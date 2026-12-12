"""Read-only SQLite, CSV, and campaign-brief query engine enforcing `as_of` cutoffs.

IMPORTANT: This module must NEVER read gold/worked output files during inference.
"""

from __future__ import annotations

import csv
import math
import re
import sqlite3
from contextlib import contextmanager
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional

from .config import CAMPAIGN_BRIEFS_DIR, DB_PATHS

DELIVERY_ID_RE = re.compile(r"\bdelivery_\d+\b")
CAMPAIGN_ID_IN_BRIEF_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`", re.IGNORECASE)


@contextmanager
def _open_ro(db_key: str) -> Iterator[sqlite3.Connection]:
    db_path = DB_PATHS[db_key]
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _parse_optional_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    return float(s)


def _round_clean(val: Optional[float], digits: int = 2) -> Optional[int | float]:
    if val is None:
        return None
    r = round(float(val), digits)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


def format_ms_timestamp(ms: int) -> str:
    """Format milliseconds into MM:SS or MM:SS.d (matching challenge timestamp style)."""
    total_tenths = round(ms / 100.0)
    tenths = total_tenths % 10
    total_seconds = total_tenths // 10
    minutes = total_seconds // 60
    seconds = total_seconds % 60
    if tenths == 0:
        return f"{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}.{tenths}"


def format_ms_range(start_ms: int, end_ms: int) -> str:
    """Format millisecond bounds as `MM:SS–MM:SS` or `MM:SS–MM:SS.d`."""
    return f"{format_ms_timestamp(start_ms)}\u2013{format_ms_timestamp(end_ms)}"


def parse_media_paths(media_path_str: Optional[str]) -> list[str]:
    """Split newline-separated `media_path` cells (e.g. carousel ads) into relative paths."""
    if not media_path_str:
        return []
    return [line.strip() for line in str(media_path_str).splitlines() if line.strip()]


def load_requests(csv_path: Path | str) -> list[dict[str, Any]]:
    """Load and normalize marketing requests from CSV."""
    path = Path(csv_path)
    requests: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            requests.append(
                {
                    "case_id": row["case_id"].strip(),
                    "campaign_id": row["campaign_id"].strip(),
                    "question": row["question"].strip(),
                    "as_of": row["as_of"].strip(),
                    "decision_deadline": row["decision_deadline"].strip(),
                    "budget_usd": float(row["budget_usd"]),
                    "objective": row["objective"].strip(),
                    "success_event": row["success_event"].strip(),
                    "outcome_value_usd": _parse_optional_float(row.get("outcome_value_usd")),
                    "incentive_cost_usd": _parse_optional_float(row.get("incentive_cost_usd")),
                    "secondary_metric": row["secondary_metric"].strip(),
                    "secondary_operator": row["secondary_operator"].strip(),
                    "secondary_limit_pct": float(row["secondary_limit_pct"]),
                }
            )
    return requests


def _parse_brief_markdown(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    title = ""
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    m = CAMPAIGN_ID_IN_BRIEF_RE.search(text)
    campaign_id = m.group(1).strip() if m else ""

    sections: dict[str, str] = {}
    current_heading = "_header"
    buf: list[str] = []
    for line in lines:
        if line.startswith("## "):
            sections[current_heading] = "\n".join(buf).strip()
            current_heading = line[3:].strip().lower()
            buf = []
        else:
            buf.append(line)
    sections[current_heading] = "\n".join(buf).strip()

    def _extract_bullet(section_text: str, key: str) -> str:
        pat = re.compile(rf"^\s*-\s*\*\*{re.escape(key)}\*\*\s*(.+)$", re.MULTILINE | re.IGNORECASE)
        bm = pat.search(section_text)
        return bm.group(1).strip() if bm else ""

    success_sec = sections.get("success criteria", "")
    budget_sec = sections.get("budget", "")

    return {
        "campaign_id": campaign_id,
        "title": title,
        "brief_file": path.name,
        "about": sections.get("what the campaign is about", ""),
        "primary_metric": _extract_bullet(success_sec, "Primary metric"),
        "qualifying_outcome": _extract_bullet(success_sec, "Qualifying outcome"),
        "total_budget": _extract_bullet(budget_sec, "Total budget"),
        "testing_allowance": _extract_bullet(budget_sec, "Testing allowance"),
        "decision_deadline_note": _extract_bullet(budget_sec, "Decision deadline"),
        "raw_markdown": text,
    }


@lru_cache(maxsize=1)
def _load_all_briefs() -> dict[str, dict[str, Any]]:
    briefs: dict[str, dict[str, Any]] = {}
    for md_path in sorted(CAMPAIGN_BRIEFS_DIR.glob("*.md")):
        parsed = _parse_brief_markdown(md_path)
        cid = parsed.get("campaign_id")
        if cid:
            briefs[cid] = parsed
    return briefs


def get_campaign_brief(campaign_id: str) -> dict[str, Any]:
    """Return parsed campaign brief for `campaign_id`."""
    briefs = _load_all_briefs()
    if campaign_id not in briefs:
        raise KeyError(f"Campaign brief not found for campaign_id='{campaign_id}'")
    return dict(briefs[campaign_id])


def _classify_outcome_status(row: Optional[sqlite3.Row]) -> str:
    if row is None:
        return "unavailable"
    if row["count"] is None:
        return "pending"
    mdef = (row["measurement_definition"] or "").lower()
    if (
        "final day is incomplete" in mdef
        or "final day is a partial export" in mdef
        or "partial window" in mdef
    ):
        return "partial_window"
    return "confirmed"


def _evaluate_secondary_operator(
    numerator: int,
    denominator: int,
    operator: str,
    limit_pct: float,
) -> Optional[bool]:
    if denominator <= 0:
        return None
    rate_frac = Fraction(numerator * 100, denominator)
    limit_frac = Fraction(str(limit_pct))
    if operator == "<=":
        return rate_frac <= limit_frac
    if operator == ">=":
        return rate_frac >= limit_frac
    if operator == "<":
        return rate_frac < limit_frac
    if operator == ">":
        return rate_frac > limit_frac
    if operator == "==":
        return rate_frac == limit_frac
    raise ValueError(f"Unsupported secondary_operator: '{operator}'")


def _format_ad_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "ad_id": row["ad_id"],
        "campaign_id": row["campaign_id"],
        "ad_source": row["ad_source"],
        "brand": row["brand"],
        "ad_copy": row["ad_copy"],
        "cta": row["cta"],
        "media_paths": parse_media_paths(row["media_path"]),
    }


def _format_scope_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "scope_id": row["scope_id"],
        "case_id": row["case_id"],
        "country": row["country"],
        "region": row["region"],
        "audience": row["audience"],
        "platform": row["platform"],
        "channel": row["channel"],
        "device": row["device"],
        "os": row["os"],
        "language": row["language"],
        "age_band": row["age_band"],
        "eligible": None if row["eligible"] is None else bool(row["eligible"]),
        "max_spend_usd": row["max_spend_usd"],
    }


def _fetch_latest_outcomes(
    conn_out: sqlite3.Connection,
    delivery_id: str,
    as_of: str,
    success_event: Optional[str],
) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    """Return (primary_outcome_dict, funnel_and_other_reports) for delivery <= as_of."""
    rows = conn_out.execute(
        """
        SELECT report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition
        FROM outcome_reports
        WHERE delivery_id = ? AND reported_on <= ?
        ORDER BY reported_on DESC, report_id DESC
        """,
        (delivery_id, as_of),
    ).fetchall()

    latest_by_key: dict[tuple[str, str], sqlite3.Row] = {}
    for r in rows:
        key = (r["stage"], r["event"])
        if key not in latest_by_key:
            latest_by_key[key] = r

    primary_row: Optional[sqlite3.Row] = None
    if success_event:
        primary_row = latest_by_key.get(("outcome", success_event))

    primary_dict: Optional[dict[str, Any]] = None
    if primary_row is not None:
        primary_dict = {
            "report_id": primary_row["report_id"],
            "delivery_id": primary_row["delivery_id"],
            "event": primary_row["event"],
            "stage": primary_row["stage"],
            "count": primary_row["count"],
            "reported_on": primary_row["reported_on"],
            "settles_on": primary_row["settles_on"],
            "measurement_definition": primary_row["measurement_definition"],
            "status": _classify_outcome_status(primary_row),
        }

    funnel_reports: list[dict[str, Any]] = []
    for (stage, event), r in sorted(latest_by_key.items()):
        if success_event and stage == "outcome" and event == success_event:
            continue
        funnel_reports.append(
            {
                "report_id": r["report_id"],
                "event": r["event"],
                "stage": r["stage"],
                "count": r["count"],
                "reported_on": r["reported_on"],
                "settles_on": r["settles_on"],
                "measurement_definition": r["measurement_definition"],
                "status": _classify_outcome_status(r),
            }
        )

    return primary_dict, funnel_reports


def _fetch_latest_secondary(
    conn_sec: sqlite3.Connection,
    delivery_id: str,
    as_of: str,
    secondary_metric: Optional[str],
    secondary_operator: str,
    secondary_limit_pct: Optional[float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (target_secondary_dict, other_secondary_reports) for delivery <= as_of."""
    rows = conn_sec.execute(
        """
        SELECT report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on
        FROM secondary_reports
        WHERE delivery_id = ? AND reported_on <= ?
        ORDER BY reported_on DESC, report_id DESC
        """,
        (delivery_id, as_of),
    ).fetchall()

    latest_by_metric: dict[str, sqlite3.Row] = {}
    for r in rows:
        if r["metric"] not in latest_by_metric:
            latest_by_metric[r["metric"]] = r

    def _build_sec(r: Optional[sqlite3.Row], metric_name: Optional[str]) -> dict[str, Any]:
        if r is None:
            return {
                "report_id": None,
                "name": metric_name,
                "value": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": None,
                "numerator": None,
                "denominator": None,
                "window_days": None,
                "reported_on": None,
                "settles_on": None,
            }
        num = r["numerator"]
        den = r["denominator"]
        if num is None:
            return {
                "report_id": r["report_id"],
                "name": r["metric"],
                "value": None,
                "unit": "percent",
                "status": "pending",
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": None,
                "numerator": None,
                "denominator": den,
                "window_days": r["window_days"],
                "reported_on": r["reported_on"],
                "settles_on": r["settles_on"],
            }
        if den is None or den == 0:
            return {
                "report_id": r["report_id"],
                "name": r["metric"],
                "value": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": None,
                "numerator": num,
                "denominator": den,
                "window_days": r["window_days"],
                "reported_on": r["reported_on"],
                "settles_on": r["settles_on"],
            }
        rate_val = _round_clean((num / den) * 100.0, 2)
        meets = (
            _evaluate_secondary_operator(num, den, secondary_operator, secondary_limit_pct)
            if secondary_limit_pct is not None
            else None
        )
        return {
            "report_id": r["report_id"],
            "name": r["metric"],
            "value": rate_val,
            "unit": "percent",
            "status": "confirmed",
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": meets,
            "numerator": num,
            "denominator": den,
            "window_days": r["window_days"],
            "reported_on": r["reported_on"],
            "settles_on": r["settles_on"],
        }

    target_row = latest_by_metric.get(secondary_metric) if secondary_metric else None
    target_sec = _build_sec(target_row, secondary_metric)

    others: list[dict[str, Any]] = []
    for m_name, r in sorted(latest_by_metric.items()):
        if secondary_metric and m_name == secondary_metric:
            continue
        others.append(_build_sec(r, m_name))

    return target_sec, others


def _fetch_ad_limit(
    conn_lim: sqlite3.Connection,
    scope_id: str,
    ad_id: str,
    as_of: str,
) -> tuple[Optional[dict[str, Any]], list[dict[str, Any]]]:
    """Return (active_ad_limit, scheduled_future_limits_reported_by_as_of)."""
    active_row = conn_lim.execute(
        """
        SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, effective_on, reported_on, reason
        FROM ad_limits
        WHERE scope_id = ? AND ad_id = ? AND reported_on <= ? AND effective_on <= ?
        ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
        LIMIT 1
        """,
        (scope_id, ad_id, as_of, as_of),
    ).fetchone()

    active_dict = dict(active_row) if active_row is not None else None

    future_rows = conn_lim.execute(
        """
        SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, effective_on, reported_on, reason
        FROM ad_limits
        WHERE scope_id = ? AND ad_id = ? AND reported_on <= ? AND effective_on > ?
        ORDER BY effective_on ASC, reported_on DESC, limit_id DESC
        """,
        (scope_id, ad_id, as_of, as_of),
    ).fetchall()

    return active_dict, [dict(r) for r in future_rows]


def _compute_primary_metric(
    *,
    objective: str,
    spend_usd: float,
    outcome_status: str,
    qualifying_outcomes: Optional[int],
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float],
) -> dict[str, Any]:
    if objective == "max_confirmed_outcomes":
        return {
            "name": "max_confirmed_outcomes",
            "value": qualifying_outcomes if outcome_status in ("confirmed", "partial_window") else None,
            "unit": "count",
            "status": outcome_status,
        }

    if objective == "net_value":
        val: Optional[int | float] = None
        net_after_incentive: Optional[int | float] = None
        if outcome_status in ("confirmed", "partial_window") and qualifying_outcomes is not None:
            if outcome_value_usd is not None:
                val = _round_clean(qualifying_outcomes * outcome_value_usd - spend_usd, 2)
                if incentive_cost_usd is not None:
                    net_after_incentive = _round_clean(
                        qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd,
                        2,
                    )
        res: dict[str, Any] = {
            "name": "net_value",
            "value": val,
            "unit": "USD",
            "status": outcome_status,
        }
        if net_after_incentive is not None:
            res["net_value_after_incentive_usd"] = net_after_incentive
        if val is not None and spend_usd > 0:
            res["net_return_per_dollar"] = round(val / spend_usd, 4)
        return res

    # Default: cost_per_outcome
    cpo: Optional[int | float] = None
    if outcome_status in ("confirmed", "partial_window") and qualifying_outcomes is not None and qualifying_outcomes > 0:
        cpo = _round_clean(spend_usd / qualifying_outcomes, 2)
    return {
        "name": "cost_per_outcome",
        "value": cpo,
        "unit": "USD",
        "status": outcome_status,
    }


def _build_delivery_record(
    *,
    dr_row: sqlite3.Row,
    scope_dict: Optional[dict[str, Any]],
    ad_dict: Optional[dict[str, Any]],
    as_of: str,
    success_event: Optional[str],
    secondary_metric: Optional[str],
    secondary_operator: str,
    secondary_limit_pct: Optional[float],
    objective: str,
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float],
    conn_out: sqlite3.Connection,
    conn_sec: sqlite3.Connection,
    conn_lim: sqlite3.Connection,
) -> dict[str, Any]:
    delivery_id = dr_row["delivery_id"]
    scope_id = dr_row["scope_id"]
    ad_id = dr_row["ad_id"]
    spend_usd = float(dr_row["spend_usd"])

    primary_outcome, funnel_reports = _fetch_latest_outcomes(
        conn_out, delivery_id, as_of, success_event
    )
    outcome_status = primary_outcome["status"] if primary_outcome else "unavailable"
    qualifying_outcomes = primary_outcome["count"] if primary_outcome else None

    primary = _compute_primary_metric(
        objective=objective,
        spend_usd=spend_usd,
        outcome_status=outcome_status,
        qualifying_outcomes=qualifying_outcomes,
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
    )

    secondary, other_secondary = _fetch_latest_secondary(
        conn_sec,
        delivery_id,
        as_of,
        secondary_metric,
        secondary_operator,
        secondary_limit_pct,
    )

    active_limit, future_limits = _fetch_ad_limit(conn_lim, scope_id, ad_id, as_of)
    scope_cap = scope_dict["max_spend_usd"] if scope_dict else None
    ad_cap = active_limit["max_spend_usd"] if active_limit else None
    caps = [c for c in (scope_cap, ad_cap) if c is not None]
    effective_max_spend = min(caps) if caps else None

    return {
        "delivery_id": delivery_id,
        "ad_id": ad_id,
        "ad_source": ad_dict["ad_source"] if ad_dict else None,
        "brand": ad_dict["brand"] if ad_dict else None,
        "scope_id": scope_id,
        "scope": scope_dict,
        "eligible": scope_dict["eligible"] if scope_dict else None,
        "delivery_date": dr_row["delivery_date"],
        "impressions": dr_row["impressions"],
        "clicks": dr_row["clicks"],
        "interactions": dr_row["interactions"],
        "video_starts": dr_row["video_starts"],
        "spend_usd": _round_clean(spend_usd, 2),
        "qualifying_outcomes": qualifying_outcomes,
        "primary": primary,
        "outcome_report": primary_outcome,
        "funnel_reports": funnel_reports,
        "secondary": secondary,
        "other_secondary_reports": other_secondary,
        "scope_max_spend_usd": scope_cap,
        "ad_limit": active_limit,
        "scheduled_future_limits": future_limits,
        "remaining_capacity": active_limit["remaining_capacity"] if active_limit else None,
        "effective_max_spend_usd": effective_max_spend,
    }


def _pool_deliveries(
    deliveries: list[dict[str, Any]],
    *,
    objective: str,
    secondary_metric: Optional[str],
    secondary_operator: str,
    secondary_limit_pct: Optional[float],
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float],
) -> dict[str, Any]:
    """Pool metrics across multiple deliveries while preserving unsettled statuses.

    NEVER coerces `None` (`pending`/`unavailable`) counts or numerators to `0`.
    """
    delivery_ids = [d["delivery_id"] for d in deliveries]
    total_spend = round(sum(float(d["spend_usd"]) for d in deliveries), 2)
    per_delivery_statuses = [
        {
            "delivery_id": d["delivery_id"],
            "spend_usd": d["spend_usd"],
            "qualifying_outcomes": d["qualifying_outcomes"],
            "primary_status": d["primary"]["status"],
            "primary_value": d["primary"]["value"],
            "secondary_status": d["secondary"]["status"],
            "secondary_value": d["secondary"]["value"],
            "secondary_numerator": d["secondary"]["numerator"],
            "secondary_denominator": d["secondary"]["denominator"],
            "meets_limit": d["secondary"]["meets_limit"],
        }
        for d in deliveries
    ]

    # Primary pooling
    p_statuses = [d["primary"]["status"] for d in deliveries]
    settled_primary = [
        d for d in deliveries if d["primary"]["status"] in ("confirmed", "partial_window") and d["qualifying_outcomes"] is not None
    ]
    settled_outcomes_sum = sum(int(d["qualifying_outcomes"]) for d in settled_primary)
    settled_spend_sum = round(sum(float(d["spend_usd"]) for d in settled_primary), 2)

    if any(s == "unavailable" for s in p_statuses) and not any(s == "pending" for s in p_statuses):
        pooled_p_status = "unavailable"
    elif any(s == "pending" for s in p_statuses):
        pooled_p_status = "pending"
    elif any(s == "unavailable" for s in p_statuses):
        pooled_p_status = "unavailable"
    elif any(s == "partial_window" for s in p_statuses):
        pooled_p_status = "partial_window"
    else:
        pooled_p_status = "confirmed"

    if pooled_p_status in ("confirmed", "partial_window") and len(settled_primary) == len(deliveries):
        pooled_primary = _compute_primary_metric(
            objective=objective,
            spend_usd=total_spend,
            outcome_status=pooled_p_status,
            qualifying_outcomes=settled_outcomes_sum,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
        pooled_qualifying_outcomes: Optional[int] = settled_outcomes_sum
    else:
        pooled_primary = {
            "name": objective,
            "value": None,
            "unit": "count" if objective == "max_confirmed_outcomes" else "USD",
            "status": pooled_p_status,
        }
        pooled_qualifying_outcomes = None

    # Secondary pooling
    s_statuses = [d["secondary"]["status"] for d in deliveries]
    settled_sec = [
        d
        for d in deliveries
        if d["secondary"]["status"] == "confirmed"
        and d["secondary"]["numerator"] is not None
        and d["secondary"]["denominator"] not in (None, 0)
    ]
    if any(s == "pending" for s in s_statuses):
        pooled_s_status = "pending"
    elif any(s == "unavailable" for s in s_statuses):
        pooled_s_status = "unavailable"
    else:
        pooled_s_status = "confirmed"

    if pooled_s_status == "confirmed" and len(settled_sec) == len(deliveries):
        num_sum = sum(int(d["secondary"]["numerator"]) for d in settled_sec)
        den_sum = sum(int(d["secondary"]["denominator"]) for d in settled_sec)
        if den_sum > 0:
            sec_val = _round_clean((num_sum / den_sum) * 100.0, 2)
            meets = (
                _evaluate_secondary_operator(num_sum, den_sum, secondary_operator, secondary_limit_pct)
                if secondary_limit_pct is not None
                else None
            )
            pooled_secondary = {
                "name": secondary_metric,
                "value": sec_val,
                "unit": "percent",
                "status": "confirmed",
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": meets,
                "numerator": num_sum,
                "denominator": den_sum,
            }
        else:
            pooled_secondary = {
                "name": secondary_metric,
                "value": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": None,
                "numerator": num_sum,
                "denominator": den_sum,
            }
    else:
        pooled_secondary = {
            "name": secondary_metric,
            "value": None,
            "unit": "percent",
            "status": pooled_s_status,
            "operator": secondary_operator,
            "limit": secondary_limit_pct,
            "meets_limit": None,
            "numerator": None,
            "denominator": None,
        }

    result: dict[str, Any] = {
        "delivery_ids": delivery_ids,
        "total_spend_usd": _round_clean(total_spend, 2),
        "qualifying_outcomes": pooled_qualifying_outcomes,
        "primary": pooled_primary,
        "secondary": pooled_secondary,
        "per_delivery": per_delivery_statuses,
    }
    if len(settled_primary) < len(deliveries) and settled_primary:
        result["settled_subset_summary"] = {
            "settled_delivery_ids": [d["delivery_id"] for d in settled_primary],
            "settled_spend_usd": _round_clean(settled_spend_sum, 2),
            "settled_qualifying_outcomes": settled_outcomes_sum,
        }
    return result


def get_case_evidence(case_row: dict[str, Any]) -> dict[str, Any]:
    """Retrieve full `<= as_of` structured evidence bundle for a marketing request."""
    case_id = str(case_row["case_id"]).strip()
    campaign_id = str(case_row["campaign_id"]).strip()
    as_of = str(case_row["as_of"]).strip()
    question = str(case_row.get("question", "")).strip()
    objective = str(case_row.get("objective", "cost_per_outcome")).strip()
    success_event = str(case_row.get("success_event", "")).strip() or None
    outcome_value_usd = _parse_optional_float(case_row.get("outcome_value_usd"))
    incentive_cost_usd = _parse_optional_float(case_row.get("incentive_cost_usd"))
    secondary_metric = str(case_row.get("secondary_metric", "")).strip() or None
    secondary_operator = str(case_row.get("secondary_operator", "<=")).strip() or "<="
    secondary_limit_pct = _parse_optional_float(case_row.get("secondary_limit_pct"))

    brief = get_campaign_brief(campaign_id)

    with (
        _open_ro("ads") as conn_ads,
        _open_ro("case_scopes") as conn_cs,
        _open_ro("delivery_report") as conn_dr,
        _open_ro("outcome_reports") as conn_out,
        _open_ro("secondary_reports") as conn_sec,
        _open_ro("ad_limits") as conn_lim,
        _open_ro("ab_tests") as conn_ab,
        _open_ro("video_segment_metrics") as conn_vid,
    ):
        # 1. Scopes for this case
        scope_rows = conn_cs.execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
        eligible_scopes: list[dict[str, Any]] = []
        ineligible_scopes: list[dict[str, Any]] = []
        scope_by_id: dict[str, dict[str, Any]] = {}
        for r in scope_rows:
            sd = _format_scope_row(r)
            scope_by_id[sd["scope_id"]] = sd
            if sd["eligible"]:
                eligible_scopes.append(sd)
            else:
                ineligible_scopes.append(sd)

        # 2. Ads for this campaign (campaign + peer)
        ad_rows = conn_ads.execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        ).fetchall()
        ads_by_id: dict[str, dict[str, Any]] = {}
        for r in ad_rows:
            ad_d = _format_ad_row(r)
            ads_by_id[ad_d["ad_id"]] = ad_d

        def _get_ad(ad_id: str) -> Optional[dict[str, Any]]:
            if ad_id in ads_by_id:
                return ads_by_id[ad_id]
            r = conn_ads.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
            if r is not None:
                ad_d = _format_ad_row(r)
                ads_by_id[ad_id] = ad_d
                return ad_d
            return None

        def _get_scope(scope_id: str) -> Optional[dict[str, Any]]:
            if scope_id in scope_by_id:
                return scope_by_id[scope_id]
            r = conn_cs.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (scope_id,)).fetchone()
            if r is not None:
                return _format_scope_row(r)
            return None

        # 3. Candidate deliveries for case's scopes with delivery_date <= as_of
        candidates: list[dict[str, Any]] = []
        candidate_by_delivery: dict[str, dict[str, Any]] = {}
        if scope_by_id:
            placeholders = ",".join("?" for _ in scope_by_id)
            dr_rows = conn_dr.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
                ORDER BY scope_id, ad_id, delivery_date, delivery_id
                """,
                (*sorted(scope_by_id.keys()), as_of),
            ).fetchall()
            for dr_row in dr_rows:
                rec = _build_delivery_record(
                    dr_row=dr_row,
                    scope_dict=scope_by_id.get(dr_row["scope_id"]),
                    ad_dict=_get_ad(dr_row["ad_id"]),
                    as_of=as_of,
                    success_event=success_event,
                    secondary_metric=secondary_metric,
                    secondary_operator=secondary_operator,
                    secondary_limit_pct=secondary_limit_pct,
                    objective=objective,
                    outcome_value_usd=outcome_value_usd,
                    incentive_cost_usd=incentive_cost_usd,
                    conn_out=conn_out,
                    conn_sec=conn_sec,
                    conn_lim=conn_lim,
                )
                candidates.append(rec)
                candidate_by_delivery[rec["delivery_id"]] = rec

        # Pool any (ad_id, scope_id) groups that have >1 delivery
        grouped_cands: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for c in candidates:
            grouped_cands.setdefault((c["ad_id"], c["scope_id"]), []).append(c)
        pooled_candidates: list[dict[str, Any]] = []
        for (ad_id, scope_id), group in grouped_cands.items():
            if len(group) > 1:
                pooled = _pool_deliveries(
                    group,
                    objective=objective,
                    secondary_metric=secondary_metric,
                    secondary_operator=secondary_operator,
                    secondary_limit_pct=secondary_limit_pct,
                    outcome_value_usd=outcome_value_usd,
                    incentive_cost_usd=incentive_cost_usd,
                )
                pooled["ad_id"] = ad_id
                pooled["scope_id"] = scope_id
                pooled["eligible"] = group[0]["eligible"]
                pooled["effective_max_spend_usd"] = group[0]["effective_max_spend_usd"]
                pooled_candidates.append(pooled)

        # 4. Explicit `delivery_XXXX` IDs referenced in question + same-campaign peer deliveries (<= as_of)
        question_delivery_ids = sorted(set(DELIVERY_ID_RE.findall(question)))
        referenced_deliveries: list[dict[str, Any]] = []
        seen_ref_ids: set[str] = set()

        for q_did in question_delivery_ids:
            if q_did in candidate_by_delivery:
                continue
            dr_row = conn_dr.execute(
                "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
                (q_did, as_of),
            ).fetchone()
            if dr_row is not None:
                rec = _build_delivery_record(
                    dr_row=dr_row,
                    scope_dict=_get_scope(dr_row["scope_id"]),
                    ad_dict=_get_ad(dr_row["ad_id"]),
                    as_of=as_of,
                    success_event=success_event,
                    secondary_metric=secondary_metric,
                    secondary_operator=secondary_operator,
                    secondary_limit_pct=secondary_limit_pct,
                    objective=objective,
                    outcome_value_usd=outcome_value_usd,
                    incentive_cost_usd=incentive_cost_usd,
                    conn_out=conn_out,
                    conn_sec=conn_sec,
                    conn_lim=conn_lim,
                )
                rec["reference_reason"] = "mentioned_in_question"
                referenced_deliveries.append(rec)
                seen_ref_ids.add(q_did)

        # Same-campaign peer deliveries (ad_source == 'peer' and delivery_date <= as_of)
        peer_ad_ids = [ad_id for ad_id, ad in ads_by_id.items() if ad["ad_source"] == "peer"]
        if peer_ad_ids:
            placeholders = ",".join("?" for _ in peer_ad_ids)
            peer_dr_rows = conn_dr.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE ad_id IN ({placeholders}) AND delivery_date <= ?
                ORDER BY delivery_date DESC, delivery_id
                """,
                (*peer_ad_ids, as_of),
            ).fetchall()
            for dr_row in peer_dr_rows:
                did = dr_row["delivery_id"]
                if did in candidate_by_delivery or did in seen_ref_ids:
                    continue
                rec = _build_delivery_record(
                    dr_row=dr_row,
                    scope_dict=_get_scope(dr_row["scope_id"]),
                    ad_dict=_get_ad(dr_row["ad_id"]),
                    as_of=as_of,
                    success_event=success_event,
                    secondary_metric=secondary_metric,
                    secondary_operator=secondary_operator,
                    secondary_limit_pct=secondary_limit_pct,
                    objective=objective,
                    outcome_value_usd=outcome_value_usd,
                    incentive_cost_usd=incentive_cost_usd,
                    conn_out=conn_out,
                    conn_sec=conn_sec,
                    conn_lim=conn_lim,
                )
                rec["reference_reason"] = "same_campaign_peer"
                referenced_deliveries.append(rec)
                seen_ref_ids.add(did)

        # 5. A/B tests (`reported_on <= as_of`) touching case deliveries or question deliveries
        relevant_delivery_ids = set(candidate_by_delivery.keys()) | set(question_delivery_ids)
        ab_tests: list[dict[str, Any]] = []
        if relevant_delivery_ids:
            placeholders = ",".join("?" for _ in relevant_delivery_ids)
            comp_rows = conn_ab.execute(
                f"""
                SELECT DISTINCT comparison_id
                FROM ab_tests
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY comparison_id
                """,
                (*sorted(relevant_delivery_ids), as_of),
            ).fetchall()
            for (comp_id,) in comp_rows:
                arm_rows = conn_ab.execute(
                    """
                    SELECT * FROM ab_tests
                    WHERE comparison_id = ? AND reported_on <= ?
                    ORDER BY arm_id, delivery_id
                    """,
                    (comp_id, as_of),
                ).fetchall()
                if not arm_rows:
                    continue
                arms_grouped: dict[str, list[dict[str, Any]]] = {}
                for ar in arm_rows:
                    did = ar["delivery_id"]
                    d_rec = candidate_by_delivery.get(did)
                    if d_rec is None:
                        dr_row = conn_dr.execute(
                            "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
                            (did, as_of),
                        ).fetchone()
                        if dr_row is not None:
                            d_rec = _build_delivery_record(
                                dr_row=dr_row,
                                scope_dict=_get_scope(dr_row["scope_id"]),
                                ad_dict=_get_ad(dr_row["ad_id"]),
                                as_of=as_of,
                                success_event=success_event,
                                secondary_metric=secondary_metric,
                                secondary_operator=secondary_operator,
                                secondary_limit_pct=secondary_limit_pct,
                                objective=objective,
                                outcome_value_usd=outcome_value_usd,
                                incentive_cost_usd=incentive_cost_usd,
                                conn_out=conn_out,
                                conn_sec=conn_sec,
                                conn_lim=conn_lim,
                            )
                            if did not in seen_ref_ids:
                                d_rec_copy = dict(d_rec)
                                d_rec_copy["reference_reason"] = f"ab_test:{comp_id}"
                                referenced_deliveries.append(d_rec_copy)
                                seen_ref_ids.add(did)
                    if d_rec is not None:
                        arms_grouped.setdefault(ar["arm_id"], []).append(d_rec)

                arms_summary: dict[str, Any] = {}
                for arm_id, arm_deliveries in arms_grouped.items():
                    pooled_arm = _pool_deliveries(
                        arm_deliveries,
                        objective=objective,
                        secondary_metric=secondary_metric,
                        secondary_operator=secondary_operator,
                        secondary_limit_pct=secondary_limit_pct,
                        outcome_value_usd=outcome_value_usd,
                        incentive_cost_usd=incentive_cost_usd,
                    )
                    pooled_arm["ad_ids"] = sorted({d["ad_id"] for d in arm_deliveries})
                    pooled_arm["scope_ids"] = sorted({d["scope_id"] for d in arm_deliveries})
                    arms_summary[arm_id] = pooled_arm

                ab_tests.append(
                    {
                        "comparison_id": comp_id,
                        "assignment_method": arm_rows[0]["assignment_method"],
                        "changed_element": arm_rows[0]["changed_element"],
                        "held_fixed": arm_rows[0]["held_fixed"],
                        "reported_on": max(r["reported_on"] for r in arm_rows),
                        "arms": arms_summary,
                    }
                )

        # 6. Video segments (`reported_on <= as_of`) for all relevant deliveries
        all_vid_delivery_ids = sorted(
            set(candidate_by_delivery.keys())
            | seen_ref_ids
            | set(question_delivery_ids)
        )
        video_segments: list[dict[str, Any]] = []
        if all_vid_delivery_ids:
            placeholders = ",".join("?" for _ in all_vid_delivery_ids)
            vid_rows = conn_vid.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms, segment_report_id
                """,
                (*all_vid_delivery_ids, as_of),
            ).fetchall()
            for vr in vid_rows:
                starts = vr["playbacks_at_start"]
                ends = vr["playbacks_at_end"]
                clicks = vr["cta_clicks"]
                cta_rate = (
                    _round_clean((clicks / starts) * 100.0, 2)
                    if clicks is not None and starts > 0
                    else None
                )
                retention_pct = _round_clean((ends / starts) * 100.0, 2) if starts > 0 else None
                video_segments.append(
                    {
                        "segment_report_id": vr["segment_report_id"],
                        "delivery_id": vr["delivery_id"],
                        "segment_start_ms": vr["segment_start_ms"],
                        "segment_end_ms": vr["segment_end_ms"],
                        "timestamp_range": format_ms_range(
                            vr["segment_start_ms"], vr["segment_end_ms"]
                        ),
                        "playbacks_at_start": starts,
                        "playbacks_at_end": ends,
                        "retention_pct": retention_pct,
                        "cta_clicks": clicks,
                        "cta_clicks_per_100_playbacks": cta_rate,
                        "reported_on": vr["reported_on"],
                    }
                )

    return {
        "case": {
            "case_id": case_id,
            "campaign_id": campaign_id,
            "question": question,
            "as_of": as_of,
            "decision_deadline": case_row.get("decision_deadline"),
            "budget_usd": _round_clean(float(case_row["budget_usd"]), 2),
            "objective": objective,
            "success_event": success_event,
            "outcome_value_usd": outcome_value_usd,
            "incentive_cost_usd": incentive_cost_usd,
            "secondary_metric": secondary_metric,
            "secondary_operator": secondary_operator,
            "secondary_limit_pct": secondary_limit_pct,
        },
        "brief": brief,
        "scopes": {
            "eligible_scopes": eligible_scopes,
            "ineligible_scopes": ineligible_scopes,
        },
        "candidates": candidates,
        "pooled_candidates": pooled_candidates,
        "ab_tests": ab_tests,
        "video_segments": video_segments,
        "referenced_deliveries": referenced_deliveries,
        "all_campaign_ads": sorted(ads_by_id.values(), key=lambda a: a["ad_id"]),
    }


# ---------------------------------------------------------------------------
# Tool-callable query functions for optional multi-turn agent tool calls
# ---------------------------------------------------------------------------


def query_delivery_detail(
    delivery_id: str,
    as_of: str,
    *,
    success_event: Optional[str] = None,
    secondary_metric: Optional[str] = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: Optional[float] = None,
    objective: str = "cost_per_outcome",
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a single delivery record and all `<= as_of` reports/limits/creative."""
    with (
        _open_ro("ads") as conn_ads,
        _open_ro("case_scopes") as conn_cs,
        _open_ro("delivery_report") as conn_dr,
        _open_ro("outcome_reports") as conn_out,
        _open_ro("secondary_reports") as conn_sec,
        _open_ro("ad_limits") as conn_lim,
    ):
        dr_row = conn_dr.execute(
            "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
            (delivery_id, as_of),
        ).fetchone()
        if dr_row is None:
            return None
        scope_row = conn_cs.execute(
            "SELECT * FROM case_scopes WHERE scope_id = ?", (dr_row["scope_id"],)
        ).fetchone()
        ad_row = conn_ads.execute(
            "SELECT * FROM ads WHERE ad_id = ?", (dr_row["ad_id"],)
        ).fetchone()
        rec = _build_delivery_record(
            dr_row=dr_row,
            scope_dict=_format_scope_row(scope_row) if scope_row else None,
            ad_dict=_format_ad_row(ad_row) if ad_row else None,
            as_of=as_of,
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            objective=objective,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
            conn_out=conn_out,
            conn_sec=conn_sec,
            conn_lim=conn_lim,
        )
        rec["ad"] = _format_ad_row(ad_row) if ad_row else None
        return rec


def query_ab_test_detail(
    comparison_id: str,
    as_of: str,
    *,
    success_event: Optional[str] = None,
    secondary_metric: Optional[str] = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: Optional[float] = None,
    objective: str = "cost_per_outcome",
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a single A/B comparison and arm-level pooled metrics at `<= as_of`."""
    with (
        _open_ro("ads") as conn_ads,
        _open_ro("case_scopes") as conn_cs,
        _open_ro("delivery_report") as conn_dr,
        _open_ro("outcome_reports") as conn_out,
        _open_ro("secondary_reports") as conn_sec,
        _open_ro("ad_limits") as conn_lim,
        _open_ro("ab_tests") as conn_ab,
    ):
        arm_rows = conn_ab.execute(
            """
            SELECT * FROM ab_tests
            WHERE comparison_id = ? AND reported_on <= ?
            ORDER BY arm_id, delivery_id
            """,
            (comparison_id, as_of),
        ).fetchall()
        if not arm_rows:
            return None

        arms_grouped: dict[str, list[dict[str, Any]]] = {}
        for ar in arm_rows:
            dr_row = conn_dr.execute(
                "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
                (ar["delivery_id"], as_of),
            ).fetchone()
            if dr_row is None:
                continue
            scope_row = conn_cs.execute(
                "SELECT * FROM case_scopes WHERE scope_id = ?", (dr_row["scope_id"],)
            ).fetchone()
            ad_row = conn_ads.execute(
                "SELECT * FROM ads WHERE ad_id = ?", (dr_row["ad_id"],)
            ).fetchone()
            d_rec = _build_delivery_record(
                dr_row=dr_row,
                scope_dict=_format_scope_row(scope_row) if scope_row else None,
                ad_dict=_format_ad_row(ad_row) if ad_row else None,
                as_of=as_of,
                success_event=success_event,
                secondary_metric=secondary_metric,
                secondary_operator=secondary_operator,
                secondary_limit_pct=secondary_limit_pct,
                objective=objective,
                outcome_value_usd=outcome_value_usd,
                incentive_cost_usd=incentive_cost_usd,
                conn_out=conn_out,
                conn_sec=conn_sec,
                conn_lim=conn_lim,
            )
            arms_grouped.setdefault(ar["arm_id"], []).append(d_rec)

        arms_summary: dict[str, Any] = {}
        for arm_id, arm_deliveries in arms_grouped.items():
            pooled_arm = _pool_deliveries(
                arm_deliveries,
                objective=objective,
                secondary_metric=secondary_metric,
                secondary_operator=secondary_operator,
                secondary_limit_pct=secondary_limit_pct,
                outcome_value_usd=outcome_value_usd,
                incentive_cost_usd=incentive_cost_usd,
            )
            pooled_arm["ad_ids"] = sorted({d["ad_id"] for d in arm_deliveries})
            pooled_arm["scope_ids"] = sorted({d["scope_id"] for d in arm_deliveries})
            arms_summary[arm_id] = pooled_arm

        return {
            "comparison_id": comparison_id,
            "assignment_method": arm_rows[0]["assignment_method"],
            "changed_element": arm_rows[0]["changed_element"],
            "held_fixed": arm_rows[0]["held_fixed"],
            "reported_on": max(r["reported_on"] for r in arm_rows),
            "arms": arms_summary,
        }


def query_video_segments(delivery_id: str, as_of: str) -> list[dict[str, Any]]:
    """Fetch `video_segment_metrics` rows for `delivery_id` with `reported_on <= as_of`."""
    with _open_ro("video_segment_metrics") as conn_vid:
        rows = conn_vid.execute(
            """
            SELECT * FROM video_segment_metrics
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY segment_start_ms, segment_report_id
            """,
            (delivery_id, as_of),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for vr in rows:
            starts = vr["playbacks_at_start"]
            ends = vr["playbacks_at_end"]
            clicks = vr["cta_clicks"]
            out.append(
                {
                    "segment_report_id": vr["segment_report_id"],
                    "delivery_id": vr["delivery_id"],
                    "segment_start_ms": vr["segment_start_ms"],
                    "segment_end_ms": vr["segment_end_ms"],
                    "timestamp_range": format_ms_range(
                        vr["segment_start_ms"], vr["segment_end_ms"]
                    ),
                    "playbacks_at_start": starts,
                    "playbacks_at_end": ends,
                    "retention_pct": _round_clean((ends / starts) * 100.0, 2) if starts > 0 else None,
                    "cta_clicks": clicks,
                    "cta_clicks_per_100_playbacks": (
                        _round_clean((clicks / starts) * 100.0, 2)
                        if clicks is not None and starts > 0
                        else None
                    ),
                    "reported_on": vr["reported_on"],
                }
            )
        return out


def compute_projection_math(
    *,
    historical_spend_usd: float,
    historical_outcomes: int,
    quoted_budget_usd: float,
    outcome_value_usd: Optional[float] = None,
    incentive_cost_usd: float = 0.0,
    floor_outcomes: bool = True,
) -> dict[str, Any]:
    """Compute projected qualifying outcomes and net value for reservation/block quotes."""
    if historical_spend_usd <= 0:
        raise ValueError("historical_spend_usd must be > 0 for projection math")
    outcomes_per_dollar = historical_outcomes / historical_spend_usd
    raw_projected = quoted_budget_usd * outcomes_per_dollar
    projected_outcomes = (
        math.floor(raw_projected + 1e-12) if floor_outcomes else round(raw_projected, 4)
    )
    projected_cpo = (
        _round_clean(quoted_budget_usd / projected_outcomes, 2)
        if projected_outcomes > 0
        else None
    )
    res: dict[str, Any] = {
        "historical_spend_usd": _round_clean(historical_spend_usd, 2),
        "historical_outcomes": int(historical_outcomes),
        "outcomes_per_dollar": round(outcomes_per_dollar, 6),
        "quoted_budget_usd": _round_clean(quoted_budget_usd, 2),
        "raw_projected_outcomes": round(raw_projected, 6),
        "projected_outcomes": projected_outcomes,
        "projected_cost_per_outcome": projected_cpo,
    }
    if outcome_value_usd is not None:
        unit_net = float(outcome_value_usd) - float(incentive_cost_usd or 0.0)
        gross_contrib = projected_outcomes * unit_net
        net_val = gross_contrib - quoted_budget_usd
        res["unit_contribution_after_incentive_usd"] = _round_clean(unit_net, 2)
        res["gross_contribution_usd"] = _round_clean(gross_contrib, 2)
        res["projected_net_value_usd"] = _round_clean(net_val, 2)
    return res
