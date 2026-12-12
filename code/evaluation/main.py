"""Automated evaluator and usage reporter for "Are the Campaigns Working?".

Supports two CLI modes:
  1. --mode sample : Audits predicted sample output against `dataset/sample_output.csv`
                     and full deterministic Evidence/Reasoning/Decision checks.
  2. --mode scored : Audits all 500 rows of `output.csv` against `get_case_evidence()`
                     (zero leakage: never touches `sample_output.csv`), writes
                     `code/evaluation/evaluation.md` (500 per-case verdicts) and
                     `code/evaluation/usage_report.md` (strictly filtered by `run_id`).

Must run cleanly from repo root via:
  python code/evaluation/main.py ...
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

# Ensure `code/` is first on sys.path so `from src import ...` works cleanly
# without colliding with Python's stdlib `code` module.
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src import config, data_tools, quota_tracker  # noqa: E402

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

VALID_STATUSES = frozenset(
    {"confirmed", "pending", "unavailable", "partial_window", "projected"}
)
TIMESTAMP_RANGE_RE = re.compile(
    r"^\d{2}:\d{2}(?:\.\d+)?\s*[\u2013\-]\s*\d{2}:\d{2}(?:\.\d+)?$"
)
SHARED_CAP_ADS_RE = re.compile(
    r"shared cap covers\s+((?:ad_\d+(?:\s*(?:,|and)\s*)?)+)\s+together",
    re.IGNORECASE,
)
SHARED_CAP_RULE_RE = re.compile(
    r"shared cap published and effective on\s+(\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
AD_ID_RE = re.compile(r"\bad_\d+\b")
EXPLICIT_CAP_OVERRIDE_RE = re.compile(
    r"\b(?:override\w*|regardless of (?:the )?(?:spend )?cap|ignore (?:the )?(?:spend )?cap|waive(?:d)? cap)\b",
    re.IGNORECASE,
)
FIXED_BLOCK_RE = re.compile(
    r"\b(?:complete block|full-budget|mutually exclusive|indivisible|reservation)\b",
    re.IGNORECASE,
)

JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "semantic_verdict": {"type": "string", "enum": ["PASS", "WARN", "FAIL"]},
        "evidence_grounding_ok": {"type": "boolean"},
        "reasoning_sound": {"type": "boolean"},
        "decision_aligned": {"type": "boolean"},
        "summary": {"type": "string"},
    },
    "required": [
        "semantic_verdict",
        "evidence_grounding_ok",
        "reasoning_sound",
        "decision_aligned",
        "summary",
    ],
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _detect_line_endings(path: Path) -> str:
    raw = path.read_bytes()
    has_crlf = b"\r\n" in raw
    has_lf = b"\n" in raw.replace(b"\r\n", b"")
    if has_crlf and has_lf:
        return "MIXED"
    if has_crlf:
        return "CRLF"
    if has_lf:
        return "LF"
    return "NONE"


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    line_endings = _detect_line_endings(path)
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]
    return fieldnames, rows, line_endings


def _parse_json_array(raw: Any, col_name: str) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
    if raw is None:
        return None, f"{col_name}: missing value"
    text = str(raw).strip()
    if not text:
        return None, f"{col_name}: empty string (expected JSON array)"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"{col_name}: invalid JSON ({exc})"
    if not isinstance(parsed, list):
        return None, f"{col_name}: expected JSON array, got {type(parsed).__name__}"
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            return None, f"{col_name}[{idx}]: expected JSON object, got {type(item).__name__}"
    return parsed, None


def _evaluate_operator_float(
    value: float, operator: str, limit: float, tol: float = 1e-6
) -> Optional[bool]:
    if operator == "<=":
        return value <= limit + tol
    if operator == ">=":
        return value >= limit - tol
    if operator == "<":
        return value < limit - tol
    if operator == ">":
        return value > limit + tol
    if operator == "==":
        return abs(value - limit) <= tol
    return None


def _evaluate_operator_fraction(
    numerator: int, denominator: int, operator: str, limit_pct: float
) -> Optional[bool]:
    if denominator <= 0:
        return None
    rate_frac = Fraction(int(numerator) * 100, int(denominator))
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
    return None


def _extract_shared_caps(question: str, as_of: str) -> list[dict[str, Any]]:
    """Parse effective-dated shared ad caps explicitly stated in `question`."""
    ads_match = SHARED_CAP_ADS_RE.search(question or "")
    if not ads_match:
        return []
    ad_ids = sorted(set(AD_ID_RE.findall(ads_match.group(1))))
    if not ad_ids:
        return []
    rules = [
        (m.group(1), float(m.group(2)))
        for m in SHARED_CAP_RULE_RE.finditer(question or "")
        if m.group(1) <= as_of
    ]
    if not rules:
        return []
    rules.sort(key=lambda x: x[0])
    eff_date, cap_usd = rules[-1]
    return [{"ad_ids": set(ad_ids), "effective_on": eff_date, "max_spend_usd": cap_usd}]


def _collect_valid_source_ids(ev: dict[str, Any]) -> set[str]:
    """Collect every valid `<= as_of` source_id present in `get_case_evidence()`."""
    case_meta = ev["case"]
    valid: set[str] = {case_meta["case_id"], case_meta["campaign_id"]}

    for s in ev["scopes"]["eligible_scopes"] + ev["scopes"]["ineligible_scopes"]:
        valid.add(s["scope_id"])
    for a in ev["all_campaign_ads"]:
        valid.add(a["ad_id"])
    for d in ev["candidates"] + ev["referenced_deliveries"]:
        valid.add(d["delivery_id"])
        if d.get("scope_id"):
            valid.add(d["scope_id"])
        if d.get("ad_id"):
            valid.add(d["ad_id"])
        if d.get("outcome_report") and d["outcome_report"].get("report_id"):
            valid.add(d["outcome_report"]["report_id"])
        for fr in d.get("funnel_reports", []):
            if fr.get("report_id"):
                valid.add(fr["report_id"])
        if d.get("secondary") and d["secondary"].get("report_id"):
            valid.add(d["secondary"]["report_id"])
        for osr in d.get("other_secondary_reports", []):
            if osr.get("report_id"):
                valid.add(osr["report_id"])
        if d.get("ad_limit") and d["ad_limit"].get("limit_id"):
            valid.add(d["ad_limit"]["limit_id"])
        for fl in d.get("scheduled_future_limits", []):
            if fl.get("limit_id"):
                valid.add(fl["limit_id"])
    for ab in ev["ab_tests"]:
        valid.add(ab["comparison_id"])
    for vs in ev["video_segments"]:
        valid.add(vs["segment_report_id"])

    return valid


def _classify_unknown_source_id(source_id: str, as_of: str) -> str:
    """Check if an unknown `source_id` exists in SQLite after `as_of` (leak) or is fabricated."""
    prefix_table = {
        "delivery": ("delivery_report", "delivery_report", "delivery_id", "delivery_date"),
        "outcome-report": ("outcome_reports", "outcome_reports", "report_id", "reported_on"),
        "secondary-report": ("secondary_reports", "secondary_reports", "report_id", "reported_on"),
        "ad-limit": ("ad_limits", "ad_limits", "limit_id", "reported_on"),
        "ab-test": ("ab_tests", "ab_tests", "comparison_id", "reported_on"),
        "video-segment": (
            "video_segment_metrics",
            "video_segment_metrics",
            "segment_report_id",
            "reported_on",
        ),
    }
    prefix = source_id.split("_", 1)[0]
    spec = prefix_table.get(prefix)
    if spec is None:
        return f"unknown/out-of-scope source_id '{source_id}'"
    db_key, table, id_col, date_col = spec
    db_path = config.DB_PATHS.get(db_key)
    if not db_path or not db_path.exists():
        return f"unknown source_id '{source_id}'"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        row = conn.execute(
            f"SELECT {date_col} FROM {table} WHERE {id_col} = ? LIMIT 1",
            (source_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is not None and str(row[0]) > as_of:
        return f"post-cutoff leak '{source_id}' ({date_col}={row[0]} > as_of={as_of})"
    if row is not None:
        return f"out-of-scope source_id '{source_id}'"
    return f"fabricated/non-existent source_id '{source_id}'"


def _load_traces(traces_path: Optional[Path], run_id: Optional[str]) -> dict[str, dict[str, Any]]:
    """Load `run_traces.jsonl` indexed by `case_id` (filtered to `run_id` when supplied)."""
    if not traces_path or not traces_path.exists():
        return {}
    by_case: dict[str, dict[str, Any]] = {}
    with traces_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if run_id and rec.get("run_id") != run_id:
                continue
            cid = rec.get("case_id")
            if cid:
                by_case[str(cid)] = rec
    return by_case


def _resolve_latest_run_id(
    traces_path: Optional[Path], ledger_path: Optional[Path]
) -> tuple[Optional[str], Optional[str]]:
    """Infer latest inference `run_id` and latest `media_preanalysis` `run_id`."""
    inference_run_id: Optional[str] = None
    media_run_id: Optional[str] = None

    if traces_path and traces_path.exists():
        with traces_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if rec.get("run_id"):
                    inference_run_id = str(rec["run_id"])

    if ledger_path and ledger_path.exists():
        with ledger_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                rid = rec.get("run_id")
                stage = rec.get("stage")
                if not rid:
                    continue
                if stage in ("inference", "repair") and inference_run_id is None:
                    inference_run_id = str(rid)
                elif stage == "inference":
                    inference_run_id = str(rid)
                if stage == "media_preanalysis":
                    media_run_id = str(rid)

    if media_run_id == inference_run_id:
        media_run_id = None
    return inference_run_id, media_run_id


def evaluate_case(
    req_row: dict[str, Any],
    pred_row: Optional[dict[str, str]],
    ev: dict[str, Any],
    trace_rec: Optional[dict[str, Any]] = None,
    traces_file_present: bool = False,
) -> dict[str, Any]:
    """Run full deterministic Evidence / Reasoning / Decision audit on a single case."""
    case_id = req_row["case_id"]
    as_of = req_row["as_of"]
    budget_usd = float(req_row["budget_usd"])
    objective = req_row["objective"]
    sec_op = req_row["secondary_operator"]
    sec_limit = float(req_row["secondary_limit_pct"])
    question = req_row["question"]

    ev_errors: list[str] = []
    ev_warns: list[str] = []
    rs_errors: list[str] = []
    rs_warns: list[str] = []
    dc_errors: list[str] = []
    dc_warns: list[str] = []

    if pred_row is None:
        return {
            "case_id": case_id,
            "evidence_status": "FAIL",
            "reasoning_status": "FAIL",
            "decision_status": "FAIL",
            "verdict": "FAIL",
            "reason": "Missing prediction row for case_id.",
            "parsed": None,
            "critical_failure": True,
        }

    # --- Parse columns ---
    allocs, err = _parse_json_array(pred_row.get("allocations_json"), "allocations_json")
    if err:
        dc_errors.append(err)
        allocs = []

    dm, err = _parse_json_array(pred_row.get("decision_metrics_json"), "decision_metrics_json")
    if err:
        rs_errors.append(err)
        dm = []

    cr, err = _parse_json_array(
        pred_row.get("creative_recommendations_json"), "creative_recommendations_json"
    )
    if err:
        rs_errors.append(err)
        cr = []

    cmps, err = _parse_json_array(pred_row.get("comparisons_json"), "comparisons_json")
    if err:
        rs_errors.append(err)
        cmps = []

    refs, err = _parse_json_array(pred_row.get("evidence_refs_json"), "evidence_refs_json")
    if err:
        ev_errors.append(err)
        refs = []

    unalloc_raw = pred_row.get("unallocated_budget_usd")
    unalloc_usd: Optional[float] = None
    try:
        unalloc_usd = float(str(unalloc_raw).strip())
        if not math.isfinite(unalloc_usd):
            raise ValueError("non-finite")
    except (TypeError, ValueError):
        dc_errors.append(f"unallocated_budget_usd invalid: '{unalloc_raw}'")

    rationale = str(pred_row.get("rationale") or "").strip()
    if not rationale:
        rs_errors.append("rationale is empty")

    # Build ground-truth lookup maps from `<= as_of` evidence bundle
    valid_source_ids = _collect_valid_source_ids(ev)
    all_ads = {a["ad_id"]: a for a in ev["all_campaign_ads"]}
    eligible_scope_ids = {s["scope_id"] for s in ev["scopes"]["eligible_scopes"]}
    all_scope_map = {
        s["scope_id"]: s
        for s in ev["scopes"]["eligible_scopes"] + ev["scopes"]["ineligible_scopes"]
    }

    cand_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in ev["candidates"]:
        cand_by_pair.setdefault((c["ad_id"], c["scope_id"]), []).append(c)

    pooled_by_pair = {(p["ad_id"], p["scope_id"]): p for p in ev["pooled_candidates"]}
    ref_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for rd in ev["referenced_deliveries"]:
        if rd.get("ad_id") and rd.get("scope_id"):
            ref_by_pair.setdefault((rd["ad_id"], rd["scope_id"]), rd)

    ab_by_id = {ab["comparison_id"]: ab for ab in ev["ab_tests"]}

    # --- 1. EVIDENCE CHECKS ---
    if not refs and not ev_errors:
        ev_warns.append("evidence_refs_json is empty")

    for idx, ref in enumerate(refs):
        sid = ref.get("source_id")
        detail = ref.get("detail")
        if not isinstance(sid, str) or not sid.strip():
            ev_errors.append(f"evidence_refs_json[{idx}] missing source_id")
            continue
        sid = sid.strip()
        if sid not in valid_source_ids:
            ev_errors.append(
                f"evidence_refs_json[{idx}]: {_classify_unknown_source_id(sid, as_of)}"
            )
        if not isinstance(detail, str) or not detail.strip():
            ev_warns.append(f"evidence_refs_json[{idx}] missing detail text")

    if trace_rec is not None:
        trace_as_of = trace_rec.get("as_of")
        if trace_as_of and str(trace_as_of) != as_of:
            ev_errors.append(f"trace as_of mismatch ({trace_as_of} != {as_of})")
        if trace_rec.get("evidence_retrieved") is False:
            ev_errors.append("trace indicates evidence retrieval failed")
    elif traces_file_present:
        ev_warns.append("no matching run_traces.jsonl entry for case_id/run_id")

    # --- 2. REASONING CHECKS ---
    # 2a. decision_metrics_json
    dm_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    q_lower = question.lower()
    has_question_contrib = (
        objective == "net_value"
        and req_row.get("outcome_value_usd") is None
        and ("$" in question or "contribution" in q_lower or "signed" in q_lower)
    )
    has_combined_rollout_rule = (
        "combined" in q_lower
        or "account-wide" in q_lower
        or "bundle" in q_lower
    )
    allows_explicit_block_override = bool(
        EXPLICIT_CAP_OVERRIDE_RE.search(question) and FIXED_BLOCK_RE.search(question)
    )

    for idx, item in enumerate(dm):
        aid = item.get("ad_variant_id")
        scope_obj = item.get("scope")
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        if not isinstance(aid, str) or not isinstance(sid, str):
            rs_errors.append(f"decision_metrics_json[{idx}] missing ad_variant_id or scope.scope_id")
            continue
        dm_by_pair[(aid, sid)] = item

        p_obj = item.get("primary")
        s_obj = item.get("secondary")
        if not isinstance(p_obj, dict) or not isinstance(s_obj, dict):
            rs_errors.append(f"decision_metrics_json[{idx}] missing primary or secondary object")
            continue

        p_status = p_obj.get("status")
        s_status = s_obj.get("status")
        if p_status not in VALID_STATUSES:
            rs_errors.append(f"decision_metrics_json[{idx}] invalid primary.status '{p_status}'")
        if s_status not in VALID_STATUSES:
            rs_errors.append(f"decision_metrics_json[{idx}] invalid secondary.status '{s_status}'")

        # Check secondary operator & limit consistency
        if s_obj.get("operator") != sec_op:
            rs_errors.append(
                f"decision_metrics_json[{idx}] secondary.operator '{s_obj.get('operator')}' != '{sec_op}'"
            )
        if not _is_finite_number(s_obj.get("limit")) or abs(float(s_obj["limit"]) - sec_limit) > 1e-6:
            rs_errors.append(
                f"decision_metrics_json[{idx}] secondary.limit '{s_obj.get('limit')}' != {sec_limit}"
            )

        # Verify secondary.meets_limit internal arithmetic when value is numeric
        s_val = s_obj.get("value")
        s_meets = s_obj.get("meets_limit")
        if s_status in ("pending", "unavailable") and s_val is not None:
            rs_errors.append(
                f"decision_metrics_json[{idx}] secondary.status='{s_status}' must have value=null"
            )
        if s_status == "confirmed":
            if not _is_finite_number(s_val):
                rs_errors.append(
                    f"decision_metrics_json[{idx}] confirmed secondary missing numeric value"
                )
            else:
                num = s_obj.get("numerator")
                den = s_obj.get("denominator")
                if isinstance(num, int) and isinstance(den, int) and den > 0:
                    expected_meets = _evaluate_operator_fraction(num, den, sec_op, sec_limit)
                else:
                    expected_meets = _evaluate_operator_float(float(s_val), sec_op, sec_limit, tol=0.015)
                if expected_meets is not None and s_meets is not expected_meets:
                    rs_errors.append(
                        f"decision_metrics_json[{idx}] secondary.meets_limit={s_meets} contradicts value={s_val} {sec_op} {sec_limit}"
                    )

        # Reconcile against retrieved `<= as_of` ground-truth evidence
        ev_cand = pooled_by_pair.get((aid, sid))
        if ev_cand is None and (aid, sid) in cand_by_pair:
            ev_cand = cand_by_pair[(aid, sid)][0]
        if ev_cand is None:
            ev_cand = ref_by_pair.get((aid, sid))

        if ev_cand is not None:
            ev_p = ev_cand["primary"]
            ev_s = ev_cand["secondary"]
            if p_status != "projected":
                if ev_p["status"] != p_status:
                    # Allow partial_window/confirmed note mismatch only as warn if values align
                    rs_warns.append(
                        f"decision_metrics_json[{idx}] ({aid},{sid}) primary.status='{p_status}' vs ev='{ev_p['status']}'"
                    )
                if (
                    ev_p["value"] is not None
                    and _is_finite_number(p_obj.get("value"))
                    and not (objective == "net_value" and has_question_contrib)
                ):
                    allowed_vals = [float(ev_p["value"])]
                    if ev_p.get("net_value_after_incentive_usd") is not None:
                        allowed_vals.append(float(ev_p["net_value_after_incentive_usd"]))
                    if min(abs(float(p_obj["value"]) - av) for av in allowed_vals) > 0.03:
                        rs_errors.append(
                            f"decision_metrics_json[{idx}] ({aid},{sid}) primary.value={p_obj['value']} != expected {allowed_vals}"
                        )
            if s_status != "projected":
                if ev_s["status"] != s_status:
                    rs_errors.append(
                        f"decision_metrics_json[{idx}] ({aid},{sid}) secondary.status='{s_status}' != ev='{ev_s['status']}'"
                    )
                if ev_s["value"] is not None and _is_finite_number(s_val):
                    if abs(float(s_val) - float(ev_s["value"])) > 0.02:
                        rs_errors.append(
                            f"decision_metrics_json[{idx}] ({aid},{sid}) secondary.value={s_val} != ev={ev_s['value']}"
                        )
                if s_meets is not ev_s["meets_limit"]:
                    rs_errors.append(
                        f"decision_metrics_json[{idx}] ({aid},{sid}) secondary.meets_limit={s_meets} != ev={ev_s['meets_limit']}"
                    )

    # 2b. comparisons_json
    analyzed_ids_seen: set[str] = set()
    for idx, cmp_obj in enumerate(cmps):
        status = cmp_obj.get("status")
        if status not in ("analyzed", "proposed"):
            rs_errors.append(f"comparisons_json[{idx}] invalid status '{status}'")
            continue
        for list_field in ("arms", "varied", "held_fixed"):
            val = cmp_obj.get(list_field)
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                rs_errors.append(f"comparisons_json[{idx}].{list_field} must be list[str]")

        if status == "analyzed":
            comp_id = cmp_obj.get("comparison_id")
            if not isinstance(comp_id, str) or comp_id not in ab_by_id:
                rs_errors.append(
                    f"comparisons_json[{idx}] analyzed comparison_id '{comp_id}' not in <= as_of ab_tests"
                )
            else:
                analyzed_ids_seen.add(comp_id)
                recorded_arms = set(ab_by_id[comp_id]["arms"].keys())
                pred_arms = set(cmp_obj.get("arms") or [])
                if recorded_arms and pred_arms and not pred_arms.issubset(recorded_arms):
                    rs_warns.append(
                        f"comparisons_json[{idx}] arms {sorted(pred_arms)} differ from recorded {sorted(recorded_arms)}"
                    )
            if not str(cmp_obj.get("finding") or "").strip():
                rs_errors.append(f"comparisons_json[{idx}] analyzed comparison missing finding")
        else:
            if cmp_obj.get("comparison_id") is not None:
                rs_errors.append(
                    f"comparisons_json[{idx}] proposed comparison must have comparison_id=null"
                )
            if not str(cmp_obj.get("decision_rule") or "").strip():
                rs_errors.append(f"comparisons_json[{idx}] proposed comparison missing decision_rule")
            if "estimated_cost_usd" in cmp_obj and "available_for_test_usd" in cmp_obj:
                est = cmp_obj.get("estimated_cost_usd")
                avail = cmp_obj.get("available_for_test_usd")
                fits = cmp_obj.get("fits_budget")
                if not _is_finite_number(est) or not _is_finite_number(avail):
                    rs_errors.append(f"comparisons_json[{idx}] non-numeric test feasibility cost fields")
                else:
                    if unalloc_usd is not None and abs(float(avail) - unalloc_usd) > 1e-6:
                        rs_errors.append(
                            f"comparisons_json[{idx}] available_for_test_usd={avail} != unallocated_budget_usd={unalloc_usd}"
                        )
                    expected_fits = float(avail) >= float(est) - 1e-6
                    if fits is not expected_fits:
                        rs_errors.append(
                            f"comparisons_json[{idx}] fits_budget={fits} contradicts available={avail} vs cost={est}"
                        )
            if "fits_deadline" in cmp_obj and not isinstance(cmp_obj.get("fits_deadline"), bool):
                rs_errors.append(f"comparisons_json[{idx}] fits_deadline must be boolean")

    if ab_by_id and not analyzed_ids_seen:
        rs_warns.append(
            f"case has <= as_of ab_tests {sorted(ab_by_id.keys())} not summarized in comparisons_json"
        )

    # 2c. creative_recommendations_json
    for idx, crec in enumerate(cr):
        aid = crec.get("ad_variant_id")
        if aid is not None and (not isinstance(aid, str) or aid not in all_ads):
            rs_errors.append(
                f"creative_recommendations_json[{idx}] unknown ad_variant_id '{aid}'"
            )
        if not str(crec.get("element") or "").strip():
            rs_errors.append(f"creative_recommendations_json[{idx}] missing element")
        if not str(crec.get("proposed_change") or "").strip():
            rs_errors.append(f"creative_recommendations_json[{idx}] missing proposed_change")
        sid = crec.get("source_id")
        if sid is not None:
            if not isinstance(sid, str) or sid not in valid_source_ids:
                rs_errors.append(
                    f"creative_recommendations_json[{idx}] invalid source_id '{sid}'"
                )
        ref_str = crec.get("reference")
        if isinstance(ref_str, str) and ":" in ref_str and any(ch.isdigit() for ch in ref_str):
            if re.match(r"^\d{2}:\d{2}", ref_str.strip()) and not TIMESTAMP_RANGE_RE.match(
                ref_str.strip()
            ):
                rs_warns.append(
                    f"creative_recommendations_json[{idx}] unusual timestamp format '{ref_str}'"
                )

    # --- 3. DECISION CHECKS ---
    alloc_sum = 0.0
    by_pair_spend: dict[tuple[str, str], float] = {}
    by_scope_spend: dict[str, float] = {}
    by_ad_spend: dict[str, float] = {}
    funded_dm_entries: list[dict[str, Any]] = []

    for idx, alloc in enumerate(allocs):
        aid = alloc.get("ad_variant_id")
        scope_obj = alloc.get("scope")
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt = alloc.get("allocation_usd")

        if not isinstance(aid, str) or not isinstance(sid, str):
            dc_errors.append(f"allocations_json[{idx}] missing ad_variant_id or scope.scope_id")
            continue
        if not _is_finite_number(amt) or float(amt) <= 0.0:
            dc_errors.append(f"allocations_json[{idx}] allocation_usd must be > 0, got {amt}")
            continue
        amt_f = float(amt)
        alloc_sum += amt_f
        by_pair_spend[(aid, sid)] = by_pair_spend.get((aid, sid), 0.0) + amt_f
        by_scope_spend[sid] = by_scope_spend.get(sid, 0.0) + amt_f
        by_ad_spend[aid] = by_ad_spend.get(aid, 0.0) + amt_f

        # Eligibility & campaign ad check
        scope_rec = all_scope_map.get(sid)
        ad_rec = all_ads.get(aid)
        if scope_rec is None or sid not in eligible_scope_ids:
            dc_errors.append(f"allocations_json[{idx}] scope '{sid}' is not eligible for case")
        if ad_rec is None:
            dc_errors.append(f"allocations_json[{idx}] ad '{aid}' not found in campaign ads")
        elif ad_rec.get("ad_source") != "campaign":
            dc_errors.append(
                f"allocations_json[{idx}] ad '{aid}' has ad_source='{ad_rec.get('ad_source')}' (must be 'campaign')"
            )

        # Effective cap & remaining_capacity checks
        pair_cands = cand_by_pair.get((aid, sid), [])
        if pair_cands:
            rem_caps = [c["remaining_capacity"] for c in pair_cands if c["remaining_capacity"] is not None]
            if any(rc == 0 for rc in rem_caps):
                dc_errors.append(f"allocations_json[{idx}] ({aid},{sid}) has remaining_capacity == 0")
            eff_caps = [
                c["effective_max_spend_usd"]
                for c in pair_cands
                if c["effective_max_spend_usd"] is not None
            ]
            if eff_caps:
                cap = min(eff_caps)
                if amt_f > cap + 1e-6:
                    if not (allows_explicit_block_override and cap > 0 and abs(amt_f - budget_usd) <= 1e-6):
                        dc_errors.append(
                            f"allocations_json[{idx}] ({aid},{sid}) allocation {amt_f} > effective cap {cap}"
                        )
        elif scope_rec is not None and scope_rec.get("max_spend_usd") is not None:
            cap = float(scope_rec["max_spend_usd"])
            if amt_f > cap + 1e-6:
                if not (allows_explicit_block_override and cap > 0 and abs(amt_f - budget_usd) <= 1e-6):
                    dc_errors.append(
                        f"allocations_json[{idx}] ({aid},{sid}) allocation {amt_f} > scope cap {cap}"
                    )

        # Secondary limit adherence for funded placement
        ev_cand = pooled_by_pair.get((aid, sid)) or (pair_cands[0] if pair_cands else None)
        dm_entry = dm_by_pair.get((aid, sid))
        if dm_entry:
            funded_dm_entries.append(dm_entry)

        ev_meets = ev_cand["secondary"]["meets_limit"] if ev_cand else None
        dm_sec = (
            dm_entry.get("secondary", {})
            if isinstance(dm_entry, dict) and isinstance(dm_entry.get("secondary"), dict)
            else {}
        )
        dm_meets = dm_sec.get("meets_limit")
        dm_status = dm_sec.get("status")
        if dm_entry is not None and (dm_status == "projected" or dm_meets is not None):
            effective_meets = dm_meets
        else:
            effective_meets = ev_meets
        if effective_meets is not True:
            if not has_combined_rollout_rule:
                dc_errors.append(
                    f"allocations_json[{idx}] ({aid},{sid}) does not pass secondary limit (ev={ev_meets}, dm={dm_meets}, dm_status={dm_status})"
                )

    # Check aggregate pair/scope/shared caps
    for (aid, sid), total_pair in by_pair_spend.items():
        pair_cands = cand_by_pair.get((aid, sid), [])
        eff_caps = [
            c["effective_max_spend_usd"]
            for c in pair_cands
            if c["effective_max_spend_usd"] is not None
        ]
        if eff_caps and total_pair > min(eff_caps) + 1e-6:
            cap = min(eff_caps)
            if not (allows_explicit_block_override and cap > 0 and abs(total_pair - budget_usd) <= 1e-6):
                dc_errors.append(
                    f"duplicate allocations to ({aid},{sid}) sum to {total_pair} > effective cap {cap}"
                )

    for sid, total_scope in by_scope_spend.items():
        scope_rec = all_scope_map.get(sid)
        if scope_rec and scope_rec.get("max_spend_usd") is not None:
            scap = float(scope_rec["max_spend_usd"])
            if total_scope > scap + 1e-6:
                if not (allows_explicit_block_override and scap > 0 and abs(total_scope - budget_usd) <= 1e-6):
                    dc_errors.append(
                        f"scope '{sid}' total allocation {total_scope} > scope.max_spend_usd {scap}"
                    )

    for scap in _extract_shared_caps(question, as_of):
        shared_total = sum(by_ad_spend.get(aid, 0.0) for aid in scap["ad_ids"])
        if shared_total > scap["max_spend_usd"] + 1e-6:
            dc_errors.append(
                f"shared cap on {sorted(scap['ad_ids'])} violated: {shared_total} > {scap['max_spend_usd']} (effective {scap['effective_on']})"
            )

    # Combined rollout secondary check if individual placement relied on combined rule
    if allocs and has_combined_rollout_rule:
        def _placement_meets(aid_p: str, sid_p: str) -> Optional[bool]:
            dm_e = dm_by_pair.get((aid_p, sid_p))
            p_cands = cand_by_pair.get((aid_p, sid_p), [])
            ev_c = pooled_by_pair.get((aid_p, sid_p)) or (p_cands[0] if p_cands else None)
            ev_m = ev_c["secondary"]["meets_limit"] if ev_c else None
            dm_s = (
                dm_e.get("secondary", {})
                if isinstance(dm_e, dict) and isinstance(dm_e.get("secondary"), dict)
                else {}
            )
            dm_m = dm_s.get("meets_limit")
            if dm_e is not None and (dm_s.get("status") == "projected" or dm_m is not None):
                return dm_m
            return ev_m

        indiv_all_pass = all(
            _placement_meets(a["ad_variant_id"], a["scope"]["scope_id"]) is True
            for a in allocs
            if isinstance(a.get("ad_variant_id"), str) and isinstance(a.get("scope"), dict) and isinstance(a["scope"].get("scope_id"), str)
        )
        if not indiv_all_pass:
            nums = [
                e.get("secondary", {}).get("numerator")
                for e in funded_dm_entries
                if isinstance(e.get("secondary", {}).get("numerator"), int)
                and not isinstance(e.get("secondary", {}).get("numerator"), bool)
                and isinstance(e.get("secondary", {}).get("denominator"), int)
                and not isinstance(e.get("secondary", {}).get("denominator"), bool)
            ]
            dens = [
                e.get("secondary", {}).get("denominator")
                for e in funded_dm_entries
                if isinstance(e.get("secondary", {}).get("numerator"), int)
                and not isinstance(e.get("secondary", {}).get("numerator"), bool)
                and isinstance(e.get("secondary", {}).get("denominator"), int)
                and not isinstance(e.get("secondary", {}).get("denominator"), bool)
            ]
            if not nums or not dens or sum(dens) <= 0:
                dc_errors.append(
                    "combined rollout secondary rule used without numeric numerator/denominator counts in decision_metrics_json"
                )
            else:
                comb_ok = _evaluate_operator_fraction(sum(nums), sum(dens), sec_op, sec_limit)
                if comb_ok is not True:
                    dc_errors.append(
                        f"combined funded secondary rate {sum(nums)}/{sum(dens)} fails {sec_op} {sec_limit}%"
                    )

    # Budget conservation
    if unalloc_usd is not None:
        if unalloc_usd < -1e-6:
            dc_errors.append(f"unallocated_budget_usd={unalloc_usd} < 0")
        if abs(alloc_sum + unalloc_usd - budget_usd) > 1e-6:
            dc_errors.append(
                f"budget conservation failed: allocations({alloc_sum}) + unallocated({unalloc_usd}) != budget({budget_usd})"
            )

    def _dim_status(errs: list[str], warns: list[str]) -> str:
        if errs:
            return "FAIL"
        if warns:
            return "WARN"
        return "PASS"

    ev_status = _dim_status(ev_errors, ev_warns)
    rs_status = _dim_status(rs_errors, rs_warns)
    dc_status = _dim_status(dc_errors, dc_warns)

    all_errs = ev_errors + rs_errors + dc_errors
    all_warns = ev_warns + rs_warns + dc_warns
    if all_errs:
        verdict = "FAIL"
        reason = "; ".join(all_errs[:4])
    elif all_warns:
        verdict = "WARN"
        reason = "; ".join(all_warns[:4])
    else:
        verdict = "PASS"
        reason = (
            f"All Evidence/Reasoning/Decision checks passed "
            f"(alloc=${alloc_sum:g}, unalloc=${unalloc_usd if unalloc_usd is not None else 'N/A'}, "
            f"refs={len(refs)}, dm={len(dm)})."
        )

    return {
        "case_id": case_id,
        "evidence_status": ev_status,
        "reasoning_status": rs_status,
        "decision_status": dc_status,
        "verdict": verdict,
        "reason": reason,
        "evidence_errors": ev_errors,
        "evidence_warnings": ev_warns,
        "reasoning_errors": rs_errors,
        "reasoning_warnings": rs_warns,
        "decision_errors": dc_errors,
        "decision_warnings": dc_warns,
        "critical_failure": bool(ev_errors or dc_errors or any("invalid JSON" in e or "empty" in e for e in rs_errors)),
        "parsed": {
            "allocations": allocs,
            "unallocated_budget_usd": unalloc_usd,
            "decision_metrics": dm,
            "creative_recommendations": cr,
            "comparisons": cmps,
            "evidence_refs": refs,
            "rationale": rationale,
        },
    }


def _compare_sample_against_gold(
    audit_res: dict[str, Any],
    gold_row: dict[str, str],
) -> dict[str, Any]:
    """Compare one predicted sample case against its `dataset/sample_output.csv` gold row."""
    parsed = audit_res.get("parsed")
    if parsed is None:
        return {
            "allocation_exact_match": False,
            "allocation_scope_match": False,
            "unallocated_match": False,
            "meets_limit_parity": False,
            "primary_value_parity": False,
            "comparison_presence_match": False,
            "creative_presence_match": False,
            "feasibility_parity": True,
        }

    g_allocs = json.loads(gold_row["allocations_json"])
    g_unalloc = float(gold_row["unallocated_budget_usd"])
    g_dm = json.loads(gold_row["decision_metrics_json"])
    g_cr = json.loads(gold_row["creative_recommendations_json"])
    g_cmps = json.loads(gold_row["comparisons_json"])

    p_alloc_set = {
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in parsed["allocations"]
        if isinstance(a.get("scope"), dict) and _is_finite_number(a.get("allocation_usd"))
    }
    g_alloc_set = {
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in g_allocs
    }
    p_scope_set = {(a[0], a[1]) for a in p_alloc_set}
    g_scope_set = {(a[0], a[1]) for a in g_alloc_set}

    unalloc_match = (
        parsed["unallocated_budget_usd"] is not None
        and abs(float(parsed["unallocated_budget_usd"]) - g_unalloc) <= 1e-6
    )

    p_dm_map = {
        (m["ad_variant_id"], m["scope"]["scope_id"]): m
        for m in parsed["decision_metrics"]
        if isinstance(m.get("scope"), dict)
    }
    g_dm_map = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in g_dm}

    meets_matches = []
    pval_matches = []
    for key, gm in g_dm_map.items():
        pm = p_dm_map.get(key)
        if pm is None:
            meets_matches.append(False)
            pval_matches.append(False)
            continue
        meets_matches.append(
            pm.get("secondary", {}).get("meets_limit")
            == gm.get("secondary", {}).get("meets_limit")
        )
        gpv = gm.get("primary", {}).get("value")
        ppv = pm.get("primary", {}).get("value")
        if gpv is None and ppv is None:
            pval_matches.append(True)
        elif _is_finite_number(gpv) and _is_finite_number(ppv):
            pval_matches.append(abs(float(ppv) - float(gpv)) <= 0.03)
        else:
            pval_matches.append(False)

    # Feasibility parity on proposed comparisons when gold has fits_budget / fits_deadline
    feas_ok = True
    g_proposed = [c for c in g_cmps if c.get("status") == "proposed"]
    p_proposed = [c for c in parsed["comparisons"] if c.get("status") == "proposed"]
    for gc in g_proposed:
        if "fits_budget" in gc:
            if not any(pc.get("fits_budget") is gc["fits_budget"] for pc in p_proposed):
                feas_ok = False
        if "fits_deadline" in gc:
            if not any(pc.get("fits_deadline") is gc["fits_deadline"] for pc in p_proposed):
                feas_ok = False

    return {
        "allocation_exact_match": p_alloc_set == g_alloc_set,
        "allocation_scope_match": p_scope_set == g_scope_set,
        "unallocated_match": unalloc_match,
        "meets_limit_parity": all(meets_matches) if meets_matches else True,
        "primary_value_parity": all(pval_matches) if pval_matches else True,
        "comparison_presence_match": bool(parsed["comparisons"]) == bool(g_cmps),
        "creative_presence_match": bool(parsed["creative_recommendations"]) == bool(g_cr),
        "feasibility_parity": feas_ok,
    }


def _run_llm_judge_sample(
    *,
    sample_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]],
    run_id: str,
    ledger_path: Path,
    judge_model: str,
) -> dict[str, dict[str, Any]]:
    """Run bounded Gemini Free-Tier semantic audit on `N` sampled cases (`stage='eval_judge'`)."""
    from google import genai  # Lazy import so deterministic eval requires 0 API setup

    client = genai.Client(api_key=config.require_gemini_api_key())
    limiter = quota_tracker.QuotaLimiter()
    ledger = quota_tracker.UsageLedger(ledger_path)
    results: dict[str, dict[str, Any]] = {}

    sys_instr = (
        "You are a strict marketing-plan auditor. Compare the candidate output plan against "
        "the <= as_of evidence summary and verify: (1) evidence grounding, (2) arithmetic & "
        "comparison reasoning, and (3) adherence to objective, budget, and secondary limit."
    )

    for req_row, ev, audit_res in sample_items:
        cid = req_row["case_id"]
        compact_ev = {
            "case": ev["case"],
            "eligible_scope_ids": [s["scope_id"] for s in ev["scopes"]["eligible_scopes"]],
            "candidates": [
                {
                    "ad_id": c["ad_id"],
                    "scope_id": c["scope_id"],
                    "eligible": c["eligible"],
                    "ad_source": c["ad_source"],
                    "spend_usd": c["spend_usd"],
                    "qualifying_outcomes": c["qualifying_outcomes"],
                    "primary": c["primary"],
                    "secondary": c["secondary"],
                    "effective_max_spend_usd": c["effective_max_spend_usd"],
                }
                for c in ev["candidates"]
            ],
            "ab_tests": ev["ab_tests"],
        }
        payload = {
            "evidence_summary": compact_ev,
            "predicted_plan": audit_res["parsed"],
            "deterministic_audit": {
                "verdict": audit_res["verdict"],
                "reason": audit_res["reason"],
            },
        }
        prompt_text = json.dumps(payload, ensure_ascii=False)
        est_tokens = max(1500, len(prompt_text) // 4 + 300)

        t0 = time.perf_counter()
        interaction = quota_tracker.call_with_retry(
            lambda: client.interactions.create(
                model=judge_model,
                system_instruction=sys_instr,
                input=prompt_text,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": JUDGE_JSON_SCHEMA,
                },
            ),
            limiter=limiter,
            model=judge_model,
            estimated_tokens=est_tokens,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage_counts = quota_tracker.extract_usage_counts(interaction)
        limiter.record_actual_tokens(judge_model, usage_counts["total_tokens"])
        ledger.record(
            run_id=run_id,
            stage="eval_judge",
            case_id=cid,
            model=judge_model,
            usage=interaction,
            latency_ms=latency_ms,
            cost_usd=0.0,
        )
        try:
            results[cid] = json.loads(interaction.output_text)
        except Exception as exc:  # pragma: no cover - defensive fallback
            results[cid] = {
                "semantic_verdict": "WARN",
                "evidence_grounding_ok": True,
                "reasoning_sound": True,
                "decision_aligned": True,
                "summary": f"Judge parse fallback: {exc}",
            }
    return results


def _render_evaluation_md(
    *,
    mode: str,
    input_path: Path,
    output_path: Path,
    header_ok: bool,
    line_endings: str,
    expected_count: int,
    actual_count: int,
    run_id: Optional[str],
    results: list[dict[str, Any]],
    judge_notes: Optional[dict[str, dict[str, Any]]] = None,
    sample_parity: Optional[dict[str, Any]] = None,
) -> str:
    total = len(results)
    pass_n = sum(1 for r in results if r["verdict"] == "PASS")
    warn_n = sum(1 for r in results if r["verdict"] == "WARN")
    fail_n = sum(1 for r in results if r["verdict"] == "FAIL")

    ev_pass = sum(1 for r in results if r["evidence_status"] == "PASS")
    rs_pass = sum(1 for r in results if r["reasoning_status"] == "PASS")
    dc_pass = sum(1 for r in results if r["decision_status"] == "PASS")

    lines = [
        "# Evaluation Report — \"Are the Campaigns Working?\"",
        "",
        f"- **Generated (UTC):** `{_utc_now_iso()}`",
        f"- **Mode:** `{mode}`",
        f"- **Run ID:** `{run_id or 'N/A'}`",
        f"- **Input Requests:** `{input_path.as_posix()}` ({expected_count} expected)",
        f"- **Evaluated Output:** `{output_path.as_posix()}` ({actual_count} rows, header_valid=`{header_ok}`, line_endings=`{line_endings}`)",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Count | Rate |",
        "| --- | --- | --- |",
        f"| **Overall PASS** | {pass_n} / {total} | {(pass_n / total * 100):.2f}% |" if total else "| **Overall PASS** | 0 / 0 | 0.00% |",
        f"| **Overall WARN** | {warn_n} / {total} | {(warn_n / total * 100):.2f}% |" if total else "| **Overall WARN** | 0 / 0 | 0.00% |",
        f"| **Overall FAIL** | {fail_n} / {total} | {(fail_n / total * 100):.2f}% |" if total else "| **Overall FAIL** | 0 / 0 | 0.00% |",
        f"| **Evidence PASS** | {ev_pass} / {total} | {(ev_pass / total * 100):.2f}% |" if total else "| **Evidence PASS** | 0 / 0 | 0.00% |",
        f"| **Reasoning PASS** | {rs_pass} / {total} | {(rs_pass / total * 100):.2f}% |" if total else "| **Reasoning PASS** | 0 / 0 | 0.00% |",
        f"| **Decision PASS** | {dc_pass} / {total} | {(dc_pass / total * 100):.2f}% |" if total else "| **Decision PASS** | 0 / 0 | 0.00% |",
        "",
    ]

    if sample_parity is not None:
        lines.extend(
            [
                "## Sample Parity vs `dataset/sample_output.csv`",
                "",
                "| Parity Check | Match Count | Rate |",
                "| --- | --- | --- |",
            ]
        )
        for k, v in sample_parity.items():
            lines.append(f"| `{k}` | {v['matched']} / {v['total']} | {v['rate_pct']:.2f}% |")
        lines.append("")

    if judge_notes:
        lines.extend(
            [
                f"## Optional Gemini Semantic Judge Spot Audit ({len(judge_notes)} sampled cases)",
                "",
                "| case_id | Semantic Verdict | Evidence OK | Reasoning OK | Decision OK | Summary |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for cid, note in sorted(judge_notes.items()):
            summary_clean = str(note.get("summary", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| `{cid}` | `{note.get('semantic_verdict')}` | `{note.get('evidence_grounding_ok')}` | "
                f"`{note.get('reasoning_sound')}` | `{note.get('decision_aligned')}` | {summary_clean} |"
            )
        lines.append("")

    lines.extend(
        [
            f"## Per-Case Verdicts ({total} cases)",
            "",
            "| # | case_id | Evidence | Reasoning | Decision | Verdict | Reason |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for idx, r in enumerate(results, start=1):
        reason_clean = str(r["reason"]).replace("|", "\\|").replace("\n", " ")
        if judge_notes and r["case_id"] in judge_notes:
            jn = judge_notes[r["case_id"]]
            reason_clean += f" [LLM Judge: {jn.get('semantic_verdict')} — {str(jn.get('summary', '')).replace('|', '/')}]"
        lines.append(
            f"| {idx} | `{r['case_id']}` | `{r['evidence_status']}` | `{r['reasoning_status']}` | "
            f"`{r['decision_status']}` | **{r['verdict']}** | {reason_clean} |"
        )

    lines.append("")
    return "\n".join(lines)


def _render_usage_report_md(
    *,
    summary: dict[str, Any],
    num_requests: int,
    ledger_path: Path,
) -> str:
    totals = summary["totals"]
    calls = totals["calls"]
    tot_tokens = totals["total_tokens"]
    avg_tokens = (tot_tokens / num_requests) if num_requests > 0 else 0.0
    avg_in = (totals["total_input_tokens"] / num_requests) if num_requests > 0 else 0.0
    avg_out = (totals["total_output_tokens"] / num_requests) if num_requests > 0 else 0.0
    avg_thought = (totals["total_thought_tokens"] / num_requests) if num_requests > 0 else 0.0
    total_cost = totals["total_cost_usd"]
    avg_cost = (total_cost / num_requests) if num_requests > 0 else 0.0

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Generated (UTC):** `{_utc_now_iso()}`",
        "- **Model Provider:** `Google Gemini AI Studio` (`google-genai` Interactions API)",
        "- **Pricing Tier:** `Free Tier` (`$0.00` estimated spend)",
        f"- **Target Run ID:** `{summary['run_id'] or 'N/A'}`",
        f"- **Ledger Source:** `{ledger_path.as_posix()}`",
        f"- **Requests in Run:** `{num_requests}` (distinct cases logged in ledger: `{summary['distinct_case_count']}`)",
        "",
        "## Overall Run Totals & Per-Request Averages",
        "",
        "| Metric | Total | Average per Request (`total / " + str(num_requests) + "`) |",
        "| --- | --- | --- |",
        f"| **Model Calls** | {calls:,} | {(calls / num_requests):.2f} |" if num_requests else f"| **Model Calls** | {calls:,} | 0.00 |",
        f"| **Input Tokens** | {totals['total_input_tokens']:,} | {avg_in:,.2f} |",
        f"| **Output Tokens** | {totals['total_output_tokens']:,} | {avg_out:,.2f} |",
        f"| **Thought Tokens** | {totals['total_thought_tokens']:,} | {avg_thought:,.2f} |",
        f"| **Cached Tokens** | {totals['total_cached_tokens']:,} | {(totals['total_cached_tokens'] / num_requests):,.2f} |" if num_requests else f"| **Cached Tokens** | {totals['total_cached_tokens']:,} | 0.00 |",
        f"| **Total Tokens** | {tot_tokens:,} | {avg_tokens:,.2f} |",
        f"| **Estimated Cost (USD)** | `${total_cost:.2f}` | `${avg_cost:.4f}` |",
        "",
        "## Breakdown by Model",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Thought Tokens | Cached Tokens | Total Tokens | Latency (ms) | Est. Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    if summary["by_model"]:
        for model_name, b in sorted(summary["by_model"].items()):
            lines.append(
                f"| Google Gemini AI Studio | `{model_name}` | {b['calls']:,} | {b['total_input_tokens']:,} | "
                f"{b['total_output_tokens']:,} | {b['total_thought_tokens']:,} | {b['total_cached_tokens']:,} | "
                f"{b['total_tokens']:,} | {b['total_latency_ms']:,.2f} | `${b['total_cost_usd']:.2f}` |"
            )
    else:
        lines.append("| Google Gemini AI Studio | *(none recorded for run_id)* | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | `$0.00` |")

    lines.extend(
        [
            "",
            "## Breakdown by Stage",
            "",
            "| Stage | Calls | Input Tokens | Output Tokens | Thought Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    if summary["by_stage"]:
        for stage_name, b in sorted(summary["by_stage"].items()):
            lines.append(
                f"| `{stage_name}` | {b['calls']:,} | {b['total_input_tokens']:,} | {b['total_output_tokens']:,} | "
                f"{b['total_thought_tokens']:,} | {b['total_cached_tokens']:,} | {b['total_tokens']:,} | `${b['total_cost_usd']:.2f}` |"
            )
    else:
        lines.append("| *(none recorded)* | 0 | 0 | 0 | 0 | 0 | 0 | `$0.00` |")

    media_sec = summary.get("media_preanalysis")
    if media_sec:
        mt = media_sec["totals"]
        lines.extend(
            [
                "",
                "## Separate Media Pre-Analysis Attribution (`media_preanalysis`)",
                "",
                "> Logged under a separate asset-caching stage/run and **excluded** from the per-request inference totals above.",
                "",
                f"- **Media Pre-Analysis Run ID:** `{media_sec.get('run_id')}`",
                f"- **Distinct Media Assets Logged:** `{media_sec.get('distinct_assets', 'N/A')}`",
                f"- **Calls:** {mt['calls']:,} | **Input:** {mt['total_input_tokens']:,} | "
                f"**Output:** {mt['total_output_tokens']:,} | **Thought:** {mt['total_thought_tokens']:,} | "
                f"**Total Tokens:** {mt['total_tokens']:,} | **Est. Cost:** `${mt['total_cost_usd']:.2f}`",
                "",
            ]
        )
        if media_sec.get("by_model"):
            lines.extend(
                [
                    "| Model | Calls | Input Tokens | Output Tokens | Thought Tokens | Total Tokens | Est. Cost (USD) |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for mname, mb in sorted(media_sec["by_model"].items()):
                lines.append(
                    f"| `{mname}` | {mb['calls']:,} | {mb['total_input_tokens']:,} | {mb['total_output_tokens']:,} | "
                    f"{mb['total_thought_tokens']:,} | {mb['total_tokens']:,} | `${mb['total_cost_usd']:.2f}` |"
                )

    lines.append("")
    return "\n".join(lines)


def run_sample_mode(args: argparse.Namespace) -> int:
    pred_path = Path(args.pred)
    gold_path = Path(args.gold)
    requests_path = Path(args.requests)

    if not pred_path.exists():
        print(json.dumps({"error": f"Predicted CSV not found: {pred_path}"}))
        return 1
    if not gold_path.exists():
        print(json.dumps({"error": f"Gold CSV not found: {gold_path}"}))
        return 1
    if not requests_path.exists():
        print(json.dumps({"error": f"Requests CSV not found: {requests_path}"}))
        return 1

    requests = data_tools.load_requests(requests_path)
    req_by_id = {r["case_id"]: r for r in requests}

    _, gold_rows_list, _ = _read_csv_rows(gold_path)
    gold_by_id = {r["case_id"].strip(): r for r in gold_rows_list}

    pred_header, pred_rows_list, line_endings = _read_csv_rows(pred_path)
    header_ok = pred_header == EXPECTED_HEADER
    pred_by_id = {r.get("case_id", "").strip(): r for r in pred_rows_list}

    audit_results: list[dict[str, Any]] = []
    parity_rows: list[dict[str, bool]] = []
    for req in requests:
        cid = req["case_id"]
        ev = data_tools.get_case_evidence(req)
        ares = evaluate_case(req, pred_by_id.get(cid), ev)
        audit_results.append(ares)
        if cid in gold_by_id:
            parity_rows.append(_compare_sample_against_gold(ares, gold_by_id[cid]))

    total = len(audit_results)
    parity_summary: dict[str, dict[str, Any]] = {}
    if parity_rows:
        keys = list(parity_rows[0].keys())
        for k in keys:
            matched = sum(1 for pr in parity_rows if pr[k])
            parity_summary[k] = {
                "matched": matched,
                "total": len(parity_rows),
                "rate_pct": round((matched / len(parity_rows)) * 100.0, 2),
            }

    pass_n = sum(1 for r in audit_results if r["verdict"] == "PASS")
    warn_n = sum(1 for r in audit_results if r["verdict"] == "WARN")
    fail_n = sum(1 for r in audit_results if r["verdict"] == "FAIL")
    critical_failures = [
        {"case_id": r["case_id"], "reason": r["reason"]}
        for r in audit_results
        if r["critical_failure"]
    ]
    coverage_ok = len(pred_rows_list) == len(requests) and set(pred_by_id.keys()) == set(req_by_id.keys())

    summary_payload = {
        "mode": "sample",
        "pred_path": str(pred_path),
        "gold_path": str(gold_path),
        "header_valid": header_ok,
        "line_endings": line_endings,
        "expected_cases": len(requests),
        "actual_rows": len(pred_rows_list),
        "coverage_valid": coverage_ok,
        "verdicts": {"PASS": pass_n, "WARN": warn_n, "FAIL": fail_n},
        "critical_failure_count": len(critical_failures),
        "critical_failures": critical_failures[:10],
        "parity_vs_gold": parity_summary,
    }

    if args.eval_out:
        eval_out_path = Path(args.eval_out)
        eval_out_path.parent.mkdir(parents=True, exist_ok=True)
        eval_md = _render_evaluation_md(
            mode="sample",
            input_path=requests_path,
            output_path=pred_path,
            header_ok=header_ok,
            line_endings=line_endings,
            expected_count=len(requests),
            actual_count=len(pred_rows_list),
            run_id="sample",
            results=audit_results,
            sample_parity=parity_summary,
        )
        eval_out_path.write_text(eval_md, encoding="utf-8", newline="\n")

    if args.json_out:
        json_out_path = Path(args.json_out)
        json_out_path.parent.mkdir(parents=True, exist_ok=True)
        json_out_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(json.dumps(summary_payload, indent=2))
    if not header_ok or not coverage_ok or critical_failures:
        return 1
    return 0


def run_scored_mode(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_path = Path(args.output)
    traces_path = Path(args.traces) if args.traces else None
    ledger_path = Path(args.ledger) if args.ledger else config.USAGE_LEDGER_PATH
    eval_out_path = Path(args.eval_out)
    usage_out_path = Path(args.usage_out)

    if not input_path.exists():
        print(json.dumps({"error": f"Input CSV not found: {input_path}"}))
        return 1
    if not output_path.exists():
        print(json.dumps({"error": f"Output CSV not found: {output_path}"}))
        return 1

    # Zero leakage: never reads sample_output.csv in scored mode.
    requests = data_tools.load_requests(input_path)
    req_by_id = {r["case_id"]: r for r in requests}

    out_header, out_rows_list, line_endings = _read_csv_rows(output_path)
    header_ok = out_header == EXPECTED_HEADER
    out_by_id = {r.get("case_id", "").strip(): r for r in out_rows_list}

    inferred_run_id, inferred_media_run_id = _resolve_latest_run_id(traces_path, ledger_path)
    target_run_id = args.run_id if args.run_id is not None else (inferred_run_id or "")
    media_run_id = args.media_run_id if args.media_run_id is not None else inferred_media_run_id

    traces_by_case = _load_traces(traces_path, target_run_id or None)
    traces_file_present = bool(traces_path and traces_path.exists())

    audit_results: list[dict[str, Any]] = []
    evidence_cache: dict[str, dict[str, Any]] = {}
    for req in requests:
        cid = req["case_id"]
        ev = data_tools.get_case_evidence(req)
        evidence_cache[cid] = ev
        ares = evaluate_case(
            req,
            out_by_id.get(cid),
            ev,
            trace_rec=traces_by_case.get(cid),
            traces_file_present=traces_file_present,
        )
        audit_results.append(ares)

    judge_notes: Optional[dict[str, dict[str, Any]]] = None
    judge_n = max(0, int(args.llm_judge_sample or 0))
    if judge_n > 0:
        step = max(1, len(requests) // judge_n)
        sampled_req = requests[::step][:judge_n]
        res_by_cid = {r["case_id"]: r for r in audit_results}
        sample_items = [
            (r, evidence_cache[r["case_id"]], res_by_cid[r["case_id"]])
            for r in sampled_req
        ]
        judge_notes = _run_llm_judge_sample(
            sample_items=sample_items,
            run_id=target_run_id or "eval_judge",
            ledger_path=ledger_path,
            judge_model=args.judge_model,
        )

    eval_out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md = _render_evaluation_md(
        mode="scored",
        input_path=input_path,
        output_path=output_path,
        header_ok=header_ok,
        line_endings=line_endings,
        expected_count=len(requests),
        actual_count=len(out_rows_list),
        run_id=target_run_id or None,
        results=audit_results,
        judge_notes=judge_notes,
    )
    eval_out_path.write_text(eval_md, encoding="utf-8", newline="\n")

    usage_summary = quota_tracker.summarize_usage(
        ledger_path=ledger_path,
        run_id=target_run_id,
        include_stages=None if judge_n > 0 else ("inference", "repair", "media_preanalysis"),
        media_preanalysis_run_id=media_run_id,
    )
    usage_out_path.parent.mkdir(parents=True, exist_ok=True)
    usage_md = _render_usage_report_md(
        summary=usage_summary,
        num_requests=len(requests),
        ledger_path=ledger_path,
    )
    usage_out_path.write_text(usage_md, encoding="utf-8", newline="\n")

    pass_n = sum(1 for r in audit_results if r["verdict"] == "PASS")
    warn_n = sum(1 for r in audit_results if r["verdict"] == "WARN")
    fail_n = sum(1 for r in audit_results if r["verdict"] == "FAIL")
    critical_failures = [
        {"case_id": r["case_id"], "reason": r["reason"]}
        for r in audit_results
        if r["critical_failure"]
    ]
    coverage_ok = len(out_rows_list) == len(requests) and set(out_by_id.keys()) == set(req_by_id.keys())

    summary_payload = {
        "mode": "scored",
        "run_id": target_run_id,
        "header_valid": header_ok,
        "line_endings": line_endings,
        "expected_cases": len(requests),
        "actual_rows": len(out_rows_list),
        "coverage_valid": coverage_ok,
        "verdicts": {"PASS": pass_n, "WARN": warn_n, "FAIL": fail_n},
        "critical_failure_count": len(critical_failures),
        "critical_failures": critical_failures[:10],
        "eval_out": str(eval_out_path),
        "usage_out": str(usage_out_path),
    }
    print(json.dumps(summary_payload, indent=2))

    if not header_ok or not coverage_ok or critical_failures:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated evaluator and usage report generator for campaign plans."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["sample", "scored"],
        help="Evaluation mode: 'sample' (vs sample_output.csv) or 'scored' (500-case output.csv).",
    )
    # Sample mode arguments
    parser.add_argument("--pred", help="Predicted sample CSV path (required for --mode sample).")
    parser.add_argument(
        "--gold",
        default=str(config.DATASET_DIR / "sample_output.csv"),
        help="Gold sample CSV path for --mode sample.",
    )
    parser.add_argument(
        "--requests",
        default=str(config.SAMPLE_MARKETING_REQUESTS_CSV),
        help="Sample marketing requests CSV path.",
    )
    # Scored mode arguments
    parser.add_argument(
        "--input",
        default=str(config.MARKETING_REQUESTS_CSV),
        help="Scored marketing requests CSV path.",
    )
    parser.add_argument(
        "--output",
        default=str(config.DEFAULT_OUTPUT_CSV),
        help="Generated output.csv path.",
    )
    parser.add_argument("--run-id", default=None, help="Target run_id for trace/usage filtering.")
    parser.add_argument(
        "--media-run-id",
        default=None,
        help="Optional separate run_id for media_preanalysis attribution.",
    )
    parser.add_argument(
        "--traces",
        default=str(config.RUN_TRACES_PATH),
        help="Path to run_traces.jsonl.",
    )
    parser.add_argument(
        "--ledger",
        default=str(config.USAGE_LEDGER_PATH),
        help="Path to usage_ledger.jsonl.",
    )
    parser.add_argument(
        "--eval-out",
        default=str(config.EVALUATION_DIR / "evaluation.md"),
        help="Output markdown path for evaluation report.",
    )
    parser.add_argument(
        "--usage-out",
        default=str(config.EVALUATION_DIR / "usage_report.md"),
        help="Output markdown path for usage report (scored mode).",
    )
    parser.add_argument(
        "--llm-judge-sample",
        type=int,
        default=0,
        help="Optional number of sampled cases for Gemini semantic spot audit (default 0).",
    )
    parser.add_argument(
        "--judge-model",
        default=config.FAST_MODEL,
        help="Gemini model used when --llm-judge-sample > 0.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional JSON summary output path (sample mode).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    # In sample mode, don't write to evaluation/evaluation.md unless user explicitly passed --eval-out
    if argv is None:
        raw_argv = sys.argv[1:]
    else:
        raw_argv = list(argv)
    args = parser.parse_args(raw_argv)

    if args.mode == "sample":
        if not args.pred:
            parser.error("--pred is required when --mode sample")
        if "--eval-out" not in raw_argv:
            args.eval_out = None
        return run_sample_mode(args)
    return run_scored_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
