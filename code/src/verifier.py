"""Deterministic plan verifier enforcing eligibility, caps, limits, and `<= as_of` grounding.

This module ONLY validates candidate plans and emits structured errors/warnings
for Gemini self-repair; it never fabricates or hand-patches output rows.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any, Mapping, Optional

from .prompts import collect_valid_source_ids

VALID_STATUSES = frozenset(
    {"confirmed", "pending", "unavailable", "partial_window", "projected"}
)
JSON_ARRAY_FIELDS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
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


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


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


def _evaluate_operator_float(
    value: float, operator: str, limit: float, tol: float = 0.015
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


def _effective_secondary_meets_limit(
    dm_entry: Optional[Mapping[str, Any]],
    ev_cand: Optional[Mapping[str, Any]],
) -> Optional[bool]:
    """Return authoritative `meets_limit` for a placement.

    When `decision_metrics_json` supplies a `projected` secondary status or an
    explicit non-None `meets_limit`, that decision-metric value is authoritative
    and must NOT be overridden by historical `ev_cand` `meets_limit`.
    """
    if isinstance(dm_entry, Mapping) and isinstance(dm_entry.get("secondary"), Mapping):
        sec = dm_entry["secondary"]
        dm_meets = sec.get("meets_limit")
        if sec.get("status") == "projected" or dm_meets is not None:
            return dm_meets
    if isinstance(ev_cand, Mapping) and isinstance(ev_cand.get("secondary"), Mapping):
        return ev_cand["secondary"].get("meets_limit")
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


def verify_plan(
    plan: Mapping[str, Any],
    evidence_bundle: Mapping[str, Any],
) -> tuple[bool, list[str], list[str]]:
    """Deterministically validate a generated plan against `<= as_of` evidence.

    Returns `(ok, errors, warnings)` where `ok` is `len(errors) == 0`.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(plan, Mapping):
        return False, ["plan must be a JSON object/dict"], []

    case_meta = evidence_bundle.get("case", {})
    expected_case_id = str(case_meta.get("case_id", "")).strip()
    as_of = str(case_meta.get("as_of", "")).strip()
    budget_usd = float(case_meta.get("budget_usd", 0.0))
    objective = str(case_meta.get("objective", "")).strip()
    sec_op = str(case_meta.get("secondary_operator", "<=")).strip()
    sec_limit = float(case_meta.get("secondary_limit_pct", 0.0))
    question = str(case_meta.get("question", "")).strip()
    q_lower = question.lower()

    # 1. Core fields & types
    plan_case_id = plan.get("case_id")
    if expected_case_id and str(plan_case_id or "").strip() != expected_case_id:
        errors.append(
            f"case_id mismatch: got '{plan_case_id}', expected '{expected_case_id}'"
        )

    parsed_arrays: dict[str, list[dict[str, Any]]] = {}
    for field in JSON_ARRAY_FIELDS:
        val = plan.get(field)
        if not isinstance(val, list):
            errors.append(f"{field} must be a list of objects, got {type(val).__name__}")
            parsed_arrays[field] = []
            continue
        bad_items = [i for i, item in enumerate(val) if not isinstance(item, Mapping)]
        if bad_items:
            errors.append(
                f"{field} elements at indices {bad_items} must be JSON objects/dicts"
            )
        parsed_arrays[field] = [dict(item) for item in val if isinstance(item, Mapping)]

    rationale = plan.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be a non-empty string")

    unalloc_raw = plan.get("unallocated_budget_usd")
    unalloc_usd: Optional[float] = None
    if not _is_finite_number(unalloc_raw):
        errors.append(f"unallocated_budget_usd must be a finite number, got {unalloc_raw!r}")
    else:
        unalloc_usd = float(unalloc_raw)
        if unalloc_usd < -1e-6:
            errors.append(f"unallocated_budget_usd={unalloc_usd} cannot be negative")

    # Build ground-truth lookups from <= as_of bundle
    valid_source_ids = set(collect_valid_source_ids(evidence_bundle))
    all_ads = {a["ad_id"]: a for a in evidence_bundle.get("all_campaign_ads") or []}
    eligible_scopes = {
        s["scope_id"]: s
        for s in (evidence_bundle.get("scopes", {}).get("eligible_scopes") or [])
    }
    ineligible_scopes = {
        s["scope_id"]: s
        for s in (evidence_bundle.get("scopes", {}).get("ineligible_scopes") or [])
    }
    all_scopes = {**ineligible_scopes, **eligible_scopes}

    cand_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in evidence_bundle.get("candidates") or []:
        cand_by_pair.setdefault((c["ad_id"], c["scope_id"]), []).append(c)

    pooled_by_pair: dict[tuple[str, str], dict[str, Any]] = {
        (p["ad_id"], p["scope_id"]): p
        for p in (evidence_bundle.get("pooled_candidates") or [])
    }
    ref_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for rd in evidence_bundle.get("referenced_deliveries") or []:
        if rd.get("ad_id") and rd.get("scope_id"):
            ref_by_pair.setdefault((rd["ad_id"], rd["scope_id"]), rd)

    ab_by_id = {
        ab["comparison_id"]: ab for ab in (evidence_bundle.get("ab_tests") or [])
    }

    has_question_contrib = (
        objective == "net_value"
        and case_meta.get("outcome_value_usd") is None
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

    # 2. Validate decision_metrics_json
    dm_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, item in enumerate(parsed_arrays["decision_metrics_json"]):
        aid = item.get("ad_variant_id")
        scope_obj = item.get("scope")
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, Mapping) else None
        if not isinstance(aid, str) or not aid.strip() or not isinstance(sid, str) or not sid.strip():
            errors.append(
                f"decision_metrics_json[{idx}] must include valid ad_variant_id and scope.scope_id"
            )
            continue
        dm_by_pair[(aid, sid)] = item

        p_obj = item.get("primary")
        s_obj = item.get("secondary")
        if not isinstance(p_obj, Mapping) or not isinstance(s_obj, Mapping):
            errors.append(
                f"decision_metrics_json[{idx}] ({aid},{sid}) missing primary or secondary dict"
            )
            continue

        p_status = p_obj.get("status")
        s_status = s_obj.get("status")
        if p_status not in VALID_STATUSES:
            errors.append(
                f"decision_metrics_json[{idx}] invalid primary.status '{p_status}'"
            )
        if s_status not in VALID_STATUSES:
            errors.append(
                f"decision_metrics_json[{idx}] invalid secondary.status '{s_status}'"
            )

        if p_status in ("pending", "unavailable") and p_obj.get("value") is not None:
            errors.append(
                f"decision_metrics_json[{idx}] primary.status='{p_status}' must have value=null"
            )

        if s_obj.get("operator") != sec_op:
            errors.append(
                f"decision_metrics_json[{idx}] secondary.operator '{s_obj.get('operator')}' != '{sec_op}'"
            )
        if not _is_finite_number(s_obj.get("limit")) or abs(float(s_obj["limit"]) - sec_limit) > 1e-6:
            errors.append(
                f"decision_metrics_json[{idx}] secondary.limit '{s_obj.get('limit')}' != {sec_limit}"
            )

        s_val = s_obj.get("value")
        s_meets = s_obj.get("meets_limit")
        if s_status in ("pending", "unavailable"):
            if s_val is not None:
                errors.append(
                    f"decision_metrics_json[{idx}] secondary.status='{s_status}' must have value=null"
                )
            if s_meets is not None:
                errors.append(
                    f"decision_metrics_json[{idx}] secondary.status='{s_status}' must have meets_limit=null"
                )
        elif s_status in ("confirmed", "projected"):
            if s_status == "confirmed" and not _is_finite_number(s_val):
                errors.append(
                    f"decision_metrics_json[{idx}] confirmed secondary missing numeric value"
                )
            elif _is_finite_number(s_val):
                num = s_obj.get("numerator")
                den = s_obj.get("denominator")
                if isinstance(num, int) and not isinstance(num, bool) and isinstance(den, int) and not isinstance(den, bool) and den > 0:
                    expected_meets = _evaluate_operator_fraction(num, den, sec_op, sec_limit)
                else:
                    expected_meets = _evaluate_operator_float(float(s_val), sec_op, sec_limit)
                if expected_meets is not None and s_meets is not expected_meets:
                    errors.append(
                        f"decision_metrics_json[{idx}] secondary.meets_limit={s_meets} contradicts {s_val} {sec_op} {sec_limit}"
                    )

        # Reconcile against <= as_of evidence bundle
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
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid},{sid}) primary.status='{p_status}' != evidence='{ev_p['status']}' (must match <= as_of evidence status; value=null if pending/unavailable)"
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
                        errors.append(
                            f"decision_metrics_json[{idx}] ({aid},{sid}) primary.value={p_obj['value']} != expected {allowed_vals}"
                        )
            if s_status != "projected":
                if ev_s["status"] != s_status:
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid},{sid}) secondary.status='{s_status}' != evidence='{ev_s['status']}'"
                    )
                if ev_s["value"] is not None and _is_finite_number(s_val):
                    if abs(float(s_val) - float(ev_s["value"])) > 0.02:
                        errors.append(
                            f"decision_metrics_json[{idx}] ({aid},{sid}) secondary.value={s_val} != evidence={ev_s['value']}"
                        )
                if s_meets is not ev_s["meets_limit"]:
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid},{sid}) secondary.meets_limit={s_meets} != evidence={ev_s['meets_limit']}"
                    )

    # 3. Validate allocations_json, eligibility, ad_source, caps, secondary limits & budget conservation
    alloc_sum = 0.0
    by_pair_spend: dict[tuple[str, str], float] = {}
    by_scope_spend: dict[str, float] = {}
    by_ad_spend: dict[str, float] = {}
    funded_dm_entries: list[dict[str, Any]] = []

    for idx, alloc in enumerate(parsed_arrays["allocations_json"]):
        aid = alloc.get("ad_variant_id")
        scope_obj = alloc.get("scope")
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, Mapping) else None
        amt = alloc.get("allocation_usd")

        if not isinstance(aid, str) or not aid.strip() or not isinstance(sid, str) or not sid.strip():
            errors.append(
                f"allocations_json[{idx}] missing valid ad_variant_id or scope.scope_id"
            )
            continue
        if not _is_finite_number(amt) or float(amt) <= 0.0:
            errors.append(
                f"allocations_json[{idx}] allocation_usd must be > 0, got {amt!r}"
            )
            continue

        amt_f = float(amt)
        alloc_sum += amt_f
        by_pair_spend[(aid, sid)] = by_pair_spend.get((aid, sid), 0.0) + amt_f
        by_scope_spend[sid] = by_scope_spend.get(sid, 0.0) + amt_f
        by_ad_spend[aid] = by_ad_spend.get(aid, 0.0) + amt_f

        # Eligibility & campaign ad_source
        scope_rec = all_scopes.get(sid)
        ad_rec = all_ads.get(aid)
        if scope_rec is None or sid not in eligible_scopes:
            errors.append(
                f"allocations_json[{idx}] scope '{sid}' is not in eligible_scopes"
            )
        if ad_rec is None:
            errors.append(
                f"allocations_json[{idx}] ad '{aid}' not found in case campaign ads"
            )
        elif ad_rec.get("ad_source") != "campaign":
            errors.append(
                f"allocations_json[{idx}] ad '{aid}' has ad_source='{ad_rec.get('ad_source')}' (must be 'campaign')"
            )

        # Caps & remaining_capacity
        pair_cands = cand_by_pair.get((aid, sid), [])
        if pair_cands:
            rem_caps = [
                c["remaining_capacity"]
                for c in pair_cands
                if c.get("remaining_capacity") is not None
            ]
            if any(rc == 0 for rc in rem_caps):
                errors.append(
                    f"allocations_json[{idx}] ({aid},{sid}) has remaining_capacity == 0"
                )
            eff_caps = [
                float(c["effective_max_spend_usd"])
                for c in pair_cands
                if c.get("effective_max_spend_usd") is not None
            ]
            if eff_caps:
                cap = min(eff_caps)
                if amt_f > cap + 1e-6:
                    if not (allows_explicit_block_override and cap > 0 and abs(amt_f - budget_usd) <= 1e-6):
                        errors.append(
                            f"allocations_json[{idx}] ({aid},{sid}) allocation {amt_f} > effective_max_spend_usd {cap}"
                        )
        elif scope_rec is not None and scope_rec.get("max_spend_usd") is not None:
            scap = float(scope_rec["max_spend_usd"])
            if amt_f > scap + 1e-6:
                if not (allows_explicit_block_override and scap > 0 and abs(amt_f - budget_usd) <= 1e-6):
                    errors.append(
                        f"allocations_json[{idx}] ({aid},{sid}) allocation {amt_f} > scope.max_spend_usd {scap}"
                    )

        # Secondary limit compliance
        ev_cand = pooled_by_pair.get((aid, sid)) or (pair_cands[0] if pair_cands else None)
        dm_entry = dm_by_pair.get((aid, sid))
        if dm_entry:
            funded_dm_entries.append(dm_entry)

        ev_meets = ev_cand["secondary"]["meets_limit"] if ev_cand else None
        dm_meets = (
            dm_entry.get("secondary", {}).get("meets_limit")
            if isinstance(dm_entry, Mapping) and isinstance(dm_entry.get("secondary"), Mapping)
            else None
        )
        effective_meets = _effective_secondary_meets_limit(dm_entry, ev_cand)
        if effective_meets is not True:
            if not has_combined_rollout_rule:
                errors.append(
                    f"allocations_json[{idx}] ({aid},{sid}) fails or has unconfirmed secondary limit (effective={effective_meets}, evidence={ev_meets}, decision_metrics={dm_meets})"
                )

    # Aggregate pair/scope/shared caps
    for (aid, sid), total_pair in by_pair_spend.items():
        pair_cands = cand_by_pair.get((aid, sid), [])
        eff_caps = [
            float(c["effective_max_spend_usd"])
            for c in pair_cands
            if c.get("effective_max_spend_usd") is not None
        ]
        if eff_caps and total_pair > min(eff_caps) + 1e-6:
            cap = min(eff_caps)
            if not (allows_explicit_block_override and cap > 0 and abs(total_pair - budget_usd) <= 1e-6):
                errors.append(
                    f"total allocations to ({aid},{sid}) = {total_pair} > effective_max_spend_usd {cap}"
                )

    for sid, total_scope in by_scope_spend.items():
        scope_rec = all_scopes.get(sid)
        if scope_rec and scope_rec.get("max_spend_usd") is not None:
            scap = float(scope_rec["max_spend_usd"])
            if total_scope > scap + 1e-6:
                if not (allows_explicit_block_override and scap > 0 and abs(total_scope - budget_usd) <= 1e-6):
                    errors.append(
                        f"scope '{sid}' total allocation {total_scope} > scope.max_spend_usd {scap}"
                    )

    for scap in _extract_shared_caps(question, as_of):
        shared_total = sum(by_ad_spend.get(aid, 0.0) for aid in scap["ad_ids"])
        if shared_total > scap["max_spend_usd"] + 1e-6:
            errors.append(
                f"shared cap on {sorted(scap['ad_ids'])} violated: {shared_total} > {scap['max_spend_usd']} (effective {scap['effective_on']})"
            )

    # Combined secondary rule check when applicable
    if parsed_arrays["allocations_json"] and has_combined_rollout_rule:
        indiv_all_pass = all(
            _effective_secondary_meets_limit(
                dm_by_pair.get((a["ad_variant_id"], a["scope"]["scope_id"])),
                pooled_by_pair.get((a["ad_variant_id"], a["scope"]["scope_id"]))
                or (cand_by_pair.get((a["ad_variant_id"], a["scope"]["scope_id"]), [None])[0]),
            )
            is True
            for a in parsed_arrays["allocations_json"]
            if isinstance(a.get("scope"), Mapping)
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
                errors.append(
                    "combined rollout secondary rule used without numeric numerator/denominator counts in decision_metrics_json"
                )
            else:
                comb_ok = _evaluate_operator_fraction(sum(nums), sum(dens), sec_op, sec_limit)
                if comb_ok is not True:
                    errors.append(
                        f"combined funded secondary rate {sum(nums)}/{sum(dens)} fails {sec_op} {sec_limit}%"
                    )

    # Budget conservation
    if unalloc_usd is not None:
        if abs(alloc_sum + unalloc_usd - budget_usd) > 1e-6:
            errors.append(
                f"budget conservation failed: sum(allocations)={alloc_sum} + unallocated_budget_usd={unalloc_usd} != budget_usd={budget_usd}"
            )

    # 4. Validate creative_recommendations_json
    for idx, crec in enumerate(parsed_arrays["creative_recommendations_json"]):
        aid = crec.get("ad_variant_id")
        if aid is not None and (not isinstance(aid, str) or aid not in all_ads):
            errors.append(
                f"creative_recommendations_json[{idx}] ad_variant_id '{aid}' must be null or a valid ad_id in campaign ads"
            )
        if not isinstance(crec.get("element"), str) or not crec["element"].strip():
            errors.append(f"creative_recommendations_json[{idx}] missing non-empty element")
        if not isinstance(crec.get("proposed_change"), str) or not crec["proposed_change"].strip():
            errors.append(
                f"creative_recommendations_json[{idx}] missing non-empty proposed_change"
            )
        sid = crec.get("source_id")
        if sid is not None:
            if not isinstance(sid, str) or sid.strip() not in valid_source_ids:
                errors.append(
                    f"creative_recommendations_json[{idx}] source_id '{sid}' not in <= as_of valid_source_ids"
                )

    # 5. Validate evidence_refs_json
    refs = parsed_arrays["evidence_refs_json"]
    if not refs and valid_source_ids:
        errors.append(
            "evidence_refs_json must not be empty when valid <= as_of source IDs exist; cite the key scopes, deliveries, reports, or limits used"
        )
    for idx, ref in enumerate(refs):
        sid = ref.get("source_id")
        detail = ref.get("detail")
        if not isinstance(sid, str) or not sid.strip():
            errors.append(f"evidence_refs_json[{idx}] missing source_id")
        elif sid.strip() not in valid_source_ids:
            errors.append(
                f"evidence_refs_json[{idx}] source_id '{sid}' not in <= as_of valid_source_ids (post-cutoff or invalid)"
            )
        if not isinstance(detail, str) or not detail.strip():
            warnings.append(f"evidence_refs_json[{idx}] missing detail text")

    # 6. Validate comparisons_json
    analyzed_ids_seen: set[str] = set()
    for idx, cmp_obj in enumerate(parsed_arrays["comparisons_json"]):
        status = cmp_obj.get("status")
        if status not in ("analyzed", "proposed"):
            errors.append(
                f"comparisons_json[{idx}] status must be 'analyzed' or 'proposed', got '{status}'"
            )
            continue
        for lf in ("arms", "varied", "held_fixed"):
            lval = cmp_obj.get(lf)
            if not isinstance(lval, list) or not all(isinstance(x, str) for x in lval):
                errors.append(f"comparisons_json[{idx}].{lf} must be list[str]")

        if status == "analyzed":
            comp_id = cmp_obj.get("comparison_id")
            if not isinstance(comp_id, str) or comp_id not in ab_by_id:
                errors.append(
                    f"comparisons_json[{idx}] analyzed comparison_id '{comp_id}' not in <= as_of ab_tests"
                )
            else:
                analyzed_ids_seen.add(comp_id)
                raw_arms = ab_by_id[comp_id].get("arms")
                recorded_arms = (
                    sorted(raw_arms.keys())
                    if isinstance(raw_arms, Mapping)
                    else sorted(str(x) for x in (raw_arms or []))
                )
                pred_arms = [
                    str(x) for x in (cmp_obj.get("arms") or []) if isinstance(x, str)
                ]
                if recorded_arms and (
                    not pred_arms or not set(pred_arms).issubset(set(recorded_arms))
                ):
                    errors.append(
                        f"comparisons_json[{idx}] analyzed comparison '{comp_id}' arms {pred_arms} must use exact recorded arm IDs {recorded_arms} (not ad_ids)"
                    )
            if not isinstance(cmp_obj.get("finding"), str) or not cmp_obj["finding"].strip():
                errors.append(
                    f"comparisons_json[{idx}] analyzed comparison must have non-empty finding"
                )
        else:
            if cmp_obj.get("comparison_id") is not None:
                errors.append(
                    f"comparisons_json[{idx}] proposed comparison must have comparison_id=null"
                )
            if (
                not isinstance(cmp_obj.get("decision_rule"), str)
                or not cmp_obj["decision_rule"].strip()
            ):
                errors.append(
                    f"comparisons_json[{idx}] proposed comparison must have non-empty decision_rule"
                )
            has_avail = "available_for_test_usd" in cmp_obj and cmp_obj.get("available_for_test_usd") is not None
            has_est = "estimated_cost_usd" in cmp_obj and cmp_obj.get("estimated_cost_usd") is not None
            if has_avail:
                avail_val = cmp_obj.get("available_for_test_usd")
                if not _is_finite_number(avail_val):
                    errors.append(
                        f"comparisons_json[{idx}].available_for_test_usd must be numeric"
                    )
                elif unalloc_usd is not None and abs(float(avail_val) - unalloc_usd) > 1e-6:
                    errors.append(
                        f"comparisons_json[{idx}].available_for_test_usd={avail_val} != unallocated_budget_usd={unalloc_usd}"
                    )
            if has_est and has_avail:
                est_val = cmp_obj.get("estimated_cost_usd")
                avail_val = cmp_obj.get("available_for_test_usd")
                if not _is_finite_number(est_val):
                    errors.append(
                        f"comparisons_json[{idx}].estimated_cost_usd must be numeric"
                    )
                elif _is_finite_number(avail_val):
                    expected_fits = float(avail_val) >= float(est_val) - 1e-6
                    fits = cmp_obj.get("fits_budget")
                    if fits is not expected_fits:
                        errors.append(
                            f"comparisons_json[{idx}].fits_budget={fits} contradicts available={avail_val} vs estimated_cost={est_val}"
                        )
            if "fits_deadline" in cmp_obj and cmp_obj.get("fits_deadline") is not None:
                if not isinstance(cmp_obj.get("fits_deadline"), bool):
                    errors.append(
                        f"comparisons_json[{idx}].fits_deadline must be boolean"
                    )

    if ab_by_id and not analyzed_ids_seen:
        warnings.append(
            f"case has <= as_of ab_tests {sorted(ab_by_id.keys())} not summarized in comparisons_json"
        )

    return len(errors) == 0, errors, warnings


__all__ = ["verify_plan"]
