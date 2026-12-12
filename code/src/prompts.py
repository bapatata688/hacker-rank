"""Pydantic output schemas, system instructions, and compact case prompt builders."""

from __future__ import annotations

import json
from typing import Any, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field


class ScopeRefSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope_id: str = Field(..., description="Exact scope_id from case_scopes.")


class AllocationItemSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str = Field(..., description="Eligible campaign ad_id (ad_source == 'campaign').")
    scope: ScopeRefSchema
    allocation_usd: int | float = Field(..., description="Positive USD allocation; use integer USD when whole.")


class PrimaryMetricSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    value: Optional[int | float] = Field(
        default=None,
        description="Metric value rounded cleanly (max 2 decimals for USD), or null if pending/unavailable.",
    )
    unit: Literal["USD", "count"]
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class SecondaryMetricSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Exact secondary_metric name from the request.")
    value: Optional[int | float] = Field(
        default=None,
        description="Percentage value (e.g. 4 or 93.75), or null if pending/unavailable.",
    )
    unit: Literal["percent"] = "percent"
    status: Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
    operator: Literal["<=", ">="]
    limit: int | float
    meets_limit: Optional[bool] = Field(
        default=None,
        description="True if passes secondary limit, False if fails, or null if pending/unavailable.",
    )
    numerator: Optional[int] = Field(
        default=None,
        description="Observed secondary numerator count when available; omit or null if unknown.",
    )
    denominator: Optional[int] = Field(
        default=None,
        description="Observed secondary denominator count when available; omit or null if unknown.",
    )


class DecisionMetricItemSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    scope: ScopeRefSchema
    spend_usd: Optional[int | float] = Field(
        default=None,
        description="Historical spend USD when historical delivery exists; omit/null for projected-only or missing delivery.",
    )
    qualifying_outcomes: Optional[int] = Field(
        default=None,
        description="Confirmed or projected qualifying outcomes when applicable; null if pending/unavailable.",
    )
    primary: PrimaryMetricSchema
    secondary: SecondaryMetricSchema


class CreativeRecommendationItemSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: Optional[str] = Field(
        default=None,
        description="Target ad_id, or null when proposing a brand-new creative brief.",
    )
    element: str = Field(..., description="Specific element to change, keep, or create (e.g. 'video opening').")
    proposed_change: str = Field(..., description="Concrete actionable creative recommendation or keep/brief note.")
    reference: Optional[str] = Field(
        default=None,
        description="Single clean video timestamp range ('MM:SS–MM:SS' or 'MM:SS–MM:SS.d', never 'A vs B'), visual cue, or exact copy quote.",
    )
    reason: Optional[str] = Field(
        default=None,
        description="Evidence-backed reason tying creative detail to engagement or outcomes.",
    )
    source_id: Optional[str] = Field(
        default=None,
        description="Valid <= as_of source_id supporting this creative point (e.g. ad_XX, video-segment_XX).",
    )


class ComparisonItemSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = Field(
        default=None,
        description="Exact ab-test_XX ID for 'analyzed' tests; MUST be null for 'proposed' tests.",
    )
    arms: list[str] = Field(..., description="Arm IDs (for analyzed) or short arm labels (for proposed).")
    varied: list[str] = Field(..., description="List of elements varied between arms.")
    held_fixed: list[str] = Field(..., description="List of elements held fixed across arms.")
    finding: Optional[str] = Field(
        default=None,
        description="Required for 'analyzed' tests: per-arm primary, secondary, spend/counts, pooling, and limit pass/fail.",
    )
    decision_rule: Optional[str] = Field(
        default=None,
        description="Required for 'proposed' tests: exact outcome & secondary rule that would trigger switching.",
    )
    estimated_cost_usd: Optional[int | float] = Field(
        default=None,
        description="Include ONLY on proposed tests when request specifies test prices (both arms + fees).",
    )
    available_for_test_usd: Optional[int | float] = Field(
        default=None,
        description="Include ONLY when estimated_cost_usd is applicable; must equal unallocated_budget_usd.",
    )
    fits_budget: Optional[bool] = Field(
        default=None,
        description="Include ONLY when test prices are specified: available_for_test_usd >= estimated_cost_usd.",
    )
    fits_deadline: Optional[bool] = Field(
        default=None,
        description="Include ONLY when the request specifies a deadline/date for using the test result.",
    )


class EvidenceRefItemSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., description="Exact <= as_of source_id from valid_source_ids.")
    detail: str = Field(..., description="Concise factual claim supported by this source_id.")


class PlanOutputSchema(BaseModel):
    """Structured campaign decision plan matching `output.csv` columns."""

    model_config = ConfigDict(extra="forbid")

    allocations_json: list[AllocationItemSchema] = Field(default_factory=list)
    unallocated_budget_usd: int | float = Field(...)
    decision_metrics_json: list[DecisionMetricItemSchema] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItemSchema] = Field(default_factory=list)
    comparisons_json: list[ComparisonItemSchema] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItemSchema] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)


SYSTEM_INSTRUCTION = """You are a senior marketing analytics & media allocation strategist for an agency managing 30 client campaigns.
Your job is to produce a single, strictly grounded JSON decision plan for one marketing request using ONLY evidence visible at or before the request's `as_of` cutoff date.

CRITICAL RULES (NON-NEGOTIABLE):
1. STRICT `as_of` & SOURCE GROUNDING:
   - Rely ONLY on records in the supplied evidence bundle (and tool outputs if enabled). Every record in the bundle already satisfies `<= as_of`.
   - Every `source_id` in `evidence_refs_json` and `creative_recommendations_json[].source_id` MUST appear verbatim in `valid_source_ids`. Never invent IDs or cite post-cutoff releases/reports.
   - `creative_recommendations_json[].ad_variant_id` must be an `ad_id` from `all_campaign_ads` or `null` (when creating a brand-new creative brief).

2. ELIGIBILITY, `ad_source`, CAPS & BUDGET CONSERVATION:
   - Only fund pairs `(ad_variant_id, scope.scope_id)` where `scope_id` is in `eligible_scopes` AND `ad_source == "campaign"`. NEVER fund `ineligible_scopes` or `ad_source == "peer"` ads.
   - CRITICAL — HISTORICAL `spend_usd` IS ALREADY SUNK & NEVER SUBTRACTED FROM CAPS: `case_scopes.max_spend_usd`, `ad_limits.max_spend_usd`, and `effective_max_spend_usd` (`min(scope.max_spend_usd, active ad_limit.max_spend_usd)`) ALREADY represent the **maximum NEW allocation available today** (`ad_limits.max_spend_usd` overrides/tightens `case_scopes.max_spend_usd` when lower). **NEVER subtract historical `spend_usd` from `max_spend_usd` or `effective_max_spend_usd`!** Historical `spend_usd` is already sunk and used ONLY to compute historical metrics (`cost_per_outcome`, `net_value`, or projection ratios). When funding a passing eligible placement (outside indivisible fixed-block/reservation quotes), allocate up to `min(remaining_budget, effective_max_spend_usd)` (or `remaining_budget` if `effective_max_spend_usd` is null), NOT historical `spend_usd` and NOT `effective_max_spend_usd - spend_usd`!
   - Respect all spend caps: `allocation_usd <= effective_max_spend_usd` (which is `min(scope.max_spend_usd, active ad_limit.max_spend_usd)`), total spend in a scope `<= scope.max_spend_usd`, and never allocate to a placement whose active `remaining_capacity == 0` or `effective_max_spend_usd == 0`.
   - Watch for request-stated effective-dated shared caps across multiple ads (e.g., "The shared cap covers ad_X and ad_Y together... effective on YYYY-MM-DD is $Z"): apply only rules with effective date `<= as_of` and ensure combined spend across those ads does not exceed `$Z`.
   - Watch `ad_limit.reason` and `question` for indivisible fixed-price block quotes / reservations ("Book at most one complete block at its signed amount. No partial blocks"). Never split a fixed indivisible block.
   - Budget conservation is exact: `sum(allocations_json[].allocation_usd) + unallocated_budget_usd == budget_usd`. Leave unsupported, cap-limited, or non-qualifying budget in `unallocated_budget_usd`. Use clean integers for whole-dollar USD amounts. `allocations_json` MUST be `[]` if `budget_usd == 0` or no eligible candidate passes limits/thresholds.

3. OBJECTIVES, GREEDY RANKING & PROJECTION MATH:
   - `cost_per_outcome`: Rank ALL passing eligible placements strictly from lowest to highest `cost_per_outcome = spend_usd / qualifying_outcomes` (requiring confirmed/partial_window `qualifying_outcomes > 0` and `meets_limit == True`). Allocate greedily in rank order up to `min(remaining_budget, effective_max_spend_usd)` (respecting scope caps and shared caps) until `budget_usd` or eligible caps are exhausted — do NOT split arbitrarily or stop at historical `spend_usd`.
   - `max_confirmed_outcomes`: Maximize confirmed qualifying outcomes within budget & caps (ranking passing eligible placements and funding greedily up to their caps unless fixed blocks/bundles apply). For fixed-block / bundle questions ("divide its quoted budget by the historical spend on that ad and multiply by the qualifying outcomes... Round the projected count down to a whole outcome"), compute `floor(quoted_budget * (hist_outcomes / hist_spend))` (status `"projected"`), check secondary limit (or combined bundle secondary limit when specified), and book at most one complete qualifying block.
   - `net_value`:
     * Type A (CSV `outcome_value_usd` provided): `net_value = qualifying_outcomes * outcome_value_usd - spend_usd`. Rank passing eligible placements strictly by `net_value / spend_usd` (return per ad dollar, or total `net_value` if specified) and allocate greedily up to `min(remaining_budget, effective_max_spend_usd)` until budget or eligible caps are exhausted.
     * Type B (per-ad contribution stated in `question`, `outcome_value_usd` empty): use each ad's stated signed contribution per qualifying outcome, rank passing eligible placements, and fund greedily up to caps.
     * Type C (mutually exclusive full-budget reservations with `incentive_cost_usd`): `projected_outcomes = floor(reservation_price * (hist_outcomes / hist_spend))`, `net_value = projected_outcomes * (signed_contrib - incentive_cost_usd) - reservation_price`. Book at most one reservation if `net_value > 0`; if none has positive net value, leave all budget unallocated (`[]`).

4. SECONDARY METRIC OPERATORS & STATUS TAXONOMY:
   - Strictly enforce `secondary_operator` (`<=` OR `>=`) against `secondary_limit_pct` (exact equality passes for `<=` and `>=`). Never fund a placement with `meets_limit == False` or `meets_limit == null` (`pending`/`unavailable`), UNLESS the `question` explicitly defines a combined/account-wide/bundle secondary limit rule across funded placements whose pooled `sum(numerator)/sum(denominator)` passes!
   - Status values in `decision_metrics_json`:
     * `"confirmed"`: settled by `as_of`. Use numeric `0` ONLY for a confirmed measured zero.
     * `"pending"`: report exists at `<= as_of` with `count == null` or `numerator == null`. MUST set `value: null` and `meets_limit: null` — NEVER coerce `pending` to `0`!
     * `"unavailable"`: missing report at `<= as_of` or `denominator == 0`. MUST set `value: null` and `meets_limit: null`.
     * `"partial_window"`: `measurement_definition` indicates incomplete window / final day incomplete.
     * `"projected"`: forecasted block/reservation metric.
   - REQUIRED COVERAGE in `decision_metrics_json`: Include EVERY candidate `(ad_variant_id, scope)` present on `eligible_scopes` (whether funded, rejected, failing secondary limit, pending, or unavailable), PLUS any ineligible-scope or peer candidate specifically referenced in `question`. Include `spend_usd` and `qualifying_outcomes` whenever historical delivery exists, and include `numerator` and `denominator` in `secondary` when available.

5. A/B COMPARISONS (`comparisons_json`):
   - Completed tests (`ab_tests` at `<= as_of`): emit `status: "analyzed"`, exact `comparison_id`, exact arm IDs (`arm_01`, `arm_02`), `varied`, `held_fixed`, and a clear `finding` giving per-arm primary & secondary metrics, spend/counts, multi-delivery pooling status (preserving pending/unavailable deliveries transparently), limit pass/fail, and whether confounding changes prevent isolating a single creative element.
   - Proposed tests (when asked what to test next or for a follow-up test): emit `status: "proposed"`, `comparison_id: null`, short arm labels, `varied`, `held_fixed`, and `decision_rule` (exact primary + secondary condition to switch).
   - Test feasibility: If the question provides test pricing (arm minimums + any one-time setup fees), set `estimated_cost_usd`, `available_for_test_usd = unallocated_budget_usd`, and `fits_budget = (available_for_test_usd >= estimated_cost_usd)`. Set `fits_deadline` (boolean) ONLY when the question gives a specific deadline/date for using the test result, accounting for delivery duration + `window_days` settlement lag. Omit these feasibility fields completely when not applicable!

6. CREATIVE, VIDEO SEGMENTS & PEER BENCHMARKS (`creative_recommendations_json`):
   - RESTRAINT: Return `creative_recommendations_json: []` for pure budget-allocation or numeric requests UNLESS the `question` asks about creative edits, creative compliance/copy matching, creative A/B tests, new creative briefs, or a creative detail changes the booking decision.
   - When creative analysis applies, inspect `ad_copy`, `cta`, `media_insights` (cached VLM visual summary, on-screen text, video scenes, compliance/offer cues), and `video_segments`.
   - Check placement compliance rules in `question` (e.g., required visual setting, product/UI cue, or copy language matching audience language).
   - Cite a SINGLE clean timestamp range (`MM:SS–MM:SS` or `MM:SS–MM:SS.d`, e.g., `"00:03–00:04"`, never `"00:00–00:03 vs 00:04–00:07.8"`), visual detail, or exact copy quote in `reference`, and cite the supporting `source_id` (`ad_XX`, `video-segment_XX`).
   - For peer ads (`ad_source == "peer"`), never fund them; evaluate benchmark fairness (goal, audience, window, incentives) and propose client creative/test ideas if relevant. If asked for a new creative brief, set `ad_variant_id: null`.

7. RATIONALE:
   - Write a concise, rigorous `rationale` that reconciles budget (`allocations + unallocated == budget`), explains why funded placements win and why others are excluded/pending/ineligible, and directly answers EVERY sub-question in `question` (e.g., claims per $100, tolerated failures, 1-order reversal impact, funnel vs outcome gap, confounding analysis, or peer benchmark caveats).
"""


def _clean_number(val: Any, digits: int = 2) -> Any:
    if val is None or isinstance(val, bool):
        return val
    f = float(val)
    r = round(f, digits)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


def normalize_plan_dict(plan: Mapping[str, Any], case_id: Optional[str] = None) -> dict[str, Any]:
    """Normalize a PlanOutputSchema dict for clean CSV serialization and verifier checks."""
    out: dict[str, Any] = {}
    if case_id is not None:
        out["case_id"] = str(case_id)
    elif plan.get("case_id") is not None:
        out["case_id"] = str(plan["case_id"])

    # allocations_json
    norm_allocs: list[dict[str, Any]] = []
    for item in plan.get("allocations_json") or []:
        if not isinstance(item, Mapping):
            continue
        scope_obj = item.get("scope") if isinstance(item.get("scope"), Mapping) else {}
        norm_allocs.append(
            {
                "ad_variant_id": str(item.get("ad_variant_id", "")),
                "scope": {"scope_id": str(scope_obj.get("scope_id", ""))},
                "allocation_usd": _clean_number(item.get("allocation_usd"), 2),
            }
        )
    out["allocations_json"] = norm_allocs
    out["unallocated_budget_usd"] = _clean_number(plan.get("unallocated_budget_usd"), 2)

    # decision_metrics_json
    norm_dm: list[dict[str, Any]] = []
    for item in plan.get("decision_metrics_json") or []:
        if not isinstance(item, Mapping):
            continue
        scope_obj = item.get("scope") if isinstance(item.get("scope"), Mapping) else {}
        p_raw = item.get("primary") if isinstance(item.get("primary"), Mapping) else {}
        s_raw = item.get("secondary") if isinstance(item.get("secondary"), Mapping) else {}

        p_dict: dict[str, Any] = {
            "name": p_raw.get("name"),
            "value": _clean_number(p_raw.get("value"), 2) if p_raw.get("value") is not None else None,
            "unit": p_raw.get("unit"),
            "status": p_raw.get("status"),
        }
        s_dict: dict[str, Any] = {
            "name": s_raw.get("name"),
            "value": _clean_number(s_raw.get("value"), 2) if s_raw.get("value") is not None else None,
            "unit": s_raw.get("unit") or "percent",
            "status": s_raw.get("status"),
            "operator": s_raw.get("operator"),
            "limit": _clean_number(s_raw.get("limit"), 2),
            "meets_limit": s_raw.get("meets_limit"),
        }
        if s_raw.get("numerator") is not None:
            s_dict["numerator"] = int(s_raw["numerator"])
        if s_raw.get("denominator") is not None:
            s_dict["denominator"] = int(s_raw["denominator"])

        dm_entry: dict[str, Any] = {
            "ad_variant_id": str(item.get("ad_variant_id", "")),
            "scope": {"scope_id": str(scope_obj.get("scope_id", ""))},
        }
        if item.get("spend_usd") is not None:
            dm_entry["spend_usd"] = _clean_number(item["spend_usd"], 2)
        if item.get("qualifying_outcomes") is not None or "qualifying_outcomes" in item:
            if item.get("spend_usd") is not None or item.get("qualifying_outcomes") is not None:
                qo = item.get("qualifying_outcomes")
                dm_entry["qualifying_outcomes"] = int(qo) if qo is not None else None
        dm_entry["primary"] = p_dict
        dm_entry["secondary"] = s_dict
        norm_dm.append(dm_entry)
    out["decision_metrics_json"] = norm_dm

    # creative_recommendations_json
    norm_cr: list[dict[str, Any]] = []
    for item in plan.get("creative_recommendations_json") or []:
        if not isinstance(item, Mapping):
            continue
        cr_entry: dict[str, Any] = {
            "ad_variant_id": item.get("ad_variant_id"),
            "element": str(item.get("element", "")).strip(),
            "proposed_change": str(item.get("proposed_change", "")).strip(),
        }
        for opt_key in ("reference", "reason", "source_id"):
            val = item.get(opt_key)
            if val is not None and str(val).strip():
                cr_entry[opt_key] = str(val).strip()
        norm_cr.append(cr_entry)
    out["creative_recommendations_json"] = norm_cr

    # comparisons_json
    norm_cmps: list[dict[str, Any]] = []
    for item in plan.get("comparisons_json") or []:
        if not isinstance(item, Mapping):
            continue
        status = item.get("status")
        cmp_entry: dict[str, Any] = {
            "status": status,
            "comparison_id": None if status == "proposed" else item.get("comparison_id"),
            "arms": [str(x) for x in (item.get("arms") or [])],
            "varied": [str(x) for x in (item.get("varied") or [])],
            "held_fixed": [str(x) for x in (item.get("held_fixed") or [])],
        }
        if status == "analyzed":
            if item.get("finding") is not None:
                cmp_entry["finding"] = str(item["finding"]).strip()
        elif status == "proposed":
            if item.get("decision_rule") is not None:
                cmp_entry["decision_rule"] = str(item["decision_rule"]).strip()
            if item.get("estimated_cost_usd") is not None:
                cmp_entry["estimated_cost_usd"] = _clean_number(item["estimated_cost_usd"], 2)
            if item.get("available_for_test_usd") is not None:
                cmp_entry["available_for_test_usd"] = _clean_number(item["available_for_test_usd"], 2)
            if item.get("fits_budget") is not None:
                cmp_entry["fits_budget"] = bool(item["fits_budget"])
            if item.get("fits_deadline") is not None:
                cmp_entry["fits_deadline"] = bool(item["fits_deadline"])
        norm_cmps.append(cmp_entry)
    out["comparisons_json"] = norm_cmps

    # evidence_refs_json
    norm_refs: list[dict[str, Any]] = []
    for item in plan.get("evidence_refs_json") or []:
        if not isinstance(item, Mapping):
            continue
        norm_refs.append(
            {
                "source_id": str(item.get("source_id", "")).strip(),
                "detail": str(item.get("detail", "")).strip(),
            }
        )
    out["evidence_refs_json"] = norm_refs
    out["rationale"] = str(plan.get("rationale") or "").strip()
    return out


def collect_valid_source_ids(evidence_bundle: Mapping[str, Any]) -> list[str]:
    """Return sorted list of every valid `<= as_of` source_id in `evidence_bundle`."""
    case_meta = evidence_bundle.get("case", {})
    valid: set[str] = set()
    if case_meta.get("case_id"):
        valid.add(str(case_meta["case_id"]))
    if case_meta.get("campaign_id"):
        valid.add(str(case_meta["campaign_id"]))

    scopes = evidence_bundle.get("scopes", {})
    for s in (scopes.get("eligible_scopes") or []) + (scopes.get("ineligible_scopes") or []):
        if s.get("scope_id"):
            valid.add(str(s["scope_id"]))

    for a in evidence_bundle.get("all_campaign_ads") or []:
        if a.get("ad_id"):
            valid.add(str(a["ad_id"]))

    for d in (evidence_bundle.get("candidates") or []) + (
        evidence_bundle.get("referenced_deliveries") or []
    ):
        if d.get("delivery_id"):
            valid.add(str(d["delivery_id"]))
        if d.get("scope_id"):
            valid.add(str(d["scope_id"]))
        if d.get("ad_id"):
            valid.add(str(d["ad_id"]))
        orpt = d.get("outcome_report")
        if isinstance(orpt, Mapping) and orpt.get("report_id"):
            valid.add(str(orpt["report_id"]))
        for fr in d.get("funnel_reports") or []:
            if fr.get("report_id"):
                valid.add(str(fr["report_id"]))
        sec = d.get("secondary")
        if isinstance(sec, Mapping) and sec.get("report_id"):
            valid.add(str(sec["report_id"]))
        for osr in d.get("other_secondary_reports") or []:
            if osr.get("report_id"):
                valid.add(str(osr["report_id"]))
        alim = d.get("ad_limit")
        if isinstance(alim, Mapping) and alim.get("limit_id"):
            valid.add(str(alim["limit_id"]))
        for fl in d.get("scheduled_future_limits") or []:
            if fl.get("limit_id"):
                valid.add(str(fl["limit_id"]))

    for ab in evidence_bundle.get("ab_tests") or []:
        if ab.get("comparison_id"):
            valid.add(str(ab["comparison_id"]))

    for vs in evidence_bundle.get("video_segments") or []:
        if vs.get("segment_report_id"):
            valid.add(str(vs["segment_report_id"]))

    return sorted(valid)


def _compact_delivery_view(d: Mapping[str, Any]) -> dict[str, Any]:
    view: dict[str, Any] = {
        "delivery_id": d.get("delivery_id"),
        "ad_id": d.get("ad_id"),
        "ad_source": d.get("ad_source"),
        "scope_id": d.get("scope_id"),
        "eligible": d.get("eligible"),
        "delivery_date": d.get("delivery_date"),
        "impressions": d.get("impressions"),
        "clicks": d.get("clicks"),
        "interactions": d.get("interactions"),
        "video_starts": d.get("video_starts"),
        "spend_usd": d.get("spend_usd"),
        "qualifying_outcomes": d.get("qualifying_outcomes"),
        "primary": d.get("primary"),
        "secondary": d.get("secondary"),
        "scope_max_spend_usd": d.get("scope_max_spend_usd"),
        "effective_max_spend_usd": d.get("effective_max_spend_usd"),
        "remaining_capacity": d.get("remaining_capacity"),
    }
    if d.get("reference_reason"):
        view["reference_reason"] = d["reference_reason"]
    if d.get("outcome_report"):
        orpt = d["outcome_report"]
        view["outcome_report"] = {
            "report_id": orpt.get("report_id"),
            "event": orpt.get("event"),
            "stage": orpt.get("stage"),
            "count": orpt.get("count"),
            "reported_on": orpt.get("reported_on"),
            "settles_on": orpt.get("settles_on"),
            "measurement_definition": orpt.get("measurement_definition"),
        }
    if d.get("funnel_reports"):
        view["funnel_reports"] = d["funnel_reports"]
    if d.get("other_secondary_reports"):
        view["other_secondary_reports"] = d["other_secondary_reports"]
    if d.get("ad_limit"):
        view["ad_limit"] = d["ad_limit"]
    if d.get("scheduled_future_limits"):
        view["scheduled_future_limits"] = d["scheduled_future_limits"]
    return view


def _compact_brief_view(brief: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "campaign_id": brief.get("campaign_id"),
        "title": brief.get("title"),
        "about": brief.get("about"),
        "primary_metric": brief.get("primary_metric"),
        "qualifying_outcome": brief.get("qualifying_outcome"),
        "total_budget": brief.get("total_budget"),
        "testing_allowance": brief.get("testing_allowance"),
        "decision_deadline_note": brief.get("decision_deadline_note"),
    }


def _compact_ads_with_insights(
    all_ads: list[Mapping[str, Any]],
    media_insights: Optional[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    insight_map: Mapping[str, Any] = {}
    if isinstance(media_insights, Mapping):
        if "by_ad_id" in media_insights and isinstance(media_insights["by_ad_id"], Mapping):
            insight_map = media_insights["by_ad_id"]
        else:
            insight_map = media_insights

    enriched: list[dict[str, Any]] = []
    for ad in all_ads:
        ad_id = str(ad.get("ad_id", ""))
        item: dict[str, Any] = {
            "ad_id": ad_id,
            "ad_source": ad.get("ad_source"),
            "brand": ad.get("brand"),
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
            "media_paths": ad.get("media_paths") or [],
        }
        ins = insight_map.get(ad_id)
        if isinstance(ins, Mapping):
            item["media_insights"] = {
                "media_type": (ins.get("media_metadata") or {}).get("media_type"),
                "duration_sec": (ins.get("media_metadata") or {}).get("duration_sec"),
                "visual_summary": ins.get("visual_summary"),
                "on_screen_text": ins.get("on_screen_text") or [],
                "video_scenes": ins.get("video_scenes") or [],
                "creative_tags": ins.get("creative_tags") or [],
                "notable_compliance_or_offer_cues": ins.get("notable_compliance_or_offer_cues") or [],
            }
        enriched.append(item)
    return enriched


def build_case_prompt(
    evidence_bundle: Mapping[str, Any],
    media_insights: Optional[Mapping[str, Any]] = None,
) -> str:
    """Build a compact, high-signal user prompt for one case from its `<= as_of` bundle."""
    valid_source_ids = collect_valid_source_ids(evidence_bundle)
    payload = {
        "case": evidence_bundle.get("case", {}),
        "campaign_brief": _compact_brief_view(evidence_bundle.get("brief", {})),
        "eligible_scopes": evidence_bundle.get("scopes", {}).get("eligible_scopes", []),
        "ineligible_scopes": evidence_bundle.get("scopes", {}).get("ineligible_scopes", []),
        "candidates": [_compact_delivery_view(c) for c in evidence_bundle.get("candidates", [])],
        "pooled_candidates": evidence_bundle.get("pooled_candidates", []),
        "ab_tests": evidence_bundle.get("ab_tests", []),
        "video_segments": evidence_bundle.get("video_segments", []),
        "referenced_deliveries": [
            _compact_delivery_view(d) for d in evidence_bundle.get("referenced_deliveries", [])
        ],
        "all_campaign_ads": _compact_ads_with_insights(
            evidence_bundle.get("all_campaign_ads", []),
            media_insights,
        ),
        "valid_source_ids": valid_source_ids,
    }
    return (
        "Analyze the marketing request and `<= as_of` ground-truth evidence below, "
        "and return ONLY valid JSON matching the required PlanOutputSchema.\n\n"
        "EVIDENCE_BUNDLE_JSON:\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def build_repair_prompt(
    *,
    case_id: str,
    previous_plan: Mapping[str, Any],
    errors: list[str],
    warnings: list[str],
    valid_source_ids: list[str],
) -> str:
    """Build a targeted repair prompt listing exact verifier violations."""
    err_lines = "\n".join(f"- ERROR: {e}" for e in errors) if errors else "- (none)"
    warn_lines = "\n".join(f"- WARNING: {w}" for w in warnings) if warnings else "- (none)"
    return (
        f"Your previous JSON plan for {case_id} failed deterministic verification.\n"
        "Fix ALL listed errors (and address warnings where applicable) while preserving all valid evidence, "
        "answers to sub-questions, and strict <= as_of grounding. Return ONLY the corrected JSON object.\n\n"
        f"VERIFIER ERRORS:\n{err_lines}\n\n"
        f"VERIFIER WARNINGS:\n{warn_lines}\n\n"
        f"VALID <= as_of source_ids:\n{json.dumps(valid_source_ids, ensure_ascii=False)}\n\n"
        f"PREVIOUS_PLAN_JSON:\n{json.dumps(previous_plan, ensure_ascii=False, separators=(',', ':'))}"
    )


def get_plan_json_schema() -> dict[str, Any]:
    """Return JSON schema dictionary for `PlanOutputSchema`."""
    return PlanOutputSchema.model_json_schema()


__all__ = [
    "AllocationItemSchema",
    "ComparisonItemSchema",
    "CreativeRecommendationItemSchema",
    "DecisionMetricItemSchema",
    "EvidenceRefItemSchema",
    "PlanOutputSchema",
    "PrimaryMetricSchema",
    "SYSTEM_INSTRUCTION",
    "ScopeRefSchema",
    "SecondaryMetricSchema",
    "build_case_prompt",
    "build_repair_prompt",
    "collect_valid_source_ids",
    "get_plan_json_schema",
    "normalize_plan_dict",
]
