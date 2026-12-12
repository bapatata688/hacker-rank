"""Empirical challenger regression probes across all 537 cases and gold sample outputs."""

from __future__ import annotations

import csv
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation import main as eval_main  # noqa: E402
from src import config, data_tools, prompts, quota_tracker, verifier  # noqa: E402

REF_ID_RE = re.compile(r"\b(?:ad_\d+|scope_\d+|delivery_\d+|ab-test_\d+)\b")


def test_all_537_requests_build_evidence_and_prompts_cleanly() -> None:
    sample_reqs = data_tools.load_requests(config.SAMPLE_MARKETING_REQUESTS_CSV)
    scored_reqs = data_tools.load_requests(config.MARKETING_REQUESTS_CSV)
    all_reqs = sample_reqs + scored_reqs
    assert len(sample_reqs) == 37
    assert len(scored_reqs) == 500

    for req in all_reqs:
        assert req["objective"] in {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}
        assert req["secondary_operator"] in {"<=", ">="}
        ev = data_tools.get_case_evidence(req)
        assert len(ev["candidates"]) > 0, f"{req['case_id']} unexpectedly has 0 candidates"
        prompt_text = prompts.build_case_prompt(ev)
        assert req["case_id"] in prompt_text
        valid_sids = set(prompts.collect_valid_source_ids(ev))
        for ref_id in REF_ID_RE.findall(req["question"]):
            assert ref_id in valid_sids, f"{req['case_id']} missing {ref_id} in valid_source_ids"


def test_all_37_gold_sample_plans_pass_verifier_schema_and_evaluator() -> None:
    sample_reqs = data_tools.load_requests(config.SAMPLE_MARKETING_REQUESTS_CSV)
    with (config.DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as fh:
        gold_rows = {row["case_id"].strip(): row for row in csv.DictReader(fh)}

    assert len(gold_rows) == 37
    for req in sample_reqs:
        cid = req["case_id"]
        grow = gold_rows[cid]
        ev = data_tools.get_case_evidence(req)
        plan = {
            "case_id": cid,
            "allocations_json": json.loads(grow["allocations_json"]),
            "unallocated_budget_usd": float(grow["unallocated_budget_usd"]),
            "decision_metrics_json": json.loads(grow["decision_metrics_json"]),
            "creative_recommendations_json": json.loads(grow["creative_recommendations_json"]),
            "comparisons_json": json.loads(grow["comparisons_json"]),
            "evidence_refs_json": json.loads(grow["evidence_refs_json"]),
            "rationale": grow["rationale"],
        }
        prompts.PlanOutputSchema.model_validate({k: v for k, v in plan.items() if k != "case_id"})
        ok, errs, warns = verifier.verify_plan(plan, ev)
        assert ok, f"Verifier failed gold {cid}: {errs}"
        assert not warns, f"Verifier warned on gold {cid}: {warns}"

        ares = eval_main.evaluate_case(req, grow, ev)
        assert ares["verdict"] == "PASS", f"Evaluator {ares['verdict']} on gold {cid}: {ares['reason']}"


def _assert_passes_both(req: dict, plan: dict) -> None:
    cid = req["case_id"]
    ev = data_tools.get_case_evidence(req)
    norm = prompts.normalize_plan_dict(plan, case_id=cid)
    ok, errs, _ = verifier.verify_plan(norm, ev)
    assert ok, f"Verifier rejected {cid}: {errs}"
    pred_row = {
        "case_id": cid,
        "allocations_json": json.dumps(norm["allocations_json"]),
        "unallocated_budget_usd": str(norm["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps(norm["decision_metrics_json"]),
        "creative_recommendations_json": json.dumps(norm["creative_recommendations_json"]),
        "comparisons_json": json.dumps(norm["comparisons_json"]),
        "evidence_refs_json": json.dumps(norm["evidence_refs_json"]),
        "rationale": norm["rationale"],
    }
    ares = eval_main.evaluate_case(req, pred_row, ev)
    assert ares["verdict"] == "PASS", f"Evaluator {ares['verdict']} on {cid}: {ares['reason']}"


def test_scored_edge_cases_parity_between_verifier_and_evaluator() -> None:
    scored = {r["case_id"]: r for r in data_tools.load_requests(config.MARKETING_REQUESTS_CSV)}

    # case_293: combined 4/40 = 10% projected secondary rate across two markets
    _assert_passes_both(
        scored["case_293"],
        {
            "allocations_json": [
                {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_291"}, "allocation_usd": 60},
                {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_292"}, "allocation_usd": 60},
            ],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_13",
                    "scope": {"scope_id": "scope_291"},
                    "qualifying_outcomes": 12,
                    "primary": {"name": "max_confirmed_outcomes", "value": 12, "unit": "count", "status": "projected"},
                    "secondary": {"name": "seven_day_uninstall_rate", "value": 15, "unit": "percent", "status": "projected", "operator": "<=", "limit": 10, "meets_limit": False, "numerator": 3, "denominator": 20},
                },
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_292"},
                    "qualifying_outcomes": 8,
                    "primary": {"name": "max_confirmed_outcomes", "value": 8, "unit": "count", "status": "projected"},
                    "secondary": {"name": "seven_day_uninstall_rate", "value": 5, "unit": "percent", "status": "projected", "operator": "<=", "limit": 10, "meets_limit": True, "numerator": 1, "denominator": 20},
                },
            ],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_293", "detail": "Combined Seattle+Boston plan gives 20 orders at 4/40 = 10%."}],
            "rationale": "Book Seattle video ($60) + Boston text ($60) for 20 projected orders and 4/40 = 10% combined uninstall rate.",
        },
    )

    # case_82: shared cap $110 effective 2026-10-05 across ad_135 + ad_136
    _assert_passes_both(
        scored["case_82"],
        {
            "allocations_json": [
                {"ad_variant_id": "ad_135", "scope": {"scope_id": "scope_1381"}, "allocation_usd": 72},
                {"ad_variant_id": "ad_136", "scope": {"scope_id": "scope_1382"}, "allocation_usd": 38},
            ],
            "unallocated_budget_usd": 15,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_135",
                    "scope": {"scope_id": "scope_1381"},
                    "spend_usd": 407.45,
                    "qualifying_outcomes": 80,
                    "primary": {"name": "cost_per_outcome", "value": 5.09, "unit": "USD", "status": "confirmed"},
                    "secondary": {"name": "revert_rate", "value": 9.09, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 12, "meets_limit": True, "numerator": 60, "denominator": 660},
                },
                {
                    "ad_variant_id": "ad_136",
                    "scope": {"scope_id": "scope_1382"},
                    "spend_usd": 407.45,
                    "qualifying_outcomes": 50,
                    "primary": {"name": "cost_per_outcome", "value": 8.15, "unit": "USD", "status": "confirmed"},
                    "secondary": {"name": "revert_rate", "value": 10.47, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 12, "meets_limit": True, "numerator": 36, "denominator": 344},
                },
            ],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {"status": "proposed", "comparison_id": None, "arms": ["with_test_result", "without_test_result"], "varied": ["passing test result"], "held_fixed": ["audience", "placement"], "decision_rule": "Adopt variant with lower CPO and <= 12% revert rate."}
            ],
            "evidence_refs_json": [{"source_id": "delivery_2376", "detail": "ad_135 CPO $5.09"}],
            "rationale": "Allocate $72 to ad_135 and $38 to ad_136 under $110 shared cap; $15 unallocated.",
        },
    )

    # case_470: both full-budget reservation options yield negative net value -> unallocated
    ev_470 = data_tools.get_case_evidence(scored["case_470"])
    limit_id_470 = ev_470["candidates"][0]["ad_limit"]["limit_id"]
    _assert_passes_both(
        scored["case_470"],
        {
            "allocations_json": [],
            "unallocated_budget_usd": 135,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_101",
                    "scope": {"scope_id": "scope_564"},
                    "spend_usd": 1024.2,
                    "qualifying_outcomes": 19,
                    "primary": {"name": "net_value", "value": -35.25, "unit": "USD", "status": "projected"},
                    "secondary": {"name": "paid_pickup_cancellation_rate", "value": 6.19, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 8, "meets_limit": True, "numerator": 60, "denominator": 970},
                },
            ],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": limit_id_470, "detail": "Negative projected net value under $135 reservation."}],
            "rationale": "Leave $135 unallocated because both full-budget reservations have negative projected net value.",
        },
    )

    # case_275: new creative brief with ad_variant_id=None
    _assert_passes_both(
        scored["case_275"],
        {
            "allocations_json": [
                {"ad_variant_id": "ad_76", "scope": {"scope_id": "scope_257"}, "allocation_usd": 130},
            ],
            "unallocated_budget_usd": 25,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_76",
                    "scope": {"scope_id": "scope_257"},
                    "spend_usd": 120,
                    "qualifying_outcomes": 19,
                    "primary": {"name": "cost_per_outcome", "value": 6.32, "unit": "USD", "status": "confirmed"},
                    "secondary": {"name": "dealer_no_show_rate", "value": 13.64, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 18, "meets_limit": True, "numerator": 3, "denominator": 22},
                },
            ],
            "creative_recommendations_json": [
                {"ad_variant_id": None, "element": "new_still_image_brief", "proposed_change": "Show small-fleet charging + payload visual", "source_id": "ad_77", "reason": "Borrow fleet focus from peer ad_77"}
            ],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "delivery_720", "detail": "ad_76 CPO $6.32"}],
            "rationale": "Fund ad_76 at $130 scope cap, leave $25 unallocated, and propose new brief.",
        },
    )


def test_quota_limiter_and_usage_ledger_concurrency(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = quota_tracker.UsageLedger(ledger_path)
    limiter = quota_tracker.QuotaLimiter(
        window_seconds=60.0,
        safety_factor=1.0,
        model_limits_override={"test-model": {"rpm": 1000, "tpm": 1000000}},
    )

    def _worker(i: int) -> None:
        limiter.acquire("test-model", estimated_tokens=100)
        limiter.record_actual_tokens("test-model", 150)
        ledger.record(
            run_id="conc_run",
            stage="inference",
            case_id=f"case_{i}",
            model="test-model",
            total_input_tokens=100,
            total_output_tokens=50,
            total_tokens=150,
        )

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_worker, range(32)))

    summary = quota_tracker.summarize_usage(ledger_path, "conc_run")
    assert summary["totals"]["calls"] == 32
    assert summary["totals"]["total_tokens"] == 4800
    assert summary["distinct_case_count"] == 32
