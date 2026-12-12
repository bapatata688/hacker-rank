"""Unit and integration tests for M4 (`code/evaluation/main.py`)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Callable

import pytest

# Put `code/` at sys.path[0] to import `evaluation.*` and `src.*` cleanly.
CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evaluation import main as eval_main  # noqa: E402
from src import config, data_tools, quota_tracker  # noqa: E402

SAMPLE_GOLD_CSV = config.DATASET_DIR / "sample_output.csv"
SAMPLE_REQS_CSV = config.SAMPLE_MARKETING_REQUESTS_CSV


def _read_sample_gold() -> tuple[list[str], list[dict[str, str]]]:
    with SAMPLE_GOLD_CSV.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), [dict(r) for r in reader]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_sample_mode_gold_vs_gold(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_out = tmp_path / "sample_summary.json"
    eval_out = tmp_path / "sample_eval.md"

    rc = eval_main.main(
        [
            "--mode",
            "sample",
            "--pred",
            str(SAMPLE_GOLD_CSV),
            "--gold",
            str(SAMPLE_GOLD_CSV),
            "--requests",
            str(SAMPLE_REQS_CSV),
            "--json-out",
            str(json_out),
            "--eval-out",
            str(eval_out),
        ]
    )
    capsys.readouterr()

    assert rc == 0
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["header_valid"] is True
    assert summary["coverage_valid"] is True
    assert summary["expected_cases"] == 37
    assert summary["actual_rows"] == 37
    assert summary["verdicts"] == {"PASS": 37, "WARN": 0, "FAIL": 0}
    assert summary["critical_failure_count"] == 0
    for check_name, stats in summary["parity_vs_gold"].items():
        assert stats["matched"] == 37, f"{check_name} matched {stats['matched']}/37"
        assert stats["rate_pct"] == 100.0

    eval_text = eval_out.read_text(encoding="utf-8")
    assert "## Per-Case Verdicts (37 cases)" in eval_text
    verdict_rows = [ln for ln in eval_text.splitlines() if ln.startswith("| ") and "`case_" in ln]
    assert len(verdict_rows) == 37


def test_sample_mode_bad_header_and_missing_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    header, rows = _read_sample_gold()

    # 1. Bad header
    bad_header_csv = tmp_path / "bad_header.csv"
    bad_header = ["wrong_case_id" if c == "case_id" else c for c in header]
    bad_rows = [
        {"wrong_case_id" if k == "case_id" else k: v for k, v in r.items()}
        for r in rows
    ]
    _write_csv(bad_header_csv, bad_header, bad_rows)
    json_bad_hdr = tmp_path / "bad_hdr.json"
    rc_hdr = eval_main.main(
        [
            "--mode",
            "sample",
            "--pred",
            str(bad_header_csv),
            "--gold",
            str(SAMPLE_GOLD_CSV),
            "--requests",
            str(SAMPLE_REQS_CSV),
            "--json-out",
            str(json_bad_hdr),
        ]
    )
    capsys.readouterr()
    assert rc_hdr == 1
    assert json.loads(json_bad_hdr.read_text(encoding="utf-8"))["header_valid"] is False

    # 2. Missing case_id (drop case_01)
    missing_csv = tmp_path / "missing_case.csv"
    _write_csv(missing_csv, header, [r for r in rows if r["case_id"] != "case_01"])
    json_missing = tmp_path / "missing.json"
    rc_missing = eval_main.main(
        [
            "--mode",
            "sample",
            "--pred",
            str(missing_csv),
            "--gold",
            str(SAMPLE_GOLD_CSV),
            "--requests",
            str(SAMPLE_REQS_CSV),
            "--json-out",
            str(json_missing),
        ]
    )
    capsys.readouterr()
    assert rc_missing == 1
    summary_missing = json.loads(json_missing.read_text(encoding="utf-8"))
    assert summary_missing["coverage_valid"] is False
    assert summary_missing["verdicts"]["FAIL"] >= 1
    assert summary_missing["critical_failure_count"] >= 1
    assert any(f["case_id"] == "case_01" for f in summary_missing["critical_failures"])


def _mutate_budget_mismatch(rows: list[dict[str, str]]) -> None:
    for r in rows:
        if r["case_id"] == "case_01":
            r["unallocated_budget_usd"] = "999"


def _mutate_ineligible_scope(rows: list[dict[str, str]]) -> None:
    # In case_02, scope_35 is ineligible (eligible=0)
    for r in rows:
        if r["case_id"] == "case_02":
            r["allocations_json"] = json.dumps(
                [{"ad_variant_id": "ad_01", "scope": {"scope_id": "scope_35"}, "allocation_usd": 171}]
            )
            r["unallocated_budget_usd"] = "0"


def _mutate_failing_secondary(rows: list[dict[str, str]]) -> None:
    # In case_01, (ad_13, scope_110) has 12% > 10% limit -> meets_limit=False
    for r in rows:
        if r["case_id"] == "case_01":
            r["allocations_json"] = json.dumps(
                [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 70}]
            )
            r["unallocated_budget_usd"] = "110"


def _mutate_post_cutoff_ref(rows: list[dict[str, str]]) -> None:
    # secondary-report_05 belongs to delivery_04 and is reported_on='2026-06-08' > case_01 as_of='2026-06-05'
    for r in rows:
        if r["case_id"] == "case_01":
            refs = json.loads(r["evidence_refs_json"])
            refs.append({"source_id": "secondary-report_05", "detail": "Future settled report leak"})
            r["evidence_refs_json"] = json.dumps(refs)


def _mutate_fabricated_ref(rows: list[dict[str, str]]) -> None:
    for r in rows:
        if r["case_id"] == "case_01":
            refs = json.loads(r["evidence_refs_json"])
            refs.append({"source_id": "delivery_999999", "detail": "Non-existent delivery"})
            r["evidence_refs_json"] = json.dumps(refs)


@pytest.mark.parametrize(
    ("mutator", "target_case", "expected_substr"),
    [
        (_mutate_budget_mismatch, "case_01", "budget conservation failed"),
        (_mutate_ineligible_scope, "case_02", "not eligible"),
        (_mutate_failing_secondary, "case_01", "does not pass secondary limit"),
        (_mutate_post_cutoff_ref, "case_01", "post-cutoff leak"),
        (_mutate_fabricated_ref, "case_01", "fabricated/non-existent"),
    ],
)
def test_sample_mode_negative_violations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mutator: Callable[[list[dict[str, str]]], None],
    target_case: str,
    expected_substr: str,
) -> None:
    header, rows = _read_sample_gold()
    mutator(rows)
    pred_csv = tmp_path / "mutated.csv"
    json_out = tmp_path / "summary.json"
    _write_csv(pred_csv, header, rows)

    rc = eval_main.main(
        [
            "--mode",
            "sample",
            "--pred",
            str(pred_csv),
            "--gold",
            str(SAMPLE_GOLD_CSV),
            "--requests",
            str(SAMPLE_REQS_CSV),
            "--json-out",
            str(json_out),
        ]
    )
    capsys.readouterr()

    assert rc == 1
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["verdicts"]["FAIL"] >= 1
    assert summary["critical_failure_count"] >= 1
    matching = [f for f in summary["critical_failures"] if f["case_id"] == target_case]
    assert matching, f"Expected {target_case} in critical_failures: {summary['critical_failures']}"
    assert expected_substr in matching[0]["reason"]


def test_scored_mode_isolation_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reqs = data_tools.load_requests(SAMPLE_REQS_CSV)
    traces_path = tmp_path / "run_traces.jsonl"
    ledger_path = tmp_path / "usage_ledger.jsonl"
    eval_out = tmp_path / "evaluation.md"
    usage_out = tmp_path / "usage_report.md"

    # Write synthetic traces for target run_id + a stale run_id (must be ignored)
    trace_lines = [
        json.dumps({"run_id": "stale_run", "case_id": "case_01", "as_of": "1999-01-01", "evidence_retrieved": False})
    ]
    for r in reqs:
        trace_lines.append(
            json.dumps(
                {
                    "run_id": "scored_run_iso",
                    "case_id": r["case_id"],
                    "as_of": r["as_of"],
                    "evidence_retrieved": True,
                }
            )
        )
    traces_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")

    # Populate ledger with: polluting dev run, separate media run, and target scored run
    ledger = quota_tracker.UsageLedger(ledger_path)
    ledger.record(
        run_id="dev_noise_run",
        stage="inference",
        case_id="case_01",
        model="gemini-3.8-flash",
        total_input_tokens=50000,
        total_output_tokens=10000,
        cost_usd=0.0,
    )
    ledger.record(
        run_id="media_pre_iso",
        stage="media_preanalysis",
        case_id="media:ad_01",
        model="gemini-3.8-flash",
        total_input_tokens=600,
        total_output_tokens=150,
        latency_ms=120.0,
        cost_usd=0.0,
    )
    for idx, r in enumerate(reqs):
        ledger.record(
            run_id="scored_run_iso",
            stage="inference",
            case_id=r["case_id"],
            model="gemini-4-hydrogen",
            total_input_tokens=1000,
            total_output_tokens=200,
            total_thought_tokens=50,
            total_cached_tokens=100,
            latency_ms=250.0,
            cost_usd=0.0,
        )
        if idx == 0:
            ledger.record(
                run_id="scored_run_iso",
                stage="repair",
                case_id=r["case_id"],
                model="gemini-4-hydrogen",
                total_input_tokens=400,
                total_output_tokens=100,
                latency_ms=100.0,
                cost_usd=0.0,
            )

    rc = eval_main.main(
        [
            "--mode",
            "scored",
            "--input",
            str(SAMPLE_REQS_CSV),
            "--output",
            str(SAMPLE_GOLD_CSV),
            "--run-id",
            "scored_run_iso",
            "--media-run-id",
            "media_pre_iso",
            "--traces",
            str(traces_path),
            "--ledger",
            str(ledger_path),
            "--eval-out",
            str(eval_out),
            "--usage-out",
            str(usage_out),
        ]
    )
    out = capsys.readouterr().out
    summary = json.loads(out)

    assert rc == 0
    assert summary["run_id"] == "scored_run_iso"
    assert summary["header_valid"] is True
    assert summary["coverage_valid"] is True
    assert summary["verdicts"] == {"PASS": 37, "WARN": 0, "FAIL": 0}
    assert summary["critical_failure_count"] == 0

    eval_text = eval_out.read_text(encoding="utf-8")
    assert "`scored_run_iso`" in eval_text
    assert "## Per-Case Verdicts (37 cases)" in eval_text
    verdict_rows = [ln for ln in eval_text.splitlines() if ln.startswith("| ") and "`case_" in ln]
    assert len(verdict_rows) == 37

    usage_text = usage_out.read_text(encoding="utf-8")
    assert "- **Target Run ID:** `scored_run_iso`" in usage_text
    assert "- **Pricing Tier:** `Free Tier` (`$0.00` estimated spend)" in usage_text
    assert "dev_noise_run" not in usage_text
    # 37 * (1000 + 200 + 50) + (400 + 100) = 37 * 1250 + 500 = 46,750 total tokens; 38 calls
    assert "| **Model Calls** | 38 |" in usage_text
    assert "| **Total Tokens** | 46,750 |" in usage_text
    assert "| **Estimated Cost (USD)** | `$0.00` | `$0.0000` |" in usage_text
    assert "## Separate Media Pre-Analysis Attribution (`media_preanalysis`)" in usage_text
    assert "- **Media Pre-Analysis Run ID:** `media_pre_iso`" in usage_text
    assert "**Total Tokens:** 750" in usage_text
