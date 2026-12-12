"""Unit and integration tests for M1 (`config.py`, `data_tools.py`, `quota_tracker.py`)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

# Put `code/` at sys.path[0] to import `src.*` cleanly without colliding with stdlib `code`.
CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src import config, data_tools, quota_tracker  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers (read-only against dataset/)
# ---------------------------------------------------------------------------


def _load_all_requests_by_id() -> dict[str, dict]:
    sample = data_tools.load_requests(config.SAMPLE_MARKETING_REQUESTS_CSV)
    scored = data_tools.load_requests(config.MARKETING_REQUESTS_CSV)
    return {r["case_id"]: r for r in sample + scored}


@pytest.fixture(scope="module")
def all_requests() -> dict[str, dict]:
    return _load_all_requests_by_id()


def _open_ro_db(db_key: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{config.DB_PATHS[db_key]}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


def test_config_paths_and_models(monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.DATASET_DIR.exists()
    assert len(config.DB_PATHS) == 8
    for db_path in config.DB_PATHS.values():
        assert db_path.exists(), f"Missing SQLite DB: {db_path}"

    assert config.PRIMARY_MODEL == "gemini-4-hydrogen"
    assert config.SECONDARY_MODEL == "gemini-3.8-flash"
    assert config.FAST_MODEL == "gemini-3.5-flash-lite"
    assert config.get_model_limits("gemini-4-hydrogen")["rpm"] >= 1
    assert config.get_model_limits("unknown-model") == config.DEFAULT_MODEL_LIMITS

    # API key lookup without touching any local .env files
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert config.get_gemini_api_key() is None
    with pytest.raises(RuntimeError, match="Missing Gemini API key"):
        config.require_gemini_api_key()

    monkeypatch.setenv("GOOGLE_API_KEY", "  test-key-123  ")
    assert config.require_gemini_api_key() == "test-key-123"


# ---------------------------------------------------------------------------
# Media path parsing & dataset coverage tests
# ---------------------------------------------------------------------------


def test_parse_media_paths_all_221_ads_and_88_media_files() -> None:
    assert data_tools.parse_media_paths(None) == []
    assert data_tools.parse_media_paths("") == []
    assert data_tools.parse_media_paths("  \n \n ") == []

    expected_carousels = {
        "ad_33": 8,
        "ad_36": 8,
        "ad_103": 3,
        "ad_104": 3,
        "ad_106": 3,
        "ad_153": 8,
    }

    with _open_ro_db("ads") as conn:
        rows = conn.execute("SELECT ad_id, media_path FROM ads").fetchall()

    assert len(rows) == 221

    referenced_files: set[Path] = set()
    empty_ads: list[str] = []
    observed_carousels: dict[str, int] = {}

    for row in rows:
        ad_id = row["ad_id"]
        rel_paths = data_tools.parse_media_paths(row["media_path"])
        if not rel_paths:
            empty_ads.append(ad_id)
            continue
        if len(rel_paths) > 1:
            observed_carousels[ad_id] = len(rel_paths)
        for rel in rel_paths:
            resolved = (config.DATASET_DIR / rel).resolve()
            assert resolved.exists(), f"Missing media file for {ad_id}: {rel}"
            referenced_files.add(resolved)

    assert len(empty_ads) == 8
    assert observed_carousels == expected_carousels

    disk_files = {p.resolve() for p in config.MEDIA_DIR.rglob("*") if p.is_file()}
    assert len(disk_files) == 88
    assert referenced_files == disk_files


# ---------------------------------------------------------------------------
# Request CSV & Campaign Brief loader tests
# ---------------------------------------------------------------------------


def test_load_requests_and_campaign_briefs() -> None:
    sample = data_tools.load_requests(config.SAMPLE_MARKETING_REQUESTS_CSV)
    scored = data_tools.load_requests(config.MARKETING_REQUESTS_CSV)
    assert len(sample) == 37
    assert len(scored) == 500
    assert {r["case_id"] for r in sample}.isdisjoint({r["case_id"] for r in scored})

    campaign_ids = {r["campaign_id"] for r in sample + scored}
    assert len(campaign_ids) == 30
    for cid in sorted(campaign_ids):
        brief = data_tools.get_campaign_brief(cid)
        assert brief["campaign_id"] == cid
        assert brief["title"]
        assert brief["primary_metric"]
        assert brief["qualifying_outcome"]

    with pytest.raises(KeyError):
        data_tools.get_campaign_brief("campaign_999")


# ---------------------------------------------------------------------------
# Timestamp formatting & projection math tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start_ms", "end_ms", "expected"),
    [
        (0, 3000, "00:00\u201300:03"),
        (3000, 4000, "00:03\u201300:04"),
        (4000, 7800, "00:04\u201300:07.8"),
        (7800, 10005, "00:07.8\u201300:10"),
    ],
)
def test_format_ms_range(start_ms: int, end_ms: int, expected: str) -> None:
    assert data_tools.format_ms_range(start_ms, end_ms) == expected


def test_compute_projection_math() -> None:
    proj = data_tools.compute_projection_math(
        historical_spend_usd=100.0,
        historical_outcomes=10,
        quoted_budget_usd=155.0,
        outcome_value_usd=26.0,
        incentive_cost_usd=2.0,
    )
    # 155 * (10 / 100) = 15.5 -> floored to 15
    assert proj["projected_outcomes"] == 15
    assert proj["projected_cost_per_outcome"] == 10.33
    assert proj["unit_contribution_after_incentive_usd"] == 24
    assert proj["gross_contribution_usd"] == 360
    assert proj["projected_net_value_usd"] == 205


# ---------------------------------------------------------------------------
# `as_of` cutoff & snapshot resolution tests across all 5 temporal tables
# ---------------------------------------------------------------------------


def test_as_of_cutoff_outcome_reports_reconciliation_and_pending() -> None:
    # delivery_1000 has provisional (2026-08-20, count=140) and signed review (2026-08-28, count=70)
    ev_before = data_tools.query_delivery_detail(
        "delivery_1000",
        "2026-08-19",
        success_event="verified_first_sandbox_campaign_published",
    )
    assert ev_before is not None
    assert ev_before["primary"]["status"] == "unavailable"
    assert ev_before["qualifying_outcomes"] is None

    ev_provisional = data_tools.query_delivery_detail(
        "delivery_1000",
        "2026-08-20",
        success_event="verified_first_sandbox_campaign_published",
    )
    assert ev_provisional is not None
    assert ev_provisional["primary"]["status"] == "confirmed"
    assert ev_provisional["qualifying_outcomes"] == 140
    assert ev_provisional["outcome_report"]["report_id"] == "outcome-report_2056"

    ev_reconciled = data_tools.query_delivery_detail(
        "delivery_1000",
        "2026-08-28",
        success_event="verified_first_sandbox_campaign_published",
    )
    assert ev_reconciled is not None
    assert ev_reconciled["primary"]["status"] == "confirmed"
    assert ev_reconciled["qualifying_outcomes"] == 70
    assert ev_reconciled["outcome_report"]["report_id"] == "outcome-report_2059"
    assert "Signed review replacing" in ev_reconciled["outcome_report"]["measurement_definition"]

    # delivery_1003 has pending (2026-12-13, count=None) then settled (2026-12-16, count=22)
    ev_pending = data_tools.query_delivery_detail(
        "delivery_1003",
        "2026-12-15",
        success_event="fulfilled_featured_multipack_order",
    )
    assert ev_pending is not None
    assert ev_pending["primary"]["status"] == "pending"
    assert ev_pending["qualifying_outcomes"] is None
    assert ev_pending["outcome_report"]["settles_on"] == "2026-12-15"

    ev_settled = data_tools.query_delivery_detail(
        "delivery_1003",
        "2026-12-16",
        success_event="fulfilled_featured_multipack_order",
    )
    assert ev_settled is not None
    assert ev_settled["primary"]["status"] == "confirmed"
    assert ev_settled["qualifying_outcomes"] == 22


def test_outcome_stage_filtering_and_partial_window_mapping(all_requests: dict[str, dict]) -> None:
    # case_99 / delivery_2004 has stage='funnel' rows including "The final day is incomplete."
    # and NO stage='outcome' row matching success_event.
    ev99 = data_tools.get_case_evidence(all_requests["case_99"])
    d2004 = next(c for c in ev99["candidates"] if c["delivery_id"] == "delivery_2004")

    assert d2004["primary"]["status"] == "unavailable"
    assert d2004["qualifying_outcomes"] is None

    by_event = {r["event"]: r for r in d2004["funnel_reports"]}
    assert by_event["landing_page_session"]["stage"] == "funnel"
    assert by_event["landing_page_session"]["status"] == "partial_window"
    assert "The final day is incomplete." in by_event["landing_page_session"]["measurement_definition"]
    assert by_event["landing_engaged_session"]["status"] == "partial_window"


def test_case_63_incomplete_port_exclusion_remains_confirmed(
    all_requests: dict[str, dict],
) -> None:
    # Gate-2 regression: "incomplete port" inside an exclusion clause must NOT trigger partial_window
    ev63 = data_tools.get_case_evidence(all_requests["case_63"])
    d837 = next(c for c in ev63["candidates"] if c["delivery_id"] == "delivery_837")

    mdef = d837["outcome_report"]["measurement_definition"]
    assert "incomplete port" in mdef
    assert d837["outcome_report"]["status"] == "confirmed"
    assert d837["primary"]["status"] == "confirmed"
    assert d837["qualifying_outcomes"] == 48


def test_as_of_cutoff_secondary_reports() -> None:
    # delivery_04: pending on 2026-06-05 (numerator=None), settled on 2026-06-08 (numerator=0, den=28)
    s_before = data_tools.query_delivery_detail(
        "delivery_04",
        "2026-06-04",
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    assert s_before is not None
    assert s_before["secondary"]["status"] == "unavailable"
    assert s_before["secondary"]["meets_limit"] is None

    s_pending = data_tools.query_delivery_detail(
        "delivery_04",
        "2026-06-05",
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    assert s_pending is not None
    assert s_pending["secondary"]["status"] == "pending"
    assert s_pending["secondary"]["value"] is None
    assert s_pending["secondary"]["meets_limit"] is None
    assert s_pending["secondary"]["settles_on"] == "2026-06-08"

    s_settled = data_tools.query_delivery_detail(
        "delivery_04",
        "2026-06-08",
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    assert s_settled is not None
    assert s_settled["secondary"]["status"] == "confirmed"
    assert s_settled["secondary"]["numerator"] == 0
    assert s_settled["secondary"]["denominator"] == 28
    assert s_settled["secondary"]["value"] == 0
    assert s_settled["secondary"]["meets_limit"] is True


def test_as_of_cutoff_ad_limits_effective_and_reported_dates() -> None:
    # delivery_1864 (scope_1017, ad_50):
    # ad-limit_428: effective=2026-12-11, reported=2026-12-11, max=125
    # ad-limit_429: effective=2026-12-16, reported=2026-12-16, max=0, remaining=0
    # ad-limit_430: effective=2026-12-21, reported=2026-12-17, max=125
    d_none = data_tools.query_delivery_detail("delivery_1864", "2026-12-10")
    assert d_none is not None
    assert d_none["ad_limit"] is None
    assert d_none["scheduled_future_limits"] == []

    d_first = data_tools.query_delivery_detail("delivery_1864", "2026-12-11")
    assert d_first is not None
    assert d_first["ad_limit"]["limit_id"] == "ad-limit_428"
    assert d_first["ad_limit"]["max_spend_usd"] == 125.0

    d_zero = data_tools.query_delivery_detail("delivery_1864", "2026-12-16")
    assert d_zero is not None
    assert d_zero["ad_limit"]["limit_id"] == "ad-limit_429"
    assert d_zero["ad_limit"]["max_spend_usd"] == 0.0
    assert d_zero["remaining_capacity"] == 0
    assert d_zero["scheduled_future_limits"] == []

    # On 2026-12-17, ad-limit_430 is reported but not yet effective (effective_on=2026-12-21).
    d_future = data_tools.query_delivery_detail("delivery_1864", "2026-12-17")
    assert d_future is not None
    assert d_future["ad_limit"]["limit_id"] == "ad-limit_429"
    assert [l["limit_id"] for l in d_future["scheduled_future_limits"]] == ["ad-limit_430"]

    d_released = data_tools.query_delivery_detail("delivery_1864", "2026-12-21")
    assert d_released is not None
    assert d_released["ad_limit"]["limit_id"] == "ad-limit_430"
    assert d_released["ad_limit"]["max_spend_usd"] == 125.0


def test_as_of_cutoff_ab_tests_and_video_segments() -> None:
    # ab-test_01 reported_on = 2026-06-03
    assert data_tools.query_ab_test_detail("ab-test_01", "2026-06-02") is None
    ab01 = data_tools.query_ab_test_detail(
        "ab-test_01",
        "2026-06-03",
        success_event="first_fulfilled_attributed_app_order",
        secondary_metric="seven_day_uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    assert ab01 is not None
    assert ab01["comparison_id"] == "ab-test_01"
    assert set(ab01["arms"].keys()) == {"arm_01", "arm_02"}

    # delivery_03 video_segment_metrics reported_on = 2026-05-28
    assert data_tools.query_video_segments("delivery_03", "2026-05-27") == []
    segs = data_tools.query_video_segments("delivery_03", "2026-05-28")
    assert len(segs) == 4
    by_seg = {s["segment_report_id"]: s for s in segs}
    assert by_seg["video-segment_02"]["timestamp_range"] == "00:03\u201300:04"
    assert by_seg["video-segment_02"]["cta_clicks_per_100_playbacks"] == 5.22
    assert by_seg["video-segment_471"]["timestamp_range"] == "00:04\u201300:07.8"


# ---------------------------------------------------------------------------
# Named real-dataset case acceptance tests
# ---------------------------------------------------------------------------


def test_case_01_evidence_bundle(all_requests: dict[str, dict]) -> None:
    ev = data_tools.get_case_evidence(all_requests["case_01"])
    assert ev["case"]["case_id"] == "case_01"
    assert [s["scope_id"] for s in ev["scopes"]["eligible_scopes"]] == ["scope_110", "scope_29"]
    assert ev["scopes"]["ineligible_scopes"] == []

    # ab-test_01 & video-segment_02 present
    assert [t["comparison_id"] for t in ev["ab_tests"]] == ["ab-test_01"]
    seg_ids = {v["segment_report_id"] for v in ev["video_segments"]}
    assert "video-segment_02" in seg_ids

    by_pair = {(c["ad_id"], c["scope_id"]): c for c in ev["candidates"]}
    # ad_12 in scope_110 has ad-limit_01 ($55 cap, remaining_capacity=12)
    c_12_110 = by_pair[("ad_12", "scope_110")]
    assert c_12_110["ad_limit"]["limit_id"] == "ad-limit_01"
    assert c_12_110["effective_max_spend_usd"] == 55.0
    assert c_12_110["remaining_capacity"] == 12
    assert c_12_110["secondary"]["meets_limit"] is True

    # ad_12 in scope_29 has pending secondary report
    c_12_29 = by_pair[("ad_12", "scope_29")]
    assert c_12_29["secondary"]["status"] == "pending"
    assert c_12_29["secondary"]["meets_limit"] is None
    assert c_12_29["secondary"]["value"] is None


def test_case_02_eligible_vs_ineligible_scopes(all_requests: dict[str, dict]) -> None:
    ev = data_tools.get_case_evidence(all_requests["case_02"])
    elig_ids = {s["scope_id"] for s in ev["scopes"]["eligible_scopes"]}
    inelig_ids = {s["scope_id"] for s in ev["scopes"]["ineligible_scopes"]}

    assert elig_ids == {"scope_40", "scope_54"}
    assert inelig_ids == {"scope_35", "scope_64"}
    assert elig_ids.isdisjoint(inelig_ids)

    for c in ev["candidates"]:
        if c["scope_id"] in elig_ids:
            assert c["eligible"] is True
        else:
            assert c["scope_id"] in inelig_ids
            assert c["eligible"] is False


def test_case_25_ge_94_boundary_operator(all_requests: dict[str, dict]) -> None:
    ev = data_tools.get_case_evidence(all_requests["case_25"])
    assert ev["case"]["secondary_operator"] == ">="
    assert ev["case"]["secondary_limit_pct"] == 94.0

    by_did = {c["delivery_id"]: c for c in ev["candidates"]}
    # 47/50 = 94.0% >= 94.0% -> True (exact boundary equality)
    assert by_did["delivery_414"]["secondary"]["value"] == 94
    assert by_did["delivery_414"]["secondary"]["meets_limit"] is True
    assert by_did["delivery_414"]["eligible"] is True

    # 15/16 = 93.75% >= 94.0% -> False
    assert by_did["delivery_406"]["secondary"]["value"] == 93.75
    assert by_did["delivery_406"]["secondary"]["meets_limit"] is False

    # pending numerator=None -> meets_limit=None
    assert by_did["delivery_407"]["secondary"]["status"] == "pending"
    assert by_did["delivery_407"]["secondary"]["meets_limit"] is None


def test_case_46_and_case_68_question_cited_deliveries(all_requests: dict[str, dict]) -> None:
    # case_46 cites delivery_1963, which belongs to case_46's ineligible scope_1081 -> retrieved in candidates
    ev46 = data_tools.get_case_evidence(all_requests["case_46"])
    all_dids_46 = {c["delivery_id"] for c in ev46["candidates"]} | {
        d["delivery_id"] for d in ev46["referenced_deliveries"]
    }
    assert "delivery_1963" in all_dids_46
    d1963 = next(c for c in ev46["candidates"] if c["delivery_id"] == "delivery_1963")
    assert d1963["scope_id"] == "scope_1081"
    assert d1963["eligible"] is False
    assert d1963["primary"]["status"] == "unavailable"
    assert any(r["event"] == "outbound_click" and r["stage"] == "funnel" for r in d1963["funnel_reports"])

    # case_68 cites delivery_1977 (peer scope outside case_68) -> retrieved in referenced_deliveries
    ev68 = data_tools.get_case_evidence(all_requests["case_68"])
    ref_by_did = {d["delivery_id"]: d for d in ev68["referenced_deliveries"]}
    assert "delivery_1977" in ref_by_did
    assert ref_by_did["delivery_1977"]["reference_reason"] == "mentioned_in_question"
    assert ref_by_did["delivery_1977"]["ad_source"] == "peer"


def test_ab_tests_multi_delivery_pooling_preserves_pending_and_unavailable(
    all_requests: dict[str, dict],
) -> None:
    # Real dataset: case_58 -> ab-test_58 arm_02 pools delivery_698 + delivery_699 (both pending)
    ev58 = data_tools.get_case_evidence(all_requests["case_58"])
    ab58 = next(t for t in ev58["ab_tests"] if t["comparison_id"] == "ab-test_58")
    arm02 = ab58["arms"]["arm_02"]
    assert arm02["delivery_ids"] == ["delivery_698", "delivery_699"]
    assert arm02["primary"]["status"] == "pending"
    assert arm02["primary"]["value"] is None
    assert arm02["qualifying_outcomes"] is None
    assert arm02["secondary"]["status"] == "confirmed"
    assert arm02["secondary"]["numerator"] == 50
    assert arm02["secondary"]["denominator"] == 570

    # Real dataset: case_412 -> ab-test_412 arm_02 pools settled delivery_536 + delivery_537
    ev412 = data_tools.get_case_evidence(all_requests["case_412"])
    ab412 = next(t for t in ev412["ab_tests"] if t["comparison_id"] == "ab-test_412")
    arm02_412 = ab412["arms"]["arm_02"]
    assert arm02_412["delivery_ids"] == ["delivery_536", "delivery_537"]
    assert arm02_412["qualifying_outcomes"] == 192
    assert arm02_412["primary"]["status"] == "confirmed"
    assert arm02_412["primary"]["value"] == 4.58
    assert arm02_412["secondary"]["numerator"] == 64
    assert arm02_412["secondary"]["denominator"] == 720

    # Synthetic mixed-status pooling check: one confirmed delivery + one pending/unavailable delivery
    # must NOT coerce None to 0 and must preserve pending/unavailable status.
    settled = {
        "delivery_id": "d_ok",
        "spend_usd": 50.0,
        "qualifying_outcomes": 10,
        "primary": {"name": "cost_per_outcome", "value": 5.0, "unit": "USD", "status": "confirmed"},
        "secondary": {
            "name": "err_rate",
            "value": 5.0,
            "unit": "percent",
            "status": "confirmed",
            "operator": "<=",
            "limit": 10.0,
            "meets_limit": True,
            "numerator": 1,
            "denominator": 20,
        },
    }
    pending = {
        "delivery_id": "d_pend",
        "spend_usd": 40.0,
        "qualifying_outcomes": None,
        "primary": {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "pending"},
        "secondary": {
            "name": "err_rate",
            "value": None,
            "unit": "percent",
            "status": "pending",
            "operator": "<=",
            "limit": 10.0,
            "meets_limit": None,
            "numerator": None,
            "denominator": 15,
        },
    }
    unavail = {
        "delivery_id": "d_unav",
        "spend_usd": 30.0,
        "qualifying_outcomes": None,
        "primary": {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "unavailable"},
        "secondary": {
            "name": "err_rate",
            "value": None,
            "unit": "percent",
            "status": "unavailable",
            "operator": "<=",
            "limit": 10.0,
            "meets_limit": None,
            "numerator": None,
            "denominator": None,
        },
    }

    pooled_pend = data_tools._pool_deliveries(
        [settled, pending],
        objective="cost_per_outcome",
        secondary_metric="err_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        outcome_value_usd=None,
        incentive_cost_usd=None,
    )
    assert pooled_pend["primary"]["status"] == "pending"
    assert pooled_pend["primary"]["value"] is None
    assert pooled_pend["qualifying_outcomes"] is None
    assert pooled_pend["secondary"]["status"] == "pending"
    assert pooled_pend["secondary"]["meets_limit"] is None
    assert pooled_pend["settled_subset_summary"] == {
        "settled_delivery_ids": ["d_ok"],
        "settled_spend_usd": 50,
        "settled_qualifying_outcomes": 10,
    }

    pooled_unav = data_tools._pool_deliveries(
        [settled, unavail],
        objective="cost_per_outcome",
        secondary_metric="err_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
        outcome_value_usd=None,
        incentive_cost_usd=None,
    )
    assert pooled_unav["primary"]["status"] == "unavailable"
    assert pooled_unav["primary"]["value"] is None
    assert pooled_unav["qualifying_outcomes"] is None
    assert pooled_unav["secondary"]["status"] == "unavailable"
    assert pooled_unav["secondary"]["meets_limit"] is None


# ---------------------------------------------------------------------------
# Quota tracker & UsageLedger isolation tests (in tmp_path)
# ---------------------------------------------------------------------------


def test_usage_ledger_strict_run_id_isolation_and_media_preanalysis(tmp_path: Path) -> None:
    ledger_path = tmp_path / "usage_ledger.jsonl"
    ledger = quota_tracker.UsageLedger(ledger_path)

    with pytest.raises(ValueError, match="Invalid stage"):
        ledger.record(run_id="r1", stage="bogus", case_id="case_01", model="gemini-4-hydrogen")

    # Earlier/polluting dev runs must never leak into target run_id summary
    ledger.record(
        run_id="dev_sample_run",
        stage="inference",
        case_id="case_01",
        model="gemini-3.8-flash",
        total_input_tokens=9999,
        total_output_tokens=1111,
    )

    # Separate media pre-analysis run
    ledger.record(
        run_id="media_run_1",
        stage="media_preanalysis",
        case_id="media:ad_01",
        model="gemini-3.8-flash",
        usage={
            "total_input_tokens": 500,
            "total_output_tokens": 120,
            "total_thought_tokens": 0,
            "total_cached_tokens": 50,
        },
        latency_ms=210.5,
    )

    # Target scored run (inference + repair)
    ledger.record(
        run_id="scored_run_final",
        stage="inference",
        case_id="case_46",
        model="gemini-4-hydrogen",
        usage={
            "total_input_tokens": 1000,
            "total_output_tokens": 250,
            "total_thought_tokens": 100,
            "total_cached_tokens": 200,
            "total_tokens": 1350,
        },
        latency_ms=420.0,
    )
    ledger.record(
        run_id="scored_run_final",
        stage="repair",
        case_id="case_46",
        model="gemini-4-hydrogen",
        total_input_tokens=300,
        total_output_tokens=80,
        latency_ms=150.0,
    )
    ledger.record(
        run_id="scored_run_final",
        stage="inference",
        case_id="case_47",
        model="gemini-3.8-flash",
        total_input_tokens=800,
        total_output_tokens=200,
        latency_ms=300.0,
    )

    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    assert all(json.loads(line)["cost_usd"] == 0.0 for line in lines)

    summary = quota_tracker.summarize_usage(
        ledger_path,
        run_id="scored_run_final",
        media_preanalysis_run_id="media_run_1",
    )
    assert summary["run_id"] == "scored_run_final"
    assert summary["distinct_case_count"] == 2
    assert summary["totals"]["calls"] == 3
    assert summary["totals"]["total_input_tokens"] == 2100
    assert summary["totals"]["total_output_tokens"] == 530
    assert summary["totals"]["total_thought_tokens"] == 100
    assert summary["totals"]["total_cached_tokens"] == 200
    assert summary["totals"]["total_tokens"] == 2730
    assert summary["totals"]["total_cost_usd"] == 0.0

    assert summary["by_model"]["gemini-4-hydrogen"]["calls"] == 2
    assert summary["by_model"]["gemini-3.8-flash"]["calls"] == 1
    assert summary["by_stage"]["inference"]["calls"] == 2
    assert summary["by_stage"]["repair"]["calls"] == 1

    # media_preanalysis is attributed separately, never merged into totals
    assert summary["media_preanalysis"]["run_id"] == "media_run_1"
    assert summary["media_preanalysis"]["distinct_assets"] == 1
    assert summary["media_preanalysis"]["totals"]["calls"] == 1
    assert summary["media_preanalysis"]["totals"]["total_tokens"] == 620


def test_quota_limiter_and_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    limiter = quota_tracker.QuotaLimiter(
        window_seconds=60.0,
        safety_factor=1.0,
        model_limits_override={"test-model": {"rpm": 5, "tpm": 10000}},
    )
    waited = limiter.acquire("test-model", estimated_tokens=100)
    assert waited == 0.0
    limiter.record_actual_tokens("test-model", 150)

    class RateLimitErr(Exception):
        status_code = 429

    class BadRequestErr(Exception):
        status_code = 400

    assert quota_tracker.is_retryable_error(RateLimitErr("RESOURCE_EXHAUSTED"))
    assert not quota_tracker.is_retryable_error(BadRequestErr("invalid argument"))

    monkeypatch.setattr(quota_tracker.time, "sleep", lambda _: None)
    attempts = {"n": 0}

    def _flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RateLimitErr("429")
        return "ok"

    assert (
        quota_tracker.call_with_retry(
            _flaky,
            limiter=limiter,
            model="test-model",
            max_retries=4,
            base_delay=0.01,
        )
        == "ok"
    )
    assert attempts["n"] == 3

    with pytest.raises(BadRequestErr):
        quota_tracker.call_with_retry(
            lambda: (_ for _ in ()).throw(BadRequestErr("bad")),
            max_retries=3,
        )
