"""Unit and integration tests for M2 (`media_cache.py`, `creative_analyzer.py`)
and M3 (`prompts.py`, `verifier.py`, `agent.py`, `code/main.py`).
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

# Put `code/` at sys.path[0] so `src.*` and `main` import without colliding with stdlib `code`.
CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import main as cli_main  # noqa: E402
from src import (  # noqa: E402
    agent,
    config,
    creative_analyzer,
    data_tools,
    media_cache,
    prompts,
    quota_tracker,
    verifier,
)


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def all_requests() -> dict[str, dict[str, Any]]:
    sample = data_tools.load_requests(config.SAMPLE_MARKETING_REQUESTS_CSV)
    scored = data_tools.load_requests(config.MARKETING_REQUESTS_CSV)
    return {r["case_id"]: r for r in sample + scored}


def _make_valid_case_01_plan(unalloc: int | float = 15, alloc_12: int | float = 55) -> dict[str, Any]:
    return {
        "case_id": "case_01",
        "allocations_json": [
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": alloc_12},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
        ],
        "unallocated_budget_usd": unalloc,
        "decision_metrics_json": [
            {
                "ad_variant_id": "ad_12",
                "scope": {"scope_id": "scope_110"},
                "spend_usd": 45,
                "qualifying_outcomes": 5,
                "primary": {"name": "cost_per_outcome", "value": 9, "unit": "USD", "status": "confirmed"},
                "secondary": {
                    "name": "seven_day_uninstall_rate",
                    "value": 4,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10,
                    "meets_limit": True,
                    "numerator": 1,
                    "denominator": 25,
                },
            },
            {
                "ad_variant_id": "ad_13",
                "scope": {"scope_id": "scope_29"},
                "spend_usd": 60,
                "qualifying_outcomes": 10,
                "primary": {"name": "cost_per_outcome", "value": 6, "unit": "USD", "status": "confirmed"},
                "secondary": {
                    "name": "seven_day_uninstall_rate",
                    "value": 3.33,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10,
                    "meets_limit": True,
                    "numerator": 1,
                    "denominator": 30,
                },
            },
        ],
        "creative_recommendations_json": [
            {
                "ad_variant_id": "ad_13",
                "element": "video segment",
                "proposed_change": "Front-load the pickup selector seen at 00:03–00:04.",
                "reference": "00:03\u201300:04",
                "source_id": "video-segment_02",
            }
        ],
        "comparisons_json": [
            {
                "status": "analyzed",
                "comparison_id": "ab-test_01",
                "arms": ["arm_01", "arm_02"],
                "varied": ["attachment"],
                "held_fixed": ["copy", "cta"],
                "finding": "arm_01 ($6 CPO, 12% uninstall fails <=10%) vs arm_02 ($9 CPO, 4% passes).",
            }
        ],
        "evidence_refs_json": [
            {"source_id": "case_01", "detail": "Budget $180, objective cost_per_outcome."},
            {"source_id": "ad-limit_01", "detail": "ad_12 in scope_110 capped at $55."},
        ],
        "rationale": "Allocate $55 to ad_12/scope_110 and $110 to ad_13/scope_29, leaving $15 unallocated.",
    }


def _make_valid_case_02_plan() -> dict[str, Any]:
    return {
        "case_id": "case_02",
        "allocations_json": [
            {"ad_variant_id": "ad_05", "scope": {"scope_id": "scope_54"}, "allocation_usd": 77},
            {"ad_variant_id": "ad_04", "scope": {"scope_id": "scope_40"}, "allocation_usd": 77},
        ],
        "unallocated_budget_usd": 17,
        "decision_metrics_json": [
            {
                "ad_variant_id": "ad_05",
                "scope": {"scope_id": "scope_54"},
                "spend_usd": 52,
                "qualifying_outcomes": 19,
                "primary": {"name": "cost_per_outcome", "value": 2.74, "unit": "USD", "status": "confirmed"},
                "secondary": {
                    "name": "kit_request_rejection_rate",
                    "value": 5,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 8,
                    "meets_limit": True,
                    "numerator": 1,
                    "denominator": 20,
                },
            }
        ],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [
            {"source_id": "scope_54", "detail": "Eligible scope capped at $77."},
            {"source_id": "scope_40", "detail": "Eligible scope capped at $77."},
        ],
        "rationale": "Allocate $77 to ad_05/scope_54 and $77 to ad_04/scope_40, leaving $17 unallocated.",
    }


# ---------------------------------------------------------------------------
# M2: media_cache.py tests
# ---------------------------------------------------------------------------


def test_media_cache_roundtrip_signatures_and_thread_safety(tmp_path: Path) -> None:
    cache_path = tmp_path / "media_insights.json"

    sig_m1 = media_cache.make_media_signature(["media/images/a.jpg", " media/images/b.jpg "])
    sig_m2 = media_cache.make_media_signature(["media/images/a.jpg", "media/images/b.jpg"])
    assert sig_m1 == sig_m2

    sig_c1 = media_cache.make_content_signature(["media/images/a.jpg"], "Copy 1", "Shop Now", "BrandX")
    sig_c2 = media_cache.make_content_signature(["media/images/a.jpg"], "Copy 2", "Shop Now", "BrandX")
    assert sig_c1 != sig_c2

    insights = {
        "ad_01": {
            "ad_id": "ad_01",
            "media_paths": ["media/images/a.jpg"],
            "ad_copy": "Copy 1",
            "cta": "Shop Now",
            "brand": "BrandX",
            "visual_summary": "Product close-up.",
            "on_screen_text": ["20% OFF"],
        },
        "ad_02": {
            "ad_id": "ad_02",
            "media_paths": ["media/images/a.jpg"],
            "ad_copy": "Copy 2",
            "cta": "Shop Now",
            "brand": "BrandX",
            "visual_summary": "Product close-up.",
            "on_screen_text": ["20% OFF"],
        },
    }
    media_cache.save_media_insights(insights, cache_path=cache_path)

    loaded_env = media_cache.load_media_cache(cache_path=cache_path)
    assert loaded_env["schema_version"] == media_cache.CACHE_SCHEMA_VERSION
    assert set(loaded_env["by_ad_id"].keys()) == {"ad_01", "ad_02"}

    # Lookup by signature, media_signature, and get_insights_for_ads
    hit_sig = media_cache.get_insight_by_signature(sig_c1, cache_path=cache_path)
    assert hit_sig is not None and hit_sig["ad_id"] == "ad_01"

    m_sig = media_cache.make_media_signature(["media/images/a.jpg"])
    hit_msig = media_cache.get_insight_by_media_signature(m_sig, cache_path=cache_path)
    assert hit_msig is not None and hit_msig["ad_id"] in {"ad_01", "ad_02"}

    batch = media_cache.get_insights_for_ads(["ad_01", "ad_999"], cache_path=cache_path)
    assert list(batch.keys()) == ["ad_01"]

    # Concurrent save/load roundtrip leaves valid JSON and no stray temp files
    def _worker(i: int) -> None:
        entry = {
            f"ad_t{i}": {
                "ad_id": f"ad_t{i}",
                "media_paths": [f"media/images/t{i}.jpg"],
                "ad_copy": f"Copy {i}",
                "cta": "Buy",
                "brand": "B",
                "visual_summary": f"Summary {i}",
            }
        }
        media_cache.save_media_insights(entry, cache_path=cache_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(6)))

    final_cache = media_cache.load_media_cache(cache_path=cache_path)
    assert isinstance(final_cache["by_ad_id"], dict)
    assert not list(tmp_path.glob(".*.tmp"))


# ---------------------------------------------------------------------------
# M2: creative_analyzer.py tests
# ---------------------------------------------------------------------------


def test_creative_analyzer_dry_run_real_ads_db(tmp_path: Path) -> None:
    cache_path = tmp_path / "media_insights.json"
    ledger_path = tmp_path / "usage_ledger.jsonl"

    summary = creative_analyzer.analyze_ads(
        cache_path=cache_path,
        ledger_path=ledger_path,
        run_id="dry_test",
        dry_run=True,
    )
    assert summary["total_ads_in_db"] == 221
    assert summary["total_work_groups"] == 80
    assert summary["skipped_text_only"] == 8
    assert summary["vlm_calls"] == 80
    assert not cache_path.exists()
    assert not ledger_path.exists()


def _create_mini_ads_db(tmp_path: Path) -> tuple[Path, Path]:
    media_dir = tmp_path / "media" / "images"
    vid_dir = tmp_path / "media" / "videos"
    media_dir.mkdir(parents=True)
    vid_dir.mkdir(parents=True)

    (media_dir / "img1.jpg").write_bytes(b"\xff\xd8\xff\xe0dummyjpg1")
    (media_dir / "img2.jpg").write_bytes(b"\xff\xd8\xff\xe0dummyjpg2")
    (vid_dir / "clip.mp4").write_bytes(b"0000ftypmp42dummyvideo")

    db_path = tmp_path / "ads.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE ads (
            ad_id TEXT PRIMARY KEY NOT NULL,
            campaign_id TEXT NOT NULL,
            ad_copy TEXT,
            cta TEXT,
            media_path TEXT NOT NULL DEFAULT '',
            ad_source TEXT NOT NULL,
            brand TEXT NOT NULL
        )
        """
    )
    conn.executemany(
        "INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            ("ad_img", "campaign_01", "Single img", "Buy", "media/images/img1.jpg", "campaign", "B1"),
            ("ad_img_dup", "campaign_01", "Dup copy", "Learn", "media/images/img1.jpg", "campaign", "B1"),
            (
                "ad_car",
                "campaign_01",
                "Carousel",
                "Shop",
                "media/images/img1.jpg\nmedia/images/img2.jpg",
                "campaign",
                "B1",
            ),
            ("ad_vid", "campaign_01", "Video", "Install", "media/videos/clip.mp4", "campaign", "B1"),
            ("ad_txt", "campaign_01", "Text only", "Install", "", "campaign", "B1"),
        ],
    )
    conn.commit()
    conn.close()
    return db_path, tmp_path


def test_creative_analyzer_mocked_image_carousel_video_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path, dataset_dir = _create_mini_ads_db(tmp_path)
    cache_path = tmp_path / "cache" / "media_insights.json"
    ledger_path = tmp_path / "traces" / "usage_ledger.jsonl"

    monkeypatch.setattr(creative_analyzer, "probe_video_duration_sec", lambda p: 12.5)
    monkeypatch.setattr(creative_analyzer.time, "sleep", lambda _: None)

    lifecycle_events: list[str] = []
    interaction_inputs: list[Any] = []

    class FakeFiles:
        def __init__(self, fail_video: bool = False) -> None:
            self.fail_video = fail_video
            self.get_calls = 0

        def upload(self, *, file: str) -> SimpleNamespace:
            lifecycle_events.append(f"upload:{Path(file).name}")
            return SimpleNamespace(
                name="files/vid_1",
                uri="https://generativelanguage.googleapis.com/v1beta/files/vid_1",
                mime_type="video/mp4",
                state=SimpleNamespace(name="PROCESSING"),
            )

        def get(self, *, name: str) -> SimpleNamespace:
            self.get_calls += 1
            if self.fail_video:
                lifecycle_events.append("get:FAILED")
                return SimpleNamespace(
                    name=name,
                    uri="https://generativelanguage.googleapis.com/v1beta/files/vid_1",
                    mime_type="video/mp4",
                    state=SimpleNamespace(name="FAILED"),
                )
            state = "PROCESSING" if self.get_calls == 1 else "ACTIVE"
            lifecycle_events.append(f"get:{state}")
            return SimpleNamespace(
                name=name,
                uri="https://generativelanguage.googleapis.com/v1beta/files/vid_1",
                mime_type="video/mp4",
                state=SimpleNamespace(name=state),
            )

        def delete(self, *, name: str) -> None:
            lifecycle_events.append(f"delete:{name}")

    class FakeInteractions:
        def create(self, **kwargs: Any) -> SimpleNamespace:
            interaction_inputs.append(kwargs["input"])
            is_video = any(isinstance(p, dict) and p.get("type") == "video" for p in kwargs["input"])
            payload = {
                "visual_summary": "Video demo" if is_video else "Image/carousel visual",
                "on_screen_text": ["SAVE NOW"],
                "video_scenes": (
                    [
                        {
                            "start_time": "00:00",
                            "end_time": "00:05",
                            "description": "Opening hook",
                            "cta_visible": True,
                            "product_demo_visible": True,
                        }
                    ]
                    if is_video
                    else []
                ),
                "creative_tags": ["demo"],
                "notable_compliance_or_offer_cues": [],
            }
            return SimpleNamespace(
                id=f"int_{len(interaction_inputs)}",
                output_text=json.dumps(payload),
                usage={
                    "total_input_tokens": 200,
                    "total_output_tokens": 50,
                    "total_thought_tokens": 10,
                    "total_cached_tokens": 0,
                    "total_tokens": 260,
                },
            )

    fake_client = SimpleNamespace(files=FakeFiles(fail_video=False), interactions=FakeInteractions())
    limiter = quota_tracker.QuotaLimiter(safety_factor=1.0)

    res = creative_analyzer.analyze_ads(
        client=fake_client,
        model=config.SECONDARY_MODEL,
        db_path=db_path,
        dataset_dir=dataset_dir,
        cache_path=cache_path,
        ledger_path=ledger_path,
        run_id="media_unit_run",
        limiter=limiter,
        video_poll_interval_s=0.0,
    )

    assert res["total_ads_in_db"] == 5
    assert res["total_work_groups"] == 3  # ad_img+ad_img_dup grouped together, ad_car, ad_vid
    assert res["skipped_text_only"] == 1
    assert res["vlm_calls"] == 3
    assert res["total_cached_ads"] == 4

    # Carousel input had 2 image parts
    carousel_parts = [
        inp for inp in interaction_inputs if sum(1 for p in inp if p.get("type") == "image") == 2
    ]
    assert len(carousel_parts) == 1

    # Video lifecycle: upload -> get PROCESSING -> get ACTIVE -> delete in finally
    assert lifecycle_events == [
        "upload:clip.mp4",
        "get:PROCESSING",
        "get:ACTIVE",
        "delete:files/vid_1",
    ]

    # UsageLedger attribution under stage='media_preanalysis'
    usage_sum = quota_tracker.summarize_usage(ledger_path, run_id="media_unit_run")
    assert usage_sum["totals"]["calls"] == 3
    assert usage_sum["by_stage"]["media_preanalysis"]["calls"] == 3
    assert usage_sum["totals"]["total_tokens"] == 780

    # Verify FAILED video still triggers client.files.delete in finally:
    lifecycle_events.clear()
    failing_client = SimpleNamespace(files=FakeFiles(fail_video=True), interactions=FakeInteractions())
    ads = creative_analyzer.load_ads_from_db(db_path=db_path)
    vid_ad = [a for a in ads if a["ad_id"] == "ad_vid"]
    vid_meta = creative_analyzer.extract_media_metadata(vid_ad[0]["media_paths"], dataset_dir=dataset_dir)
    with pytest.raises(RuntimeError, match="FAILED"):
        creative_analyzer._call_vlm_for_group(
            client=failing_client,
            model=config.SECONDARY_MODEL,
            ads_group=vid_ad,
            media_meta=vid_meta,
            dataset_dir=dataset_dir,
            limiter=None,
            ledger=None,
            run_id="fail_run",
            video_poll_interval_s=0.0,
        )
    assert lifecycle_events == ["upload:clip.mp4", "get:FAILED", "delete:files/vid_1"]


def test_creative_analyzer_cache_reuse_updates_by_ad_id_and_by_signature(tmp_path: Path) -> None:
    """Regression test: by_media_signature cache hit for an uncached ad_id must not raise NameError."""
    media_dir = tmp_path / "media" / "images"
    media_dir.mkdir(parents=True)
    (media_dir / "shared.jpg").write_bytes(b"\xff\xd8\xff\xe0sharedjpg")

    db_path = tmp_path / "ads.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE ads (
            ad_id TEXT PRIMARY KEY NOT NULL,
            campaign_id TEXT NOT NULL,
            ad_copy TEXT,
            cta TEXT,
            media_path TEXT NOT NULL DEFAULT '',
            ad_source TEXT NOT NULL,
            brand TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("ad_new", "campaign_01", "New copy", "Shop Now", "media/images/shared.jpg", "campaign", "B1"),
    )
    conn.commit()
    conn.close()

    cache_path = tmp_path / "cache" / "media_insights.json"
    ledger_path = tmp_path / "traces" / "usage_ledger.jsonl"

    # Seed cache with an older ad sharing the exact same media_signature,
    # while `ad_new` is NOT yet in `by_ad_id` or `by_signature`.
    media_cache.save_media_insights(
        {
            "ad_seed": {
                "ad_id": "ad_seed",
                "source_ad_id": "ad_seed",
                "media_paths": ["media/images/shared.jpg"],
                "ad_copy": "Original copy",
                "cta": "Learn More",
                "brand": "B1",
                "model": config.SECONDARY_MODEL,
                "analyzed_at": "2026-12-12T00:00:00Z",
                "visual_summary": "Cached product shot.",
                "on_screen_text": ["20% OFF"],
                "video_scenes": [],
                "creative_tags": ["product_shot"],
                "notable_compliance_or_offer_cues": [],
            }
        },
        cache_path=cache_path,
    )

    class FailIfCalledClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(create=self._fail)

        def _fail(self, **kwargs: Any) -> Any:
            raise AssertionError("VLM API should not be called on by_media_signature cache hit")

    summary = creative_analyzer.analyze_ads(
        client=FailIfCalledClient(),
        model=config.SECONDARY_MODEL,
        db_path=db_path,
        dataset_dir=tmp_path,
        cache_path=cache_path,
        ledger_path=ledger_path,
        run_id="cache_reuse_regression",
        dry_run=False,
    )

    assert summary["vlm_calls"] == 0
    assert summary["reused_from_cache"] == 1
    assert summary["ads_updated"] == 1

    reloaded = media_cache.load_media_cache(cache_path=cache_path)
    assert "ad_new" in reloaded["by_ad_id"]
    assert reloaded["by_ad_id"]["ad_new"]["source_ad_id"] == "ad_seed"
    assert reloaded["by_ad_id"]["ad_new"]["visual_summary"] == "Cached product shot."

    new_content_sig = media_cache.make_content_signature(
        ["media/images/shared.jpg"], "New copy", "Shop Now", "B1"
    )
    assert new_content_sig in reloaded["by_signature"]
    assert reloaded["by_signature"][new_content_sig]["ad_id"] == "ad_new"


# ---------------------------------------------------------------------------
# M3: prompts.py & verifier.py tests
# ---------------------------------------------------------------------------


def test_prompts_schema_normalize_and_build_case_prompt(all_requests: dict[str, dict[str, Any]]) -> None:
    ev01 = data_tools.get_case_evidence(all_requests["case_01"])
    valid_ids = prompts.collect_valid_source_ids(ev01)

    for expected in ("case_01", "campaign_03", "scope_110", "ad_12", "delivery_02", "ad-limit_01", "ab-test_01", "video-segment_02"):
        assert expected in valid_ids
    # Future post-cutoff report must NOT appear in valid_source_ids
    assert "secondary-report_05" not in valid_ids

    plan = _make_valid_case_01_plan()
    plan.pop("case_id", None)
    plan["comparisons_json"].append(
        {
            "status": "proposed",
            "comparison_id": "should-be-nulled",
            "arms": ["A", "B"],
            "varied": ["hook"],
            "held_fixed": ["offer"],
            "decision_rule": "Switch if CPO drops and uninstall <= 10%.",
            "estimated_cost_usd": 40.0,
            "available_for_test_usd": 15.0,
            "fits_budget": False,
        }
    )
    schema_obj = prompts.PlanOutputSchema.model_validate(plan)
    norm = prompts.normalize_plan_dict(schema_obj.model_dump(), case_id="case_01")
    assert norm["comparisons_json"][1]["comparison_id"] is None
    assert norm["allocations_json"][0]["allocation_usd"] == 55

    prompt_txt = prompts.build_case_prompt(
        ev01,
        media_insights={
            "ad_13": {
                "media_metadata": {"media_type": "video", "duration_sec": 10.0},
                "visual_summary": "App pickup selector UI.",
                "on_screen_text": ["Order ahead"],
                "video_scenes": [],
                "creative_tags": ["app_demo"],
                "notable_compliance_or_offer_cues": [],
            }
        },
    )
    assert "EVIDENCE_BUNDLE_JSON:" in prompt_txt
    assert "App pickup selector UI." in prompt_txt
    assert "ad-limit_01" in prompt_txt


def test_verifier_passes_valid_plan_variants(all_requests: dict[str, dict[str, Any]]) -> None:
    # 1. Standard case_01 plan
    ev01 = data_tools.get_case_evidence(all_requests["case_01"])
    ok, errs, _ = verifier.verify_plan(_make_valid_case_01_plan(), ev01)
    assert ok and errs == []

    # 2. Empty allocations_json: [] on zero-budget case_34
    ev34 = data_tools.get_case_evidence(all_requests["case_34"])
    plan34 = {
        "case_id": "case_34",
        "allocations_json": [],
        "unallocated_budget_usd": 0,
        "decision_metrics_json": [],
        "creative_recommendations_json": [
            {
                "ad_variant_id": "ad_13",
                "element": "opening hook",
                "proposed_change": "Move pickup selector earlier.",
                "reference": "00:04\u201300:07.8",
                "source_id": "video-segment_473",
            }
        ],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "case_34", "detail": "Budget is $0."}],
        "rationale": "Budget is $0 so no new allocations are made.",
    }
    ok34, errs34, _ = verifier.verify_plan(plan34, ev34)
    assert ok34 and errs34 == []

    # 3. ad_variant_id: null new creative brief (case_275)
    ev275 = data_tools.get_case_evidence(all_requests["case_275"])
    plan275 = {
        "case_id": "case_275",
        "allocations_json": [
            {"ad_variant_id": "ad_76", "scope": {"scope_id": "scope_257"}, "allocation_usd": 130}
        ],
        "unallocated_budget_usd": 25,
        "decision_metrics_json": [],
        "creative_recommendations_json": [
            {
                "ad_variant_id": None,
                "element": "new image brief",
                "proposed_change": "Show fleet van loading bay in Greater London.",
                "source_id": "ad_76",
            }
        ],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "scope_257", "detail": "Eligible scope capped at $130."}],
        "rationale": "Allocate $130 to ad_76/scope_257 and provide new brief.",
    }
    ok275, errs275, _ = verifier.verify_plan(plan275, ev275)
    assert ok275 and errs275 == []

    # 4. >= 94 boundary operator (case_25)
    ev25 = data_tools.get_case_evidence(all_requests["case_25"])
    plan25 = {
        "case_id": "case_25",
        "allocations_json": [
            {"ad_variant_id": "ad_113", "scope": {"scope_id": "scope_94"}, "allocation_usd": 65}
        ],
        "unallocated_budget_usd": 106,
        "decision_metrics_json": [
            {
                "ad_variant_id": "ad_113",
                "scope": {"scope_id": "scope_94"},
                "spend_usd": 50,
                "qualifying_outcomes": 15,
                "primary": {"name": "cost_per_outcome", "value": 3.33, "unit": "USD", "status": "confirmed"},
                "secondary": {
                    "name": "published_workflow_verification_rate",
                    "value": 94,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": ">=",
                    "limit": 94,
                    "meets_limit": True,
                    "numerator": 47,
                    "denominator": 50,
                },
            }
        ],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "delivery_414", "detail": "47/50 = 94% passes >= 94%."}],
        "rationale": "ad_113/scope_94 meets the >= 94% boundary exactly.",
    }
    ok25, errs25, _ = verifier.verify_plan(plan25, ev25)
    assert ok25 and errs25 == []

    # 5. Combined bundle secondary rule (case_293: one failing placement pooled with passing placement)
    ev293 = data_tools.get_case_evidence(all_requests["case_293"])
    plan293 = {
        "case_id": "case_293",
        "allocations_json": [
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_291"}, "allocation_usd": 60},
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_291"}, "allocation_usd": 60},
        ],
        "unallocated_budget_usd": 0,
        "decision_metrics_json": [
            {
                "ad_variant_id": "ad_12",
                "scope": {"scope_id": "scope_291"},
                "primary": {"name": "max_confirmed_outcomes", "value": 10, "unit": "count", "status": "projected"},
                "secondary": {
                    "name": "seven_day_uninstall_rate",
                    "value": 12.07,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10,
                    "meets_limit": False,
                    "numerator": 7,
                    "denominator": 58,
                },
            },
            {
                "ad_variant_id": "ad_13",
                "scope": {"scope_id": "scope_291"},
                "primary": {"name": "max_confirmed_outcomes", "value": 12, "unit": "count", "status": "projected"},
                "secondary": {
                    "name": "seven_day_uninstall_rate",
                    "value": 8,
                    "unit": "percent",
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10,
                    "meets_limit": True,
                    "numerator": 4,
                    "denominator": 50,
                },
            },
        ],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "case_293", "detail": "Bundle test."}],
        "rationale": "Bundle test.",
    }
    # 7+4 = 11 / (58+50 = 108) = 10.19% > 10% -> fails combined rule
    ok_fail_bundle, errs_fail_bundle, _ = verifier.verify_plan(plan293, ev293)
    assert not ok_fail_bundle
    assert any("combined funded secondary rate" in e for e in errs_fail_bundle)

    # Now adjust numerator/denominator in a synthetic bundle evidence where combined passes (8/100 <= 10%)
    synth_ev = {
        "case": {
            "case_id": "case_bundle",
            "campaign_id": "campaign_01",
            "as_of": "2026-06-05",
            "budget_usd": 100.0,
            "objective": "max_confirmed_outcomes",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10.0,
            "question": "Book one bundle with combined secondary rate <= 10%.",
        },
        "scopes": {
            "eligible_scopes": [{"scope_id": "s1", "eligible": True, "max_spend_usd": 100.0}],
            "ineligible_scopes": [],
        },
        "all_campaign_ads": [
            {"ad_id": "a1", "ad_source": "campaign"},
            {"ad_id": "a2", "ad_source": "campaign"},
        ],
        "candidates": [
            {
                "delivery_id": "d1",
                "ad_id": "a1",
                "scope_id": "s1",
                "eligible": True,
                "effective_max_spend_usd": 60.0,
                "remaining_capacity": None,
                "primary": {"name": "max_confirmed_outcomes", "value": 8, "unit": "count", "status": "confirmed"},
                "secondary": {
                    "name": "err",
                    "value": 12,
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10.0,
                    "meets_limit": False,
                    "numerator": 6,
                    "denominator": 50,
                },
            },
            {
                "delivery_id": "d2",
                "ad_id": "a2",
                "scope_id": "s1",
                "eligible": True,
                "effective_max_spend_usd": 60.0,
                "remaining_capacity": None,
                "primary": {"name": "max_confirmed_outcomes", "value": 6, "unit": "count", "status": "confirmed"},
                "secondary": {
                    "name": "err",
                    "value": 4,
                    "status": "confirmed",
                    "operator": "<=",
                    "limit": 10.0,
                    "meets_limit": True,
                    "numerator": 2,
                    "denominator": 50,
                },
            },
        ],
        "pooled_candidates": [],
        "referenced_deliveries": [],
        "ab_tests": [],
        "video_segments": [],
    }
    synth_plan = {
        "case_id": "case_bundle",
        "allocations_json": [
            {"ad_variant_id": "a1", "scope": {"scope_id": "s1"}, "allocation_usd": 50},
            {"ad_variant_id": "a2", "scope": {"scope_id": "s1"}, "allocation_usd": 50},
        ],
        "unallocated_budget_usd": 0,
        "decision_metrics_json": [
            {
                "ad_variant_id": "a1",
                "scope": {"scope_id": "s1"},
                "primary": {"name": "max_confirmed_outcomes", "value": 8, "unit": "count", "status": "confirmed"},
                "secondary": {"name": "err", "value": 12, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 10, "meets_limit": False, "numerator": 6, "denominator": 50},
            },
            {
                "ad_variant_id": "a2",
                "scope": {"scope_id": "s1"},
                "primary": {"name": "max_confirmed_outcomes", "value": 6, "unit": "count", "status": "confirmed"},
                "secondary": {"name": "err", "value": 4, "unit": "percent", "status": "confirmed", "operator": "<=", "limit": 10, "meets_limit": True, "numerator": 2, "denominator": 50},
            },
        ],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "d1", "detail": "Combined 8/100 = 8% passes <=10%."}],
        "rationale": "Combined bundle rate 8/100 = 8% passes <= 10%.",
    }
    ok_bundle, errs_bundle, _ = verifier.verify_plan(synth_plan, synth_ev)
    assert ok_bundle and errs_bundle == []


def test_verifier_rejects_all_violation_classes(all_requests: dict[str, dict[str, Any]]) -> None:
    ev01 = data_tools.get_case_evidence(all_requests["case_01"])

    # 1. Budget mismatch
    p_budget = _make_valid_case_01_plan(unalloc=99)
    ok, errs, _ = verifier.verify_plan(p_budget, ev01)
    assert not ok and any("budget conservation failed" in e for e in errs)

    # 2. Over-cap
    p_cap = _make_valid_case_01_plan(unalloc=10, alloc_12=60)
    ok, errs, _ = verifier.verify_plan(p_cap, ev01)
    assert not ok and any("effective_max_spend_usd" in e for e in errs)

    # 3. Failing secondary limit
    p_sec = _make_valid_case_01_plan()
    p_sec["allocations_json"] = [
        {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 70},
        {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
    ]
    p_sec["unallocated_budget_usd"] = 0
    ok, errs, _ = verifier.verify_plan(p_sec, ev01)
    assert not ok and any("secondary limit" in e for e in errs)

    # 4. Post-cutoff source_id
    p_post = _make_valid_case_01_plan()
    p_post["evidence_refs_json"].append({"source_id": "secondary-report_05", "detail": "Future leak"})
    ok, errs, _ = verifier.verify_plan(p_post, ev01)
    assert not ok and any("valid_source_ids" in e for e in errs)

    # 5. Fabricated source_id
    p_fab = _make_valid_case_01_plan()
    p_fab["evidence_refs_json"].append({"source_id": "delivery_999999", "detail": "Fake"})
    ok, errs, _ = verifier.verify_plan(p_fab, ev01)
    assert not ok and any("valid_source_ids" in e for e in errs)

    # 6. Invalid analyzed comparison_id
    p_cmp = _make_valid_case_01_plan()
    p_cmp["comparisons_json"][0]["comparison_id"] = "ab-test_999"
    ok, errs, _ = verifier.verify_plan(p_cmp, ev01)
    assert not ok and any("ab-test_999" in e for e in errs)

    # 7. Ineligible scope (case_02 -> scope_35)
    ev02 = data_tools.get_case_evidence(all_requests["case_02"])
    p_inelig = _make_valid_case_02_plan()
    p_inelig["allocations_json"] = [
        {"ad_variant_id": "ad_01", "scope": {"scope_id": "scope_35"}, "allocation_usd": 171}
    ]
    p_inelig["unallocated_budget_usd"] = 0
    ok, errs, _ = verifier.verify_plan(p_inelig, ev02)
    assert not ok and any("eligible_scopes" in e for e in errs)

    # 8. Effective-dated shared cap (case_82: $110 shared cap across ad_135 + ad_136)
    ev82 = data_tools.get_case_evidence(all_requests["case_82"])
    p_shared = {
        "case_id": "case_82",
        "allocations_json": [
            {"ad_variant_id": "ad_135", "scope": {"scope_id": "scope_1381"}, "allocation_usd": 72},
            {"ad_variant_id": "ad_136", "scope": {"scope_id": "scope_1382"}, "allocation_usd": 53},
        ],
        "unallocated_budget_usd": 0,
        "decision_metrics_json": [],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "case_82", "detail": "Shared cap test"}],
        "rationale": "Test shared cap rejection.",
    }
    ok, errs, _ = verifier.verify_plan(p_shared, ev82)
    assert not ok and any("shared cap" in e for e in errs)

    # 9. Empty evidence_refs_json when valid source IDs exist
    p_empty_refs = _make_valid_case_01_plan()
    p_empty_refs["evidence_refs_json"] = []
    ok, errs, _ = verifier.verify_plan(p_empty_refs, ev01)
    assert not ok and any("evidence_refs_json must not be empty" in e for e in errs)

    # 10. primary.status mismatch vs <= as_of evidence
    p_pstatus = _make_valid_case_01_plan()
    p_pstatus["decision_metrics_json"][0]["primary"]["status"] = "pending"
    p_pstatus["decision_metrics_json"][0]["primary"]["value"] = None
    ok, errs, _ = verifier.verify_plan(p_pstatus, ev01)
    assert not ok and any("primary.status=" in e for e in errs)

    # 11. Analyzed comparison arms using ad_ids instead of recorded arm IDs
    p_bad_arms = _make_valid_case_01_plan()
    p_bad_arms["comparisons_json"][0]["arms"] = ["ad_12", "ad_13"]
    ok, errs, _ = verifier.verify_plan(p_bad_arms, ev01)
    assert not ok and any("must use exact recorded arm IDs" in e for e in errs)


def test_verifier_projected_secondary_overrides_historical_meets_limit(
    all_requests: dict[str, dict[str, Any]],
) -> None:
    # Gate-2 regression: projected secondary (3/20=15%, meets_limit=False) must NOT be masked
    # by historical ev_cand.secondary.meets_limit==True, while valid 4/40=10% bundle passes.
    ev442 = data_tools.get_case_evidence(all_requests["case_442"])
    c_seattle = next(
        c for c in ev442["candidates"] if c["ad_id"] == "ad_13" and c["scope_id"] == "scope_293"
    )
    assert c_seattle["secondary"]["meets_limit"] is True

    seattle_dm = {
        "ad_variant_id": "ad_13",
        "scope": {"scope_id": "scope_293"},
        "primary": {"name": "max_confirmed_outcomes", "value": 12, "unit": "count", "status": "projected"},
        "secondary": {
            "name": "seven_day_uninstall_rate",
            "value": 15,
            "unit": "percent",
            "status": "projected",
            "operator": "<=",
            "limit": 10,
            "meets_limit": False,
            "numerator": 3,
            "denominator": 20,
        },
    }
    boston_dm = {
        "ad_variant_id": "ad_12",
        "scope": {"scope_id": "scope_294"},
        "primary": {"name": "max_confirmed_outcomes", "value": 8, "unit": "count", "status": "projected"},
        "secondary": {
            "name": "seven_day_uninstall_rate",
            "value": 5,
            "unit": "percent",
            "status": "projected",
            "operator": "<=",
            "limit": 10,
            "meets_limit": True,
            "numerator": 1,
            "denominator": 20,
        },
    }

    bad_standalone = {
        "case_id": "case_442",
        "allocations_json": [
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_293"}, "allocation_usd": 60}
        ],
        "unallocated_budget_usd": 60,
        "decision_metrics_json": [seattle_dm],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "case_442", "detail": "Projected Seattle block 3/20=15%."}],
        "rationale": "Standalone Seattle video fails 10% ceiling at 3/20=15%.",
    }
    ok_bad, errs_bad, _ = verifier.verify_plan(bad_standalone, ev442)
    assert not ok_bad
    assert any("3/20 fails <= 10.0%" in e for e in errs_bad)

    valid_bundle = {
        "case_id": "case_442",
        "allocations_json": [
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_293"}, "allocation_usd": 60},
            {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_294"}, "allocation_usd": 60},
        ],
        "unallocated_budget_usd": 0,
        "decision_metrics_json": [seattle_dm, boston_dm],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "case_442", "detail": "Combined bundle 4/40=10% <= 10%."}],
        "rationale": "Combined Seattle + Boston bundle achieves 20 outcomes at 4/40 = 10% <= 10%.",
    }
    ok_bundle, errs_bundle, _ = verifier.verify_plan(valid_bundle, ev442)
    assert ok_bundle and errs_bundle == []


# ---------------------------------------------------------------------------
# M3: agent.py & code/main.py tests
# ---------------------------------------------------------------------------


def test_agent_fast_path_and_repair_loop(
    tmp_path: Path, all_requests: dict[str, dict[str, Any]]
) -> None:
    req01 = all_requests["case_01"]
    ledger_path = tmp_path / "usage_ledger.jsonl"
    trace_path = tmp_path / "run_traces.jsonl"

    # 1. Fast-path 1-call inference
    valid_json = json.dumps(_make_valid_case_01_plan())
    calls: list[dict[str, Any]] = []

    class FastClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(
                id="int_fast_1",
                output_text=valid_json,
                usage={"total_input_tokens": 900, "total_output_tokens": 200, "total_tokens": 1100},
            )

    ag = agent.CampaignAgent(
        client=FastClient(),
        run_id="fast_run",
        limiter=quota_tracker.QuotaLimiter(safety_factor=1.0),
        ledger_path=ledger_path,
        trace_path=trace_path,
        media_insights={},
    )
    res = ag.solve_case(req01)
    assert res["verifier_ok"] is True
    assert res["api_calls"] == 1
    assert res["repair_attempts"] == 0
    assert len(calls) == 1
    assert "tools" not in calls[0]

    # 2. Verifier repair loop (1st call invalid budget -> 2nd call repaired)
    bad_json = json.dumps(_make_valid_case_01_plan(unalloc=999))
    repair_calls: list[dict[str, Any]] = []

    class RepairClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            repair_calls.append(kwargs)
            txt = bad_json if len(repair_calls) == 1 else valid_json
            return SimpleNamespace(
                id=f"int_rep_{len(repair_calls)}",
                output_text=txt,
                usage={"total_input_tokens": 500, "total_output_tokens": 150, "total_tokens": 650},
            )

    ag_rep = agent.CampaignAgent(
        client=RepairClient(),
        run_id="repair_run",
        limiter=quota_tracker.QuotaLimiter(safety_factor=1.0),
        ledger_path=ledger_path,
        trace_path=trace_path,
        media_insights={},
        max_repairs=2,
    )
    res_rep = ag_rep.solve_case(req01)
    assert res_rep["verifier_ok"] is True
    assert res_rep["repair_attempts"] == 1
    assert res_rep["api_calls"] == 2
    assert "VERIFIER ERRORS:" in repair_calls[1]["input"]

    sum_rep = quota_tracker.summarize_usage(ledger_path, run_id="repair_run")
    assert sum_rep["by_stage"]["inference"]["calls"] == 1
    assert sum_rep["by_stage"]["repair"]["calls"] == 1

    traces = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(traces) == 2
    assert traces[1]["repair_attempts"] == 1
    assert traces[1]["evidence_retrieved"] is True


def test_agent_optional_tools_and_429_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_requests: dict[str, dict[str, Any]]
) -> None:
    req01 = all_requests["case_01"]
    ledger_path = tmp_path / "usage_ledger.jsonl"
    trace_path = tmp_path / "run_traces.jsonl"
    valid_json = json.dumps(_make_valid_case_01_plan())

    # 1. Optional --enable-tools function_call -> function_result with previous_interaction_id
    tool_calls_seen: list[dict[str, Any]] = []

    class ToolClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            tool_calls_seen.append(kwargs)
            if len(tool_calls_seen) == 1:
                return SimpleNamespace(
                    id="int_tool_1",
                    output_text="",
                    steps=[
                        SimpleNamespace(
                            type="function_call",
                            id="call_deliv_2",
                            name="query_delivery_detail",
                            arguments={"delivery_id": "delivery_02"},
                        )
                    ],
                    usage={"total_input_tokens": 800, "total_output_tokens": 40, "total_tokens": 840},
                )
            return SimpleNamespace(
                id="int_tool_2",
                output_text=valid_json,
                steps=[
                    SimpleNamespace(
                        type="model_output",
                        content=[SimpleNamespace(type="text", text=valid_json)],
                    )
                ],
                usage={"total_input_tokens": 900, "total_output_tokens": 200, "total_tokens": 1100},
            )

    ag_tools = agent.CampaignAgent(
        client=ToolClient(),
        run_id="tool_run",
        limiter=quota_tracker.QuotaLimiter(safety_factor=1.0),
        ledger_path=ledger_path,
        trace_path=trace_path,
        media_insights={},
        enable_tools=True,
    )
    res_tools = ag_tools.solve_case(req01)
    assert res_tools["verifier_ok"] is True
    assert res_tools["tool_calls_made"] == 1
    assert res_tools["api_calls"] == 2
    assert tool_calls_seen[1]["previous_interaction_id"] == "int_tool_1"
    assert tool_calls_seen[1]["tools"] == agent.TOOL_DECLARATIONS
    assert tool_calls_seen[1]["system_instruction"] == prompts.SYSTEM_INSTRUCTION
    assert tool_calls_seen[1]["input"][0]["type"] == "function_result"
    assert "delivery_02" in tool_calls_seen[1]["input"][0]["result"]

    # 2. 429 fallback switching from primary to fallback_model
    monkeypatch.setattr(quota_tracker.time, "sleep", lambda _: None)

    class RateLimit429(Exception):
        status_code = 429

    models_attempted: list[str] = []

    class FallbackClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(create=self._create)

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            m = kwargs["model"]
            models_attempted.append(m)
            if m == config.PRIMARY_MODEL:
                raise RateLimit429("RESOURCE_EXHAUSTED")
            return SimpleNamespace(
                id="int_fb",
                output_text=valid_json,
                usage={"total_input_tokens": 600, "total_output_tokens": 150, "total_tokens": 750},
            )

    ag_fb = agent.CampaignAgent(
        client=FallbackClient(),
        model=config.PRIMARY_MODEL,
        fallback_model=config.SECONDARY_MODEL,
        run_id="fb_run",
        limiter=quota_tracker.QuotaLimiter(safety_factor=1.0),
        ledger_path=ledger_path,
        trace_path=trace_path,
        media_insights={},
    )
    res_fb = ag_fb.solve_case(req01)
    assert res_fb["verifier_ok"] is True
    assert config.PRIMARY_MODEL in models_attempted
    assert res_fb["models_used"] == [config.SECONDARY_MODEL]


def test_main_pipeline_checkpoint_resume_and_output_csv(tmp_path: Path) -> None:
    output_csv = tmp_path / "output.csv"
    checkpoint_dir = tmp_path / "checkpoints"
    ledger_path = tmp_path / "usage_ledger.jsonl"
    trace_path = tmp_path / "run_traces.jsonl"
    media_cache_path = tmp_path / "media_insights.json"

    plan_by_case = {
        "case_01": json.dumps(_make_valid_case_01_plan()),
        "case_02": json.dumps(_make_valid_case_02_plan()),
    }

    class BatchMockClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(create=self._create)
            self.calls = 0

        def _create(self, **kwargs: Any) -> SimpleNamespace:
            self.calls += 1
            prompt = kwargs["input"]
            cid = "case_01" if '"case_id":"case_01"' in prompt else "case_02"
            return SimpleNamespace(
                id=f"int_{cid}",
                output_text=plan_by_case[cid],
                usage={"total_input_tokens": 700, "total_output_tokens": 180, "total_tokens": 880},
            )

    mock_client = BatchMockClient()
    summary1 = cli_main.run_pipeline(
        input_path=config.SAMPLE_MARKETING_REQUESTS_CSV,
        output_path=output_csv,
        run_id="batch_run_1",
        case_ids={"case_01", "case_02"},
        media_cache_path=media_cache_path,
        checkpoint_dir=checkpoint_dir,
        resume=True,
        client=mock_client,
        ledger_path=ledger_path,
        trace_path=trace_path,
    )
    assert summary1["total_rows"] == 2
    assert summary1["executed_cases"] == 2
    assert summary1["resumed_from_checkpoint"] == 0
    assert mock_client.calls == 2

    # Verify UTF-8, LF-only line endings, exact header, compact JSON
    raw_bytes = output_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert b"\n" in raw_bytes
    with output_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert list(reader.fieldnames or []) == cli_main.OUTPUT_COLUMNS
        rows = list(reader)
    assert [r["case_id"] for r in rows] == ["case_01", "case_02"]
    for r in rows:
        for jcol in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            parsed = json.loads(r[jcol])
            assert isinstance(parsed, list)
            # Compact JSON has no spaces after ':' or ',' outside string values
            assert "\n" not in r[jcol]

    # Resume run must NOT invoke Gemini API again
    class FailIfCalledClient:
        def __init__(self) -> None:
            self.interactions = SimpleNamespace(create=self._fail)

        def _fail(self, **kwargs: Any) -> Any:
            raise AssertionError("Gemini API should not be called when checkpoints exist")

    summary2 = cli_main.run_pipeline(
        input_path=config.SAMPLE_MARKETING_REQUESTS_CSV,
        output_path=output_csv,
        run_id="batch_run_2",
        case_ids={"case_01", "case_02"},
        media_cache_path=media_cache_path,
        checkpoint_dir=checkpoint_dir,
        resume=True,
        client=FailIfCalledClient(),
        ledger_path=ledger_path,
        trace_path=trace_path,
    )
    assert summary2["resumed_from_checkpoint"] == 2
    assert summary2["executed_cases"] == 0
    assert output_csv.read_bytes() == raw_bytes
