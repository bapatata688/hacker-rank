"""Multimodal Creative Analyzer & Pre-Analysis Pipeline (Gemini VLM + File API).

Reads unique ads from `dataset/ads.sqlite`, splits multi-line `media_path`
carousels, extracts file/ffprobe metadata, deduplicates VLM calls across
identical media signatures, calls `client.interactions.create` with structured
JSON output (`MediaInsightSchema`), logs usage to `usage_ledger.jsonl` under
`stage="media_preanalysis"`, and persists results to `code/cache/media_insights.json`.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import mimetypes
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

if __package__ in (None, ""):
    _code_dir = Path(__file__).resolve().parents[1]
    if str(_code_dir) not in sys.path:
        sys.path.insert(0, str(_code_dir))
    __package__ = "src"

from google import genai
from pydantic import BaseModel, Field

from .config import (
    DATASET_DIR,
    DB_PATHS,
    MEDIA_INSIGHTS_CACHE_PATH,
    SECONDARY_MODEL,
    USAGE_LEDGER_PATH,
    ensure_runtime_dirs,
    require_gemini_api_key,
)
from .data_tools import parse_media_paths
from .media_cache import (
    CACHE_SCHEMA_VERSION,
    get_insight_by_media_signature,
    get_insight_by_signature,
    load_media_cache,
    make_content_signature,
    make_media_signature,
    save_media_cache,
)
from .quota_tracker import (
    QuotaLimiter,
    UsageLedger,
    call_with_retry,
    extract_usage_counts,
)

VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"})
IMAGE_MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


class VideoSceneSchema(BaseModel):
    """Chronological scene segment extracted from a video creative."""

    start_time: str = Field(
        ...,
        description="Scene start timestamp in MM:SS format (e.g., '00:00').",
    )
    end_time: str = Field(
        ...,
        description="Scene end timestamp in MM:SS format (e.g., '00:04').",
    )
    description: str = Field(
        ...,
        description="Concise factual description of visuals, UI/product demo, spoken hook, and scene action.",
    )
    cta_visible: bool = Field(
        ...,
        description="True if a call-to-action button, overlay, end-card, or explicit CTA is visible in this scene.",
    )
    product_demo_visible: bool = Field(
        ...,
        description="True if the product, app UI, or service demonstration is visible in this scene.",
    )


class MediaInsightSchema(BaseModel):
    """Structured VLM creative analysis schema for image, carousel, and video ads."""

    visual_summary: str = Field(
        ...,
        description="Concise, factual description of people, objects, setting, UI, product shots, and brand cues.",
    )
    on_screen_text: list[str] = Field(
        default_factory=list,
        description=(
            "Exact visible text, prices, offers, disclaimers, and CTAs shown inside the image or video frames "
            "(never copied from metadata ad_copy unless actually visible in the media)."
        ),
    )
    video_scenes: list[VideoSceneSchema] = Field(
        default_factory=list,
        description="Chronological scene breakdown for videos; empty list [] for still images or carousels.",
    )
    creative_tags: list[str] = Field(
        default_factory=list,
        description="Short descriptive creative/format tags (e.g., 'product_demo', 'carousel', 'price_offer').",
    )
    notable_compliance_or_offer_cues: list[str] = Field(
        default_factory=list,
        description=(
            "Notable compliance, location/parlour signage, bundled discounts, single vs multi-item framing, "
            "specific workflow/code UI, or offer eligibility cues visible in the creative."
        ),
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_run_id() -> str:
    return f"media_preanalysis_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def _guess_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in IMAGE_MIME_MAP:
        return IMAGE_MIME_MAP[ext]
    if ext == ".mp4":
        return "video/mp4"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def probe_video_duration_sec(video_path: Path) -> Optional[float]:
    """Return video duration in seconds using `ffprobe` if available, else None."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin or not video_path.exists():
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            return None
        val = proc.stdout.strip()
        if not val:
            return None
        return round(float(val), 2)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def extract_media_metadata(
    media_paths: Sequence[str],
    dataset_dir: Path | str = DATASET_DIR,
) -> dict[str, Any]:
    """Inspect local media files and compute size, media_type, and ffprobe duration."""
    base_dir = Path(dataset_dir)
    normalized = [str(p).strip() for p in media_paths if str(p).strip()]
    if not normalized:
        return {
            "media_type": "text_only",
            "file_count": 0,
            "total_size_bytes": 0,
            "duration_sec": None,
            "files": [],
        }

    files_meta: list[dict[str, Any]] = []
    total_size = 0
    has_video = False
    durations: list[float] = []

    for rel in normalized:
        abs_path = base_dir / rel
        if not abs_path.exists():
            raise FileNotFoundError(f"Media file referenced by ads.sqlite not found: {abs_path}")
        size_bytes = abs_path.stat().st_size
        total_size += size_bytes
        mime_type = _guess_mime_type(abs_path)
        is_video = abs_path.suffix.lower() in VIDEO_EXTENSIONS or mime_type.startswith("video/")
        duration_sec = probe_video_duration_sec(abs_path) if is_video else None
        if is_video:
            has_video = True
            if duration_sec is not None:
                durations.append(duration_sec)
        files_meta.append(
            {
                "path": rel,
                "file_size_bytes": size_bytes,
                "mime_type": mime_type,
                "duration_sec": duration_sec,
            }
        )

    if has_video:
        media_type = "video"
    elif len(files_meta) > 1:
        media_type = "carousel"
    else:
        media_type = "image"

    return {
        "media_type": media_type,
        "file_count": len(files_meta),
        "total_size_bytes": total_size,
        "duration_sec": max(durations) if durations else None,
        "files": files_meta,
    }


def load_ads_from_db(db_path: Optional[Path | str] = None) -> list[dict[str, Any]]:
    """Read all unique ads from `ads.sqlite` in read-only mode."""
    target = Path(db_path) if db_path is not None else DB_PATHS["ads"]
    conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand
            FROM ads
            ORDER BY ad_id
            """
        ).fetchall()
    finally:
        conn.close()

    ads: list[dict[str, Any]] = []
    for r in rows:
        media_paths = parse_media_paths(r["media_path"])
        ad_copy = r["ad_copy"]
        cta = r["cta"]
        brand = r["brand"]
        ads.append(
            {
                "ad_id": r["ad_id"],
                "campaign_id": r["campaign_id"],
                "ad_source": r["ad_source"],
                "brand": brand,
                "ad_copy": ad_copy,
                "cta": cta,
                "media_paths": media_paths,
                "media_signature": make_media_signature(media_paths),
                "content_signature": make_content_signature(media_paths, ad_copy, cta, brand),
            }
        )
    return ads


def _build_analysis_prompt(
    ads_group: Sequence[dict[str, Any]],
    media_meta: dict[str, Any],
) -> str:
    rep = ads_group[0]
    brand = rep["brand"]
    media_type = media_meta["media_type"]
    ad_ids = [a["ad_id"] for a in ads_group]

    # Collect distinct copy/CTA pairs so the VLM knows context without conflating metadata copy with on-screen text
    seen_ctx: set[tuple[str, str]] = set()
    ctx_lines: list[str] = []
    for a in ads_group:
        copy_txt = (a.get("ad_copy") or "").strip()
        cta_txt = (a.get("cta") or "").strip()
        key = (copy_txt, cta_txt)
        if key in seen_ctx:
            continue
        seen_ctx.add(key)
        ctx_lines.append(
            f"- Variant ({a['ad_id']}, CTA={cta_txt or 'None'}): {copy_txt or '[No text copy]'}"
        )

    media_files_desc = "\n".join(
        f"- File {idx + 1}: {f['path']} (mime={f['mime_type']}, size={f['file_size_bytes']} bytes"
        + (f", duration={f['duration_sec']}s" if f.get("duration_sec") is not None else "")
        + ")"
        for idx, f in enumerate(media_meta.get("files", []))
    )

    carousel_note = ""
    if media_type == "carousel":
        carousel_note = (
            f"This is a {media_meta['file_count']}-slide carousel ad. Inspect EVERY slide in order "
            "(Slide 1, Slide 2, ...) and mention slide numbers in visual_summary / notable_compliance_or_offer_cues "
            "when relevant.\n"
        )
    elif media_type == "video":
        carousel_note = (
            "This is a video ad. Populate `video_scenes` chronologically with accurate `MM:SS` start_time and "
            "end_time timestamps, noting whenever a CTA or product/UI demo is visible.\n"
        )
    elif media_type in ("image", "text_only"):
        carousel_note = "For still images or text-only ads, set `video_scenes` to an empty list `[]`.\n"

    return (
        "Analyze this marketing ad creative objectively and return ONLY valid JSON matching the requested schema.\n\n"
        f"Brand: {brand}\n"
        f"Media Type: {media_type}\n"
        f"Associated Ad IDs: {', '.join(ad_ids)}\n"
        f"{carousel_note}"
        + (f"Media Files:\n{media_files_desc}\n\n" if media_files_desc else "\n")
        + "Ad Copy / CTA Metadata Context (for reference only):\n"
        + "\n".join(ctx_lines)
        + "\n\nStrict Grounding Rules:\n"
        "1. `visual_summary`: Describe only what is actually depicted in the visual/audio creative "
        "(people, products, setting, UI screens, logos, layout, framing).\n"
        "2. `on_screen_text`: List ONLY exact text, numbers, prices, offers, disclaimers, signage, or buttons "
        "actually visible inside the image(s)/video frames. Do NOT copy metadata `ad_copy` unless it visibly "
        "appears inside the image/video.\n"
        "3. `notable_compliance_or_offer_cues`: Highlight concrete visual compliance or comparison details "
        "(e.g., location/parlour signage, single vs. multi-item framing, bundled offer graphics, workflow/code UI, "
        "fine-print disclaimers, before/after claims).\n"
        "4. `creative_tags`: Provide concise lowercase snake_case tags describing the format and creative elements.\n"
    )


def _strip_json_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _extract_output_text(interaction: Any) -> str:
    txt = getattr(interaction, "output_text", None)
    if isinstance(txt, str) and txt.strip():
        return txt
    steps = getattr(interaction, "steps", None) or []
    parts: list[str] = []
    for step in reversed(steps):
        stype = getattr(step, "type", None)
        if stype in ("user_input", "function_result"):
            break
        if stype != "model_output":
            continue
        content = getattr(step, "content", None) or []
        for item in reversed(content):
            if getattr(item, "type", None) == "text":
                t = getattr(item, "text", None)
                if t:
                    parts.append(str(t))
    if parts:
        return "".join(reversed(parts))
    return txt or ""


def _file_state_name(file_obj: Any) -> str:
    state = getattr(file_obj, "state", None)
    if state is None:
        return ""
    name = getattr(state, "name", None)
    if name:
        return str(name).upper()
    return str(state).upper()


def _estimate_tokens(media_meta: dict[str, Any]) -> int:
    mtype = media_meta.get("media_type")
    if mtype == "video":
        dur = media_meta.get("duration_sec") or 20.0
        return max(3000, int(2500 + dur * 300))
    if mtype == "carousel":
        return max(2000, int(1200 * max(1, media_meta.get("file_count", 1))))
    if mtype == "image":
        return 1800
    return 800


def _call_vlm_for_group(
    *,
    client: Any,
    model: str,
    ads_group: Sequence[dict[str, Any]],
    media_meta: dict[str, Any],
    dataset_dir: Path,
    limiter: Optional[QuotaLimiter],
    ledger: Optional[UsageLedger],
    run_id: str,
    thinking_level: Optional[str] = "low",
    video_poll_interval_s: float = 3.0,
    video_poll_timeout_s: float = 180.0,
) -> tuple[MediaInsightSchema, dict[str, int], float]:
    """Execute one Gemini `interactions.create` call for an ad or deduplicated media group."""
    prompt_text = _build_analysis_prompt(ads_group, media_meta)
    media_type = media_meta["media_type"]
    primary_ad_id = ads_group[0]["ad_id"]
    media_sig = ads_group[0]["media_signature"]
    schema = MediaInsightSchema.model_json_schema()
    est_tokens = _estimate_tokens(media_meta)

    uploaded_files: list[Any] = []
    input_parts: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    try:
        if media_type in ("image", "carousel"):
            input_parts.append({"type": "text", "text": prompt_text})
            files = media_meta["files"]
            for idx, finfo in enumerate(files):
                abs_path = dataset_dir / finfo["path"]
                b64_str = base64.b64encode(abs_path.read_bytes()).decode("ascii")
                if len(files) > 1:
                    input_parts.append(
                        {
                            "type": "text",
                            "text": f"Carousel slide {idx + 1} of {len(files)} ({abs_path.name}):",
                        }
                    )
                input_parts.append(
                    {
                        "type": "image",
                        "mime_type": finfo["mime_type"],
                        "data": b64_str,
                    }
                )
        elif media_type == "video":
            for idx, finfo in enumerate(media_meta["files"]):
                abs_path = dataset_dir / finfo["path"]
                myfile = call_with_retry(
                    lambda p=abs_path: client.files.upload(file=str(p)),
                    limiter=None,
                    max_retries=4,
                )
                uploaded_files.append(myfile)

                poll_deadline = time.monotonic() + video_poll_timeout_s
                state_name = _file_state_name(myfile)
                while state_name != "ACTIVE":
                    if state_name == "FAILED":
                        raise RuntimeError(
                            f"Gemini File API processing FAILED for {finfo['path']} (name={myfile.name})"
                        )
                    if time.monotonic() >= poll_deadline:
                        raise TimeoutError(
                            f"Timed out waiting for Gemini File API ACTIVE state on {finfo['path']} "
                            f"(last state={state_name or 'UNKNOWN'})"
                        )
                    time.sleep(video_poll_interval_s)
                    myfile = call_with_retry(
                        lambda fname=myfile.name: client.files.get(name=fname),
                        limiter=None,
                        max_retries=4,
                    )
                    uploaded_files[-1] = myfile
                    state_name = _file_state_name(myfile)

                if len(media_meta["files"]) > 1:
                    input_parts.append(
                        {"type": "text", "text": f"Video clip {idx + 1} ({abs_path.name}):"}
                    )
                input_parts.append(
                    {
                        "type": "video",
                        "uri": myfile.uri,
                        "mime_type": myfile.mime_type or finfo["mime_type"],
                    }
                )
            input_parts.append({"type": "text", "text": prompt_text})
        else:
            input_parts.append({"type": "text", "text": prompt_text})

        normalized_thinking = (
            thinking_level.strip().lower()
            if isinstance(thinking_level, str) and thinking_level.strip()
            else None
        )
        if normalized_thinking in ("none", "default"):
            normalized_thinking = None

        def _invoke() -> Any:
            kwargs: dict[str, Any] = {
                "model": model,
                "input": input_parts,
                "response_format": {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
            }
            if normalized_thinking is not None:
                kwargs["generation_config"] = {"thinking_level": normalized_thinking}
            return client.interactions.create(**kwargs)

        interaction = call_with_retry(
            _invoke,
            limiter=limiter,
            model=model,
            estimated_tokens=est_tokens,
            max_retries=5,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        output_text = _extract_output_text(interaction)
        parsed = MediaInsightSchema.model_validate_json(_strip_json_fences(output_text))

        usage_counts = extract_usage_counts(interaction)
        if limiter is not None and usage_counts["total_tokens"] > 0:
            limiter.record_actual_tokens(model, usage_counts["total_tokens"])

        if ledger is not None:
            ledger.record(
                run_id=run_id,
                stage="media_preanalysis",
                case_id=f"media:{primary_ad_id}",
                model=model,
                usage=interaction,
                latency_ms=latency_ms,
                extra={
                    "media_signature": media_sig,
                    "media_type": media_type,
                    "ad_ids": [a["ad_id"] for a in ads_group],
                    "media_paths": ads_group[0]["media_paths"],
                },
            )

        return parsed, usage_counts, latency_ms
    finally:
        for myfile in uploaded_files:
            fname = getattr(myfile, "name", None)
            if fname:
                try:
                    client.files.delete(name=fname)
                except Exception as cleanup_exc:  # pragma: no cover - defensive cleanup
                    print(
                        f"[creative_analyzer] Warning: failed to delete uploaded file {fname}: {cleanup_exc}",
                        file=sys.stderr,
                    )


def _compose_ad_entry(
    *,
    ad: dict[str, Any],
    media_meta: dict[str, Any],
    insight: MediaInsightSchema | dict[str, Any],
    model: str,
    source_ad_id: str,
    analyzed_at: str,
) -> dict[str, Any]:
    insight_dict = (
        insight.model_dump() if isinstance(insight, MediaInsightSchema) else dict(insight)
    )
    return {
        "ad_id": ad["ad_id"],
        "campaign_id": ad["campaign_id"],
        "ad_source": ad["ad_source"],
        "brand": ad["brand"],
        "ad_copy": ad["ad_copy"],
        "cta": ad["cta"],
        "media_paths": list(ad["media_paths"]),
        "media_signature": ad["media_signature"],
        "content_signature": ad["content_signature"],
        "media_metadata": media_meta,
        "visual_summary": insight_dict.get("visual_summary", ""),
        "on_screen_text": list(insight_dict.get("on_screen_text", [])),
        "video_scenes": list(insight_dict.get("video_scenes", [])),
        "creative_tags": list(insight_dict.get("creative_tags", [])),
        "notable_compliance_or_offer_cues": list(
            insight_dict.get("notable_compliance_or_offer_cues", [])
        ),
        "source_ad_id": source_ad_id,
        "model": model,
        "analyzed_at": analyzed_at,
    }


def _group_ads_for_analysis(
    ads: Sequence[dict[str, Any]],
    *,
    include_text_only: bool,
    dedup_by_media: bool,
) -> tuple[list[list[dict[str, Any]]], int]:
    """Group ads into VLM work units and count skipped text-only ads."""
    groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    skipped_text_only = 0

    for ad in ads:
        if not ad["media_paths"] and not include_text_only:
            skipped_text_only += 1
            continue
        key = (
            ad["media_signature"]
            if (dedup_by_media and ad["media_paths"])
            else ad["content_signature"]
        )
        if key not in groups_map:
            order.append(key)
        groups_map[key].append(ad)

    return [groups_map[k] for k in order], skipped_text_only


def analyze_ads(
    *,
    client: Optional[Any] = None,
    model: str = SECONDARY_MODEL,
    db_path: Optional[Path | str] = None,
    dataset_dir: Path | str = DATASET_DIR,
    cache_path: Optional[Path | str] = None,
    ledger_path: Optional[Path | str] = None,
    run_id: Optional[str] = None,
    limit: Optional[int] = None,
    force: bool = False,
    include_text_only: bool = False,
    dedup_by_media: bool = True,
    thinking_level: Optional[str] = "low",
    workers: int = 1,
    dry_run: bool = False,
    limiter: Optional[QuotaLimiter] = None,
    video_poll_interval_s: float = 3.0,
    video_poll_timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Analyze unique ad creatives and persist reusable insights to `media_insights.json`."""
    if int(workers) < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}")
    worker_count = int(workers)

    ensure_runtime_dirs()
    resolved_cache = Path(cache_path) if cache_path is not None else MEDIA_INSIGHTS_CACHE_PATH
    resolved_ledger = Path(ledger_path) if ledger_path is not None else USAGE_LEDGER_PATH
    resolved_dataset = Path(dataset_dir)
    resolved_run_id = run_id or _default_run_id()

    ads = load_ads_from_db(db_path=db_path)
    groups, skipped_text_only = _group_ads_for_analysis(
        ads,
        include_text_only=include_text_only,
        dedup_by_media=dedup_by_media,
    )

    cache_data = load_media_cache(cache_path=resolved_cache)
    by_ad_id: dict[str, dict[str, Any]] = dict(cache_data.get("by_ad_id", {}))
    by_signature: dict[str, dict[str, Any]] = dict(cache_data.get("by_signature", {}))
    by_media_signature: dict[str, dict[str, Any]] = dict(
        cache_data.get("by_media_signature", {})
    )

    active_limiter = limiter or QuotaLimiter()
    ledger = UsageLedger(ledger_path=resolved_ledger)

    vlm_calls = 0
    reused_from_cache = 0
    ads_updated = 0
    total_tokens = 0
    pending_groups: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    for grp in groups:
        rep = grp[0]
        media_meta = extract_media_metadata(rep["media_paths"], dataset_dir=resolved_dataset)

        cached_insight: Optional[dict[str, Any]] = None
        if not force:
            if dedup_by_media and rep["media_paths"]:
                cached_insight = get_insight_by_media_signature(
                    rep["media_signature"],
                    {
                        "by_ad_id": by_ad_id,
                        "by_signature": by_signature,
                        "by_media_signature": by_media_signature,
                    },
                )
            else:
                cached_insight = get_insight_by_signature(
                    rep["content_signature"],
                    {
                        "by_ad_id": by_ad_id,
                        "by_signature": by_signature,
                        "by_media_signature": by_media_signature,
                    },
                )

        if cached_insight is not None:
            reused_from_cache += 1
            source_ad_id = str(
                cached_insight.get("source_ad_id")
                or cached_insight.get("ad_id")
                or rep["ad_id"]
            )
            insight_model = str(cached_insight.get("model") or model)
            analyzed_at = str(cached_insight.get("analyzed_at") or _utc_now_iso())

            group_changed = False
            for ad in grp:
                existing_ad = by_ad_id.get(ad["ad_id"])
                if (
                    force
                    or existing_ad is None
                    or existing_ad.get("content_signature") != ad["content_signature"]
                ):
                    entry = _compose_ad_entry(
                        ad=ad,
                        media_meta=media_meta,
                        insight=cached_insight,
                        model=insight_model,
                        source_ad_id=source_ad_id,
                        analyzed_at=analyzed_at,
                    )
                    by_ad_id[ad["ad_id"]] = entry
                    by_signature[ad["content_signature"]] = entry
                    if ad["media_paths"]:
                        by_media_signature.setdefault(ad["media_signature"], entry)
                    ads_updated += 1
                    group_changed = True
            if group_changed and not dry_run:
                save_media_cache(
                    {
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "by_ad_id": by_ad_id,
                        "by_signature": by_signature,
                        "by_media_signature": by_media_signature,
                    },
                    cache_path=resolved_cache,
                )
                print(
                    f"[creative_analyzer] [{vlm_calls}/{len(pending_groups)}] "
                    f"{rep['ad_id']} ({media_meta['media_type']}) "
                    f"tokens={usage_counts.get('total_tokens', 0)}",
                    file=sys.stderr,
                    flush=True,
                )
            continue

        if limit is not None and len(pending_groups) >= limit:
            continue

        pending_groups.append((grp, media_meta))

    if dry_run:
        vlm_calls = len(pending_groups)
    elif pending_groups:
        api_key: Optional[str] = None
        if client is None:
            api_key = require_gemini_api_key()

        thread_local = threading.local()
        state_lock = threading.Lock()

        def _get_client() -> Any:
            if client is not None:
                return client
            c = getattr(thread_local, "client", None)
            if c is None:
                c = genai.Client(api_key=api_key, http_options={"timeout": 120000})
                thread_local.client = c
            return c

        def _run_group(
            grp: list[dict[str, Any]],
            media_meta: dict[str, Any],
        ) -> tuple[list[dict[str, Any]], dict[str, Any], MediaInsightSchema, dict[str, int], str]:
            parsed_insight, usage_counts, _ = _call_vlm_for_group(
                client=_get_client(),
                model=model,
                ads_group=grp,
                media_meta=media_meta,
                dataset_dir=resolved_dataset,
                limiter=active_limiter,
                ledger=ledger,
                run_id=resolved_run_id,
                thinking_level=thinking_level,
                video_poll_interval_s=video_poll_interval_s,
                video_poll_timeout_s=video_poll_timeout_s,
            )
            return grp, media_meta, parsed_insight, usage_counts, _utc_now_iso()

        def _commit_result(
            grp: list[dict[str, Any]],
            media_meta: dict[str, Any],
            parsed_insight: MediaInsightSchema,
            usage_counts: dict[str, int],
            analyzed_at: str,
        ) -> None:
            nonlocal vlm_calls, total_tokens, ads_updated
            rep = grp[0]
            with state_lock:
                vlm_calls += 1
                total_tokens += int(usage_counts.get("total_tokens", 0))
                for ad in grp:
                    entry = _compose_ad_entry(
                        ad=ad,
                        media_meta=media_meta,
                        insight=parsed_insight,
                        model=model,
                        source_ad_id=rep["ad_id"],
                        analyzed_at=analyzed_at,
                    )
                    by_ad_id[ad["ad_id"]] = entry
                    by_signature[ad["content_signature"]] = entry
                    if ad["media_paths"]:
                        by_media_signature[ad["media_signature"]] = entry
                    ads_updated += 1

                save_media_cache(
                    {
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "by_ad_id": by_ad_id,
                        "by_signature": by_signature,
                        "by_media_signature": by_media_signature,
                    },
                    cache_path=resolved_cache,
                )
                print(
                    f"[creative_analyzer] [{vlm_calls}/{len(pending_groups)}] "
                    f"{rep['ad_id']} ({media_meta['media_type']}) "
                    f"tokens={usage_counts.get('total_tokens', 0)}",
                    file=sys.stderr,
                    flush=True,
                )

        if worker_count == 1 or len(pending_groups) == 1:
            for grp, media_meta in pending_groups:
                res = _run_group(grp, media_meta)
                _commit_result(*res)
        else:
            max_workers = min(worker_count, len(pending_groups))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [
                    pool.submit(_run_group, grp, media_meta)
                    for grp, media_meta in pending_groups
                ]
                for fut in concurrent.futures.as_completed(futures):
                    res = fut.result()
                    _commit_result(*res)

    return {
        "run_id": resolved_run_id,
        "model": model,
        "thinking_level": thinking_level,
        "workers": worker_count,
        "dry_run": dry_run,
        "total_ads_in_db": len(ads),
        "total_work_groups": len(groups),
        "skipped_text_only": skipped_text_only,
        "vlm_calls": vlm_calls,
        "reused_from_cache": reused_from_cache,
        "ads_updated": ads_updated,
        "total_cached_ads": len(by_ad_id),
        "total_tokens": total_tokens,
        "cache_path": str(resolved_cache),
        "ledger_path": str(resolved_ledger),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-analyze ad creatives in dataset/ads.sqlite using Gemini VLM and persist cache."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of uncached media units (VLM calls) to analyze in this run.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-analyze creatives even if matching signatures already exist in cache.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run identifier recorded in usage_ledger.jsonl under stage='media_preanalysis'.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=SECONDARY_MODEL,
        help=f"Gemini model for VLM creative analysis (default: {SECONDARY_MODEL}).",
    )
    parser.add_argument(
        "--include-text-only",
        action="store_true",
        help="Also analyze ads with empty media_path via text-only LLM call.",
    )
    parser.add_argument(
        "--no-dedup-media",
        action="store_true",
        help="Deduplicate by full (media_paths, ad_copy, cta, brand) signature instead of media_paths.",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Optional override path for media_insights.json.",
    )
    parser.add_argument(
        "--thinking-level",
        type=str,
        default="low",
        help="Thinking level passed via generation_config={'thinking_level': ...} (default: low; pass 'none' to omit).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent worker threads for uncached media groups (default: 1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect DB and cache without making Gemini API calls.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    summary = analyze_ads(
        model=args.model,
        cache_path=args.cache_path,
        run_id=args.run_id,
        limit=args.limit,
        force=args.force,
        include_text_only=args.include_text_only,
        dedup_by_media=not args.no_dedup_media,
        thinking_level=args.thinking_level,
        workers=args.workers,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
