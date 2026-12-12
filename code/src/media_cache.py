"""Thread-safe persistent JSON cache for multimodal creative analysis insights."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .config import MEDIA_INSIGHTS_CACHE_PATH

CACHE_SCHEMA_VERSION = 1
_CACHE_LOCK = threading.RLock()


def _resolve_cache_path(cache_path: Optional[Path | str] = None) -> Path:
    if cache_path is None:
        return MEDIA_INSIGHTS_CACHE_PATH
    return Path(cache_path)


def make_media_signature(media_paths: Optional[Sequence[str]]) -> str:
    """Return a deterministic SHA-256 hex digest for an ordered sequence of media paths."""
    normalized = [str(p).strip() for p in (media_paths or []) if str(p).strip()]
    payload = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_content_signature(
    media_paths: Optional[Sequence[str]],
    ad_copy: Optional[str],
    cta: Optional[str],
    brand: Optional[str],
) -> str:
    """Return a deterministic SHA-256 hex digest for `(tuple(media_paths), ad_copy, cta, brand)`."""
    normalized_media = [str(p).strip() for p in (media_paths or []) if str(p).strip()]
    payload = json.dumps(
        [
            normalized_media,
            "" if ad_copy is None else str(ad_copy),
            "" if cta is None else str(cta),
            "" if brand is None else str(brand),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _compute_entry_signatures(entry: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
    content_sig = entry.get("content_signature")
    media_sig = entry.get("media_signature")

    has_media_field = "media_paths" in entry
    media_paths = entry.get("media_paths") if has_media_field else None

    if not media_sig and has_media_field:
        media_sig = make_media_signature(media_paths)

    if not content_sig and has_media_field and any(
        k in entry for k in ("ad_copy", "cta", "brand")
    ):
        content_sig = make_content_signature(
            media_paths,
            entry.get("ad_copy"),
            entry.get("cta"),
            entry.get("brand"),
        )

    return (
        str(content_sig) if content_sig else None,
        str(media_sig) if media_sig else None,
    )


def _normalize_loaded_cache(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "by_ad_id": {},
            "by_signature": {},
            "by_media_signature": {},
        }

    if "by_ad_id" in raw and isinstance(raw["by_ad_id"], dict):
        by_ad_id = {
            str(k): dict(v)
            for k, v in raw["by_ad_id"].items()
            if isinstance(v, dict)
        }
        by_signature = {
            str(k): dict(v)
            for k, v in raw.get("by_signature", {}).items()
            if isinstance(v, dict)
        }
        by_media_signature = {
            str(k): dict(v)
            for k, v in raw.get("by_media_signature", {}).items()
            if isinstance(v, dict)
        }
    else:
        # Backward/flat-dict compatibility: treat top-level dict as ad_id -> insight
        by_ad_id = {
            str(k): dict(v)
            for k, v in raw.items()
            if not str(k).startswith("_") and isinstance(v, dict)
        }
        by_signature = {}
        by_media_signature = {}

    for ad_id, entry in by_ad_id.items():
        entry.setdefault("ad_id", ad_id)
        content_sig, media_sig = _compute_entry_signatures(entry)
        if content_sig:
            entry.setdefault("content_signature", content_sig)
            by_signature.setdefault(content_sig, dict(entry))
        if media_sig:
            entry.setdefault("media_signature", media_sig)
            by_media_signature.setdefault(media_sig, dict(entry))

    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "by_ad_id": by_ad_id,
        "by_signature": by_signature,
        "by_media_signature": by_media_signature,
    }


def load_media_cache(cache_path: Optional[Path | str] = None) -> dict[str, Any]:
    """Load the full cache envelope (`by_ad_id`, `by_signature`, `by_media_signature`)."""
    path = _resolve_cache_path(cache_path)
    with _CACHE_LOCK:
        if not path.exists():
            return _normalize_loaded_cache({})
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return _normalize_loaded_cache({})
        raw = json.loads(text)
        return _normalize_loaded_cache(raw)


def save_media_cache(
    cache_data: Mapping[str, Any],
    cache_path: Optional[Path | str] = None,
) -> None:
    """Atomically and thread-safely write the full media cache envelope to disk."""
    path = _resolve_cache_path(cache_path)
    normalized = _normalize_loaded_cache(dict(cache_data))
    payload = json.dumps(normalized, ensure_ascii=False, indent=2) + "\n"

    with _CACHE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp_path.write_text(payload, encoding="utf-8", newline="\n")
            os.replace(tmp_path, path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def load_media_insights(cache_path: Optional[Path | str] = None) -> dict[str, dict[str, Any]]:
    """Load cached creative insights keyed by `ad_id`."""
    cache = load_media_cache(cache_path=cache_path)
    return dict(cache["by_ad_id"])


def save_media_insights(
    insights: Mapping[str, Mapping[str, Any]],
    cache_path: Optional[Path | str] = None,
) -> None:
    """Persist `ad_id -> insight` dict (or cache envelope) thread-safely to JSON."""
    if (
        isinstance(insights, Mapping)
        and "by_ad_id" in insights
        and isinstance(insights["by_ad_id"], Mapping)
    ):
        save_media_cache(insights, cache_path=cache_path)
        return

    path = _resolve_cache_path(cache_path)
    with _CACHE_LOCK:
        existing = load_media_cache(cache_path=path) if path.exists() else _normalize_loaded_cache({})
        by_ad_id = dict(existing.get("by_ad_id", {}))
        by_signature = dict(existing.get("by_signature", {}))
        by_media_signature = dict(existing.get("by_media_signature", {}))

        incoming = {str(k): dict(v) for k, v in insights.items() if isinstance(v, Mapping)}
        for ad_id, entry in incoming.items():
            entry.setdefault("ad_id", ad_id)
            content_sig, media_sig = _compute_entry_signatures(entry)
            if content_sig:
                entry.setdefault("content_signature", content_sig)
                by_signature[content_sig] = dict(entry)
            if media_sig:
                entry.setdefault("media_signature", media_sig)
                by_media_signature[media_sig] = dict(entry)
            by_ad_id[ad_id] = entry

        save_media_cache(
            {
                "schema_version": CACHE_SCHEMA_VERSION,
                "by_ad_id": by_ad_id,
                "by_signature": by_signature,
                "by_media_signature": by_media_signature,
            },
            cache_path=path,
        )


def get_ad_media_insight(
    ad_id: str,
    insights: Optional[Mapping[str, Any]] = None,
    cache_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Retrieve cached creative insight for a single `ad_id`."""
    if insights is None:
        loaded = load_media_insights(cache_path=cache_path)
        entry = loaded.get(ad_id)
        return dict(entry) if isinstance(entry, Mapping) else None

    if "by_ad_id" in insights and isinstance(insights["by_ad_id"], Mapping):
        entry = insights["by_ad_id"].get(ad_id)
    else:
        entry = insights.get(ad_id)
    return dict(entry) if isinstance(entry, Mapping) else None


def get_insights_for_ads(
    ad_ids: Sequence[str],
    insights: Optional[Mapping[str, Any]] = None,
    cache_path: Optional[Path | str] = None,
) -> dict[str, dict[str, Any]]:
    """Retrieve cached creative insights for a list of `ad_id`s."""
    source = load_media_insights(cache_path=cache_path) if insights is None else insights
    if "by_ad_id" in source and isinstance(source["by_ad_id"], Mapping):
        ad_map = source["by_ad_id"]
    else:
        ad_map = source

    result: dict[str, dict[str, Any]] = {}
    for ad_id in ad_ids:
        entry = ad_map.get(ad_id)
        if isinstance(entry, Mapping):
            result[ad_id] = dict(entry)
    return result


def get_insight_by_signature(
    content_signature: str,
    cache: Optional[Mapping[str, Any]] = None,
    cache_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Look up a cached insight by `(tuple(media_paths), ad_copy, cta, brand)` signature."""
    data = load_media_cache(cache_path=cache_path) if cache is None else cache
    if "by_signature" in data and isinstance(data["by_signature"], Mapping):
        hit = data["by_signature"].get(content_signature)
        if isinstance(hit, Mapping):
            return dict(hit)
    ad_map = data.get("by_ad_id", data) if isinstance(data, Mapping) else {}
    if isinstance(ad_map, Mapping):
        for entry in ad_map.values():
            if isinstance(entry, Mapping) and entry.get("content_signature") == content_signature:
                return dict(entry)
    return None


def get_insight_by_media_signature(
    media_signature: str,
    cache: Optional[Mapping[str, Any]] = None,
    cache_path: Optional[Path | str] = None,
) -> Optional[dict[str, Any]]:
    """Look up a cached insight by `tuple(media_paths)` media signature."""
    data = load_media_cache(cache_path=cache_path) if cache is None else cache
    if "by_media_signature" in data and isinstance(data["by_media_signature"], Mapping):
        hit = data["by_media_signature"].get(media_signature)
        if isinstance(hit, Mapping):
            return dict(hit)
    ad_map = data.get("by_ad_id", data) if isinstance(data, Mapping) else {}
    if isinstance(ad_map, Mapping):
        for entry in ad_map.values():
            if isinstance(entry, Mapping) and entry.get("media_signature") == media_signature:
                return dict(entry)
    return None


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "get_ad_media_insight",
    "get_insight_by_media_signature",
    "get_insight_by_signature",
    "get_insights_for_ads",
    "load_media_cache",
    "load_media_insights",
    "make_content_signature",
    "make_media_signature",
    "save_media_cache",
    "save_media_insights",
]
