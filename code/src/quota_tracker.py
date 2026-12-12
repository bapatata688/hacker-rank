"""Thread-safe Gemini quota rate-limiting, retry/backoff, and JSONL usage ledger."""

from __future__ import annotations

import json
import random
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, TypeVar

from .config import USAGE_LEDGER_PATH, get_model_limits

T = TypeVar("T")

VALID_STAGES = frozenset({"media_preanalysis", "inference", "repair", "eval_judge"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_retryable_error(exc: BaseException) -> bool:
    """Return True if exception represents a transient 429 RPM/TPM or 5xx/network error."""
    msg = f"{type(exc).__name__}: {exc}".upper()
    if "REQUESTS PER DAY" in msg or "PER DAY" in msg:
        return False

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and (status_code == 429 or 500 <= status_code < 600):
        return True

    retry_markers = (
        "429",
        "RESOURCE_EXHAUSTED",
        "RATE_LIMIT",
        "RATELIMIT",
        "QUOTA",
        "500",
        "502",
        "503",
        "504",
        "UNAVAILABLE",
        "INTERNAL",
        "OVERLOADED",
        "TIMEOUT",
        "TIMED OUT",
        "CONNECTIONRESET",
        "CONNECTIONERROR",
        "REMOTEPROTOCOLERROR",
        "TRY AGAIN",
    )
    return any(marker in msg for marker in retry_markers)


class QuotaLimiter:
    """Thread-safe 60-second sliding-window RPM and TPM rate limiter per model."""

    def __init__(
        self,
        window_seconds: float = 60.0,
        safety_factor: float = 0.9,
        model_limits_override: Optional[dict[str, dict[str, int]]] = None,
    ) -> None:
        self.window_seconds = float(window_seconds)
        self.safety_factor = float(safety_factor)
        self._override = model_limits_override or {}
        self._lock = threading.Lock()
        # Per-model deque of (monotonic_timestamp, token_count)
        self._history: dict[str, deque[tuple[float, int]]] = defaultdict(deque)

    def _limits_for(self, model: str) -> tuple[int, int]:
        limits = self._override.get(model) or get_model_limits(model)
        rpm = max(1, int(limits.get("rpm", 10) * self.safety_factor))
        tpm = max(1000, int(limits.get("tpm", 250000) * self.safety_factor))
        return rpm, tpm

    def _prune(self, dq: deque[tuple[float, int]], now: float) -> None:
        cutoff = now - self.window_seconds
        while dq and dq[0][0] <= cutoff:
            dq.popleft()

    def acquire(self, model: str, estimated_tokens: int = 2000) -> float:
        """Block until a request with `estimated_tokens` fits within RPM and TPM.

        Returns the total seconds waited.
        """
        tokens = max(1, int(estimated_tokens))
        total_waited = 0.0

        while True:
            wait_for = 0.0
            with self._lock:
                now = time.monotonic()
                dq = self._history[model]
                self._prune(dq, now)
                rpm, tpm = self._limits_for(model)

                used_rpm = len(dq)
                used_tpm = sum(t for _, t in dq)

                # Allow single large request if window is currently empty
                rpm_ok = used_rpm < rpm
                tpm_ok = (used_tpm + tokens <= tpm) or (used_rpm == 0)

                if rpm_ok and tpm_ok:
                    dq.append((now, tokens))
                    return total_waited

                # Compute earliest timestamp whose eviction frees enough capacity
                waits: list[float] = []
                if not rpm_ok and dq:
                    waits.append((dq[0][0] + self.window_seconds) - now)
                if not tpm_ok and dq:
                    needed = (used_tpm + tokens) - tpm
                    freed = 0
                    for ts, tok in dq:
                        freed += tok
                        if freed >= needed:
                            waits.append((ts + self.window_seconds) - now)
                            break
                    else:
                        waits.append((dq[-1][0] + self.window_seconds) - now)

                wait_for = max(0.05, max(waits, default=0.5) + 0.05)

            time.sleep(wait_for)
            total_waited += wait_for

    def record_actual_tokens(self, model: str, actual_tokens: int) -> None:
        """Adjust the most recent reservation entry for `model` with actual token count."""
        actual = max(1, int(actual_tokens))
        with self._lock:
            dq = self._history[model]
            if dq:
                ts, _ = dq.pop()
                dq.append((ts, actual))


def call_with_retry(
    fn: Callable[[], T],
    *,
    limiter: Optional[QuotaLimiter] = None,
    model: Optional[str] = None,
    estimated_tokens: int = 2000,
    max_retries: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 64.0,
    on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
) -> T:
    """Execute `fn` with optional quota pacing and exponential backoff on 429/5xx errors."""
    attempt = 0
    while True:
        if limiter is not None and model is not None:
            limiter.acquire(model, estimated_tokens=estimated_tokens)
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not is_retryable_error(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** attempt))
            jitter = random.uniform(0.0, 0.35 * delay)
            sleep_s = delay + jitter
            attempt += 1
            if on_retry is not None:
                on_retry(attempt, exc, sleep_s)
            time.sleep(sleep_s)


def extract_usage_counts(usage_obj: Any) -> dict[str, int]:
    """Extract normalized integer token counts from an Interaction or Usage object/dict."""
    if usage_obj is None:
        return {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_thought_tokens": 0,
            "total_cached_tokens": 0,
            "total_tokens": 0,
        }

    # Allow passing either the Interaction object or its .usage attribute
    if hasattr(usage_obj, "usage"):
        usage_obj = getattr(usage_obj, "usage")
        if usage_obj is None:
            return {
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "total_thought_tokens": 0,
                "total_cached_tokens": 0,
                "total_tokens": 0,
            }

    def _get(name: str) -> int:
        if isinstance(usage_obj, dict):
            val = usage_obj.get(name, 0)
        else:
            val = getattr(usage_obj, name, 0)
        return int(val) if val is not None else 0

    inp = _get("total_input_tokens")
    out = _get("total_output_tokens")
    thought = _get("total_thought_tokens")
    cached = _get("total_cached_tokens")
    total = _get("total_tokens")
    if total == 0 and (inp or out or thought):
        total = inp + out + thought

    return {
        "total_input_tokens": inp,
        "total_output_tokens": out,
        "total_thought_tokens": thought,
        "total_cached_tokens": cached,
        "total_tokens": total,
    }


class UsageLedger:
    """Thread-safe append-only JSONL ledger recording every Gemini API call."""

    def __init__(self, ledger_path: Path | str = USAGE_LEDGER_PATH) -> None:
        self.ledger_path = Path(ledger_path)
        self._lock = threading.Lock()

    def record(
        self,
        *,
        run_id: str,
        stage: str,
        case_id: str,
        model: str,
        usage: Any = None,
        total_input_tokens: Optional[int] = None,
        total_output_tokens: Optional[int] = None,
        total_thought_tokens: Optional[int] = None,
        total_cached_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        latency_ms: float = 0.0,
        cost_usd: float = 0.0,
        timestamp: Optional[str] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Append one usage record to `usage_ledger.jsonl` and return it."""
        if stage not in VALID_STAGES:
            raise ValueError(f"Invalid stage '{stage}'. Must be one of {sorted(VALID_STAGES)}")

        counts = extract_usage_counts(usage)
        if total_input_tokens is not None:
            counts["total_input_tokens"] = int(total_input_tokens)
        if total_output_tokens is not None:
            counts["total_output_tokens"] = int(total_output_tokens)
        if total_thought_tokens is not None:
            counts["total_thought_tokens"] = int(total_thought_tokens)
        if total_cached_tokens is not None:
            counts["total_cached_tokens"] = int(total_cached_tokens)
        if total_tokens is not None:
            counts["total_tokens"] = int(total_tokens)
        elif counts["total_tokens"] == 0:
            counts["total_tokens"] = (
                counts["total_input_tokens"]
                + counts["total_output_tokens"]
                + counts["total_thought_tokens"]
            )

        entry: dict[str, Any] = {
            "timestamp": timestamp or _utc_now_iso(),
            "run_id": str(run_id),
            "stage": stage,
            "case_id": str(case_id),
            "model": str(model),
            "total_input_tokens": counts["total_input_tokens"],
            "total_output_tokens": counts["total_output_tokens"],
            "total_thought_tokens": counts["total_thought_tokens"],
            "total_cached_tokens": counts["total_cached_tokens"],
            "total_tokens": counts["total_tokens"],
            "latency_ms": round(float(latency_ms), 2),
            "cost_usd": round(float(cost_usd), 6),
        }
        if extra:
            entry["extra"] = extra

        with self._lock:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fh.flush()

        return entry


def _empty_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_thought_tokens": 0,
        "total_cached_tokens": 0,
        "total_tokens": 0,
        "total_latency_ms": 0.0,
        "total_cost_usd": 0.0,
    }


def _accumulate(bucket: dict[str, Any], row: dict[str, Any]) -> None:
    bucket["calls"] += 1
    bucket["total_input_tokens"] += int(row.get("total_input_tokens") or 0)
    bucket["total_output_tokens"] += int(row.get("total_output_tokens") or 0)
    bucket["total_thought_tokens"] += int(row.get("total_thought_tokens") or 0)
    bucket["total_cached_tokens"] += int(row.get("total_cached_tokens") or 0)
    bucket["total_tokens"] += int(row.get("total_tokens") or 0)
    bucket["total_latency_ms"] += float(row.get("latency_ms") or 0.0)
    bucket["total_cost_usd"] += float(row.get("cost_usd") or 0.0)


def summarize_usage(
    ledger_path: Path | str,
    run_id: str,
    include_stages: Optional[Iterable[str]] = None,
    media_preanalysis_run_id: Optional[str] = None,
) -> dict[str, Any]:
    """Aggregate usage strictly for `run_id` (plus optional `media_preanalysis` breakdown).

    Args:
        ledger_path: Path to JSONL ledger file.
        run_id: Exact `run_id` to aggregate. Entries from other runs are ignored.
        include_stages: Optional iterable of stages to include in the primary summary.
        media_preanalysis_run_id: Optional separate `run_id` whose `media_preanalysis`
            entries are summarized in a distinct `media_preanalysis` section (never
            merged into the primary `run_id` totals).
    """
    path = Path(ledger_path)
    stage_filter = set(include_stages) if include_stages is not None else None

    overall = _empty_bucket()
    by_model: dict[str, dict[str, Any]] = {}
    by_stage: dict[str, dict[str, Any]] = {}
    cases_seen: set[str] = set()

    media_bucket = _empty_bucket()
    media_by_model: dict[str, dict[str, Any]] = {}
    media_assets_seen: set[str] = set()

    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row_run_id = row.get("run_id")
                row_stage = row.get("stage", "unknown")
                row_model = row.get("model", "unknown")

                if row_run_id == run_id and (stage_filter is None or row_stage in stage_filter):
                    _accumulate(overall, row)
                    if row_model not in by_model:
                        by_model[row_model] = _empty_bucket()
                    _accumulate(by_model[row_model], row)

                    if row_stage not in by_stage:
                        by_stage[row_stage] = _empty_bucket()
                    _accumulate(by_stage[row_stage], row)

                    if row.get("case_id"):
                        cases_seen.add(str(row["case_id"]))

                if (
                    media_preanalysis_run_id is not None
                    and row_run_id == media_preanalysis_run_id
                    and row_stage == "media_preanalysis"
                ):
                    _accumulate(media_bucket, row)
                    if row_model not in media_by_model:
                        media_by_model[row_model] = _empty_bucket()
                    _accumulate(media_by_model[row_model], row)
                    if row.get("case_id"):
                        media_assets_seen.add(str(row["case_id"]))

    overall["total_latency_ms"] = round(overall["total_latency_ms"], 2)
    overall["total_cost_usd"] = round(overall["total_cost_usd"], 6)
    for b in list(by_model.values()) + list(by_stage.values()) + [media_bucket] + list(media_by_model.values()):
        b["total_latency_ms"] = round(b["total_latency_ms"], 2)
        b["total_cost_usd"] = round(b["total_cost_usd"], 6)

    result: dict[str, Any] = {
        "run_id": run_id,
        "include_stages": sorted(stage_filter) if stage_filter is not None else None,
        "distinct_case_count": len(cases_seen),
        "totals": overall,
        "by_model": by_model,
        "by_stage": by_stage,
    }
    if media_preanalysis_run_id is not None or "media_preanalysis" in by_stage:
        if media_preanalysis_run_id is not None:
            result["media_preanalysis"] = {
                "run_id": media_preanalysis_run_id,
                "distinct_assets": len(media_assets_seen),
                "totals": media_bucket,
                "by_model": media_by_model,
            }
        else:
            result["media_preanalysis"] = {
                "run_id": run_id,
                "totals": by_stage["media_preanalysis"],
            }
    return result
