"""Campaign planning agent using Gemini Interactions API, optional tools, and verifier repair."""

from __future__ import annotations

import inspect
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from google import genai
from pydantic import ValidationError

from . import config, data_tools, media_cache
from .prompts import (
    PlanOutputSchema,
    SYSTEM_INSTRUCTION,
    build_case_prompt,
    build_repair_prompt,
    collect_valid_source_ids,
    get_plan_json_schema,
    normalize_plan_dict,
)
from .quota_tracker import (
    QuotaLimiter,
    UsageLedger,
    call_with_retry,
    extract_usage_counts,
)
from .verifier import verify_plan

_TRACE_LOCK = threading.Lock()
VALID_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high", "xhigh"})
MODELS_WITHOUT_MINIMAL_THINKING = frozenset({"gemini-4-hydrogen", "gemini-3.8-flash"})


def _normalize_thinking_level(level: Optional[str]) -> Optional[str]:
    if level is None:
        return None
    norm = str(level).strip().lower()
    if norm in ("", "none"):
        return None
    if norm not in VALID_THINKING_LEVELS:
        raise ValueError(
            f"Invalid thinking_level '{level}'. Must be one of {sorted(VALID_THINKING_LEVELS)} or 'none'."
        )
    return norm


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def _extract_trailing_function_calls(
    interaction: Any,
    handled_call_ids: set[str],
) -> list[dict[str, Any]]:
    steps = getattr(interaction, "steps", None) or []
    calls: list[dict[str, Any]] = []
    for step in reversed(steps):
        stype = getattr(step, "type", None)
        if stype in ("user_input", "function_result"):
            break
        if stype == "function_call":
            cid = str(getattr(step, "id", "") or "")
            if cid and cid in handled_call_ids:
                continue
            calls.append(
                {
                    "id": cid or f"call_{len(handled_call_ids) + len(calls) + 1}",
                    "name": str(getattr(step, "name", "") or ""),
                    "arguments": dict(getattr(step, "arguments", None) or {}),
                }
            )
    calls.reverse()
    return calls


def _build_model_chain(
    primary_model: str,
    fallback_model: Optional[str],
) -> list[str]:
    fallback_parts = (
        [part.strip() for part in str(fallback_model).split(",") if part.strip()]
        if fallback_model
        else []
    )
    chain: list[str] = []
    for m in (primary_model, *fallback_parts, config.FAST_MODEL):
        if m and m not in chain:
            chain.append(m)
    return chain


def _is_auth_or_config_error(exc: BaseException) -> bool:
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (401, 403):
        return True
    msg = f"{type(exc).__name__}: {exc}".upper()
    return any(
        tok in msg
        for tok in ("API_KEY_INVALID", "PERMISSION_DENIED", "UNAUTHENTICATED", "INVALID_ARGUMENT")
    )


TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "query_delivery_detail",
        "description": (
            "Fetch full <= as_of delivery record, outcome/funnel reports, secondary reports, "
            "and ad limits for a specific delivery_id."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "delivery_id": {"type": "string", "description": "Delivery ID, e.g. 'delivery_123'."}
            },
            "required": ["delivery_id"],
        },
    },
    {
        "type": "function",
        "name": "query_ab_test_detail",
        "description": (
            "Fetch arm-level pooled metrics and status for a completed <= as_of A/B comparison_id."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "comparison_id": {"type": "string", "description": "Comparison ID, e.g. 'ab-test_01'."}
            },
            "required": ["comparison_id"],
        },
    },
    {
        "type": "function",
        "name": "query_video_segments",
        "description": (
            "Fetch <= as_of video segment engagement rows (timestamps, retention, CTA clicks per 100) "
            "for a delivery_id."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "delivery_id": {"type": "string", "description": "Delivery ID, e.g. 'delivery_03'."}
            },
            "required": ["delivery_id"],
        },
    },
    {
        "type": "function",
        "name": "compute_projection_math",
        "description": (
            "Compute projected outcomes (floored whole outcomes) and net value for fixed-block or "
            "full-budget reservation quotes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "historical_spend_usd": {"type": "number"},
                "historical_outcomes": {"type": "integer"},
                "quoted_budget_usd": {"type": "number"},
                "outcome_value_usd": {"type": ["number", "null"]},
                "incentive_cost_usd": {"type": "number"},
                "floor_outcomes": {"type": "boolean"},
            },
            "required": ["historical_spend_usd", "historical_outcomes", "quoted_budget_usd"],
        },
    },
]


def _execute_tool_call(
    name: str,
    arguments: Mapping[str, Any],
    case_meta: Mapping[str, Any],
) -> tuple[str, bool]:
    """Execute one local read-only data tool strictly pinned to `case_meta['as_of']`."""
    as_of = str(case_meta["as_of"])
    common_kwargs = {
        "success_event": case_meta.get("success_event"),
        "secondary_metric": case_meta.get("secondary_metric"),
        "secondary_operator": str(case_meta.get("secondary_operator") or "<="),
        "secondary_limit_pct": case_meta.get("secondary_limit_pct"),
        "objective": str(case_meta.get("objective") or "cost_per_outcome"),
        "outcome_value_usd": case_meta.get("outcome_value_usd"),
        "incentive_cost_usd": case_meta.get("incentive_cost_usd"),
    }
    try:
        if name == "query_delivery_detail":
            res = data_tools.query_delivery_detail(
                str(arguments["delivery_id"]),
                as_of,
                **common_kwargs,
            )
            return json.dumps(res, ensure_ascii=False, separators=(",", ":")), False
        if name == "query_ab_test_detail":
            res = data_tools.query_ab_test_detail(
                str(arguments["comparison_id"]),
                as_of,
                **common_kwargs,
            )
            return json.dumps(res, ensure_ascii=False, separators=(",", ":")), False
        if name == "query_video_segments":
            res = data_tools.query_video_segments(str(arguments["delivery_id"]), as_of)
            return json.dumps(res, ensure_ascii=False, separators=(",", ":")), False
        if name == "compute_projection_math":
            res = data_tools.compute_projection_math(
                historical_spend_usd=float(arguments["historical_spend_usd"]),
                historical_outcomes=int(arguments["historical_outcomes"]),
                quoted_budget_usd=float(arguments["quoted_budget_usd"]),
                outcome_value_usd=(
                    float(arguments["outcome_value_usd"])
                    if arguments.get("outcome_value_usd") is not None
                    else case_meta.get("outcome_value_usd")
                ),
                incentive_cost_usd=float(
                    arguments.get("incentive_cost_usd")
                    if arguments.get("incentive_cost_usd") is not None
                    else (case_meta.get("incentive_cost_usd") or 0.0)
                ),
                floor_outcomes=bool(arguments.get("floor_outcomes", True)),
            )
            return json.dumps(res, ensure_ascii=False, separators=(",", ":")), False
        return json.dumps({"error": f"Unknown tool '{name}'"}), True
    except Exception as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True


def append_run_trace(
    trace_record: Mapping[str, Any],
    trace_path: Path | str = config.RUN_TRACES_PATH,
) -> None:
    """Thread-safely append one structured trace record to `run_traces.jsonl`."""
    path = Path(trace_path)
    line = json.dumps(dict(trace_record), ensure_ascii=False) + "\n"
    with _TRACE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()


class CampaignAgent:
    """Orchestrates Gemini Interactions inference, optional tools, and verifier repair."""

    def __init__(
        self,
        *,
        client: Optional[Any] = None,
        model: str = config.PRIMARY_MODEL,
        fallback_model: Optional[str] = config.SECONDARY_MODEL,
        run_id: Optional[str] = None,
        limiter: Optional[QuotaLimiter] = None,
        ledger: Optional[UsageLedger] = None,
        ledger_path: Path | str = config.USAGE_LEDGER_PATH,
        trace_path: Path | str = config.RUN_TRACES_PATH,
        media_insights: Optional[Mapping[str, Any]] = None,
        media_cache_path: Path | str = config.MEDIA_INSIGHTS_CACHE_PATH,
        enable_tools: bool = False,
        max_repairs: int = 3,
        max_tool_turns: int = 5,
        thinking_level: Optional[str] = "medium",
    ) -> None:
        self.client = client
        self._client_is_injected = client is not None
        self.model = model
        self.fallback_model = fallback_model
        self.model_chain = _build_model_chain(model, fallback_model)
        self.run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        self.limiter = limiter or QuotaLimiter()
        self.ledger = ledger or UsageLedger(ledger_path=ledger_path)
        self.trace_path = Path(trace_path)
        self.enable_tools = bool(enable_tools)
        self.max_repairs = max(0, int(max_repairs))
        self.max_tool_turns = max(1, int(max_tool_turns))
        self.thinking_level = _normalize_thinking_level(thinking_level)
        self._schema = get_plan_json_schema()
        self._client_lock = threading.Lock()
        self._thread_local = threading.local()

        if media_insights is not None:
            self.media_insights = dict(media_insights)
        else:
            self.media_insights = media_cache.load_media_insights(cache_path=media_cache_path)

    def _ensure_client(self) -> Any:
        if self.client is not None:
            return self.client
        tl_client = getattr(self._thread_local, "client", None)
        if tl_client is not None:
            return tl_client
        with self._client_lock:
            tl_client = getattr(self._thread_local, "client", None)
            if tl_client is None:
                api_key = config.require_gemini_api_key()
                tl_client = genai.Client(
                    api_key=api_key,
                    http_options={"timeout": 90000, "retry_options": {"attempts": 1}},
                )
                self._thread_local.client = tl_client
            return tl_client

    def _invoke_with_fallback(
        self,
        *,
        stage: str,
        case_id: str,
        user_input: Any,
        estimated_tokens: int,
        previous_interaction_id: Optional[str] = None,
        tools: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[Any, str, float, dict[str, int]]:
        client = self._ensure_client()
        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": self._schema,
        }

        last_exc: Optional[BaseException] = None
        for idx, candidate_model in enumerate(self.model_chain):
            kwargs: dict[str, Any] = {
                "model": candidate_model,
                "system_instruction": SYSTEM_INSTRUCTION,
                "input": user_input,
                "response_format": response_format,
            }
            effective_thinking = self.thinking_level
            if (
                candidate_model != self.model
                and candidate_model.startswith("gemini-4-hydrogen")
                and effective_thinking in ("medium", "high", "xhigh")
            ):
                effective_thinking = "low"
            if effective_thinking == "minimal" and any(
                candidate_model.startswith(m) for m in MODELS_WITHOUT_MINIMAL_THINKING
            ):
                effective_thinking = None
            if effective_thinking is not None:
                kwargs["generation_config"] = {"thinking_level": effective_thinking}
            if previous_interaction_id:
                kwargs["previous_interaction_id"] = previous_interaction_id
            if tools:
                kwargs["tools"] = tools
            try:
                accepts_timeout = (
                    not self._client_is_injected
                    or "timeout" in inspect.signature(client.interactions.create).parameters
                )
            except (TypeError, ValueError):
                accepts_timeout = not self._client_is_injected
            if accepts_timeout:
                kwargs["timeout"] = 90.0

            def _on_retry(attempt: int, exc: BaseException, sleep_s: float, cm: str = candidate_model) -> None:
                print(
                    f"[retry] {case_id} model={cm} attempt={attempt} sleep={sleep_s:.1f}s "
                    f"err={type(exc).__name__}: {str(exc)[:120]}",
                    file=sys.stderr,
                    flush=True,
                )

            t0 = time.perf_counter()
            try:
                interaction = call_with_retry(
                    lambda kw=kwargs: client.interactions.create(**kw),
                    limiter=self.limiter,
                    model=candidate_model,
                    estimated_tokens=estimated_tokens,
                    max_retries=3,
                    on_retry=_on_retry,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                usage_counts = extract_usage_counts(interaction)
                if usage_counts["total_tokens"] > 0:
                    self.limiter.record_actual_tokens(
                        candidate_model, usage_counts["total_tokens"]
                    )
                self.ledger.record(
                    run_id=self.run_id,
                    stage=stage,
                    case_id=case_id,
                    model=candidate_model,
                    usage=interaction,
                    latency_ms=latency_ms,
                    cost_usd=0.0,
                )
                return interaction, candidate_model, latency_ms, usage_counts
            except Exception as exc:
                last_exc = exc
                if _is_auth_or_config_error(exc):
                    raise
                if idx + 1 < len(self.model_chain):
                    print(
                        f"[fallback] {case_id} switching {candidate_model} -> {self.model_chain[idx + 1]} "
                        f"after {type(exc).__name__}: {str(exc)[:120]}",
                        file=sys.stderr,
                        flush=True,
                    )
                    # Clear previous_interaction_id if switching models mid-stream
                    previous_interaction_id = None
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def _run_turn_with_optional_tools(
        self,
        *,
        stage: str,
        case_meta: Mapping[str, Any],
        prompt_text: str,
        estimated_tokens: int,
        tool_calls_log: list[dict[str, Any]],
        models_used: list[str],
        usage_totals: dict[str, int],
    ) -> tuple[dict[str, Any], Optional[str], int]:
        case_id = str(case_meta["case_id"])
        tools = TOOL_DECLARATIONS if self.enable_tools else None
        api_calls = 0

        interaction, active_model, _, u_counts = self._invoke_with_fallback(
            stage=stage,
            case_id=case_id,
            user_input=prompt_text,
            estimated_tokens=estimated_tokens,
            tools=tools,
        )
        api_calls += 1
        models_used.append(active_model)
        for k, v in u_counts.items():
            usage_totals[k] = usage_totals.get(k, 0) + v

        handled_call_ids: set[str] = set()
        if self.enable_tools:
            for _ in range(self.max_tool_turns):
                pending_calls = _extract_trailing_function_calls(interaction, handled_call_ids)
                if not pending_calls:
                    break
                result_steps: list[dict[str, Any]] = []
                for call in pending_calls:
                    handled_call_ids.add(call["id"])
                    res_str, is_err = _execute_tool_call(
                        call["name"], call["arguments"], case_meta
                    )
                    tool_calls_log.append(
                        {
                            "call_id": call["id"],
                            "name": call["name"],
                            "arguments": call["arguments"],
                            "is_error": is_err,
                        }
                    )
                    result_steps.append(
                        {
                            "type": "function_result",
                            "call_id": call["id"],
                            "name": call["name"],
                            "result": res_str,
                            "is_error": is_err,
                        }
                    )

                interaction, active_model, _, u_counts = self._invoke_with_fallback(
                    stage=stage,
                    case_id=case_id,
                    user_input=result_steps,
                    estimated_tokens=max(1000, estimated_tokens // 2),
                    previous_interaction_id=getattr(interaction, "id", None),
                    tools=tools,
                )
                api_calls += 1
                models_used.append(active_model)
                for k, v in u_counts.items():
                    usage_totals[k] = usage_totals.get(k, 0) + v

        raw_text = _extract_output_text(interaction)
        cleaned = _strip_json_fences(raw_text)
        try:
            parsed = PlanOutputSchema.model_validate_json(cleaned)
            plan_dict = normalize_plan_dict(parsed.model_dump(), case_id=case_id)
        except (ValidationError, json.JSONDecodeError) as parse_exc:
            # Attempt best-effort JSON dict extraction so verifier/repair loop can report exact error
            try:
                raw_obj = json.loads(cleaned)
                if isinstance(raw_obj, dict):
                    plan_dict = normalize_plan_dict(raw_obj, case_id=case_id)
                else:
                    plan_dict = {"case_id": case_id, "_parse_error": str(parse_exc)}
            except json.JSONDecodeError:
                plan_dict = {
                    "case_id": case_id,
                    "allocations_json": [],
                    "unallocated_budget_usd": case_meta.get("budget_usd", 0),
                    "decision_metrics_json": [],
                    "creative_recommendations_json": [],
                    "comparisons_json": [],
                    "evidence_refs_json": [],
                    "rationale": "",
                    "_parse_error": str(parse_exc),
                }

        return plan_dict, getattr(interaction, "id", None), api_calls

    def solve_case(
        self,
        case_row: Mapping[str, Any],
        *,
        evidence_bundle: Optional[Mapping[str, Any]] = None,
        write_trace: bool = True,
    ) -> dict[str, Any]:
        """Run end-to-end evidence retrieval, Gemini synthesis, and verifier repair for one case."""
        t_start = time.perf_counter()
        case_id = str(case_row["case_id"]).strip()
        bundle = (
            dict(evidence_bundle)
            if evidence_bundle is not None
            else data_tools.get_case_evidence(dict(case_row))
        )
        case_meta = bundle["case"]
        valid_source_ids = collect_valid_source_ids(bundle)
        prompt_text = build_case_prompt(bundle, media_insights=self.media_insights)
        est_tokens = max(1500, len(prompt_text) // 4 + 800)

        models_used: list[str] = []
        tool_calls_log: list[dict[str, Any]] = []
        usage_totals: dict[str, int] = {
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_thought_tokens": 0,
            "total_cached_tokens": 0,
            "total_tokens": 0,
        }

        plan, _, total_calls = self._run_turn_with_optional_tools(
            stage="inference",
            case_meta=case_meta,
            prompt_text=prompt_text,
            estimated_tokens=est_tokens,
            tool_calls_log=tool_calls_log,
            models_used=models_used,
            usage_totals=usage_totals,
        )

        parse_err = plan.pop("_parse_error", None)
        ok, errors, warnings = verify_plan(plan, bundle)
        if parse_err:
            errors = [f"JSON/schema parse error: {parse_err}", *errors]
            ok = False

        repair_attempts = 0
        while not ok and repair_attempts < self.max_repairs:
            repair_attempts += 1
            repair_prompt = build_repair_prompt(
                case_id=case_id,
                previous_plan=plan,
                errors=errors,
                warnings=warnings,
                valid_source_ids=valid_source_ids,
            )
            repair_est = max(1200, len(repair_prompt) // 4 + 600)
            plan, _, rep_calls = self._run_turn_with_optional_tools(
                stage="repair",
                case_meta=case_meta,
                prompt_text=repair_prompt,
                estimated_tokens=repair_est,
                tool_calls_log=tool_calls_log,
                models_used=models_used,
                usage_totals=usage_totals,
            )
            total_calls += rep_calls
            parse_err = plan.pop("_parse_error", None)
            ok, errors, warnings = verify_plan(plan, bundle)
            if parse_err:
                errors = [f"JSON/schema parse error: {parse_err}", *errors]
                ok = False

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        trace_record = {
            "timestamp": _utc_now_iso(),
            "run_id": self.run_id,
            "case_id": case_id,
            "campaign_id": case_meta["campaign_id"],
            "as_of": case_meta["as_of"],
            "evidence_retrieved": True,
            "model": models_used[-1] if models_used else self.model,
            "models_used": models_used,
            "thinking_level": self.thinking_level,
            "tools_enabled": self.enable_tools,
            "tool_calls": tool_calls_log,
            "api_calls": total_calls,
            "repair_attempts": repair_attempts,
            "verifier_ok": ok,
            "verifier_errors": errors,
            "verifier_warnings": warnings,
            "valid_source_ids_count": len(valid_source_ids),
            "usage": usage_totals,
            "latency_ms": total_latency_ms,
        }
        if write_trace:
            append_run_trace(trace_record, trace_path=self.trace_path)

        return {
            "case_id": case_id,
            "plan": plan,
            "verifier_ok": ok,
            "verifier_errors": errors,
            "verifier_warnings": warnings,
            "models_used": models_used,
            "api_calls": total_calls,
            "repair_attempts": repair_attempts,
            "tool_calls_made": len(tool_calls_log),
            "usage": usage_totals,
            "trace_record": trace_record,
        }


__all__ = [
    "CampaignAgent",
    "TOOL_DECLARATIONS",
    "append_run_trace",
]
