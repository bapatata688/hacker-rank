"""CLI entry point for the "Are the Campaigns Working?" campaign planning agent."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

# Bootstrap `code/` onto sys.path before importing `src` to avoid collision with stdlib `code`.
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src import config, data_tools, media_cache, prompts  # noqa: E402
from src.agent import CampaignAgent  # noqa: E402
from src.quota_tracker import QuotaLimiter, UsageLedger  # noqa: E402

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _default_run_id() -> str:
    return f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def _resolve_repo_path(path_arg: str | Path) -> Path:
    p = Path(path_arg)
    if p.is_absolute():
        return p
    return config.REPO_ROOT / p


def _parse_case_ids(raw_args: Optional[Sequence[str]]) -> Optional[set[str]]:
    if not raw_args:
        return None
    selected: set[str] = set()
    for item in raw_args:
        for part in str(item).split(","):
            tok = part.strip()
            if tok:
                selected.add(tok)
    return selected or None


def _compact_json(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"))


def _format_unallocated(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return ""
    f = float(val)
    r = round(f, 2)
    if abs(r - round(r)) < 1e-9:
        return str(int(round(r)))
    return str(r)


def _checkpoint_file(checkpoint_dir: Path, output_stem: str, case_id: str) -> Path:
    safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in output_stem)
    safe_cid = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in case_id)
    return checkpoint_dir / safe_stem / f"{safe_cid}.json"


def _load_checkpoint(cp_path: Path, expected_case_id: str) -> Optional[dict[str, Any]]:
    if not cp_path.exists():
        return None
    try:
        data = json.loads(cp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("case_id") != expected_case_id or data.get("verifier_ok") is not True:
        return None
    plan = data.get("plan")
    if not isinstance(plan, dict):
        return None
    return plan


def _save_checkpoint(
    cp_path: Path,
    *,
    case_id: str,
    run_id: str,
    plan: Mapping[str, Any],
    verifier_warnings: list[str],
) -> None:
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": case_id,
        "run_id": run_id,
        "verifier_ok": True,
        "verifier_warnings": verifier_warnings,
        "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan": dict(plan),
    }
    tmp_path = cp_path.with_name(f".{cp_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(tmp_path, cp_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def write_output_csv(
    output_path: Path,
    ordered_case_ids: Sequence[str],
    plans_by_case_id: Mapping[str, Mapping[str, Any]],
) -> None:
    """Write output CSV in exact input row order with UTF-8, LF endings, and compact JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(OUTPUT_COLUMNS)
            for cid in ordered_case_ids:
                plan = plans_by_case_id[cid]
                writer.writerow(
                    [
                        cid,
                        _compact_json(plan.get("allocations_json", [])),
                        _format_unallocated(plan.get("unallocated_budget_usd", 0)),
                        _compact_json(plan.get("decision_metrics_json", [])),
                        _compact_json(plan.get("creative_recommendations_json", [])),
                        _compact_json(plan.get("comparisons_json", [])),
                        _compact_json(plan.get("evidence_refs_json", [])),
                        str(plan.get("rationale", "")).replace("\r\n", " ").replace("\n", " ").strip(),
                    ]
                )
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def run_pipeline(
    *,
    input_path: Path,
    output_path: Path,
    run_id: str,
    model: str = config.PRIMARY_MODEL,
    fallback_model: Optional[str] = config.SECONDARY_MODEL,
    limit: Optional[int] = None,
    case_ids: Optional[set[str]] = None,
    media_cache_path: Path = config.MEDIA_INSIGHTS_CACHE_PATH,
    checkpoint_dir: Path = config.CACHE_DIR / "checkpoints",
    resume: bool = True,
    enable_tools: bool = False,
    dry_run: bool = False,
    max_repairs: int = 3,
    thinking_level: Optional[str] = "medium",
    workers: int = 1,
    client: Optional[Any] = None,
    ledger_path: Path = config.USAGE_LEDGER_PATH,
    trace_path: Path = config.RUN_TRACES_PATH,
) -> dict[str, Any]:
    """Execute the campaign planning pipeline across selected requests."""
    config.ensure_runtime_dirs()
    workers = max(1, int(workers))
    norm_thinking = (
        None
        if thinking_level is None or str(thinking_level).strip().lower() in ("", "none")
        else str(thinking_level).strip().lower()
    )
    all_requests = data_tools.load_requests(input_path)

    selected_requests = [
        r for r in all_requests if case_ids is None or r["case_id"] in case_ids
    ]
    if limit is not None:
        selected_requests = selected_requests[: max(0, int(limit))]

    ordered_case_ids = [r["case_id"] for r in selected_requests]
    insights = media_cache.load_media_insights(cache_path=media_cache_path)
    output_stem = output_path.stem or "output"

    if dry_run:
        dry_cases: list[dict[str, Any]] = []
        cached_count = 0
        for row in selected_requests:
            cid = row["case_id"]
            bundle = data_tools.get_case_evidence(row)
            prompt_text = prompts.build_case_prompt(bundle, media_insights=insights)
            cp_path = _checkpoint_file(checkpoint_dir, output_stem, cid)
            has_cp = resume and (_load_checkpoint(cp_path, cid) is not None)
            if has_cp:
                cached_count += 1
            ad_hits = sum(
                1 for ad in bundle.get("all_campaign_ads", []) if ad["ad_id"] in insights
            )
            dry_cases.append(
                {
                    "case_id": cid,
                    "campaign_id": row["campaign_id"],
                    "as_of": row["as_of"],
                    "candidates": len(bundle.get("candidates", [])),
                    "ab_tests": len(bundle.get("ab_tests", [])),
                    "video_segments": len(bundle.get("video_segments", [])),
                    "media_insight_hits": ad_hits,
                    "valid_source_ids": len(prompts.collect_valid_source_ids(bundle)),
                    "prompt_chars": len(prompt_text),
                    "est_prompt_tokens": len(prompt_text) // 4,
                    "checkpointed": has_cp,
                }
            )
        return {
            "dry_run": True,
            "run_id": run_id,
            "input_path": str(input_path),
            "output_path": str(output_path),
            "selected_count": len(selected_requests),
            "already_checkpointed": cached_count,
            "media_cache_ads": len(insights),
            "cases": dry_cases,
        }

    limiter = QuotaLimiter()
    ledger = UsageLedger(ledger_path=ledger_path)
    agent = CampaignAgent(
        client=client,
        model=model,
        fallback_model=fallback_model,
        run_id=run_id,
        limiter=limiter,
        ledger=ledger,
        ledger_path=ledger_path,
        trace_path=trace_path,
        media_insights=insights,
        media_cache_path=media_cache_path,
        enable_tools=enable_tools,
        max_repairs=max_repairs,
        thinking_level=norm_thinking,
    )

    plans_by_case_id: dict[str, dict[str, Any]] = {}
    resumed_count = 0
    executed_count = 0
    repair_count = 0
    failed_cases: list[dict[str, Any]] = []
    pending_requests: list[tuple[int, dict[str, Any], Path]] = []

    for idx, row in enumerate(selected_requests, start=1):
        cid = row["case_id"]
        cp_path = _checkpoint_file(checkpoint_dir, output_stem, cid)
        if resume:
            cp_plan = _load_checkpoint(cp_path, cid)
            if cp_plan is not None:
                plans_by_case_id[cid] = cp_plan
                resumed_count += 1
                continue
        pending_requests.append((idx, row, cp_path))

    total_pending = len(pending_requests)
    print(
        f"[main] resuming {resumed_count} checkpointed, running {total_pending} pending "
        f"(workers={workers}, model={model})",
        file=sys.stderr,
        flush=True,
    )

    def _handle_result(idx: int, cid: str, cp_path: Path, res: dict[str, Any]) -> None:
        nonlocal executed_count, repair_count
        executed_count += 1
        repair_count += int(res.get("repair_attempts", 0))
        model_used = (res.get("models_used") or [model])[-1]
        total_toks = res.get("usage", {}).get("total_tokens", 0)
        latency_ms = res.get("trace_record", {}).get("latency_ms", 0)
        print(
            f"[main] [{executed_count}/{total_pending}] {cid} ok={res['verifier_ok']} "
            f"repairs={res.get('repair_attempts', 0)} model={model_used} "
            f"tokens={total_toks} latency_ms={latency_ms}",
            file=sys.stderr,
            flush=True,
        )
        if res["verifier_ok"]:
            plans_by_case_id[cid] = res["plan"]
            _save_checkpoint(
                cp_path,
                case_id=cid,
                run_id=run_id,
                plan=res["plan"],
                verifier_warnings=res.get("verifier_warnings", []),
            )
        else:
            failed_cases.append(
                {
                    "case_id": cid,
                    "errors": res.get("verifier_errors", []),
                }
            )
            print(
                f"[main] [{idx}/{len(selected_requests)}] {cid} FAILED verification after "
                f"{res.get('repair_attempts', 0)} repairs: {res.get('verifier_errors')}",
                file=sys.stderr,
                flush=True,
            )

    if workers == 1 or len(pending_requests) <= 1:
        for idx, row, cp_path in pending_requests:
            res = agent.solve_case(row, write_trace=True)
            _handle_result(idx, row["case_id"], cp_path, res)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(agent.solve_case, row, write_trace=True): (idx, row["case_id"], cp_path)
                for idx, row, cp_path in pending_requests
            }
            for fut in as_completed(future_map):
                idx, cid, cp_path = future_map[fut]
                res = fut.result()
                _handle_result(idx, cid, cp_path, res)

    if failed_cases:
        raise RuntimeError(
            f"{len(failed_cases)} case(s) failed deterministic verification: "
            + ", ".join(fc["case_id"] for fc in failed_cases[:10])
        )

    write_output_csv(output_path, ordered_case_ids, plans_by_case_id)

    return {
        "dry_run": False,
        "run_id": run_id,
        "model": model,
        "fallback_model": fallback_model,
        "thinking_level": norm_thinking,
        "workers": workers,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "total_rows": len(ordered_case_ids),
        "resumed_from_checkpoint": resumed_count,
        "executed_cases": executed_count,
        "total_repairs": repair_count,
        "ledger_path": str(ledger_path),
        "trace_path": str(trace_path),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Gemini campaign allocation & creative planning agent."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/marketing_requests.csv",
        help="Input requests CSV path (default: dataset/marketing_requests.csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output.csv",
        help="Output CSV path (default: output.csv).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique run_id logged to usage_ledger.jsonl and run_traces.jsonl.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=config.PRIMARY_MODEL,
        help=f"Primary Gemini model (default: {config.PRIMARY_MODEL}).",
    )
    parser.add_argument(
        "--fallback-model",
        type=str,
        default=config.SECONDARY_MODEL,
        help=f"Fallback Gemini model on quota/429 exhaustion (default: {config.SECONDARY_MODEL}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of cases to process.",
    )
    parser.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Optional subset of case_id values (space or comma separated).",
    )
    parser.add_argument(
        "--media-cache",
        type=str,
        default=str(config.MEDIA_INSIGHTS_CACHE_PATH),
        help="Path to cached VLM media_insights.json.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(config.CACHE_DIR / "checkpoints"),
        help="Directory for per-case checkpoints.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing verified per-case checkpoints (default: --resume).",
    )
    parser.add_argument(
        "--enable-tools",
        action="store_true",
        default=False,
        help="Enable optional Gemini function tool declarations for multi-turn drill-down.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Retrieve evidence and build prompts without calling Gemini or writing output.csv.",
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=3,
        help="Maximum Gemini self-repair attempts per case on verifier errors (default: 3).",
    )
    parser.add_argument(
        "--thinking-level",
        type=str,
        choices=["minimal", "low", "medium", "high", "xhigh", "none"],
        default="medium",
        help="Gemini Interactions thinking_level (default: medium; use 'none' to omit).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent worker threads for uncached cases (default: 1).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    input_path = _resolve_repo_path(args.input)
    output_path = _resolve_repo_path(args.output)
    media_cache_path = _resolve_repo_path(args.media_cache)
    checkpoint_dir = _resolve_repo_path(args.checkpoint_dir)
    run_id = args.run_id or _default_run_id()
    case_ids = _parse_case_ids(args.case_ids)

    summary = run_pipeline(
        input_path=input_path,
        output_path=output_path,
        run_id=run_id,
        model=args.model,
        fallback_model=args.fallback_model,
        limit=args.limit,
        case_ids=case_ids,
        media_cache_path=media_cache_path,
        checkpoint_dir=checkpoint_dir,
        resume=args.resume,
        enable_tools=args.enable_tools,
        dry_run=args.dry_run,
        max_repairs=args.max_repairs,
        thinking_level=args.thinking_level,
        workers=args.workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
