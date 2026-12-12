# "Are the Campaigns Working?" — Agent & Evaluator Solution

End-to-end marketing budget allocation agent, multimodal creative cache, deterministic verifier, and automated evaluator built for the HackerRank Orchestrate December 2026 challenge using the Google Gemini AI Studio Free Tier (`google-genai >= 3.8.0` Interactions API).

---

## 1. Directory Layout (`code/`)

```text
code/
├── main.py                     # CLI entry point to run the agent and generate output.csv
├── requirements.txt            # Python dependencies (google-genai, pydantic, pytest, python-dotenv)
├── README.md                   # Setup, reproduction, architecture, and reproducibility notes
├── src/
│   ├── __init__.py
│   ├── config.py               # Paths, free-tier Gemini model constants, RPM/TPM/RPD defaults
│   ├── data_tools.py           # Read-only SQLite/CSV/brief loader enforcing <= as_of cutoffs
│   ├── quota_tracker.py        # Thread-safe QuotaLimiter, exponential backoff, UsageLedger
│   ├── media_cache.py          # Persistent per-asset multimodal cache (code/cache/media_insights.json)
│   ├── creative_analyzer.py    # Gemini VLM pre-analysis for images, carousels, and .mp4 videos
│   ├── prompts.py              # System instructions, case prompt builder, and strict JSON schema
│   ├── verifier.py             # Deterministic plan verifier + targeted repair feedback builder
│   └── agent.py                # 1-call-per-case fast path + optional tool fallback + repair loop
├── evaluation/
│   ├── main.py                 # Evaluator CLI (--mode sample | --mode scored)
│   ├── evaluation.md           # 500 per-case verdicts (Evidence, Reasoning, Decision)
│   └── usage_report.md         # Token/call/cost breakdown strictly filtered to final run_id
└── tests/                      # Unit & integration tests (pytest code/tests/)
```

---

## 2. Environment Setup

Requires Python 3.11+ and a Google Gemini AI Studio API key (`GEMINI_API_KEY` or `GOOGLE_API_KEY`). Keep credentials out of version control and submission archives.

### Option A: Using `uv` (recommended)

```bash
uv venv code/.venv
# Windows PowerShell:
code\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source code/.venv/bin/activate

uv pip install -r code/requirements.txt
```

### Option B: Using standard `python -m venv`

```bash
python -m venv code/.venv
# Windows PowerShell:
code\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source code/.venv/bin/activate

pip install -r code/requirements.txt
```

Set your Gemini API key in the environment (or in a git-ignored `.env` at the repository root):

```bash
# Windows PowerShell:
$env:GEMINI_API_KEY="your-gemini-ai-studio-key"
# macOS / Linux:
# export GEMINI_API_KEY="your-gemini-ai-studio-key"
```

---

## 3. Single Commands to Reproduce `output.csv` and Evaluator Reports

Run all commands from the **repository root**:

### Reproduce `output.csv` (500 scored requests)

```bash
python code/main.py
```

*(By default this reads `dataset/marketing_requests.csv`, pre-analyzes/loads cached creative insights in `code/cache/media_insights.json`, checkpoints per `case_id`, writes `code/traces/run_traces.jsonl` and `code/traces/usage_ledger.jsonl`, and outputs UTF-8 LF `output.csv` at the repository root.)*

### Reproduce Evaluator Reports (`evaluation.md` & `usage_report.md`)

```bash
python code/evaluation/main.py --mode scored --input dataset/marketing_requests.csv --output output.csv
```

Optional flags for scored evaluation:
- `--run-id <id>`: Pin evaluation and `usage_report.md` to a specific inference `run_id` (otherwise auto-detects the latest inference `run_id` from `code/traces/`).
- `--llm-judge-sample <N>`: Optionally run a bounded Gemini Free-Tier semantic spot audit on `N` sampled cases (`default: 0`, so deterministic evaluation consumes `0` extra RPD).

### Validate on the 37 Sample Requests (Development Verification)

```bash
python code/main.py --input dataset/sample_marketing_requests.csv --output code/cache/sample_pred.csv
python code/evaluation/main.py --mode sample --pred code/cache/sample_pred.csv --gold dataset/sample_output.csv
```

### Run Automated Unit & Integration Tests

```bash
pytest code/tests/
```

---

## 4. Architecture & Design Highlights

### 4.1 `as_of`-Enforced Ground-Truth Evidence Engine (`code/src/data_tools.py`)
- Opens all 8 SQLite databases (`dataset/*.sqlite`) in read-only URI mode (`?mode=ro`) and never accesses `dataset/sample_output.csv` during inference.
- Enforces `delivery_date <= as_of`, `reported_on <= as_of`, and `effective_on <= as_of` across every query.
- Resolves multi-date snapshots in `outcome_reports` and `secondary_reports` by taking the latest `reported_on <= as_of` per `(delivery_id, event)` / `(delivery_id, metric)`, filtering qualifying outcomes strictly on `stage == 'outcome' AND event == success_event`, and exposing `measurement_definition` (`partial_window` vs reconciled `confirmed` vs `pending`).
- Evaluates secondary limit operators (`<=` and `>=`) using exact `Fraction(numerator * 100, denominator)` arithmetic to prevent floating-point boundary misclassifications.
- Splits `\n`-delimited carousel `media_path` entries and explicitly retrieves any `delivery_XXXX` IDs cited in `question` plus same-campaign `peer` deliveries (`<= as_of`).

### 4.2 Multimodal Creative Caching (`code/src/media_cache.py`, `code/src/creative_analyzer.py`)
- Across all 537 requests, there are 221 total ads (`8` text-only, `213` media-backed) referencing 88 unique media files (60 `.jpg` including 6 multi-image carousels, plus 28 `.mp4` videos up to 53.94s), deduplicated into **80 unique media groups** cached in `code/cache/media_insights.json` (`77` uncached VLM calls logged under `media_preanalysis_full` — `57` on `gemini-3.5-flash-lite`, `20` on `gemini-3.8-flash` — plus `3` groups already cached from earlier smoke runs `media_smoke_1` (1) and `media_lite_test` (2)).
- Rather than re-uploading or re-analyzing media 500 times, `creative_analyzer.py` deduplicates by `(media_paths, ad_copy, cta, brand)` and analyzes each unique visual asset **once** via Gemini VLM (`client.interactions.create` with inline base64 images for `.jpg`/carousels and `client.files.upload` + `ACTIVE` polling + `client.files.delete` for `.mp4`), persisting structured visual tags, copy/CTA cues, and timestamped scene breakdowns to `code/cache/media_insights.json`.
- During case inference, cached visual insights are injected directly alongside `video_segment_metrics` (`MM:SS–MM:SS[.d]`) for exact creative recommendations.

### 4.3 A/B Comparison Handling
- **Completed comparisons (`ab_tests.sqlite`, `reported_on <= as_of`)**: Multi-delivery arms are pooled via `_pool_deliveries()` while **strictly preserving unsettled statuses** (`pending` when `count` or `numerator` is `None`; `unavailable` when missing or `denominator == 0`). Unsettled values are never coerced to `0`. The agent reports per-arm primary/secondary metrics, limit pass/fail, and confounding vs isolated creative variables.
- **Proposed A/B tests**: When a request asks what to test next or supplies arm prices / setup fees / result deadlines, the agent emits a structured `status: "proposed"` comparison with `arms`, `varied`, `held_fixed`, `decision_rule`, `estimated_cost_usd`, `available_for_test_usd` (`== unallocated_budget_usd`), `fits_budget`, and `fits_deadline` (only when a test-result deadline is specified).

### 4.4 1-Call-Per-Case Fast Path & Deterministic Verifier (`code/src/agent.py`, `code/src/verifier.py`)
- Defaults to a **1-call-per-case fast path** using `client.interactions.create` with the pre-assembled `get_case_evidence()` bundle, cached creative insights, and strict `response_format` JSON schema. Optional multi-turn tool calls (`previous_interaction_id`) are reserved only for explicit drill-downs.
- Before any result is checkpointed or written to `output.csv`, `verifier.py` enforces hard deterministic invariants:
  - Valid 8-column schema, compact JSON arrays, non-empty `rationale`.
  - Every funded placement has `eligible == 1`, `ad_source == 'campaign'`, `allocation_usd > 0`, `remaining_capacity != 0`, respects `effective_max_spend_usd` and request-stated shared caps, satisfies `secondary.meets_limit == True` (or combined rollout rules when explicitly specified in `question`), and satisfies `abs(sum(allocations) + unallocated_budget_usd - budget_usd) <= 1e-6`.
  - Every `evidence_refs_json[].source_id` exists in the `<= as_of` evidence bundle.
- Violations trigger targeted Gemini self-repair (`stage="repair"`, up to 3 retries) with exact error diagnostics—never manual post-processing of `output.csv`.

### 4.5 Evaluator & Usage Report Design (`code/evaluation/main.py`)
- **Sample mode (`--mode sample`)**: Runs the full deterministic audit AND checks exact allocation, scope, unallocated budget, `meets_limit`, `primary.value`, comparison, feasibility, and creative parity against `dataset/sample_output.csv`. Exits non-zero if any critical compliance check fails.
- **Scored mode (`--mode scored`)**: Audits all 500 rows of `output.csv` against `data_tools.get_case_evidence()` (never reading `sample_output.csv`) across three dimensions:
  1. **Evidence**: Valid schema, `<= as_of` source IDs (detecting post-cutoff leaks or fabricated IDs), and `run_traces.jsonl` confirmation.
  2. **Reasoning**: `decision_metrics_json` reconciliation (`primary.value`, `secondary.value`, `meets_limit`, statuses), `ab_tests` and test-feasibility arithmetic, and valid creative references.
  3. **Decision**: Eligibility, `ad_source == 'campaign'`, spend/shared caps, `remaining_capacity`, secondary limit adherence, and budget conservation.
- Writes `code/evaluation/evaluation.md` (summary metrics + 500 per-case verdicts) and `code/evaluation/usage_report.md` using `quota_tracker.summarize_usage()` strictly filtered to the target `run_id` (plus separate `media_preanalysis` attribution when present).

---

## 5. Free-Tier Gemini Quota & Nondeterminism Notes

- **Free-Tier Quotas ($0.00 spend)**: `config.py` defines default model tiers (`gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.5-flash-lite`) overridable via CLI flags (`--model`, `--fallback-model`) or environment variables. For the submitted `scored_final_v1` 500-case run reported in `evaluation/usage_report.md`, execution used the free-tier Flash chain **`gemini-3.1-flash-lite`** (`415` calls), **`gemini-3.5-flash-lite`** (`265` calls), and **`gemini-3.6-flash`** (`1` call) — `681` total calls (`511` inference + `170` repair), `8,409,900` total tokens, `$0.00` estimated spend — alongside VLM media pre-analysis on `gemini-3.5-flash-lite` (`57` calls) and `gemini-3.8-flash` (`20` calls). `QuotaLimiter` enforces a thread-safe 60-second sliding-window RPM/TPM cap with `0.9` safety margin, and `call_with_retry` applies exponential backoff + jitter on `429 RESOURCE_EXHAUSTED` and transient `5xx` errors. Daily RPD quotas reset at midnight Pacific Time (`08:00 UTC` in PST).
- **Resumability**: Per-asset media caching (`code/cache/media_insights.json`) and per-`case_id` inference checkpoints prevent duplicate API spend if a run is paused and resumed.
- **Nondeterminism**: Even with strict `response_format` JSON schemas and deterministic post-generation verification, Gemini outputs can vary slightly across runs in natural-language fields (`rationale`, `evidence_refs_json[].detail`, `creative_recommendations_json[].proposed_change`, and `comparisons_json[].finding`) and occasionally in tie-breaking between equally ranked eligible placements. Deterministic checks in `verifier.py` and `evaluation/main.py` guarantee that quantitative metrics, eligibility, caps, secondary limits, and budget reconciliation remain invariant across runs.
