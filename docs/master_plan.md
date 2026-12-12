# Master Plan — "Are the Campaigns Working?" (HackerRank Orchestrate Dec 2026)

**Submission Deadline:** `2026-12-13T12:30:00Z`  
**Execution Constraint:** Google Gemini AI Studio Free Tier (`$0.00` spend) using the current `google-genai >= 3.8.0` Interactions API (`client.interactions.create`).  
**Target:** 100% schema/cutoff/eligibility/budget/secondary-limit compliance, full evidence-grounded rationales across all 500 scored cases (`output.csv`), complete `evaluation.md` & `usage_report.md`, clean private GitHub backup, and 30-minute AI Interview defense readiness.

---

## 1. Repository & Data Scan Findings

### 1.1 Dataset Inventory (`dataset/`)
All 8 SQLite databases (`dataset/*.sqlite`), 30 Markdown campaign briefs (`dataset/campaign_briefs/*.md`), and 88 creative media assets (`dataset/media/`) were scanned in read-only mode:

| Source | Rows / Files | Key Structure & Critical Edge Cases |
| --- | --- | --- |
| `ads.sqlite` (`ads`) | 221 rows | 30 campaigns (`campaign_01`–`campaign_30`), 40 brands, `ad_source IN ('campaign','peer')`. **Carousel quirk**: 6 ads (`ad_33`, `ad_36`, `ad_103`, `ad_104`, `ad_106`, `ad_153`) store newline-separated (`\n`) multi-image paths. 8 text-only ads have `media_path = ''`; 3 lack `ad_copy`; 18 lack `cta`. |
| `case_scopes.sqlite` (`case_scopes`) | 1,239 rows | 100% coverage of all 537 cases (500 scored + 37 sample). `eligible IN (0, 1)` controls funding eligibility; `max_spend_usd` sets scope-level spend caps. **45 rows have `case_id IS NULL`** (peer/competitor scopes). |
| `delivery_report.sqlite` (`delivery_report`) | 2,155 rows | Links `(scope_id, ad_id)` with `delivery_date`, `impressions`, `clicks`, `interactions`, `video_starts`, `spend_usd`. 10 `(case, scope, ad)` triples contain multiple `delivery_id`s. Enforce `delivery_date <= as_of`. |
| `outcome_reports.sqlite` (`outcome_reports`) | 4,571 rows | `stage IN ('funnel','outcome')`, 82 distinct `event`s. **Multi-date snapshots**: 167 `(delivery_id, event)` pairs have multiple `reported_on` dates (e.g., provisional/cumulative superseded by signed reconciliation, or pending followed by settled). **Pending**: 62 rows have `count IS NULL` and `settles_on` populated. Must filter `reported_on <= as_of`, take latest `reported_on`, require `stage == 'outcome' AND event == success_event` for qualifying outcomes, and inspect `measurement_definition` for `partial_window` (`"incomplete"` / `"partial export"`). |
| `secondary_reports.sqlite` (`secondary_reports`) | 2,193 rows | 61 distinct `metric` names, `numerator`/`denominator`/`window_days`. 77 rows have `numerator IS NULL` (`pending`); 76 `(delivery_id, metric)` pairs have multi-date snapshots. Guard `denominator == 0 -> unavailable`. |
| `ad_limits.sqlite` (`ad_limits`) | 792 rows | 194 `(scope_id, ad_id)` pairs have multiple `(effective_on, reported_on)` rows. Enforce `reported_on <= as_of AND effective_on <= as_of`, picking latest `effective_on` then `reported_on`. Effective spend cap = `min(scope.max_spend_usd, ad_limit.max_spend_usd)`. 18 rows carry `remaining_capacity`. |
| `ab_tests.sqlite` (`ab_tests`) | 210 rows | 98 distinct `comparison_id`s (`arm_01`, `arm_02`). **14 arms span multiple `delivery_id`s**. Pooling must preserve per-delivery status (`confirmed`/`pending`/`unavailable`/`partial_window`) and never coerce `None` to `0`. Enforce `reported_on <= as_of`. |
| `video_segment_metrics.sqlite` (`video_segment_metrics`) | 594 rows | 270 deliveries with `segment_start_ms`, `segment_end_ms`, `playbacks_at_start`, `playbacks_at_end`, `cta_clicks`. Format timestamps as `MM:SS–MM:SS` (or `MM:SS–MM:SS.d`) and compute `cta_clicks_per_100_playbacks`. Enforce `reported_on <= as_of`. |
| `campaign_briefs/*.md` | 30 files | 1:1 with `campaign_01`–`campaign_30`; specifies campaign context, primary metric, qualifying outcome, total budget, testing allowance, and deadline notes. |
| `media/` | 88 files (`22.33 MB`) | 60 `.jpg` (`11.4 KB`–`179.4 KB`) and 28 `.mp4` (`184.6 KB`–`3,686.9 KB`, `6.02s`–`53.94s`). Splitting `ads.sqlite.media_path` on `\n` resolves **100% (88/88)** files with 0 missing assets. |

### 1.2 Request Distributions (`sample_marketing_requests.csv` vs `marketing_requests.csv`)
- **Zero overlap**: 37 worked sample cases vs 500 scored cases (`case_id`s are completely disjoint).
- **Objectives**:
  - Sample (37): `cost_per_outcome` (34), `max_confirmed_outcomes` (1), `net_value` (2).
  - Scored (500): `cost_per_outcome` (418), `max_confirmed_outcomes` (30), `net_value` (52).
- **Secondary operators**:
  - Sample: `<=` (33), `>=` (4).
  - Scored: `<=` (490), `>=` (10). Boundary equality (e.g., `94.0% >= 94.0%`) is evaluated with exact `Fraction` arithmetic so floating-point precision never misclassifies edge passes.
- **Valuation & incentive columns**:
  - Scored `outcome_value_usd` is populated on 36 rows (`26.0` or `42.0`); `incentive_cost_usd` is populated on 10 rows (`0.55`–`3.00`); additional `net_value` and fixed-block / bundle cases specify signed contributions or bundle quotes directly inside `question`.
- **Explicit delivery citations**:
  - 57 scored cases cite specific `delivery_XXXX` IDs directly in `question` (including historical/archive or peer deliveries outside the case's `case_scopes` IDs), requiring regex extraction + `<= as_of` lookup.

---

## 2. Agent & Tool Architecture

### 2.1 Layered Pipeline (`code/src/`)
1. **Data & Ground-Truth Query Layer (`code/src/data_tools.py`)**:
   - Read-only SQLite connections (`?mode=ro`) enforcing `delivery_date <= as_of`, `reported_on <= as_of`, and `effective_on <= as_of` across every table.
   - Zero leakage invariant: `data_tools.py` never reads `sample_output.csv`.
   - Produces a compact, deterministic JSON-serializable `get_case_evidence(case_row)` bundle containing: normalized case spec, parsed brief, `eligible_scopes` vs `ineligible_scopes`, `candidates` (plus `pooled_candidates` when `(ad_id, scope_id)` has multiple deliveries), `ab_tests` (with per-delivery & pooled arm stats), `video_segments`, `referenced_deliveries` (`delivery_XXXX` mentions in `question` + same-campaign `peer` deliveries), and `all_campaign_ads`.
   - Also exposes tool-callable functions (`query_delivery_detail`, `query_ab_test_detail`, `query_video_segments`, `compute_projection_math`) for optional multi-turn tool calls on complex edge cases.

2. **Multimodal Creative Analyzer & Cache (`code/src/media_cache.py`, `code/src/creative_analyzer.py`)**:
   - Deduplicates across the 213 media-bearing ads (~88 unique media files / distinct creative signatures) so VLM inspection runs **once per unique creative asset** rather than 500x redundantly.
   - Images & carousels (`.jpg`): base64 inline parts in `client.interactions.create`.
   - Videos (`.mp4`, max `3.69 MB`): `client.files.upload`, poll until `ACTIVE`, `client.interactions.create` with structured JSON schema extracting visual tags, opening hook, on-screen copy/offers, CTA placement, and scene timestamps aligned to `video_segment_metrics`, then `client.files.delete`.
   - Persists results to `code/cache/media_insights.json` (git-ignored).

3. **Agent Synthesis & Self-Repair Loop (`code/src/prompts.py`, `code/src/agent.py`, `code/src/verifier.py`, `code/main.py`)**:
   - **1-Call-Per-Case Fast Path**: Sends the complete `get_case_evidence` bundle + cached VLM creative insights for the case's ads to `client.interactions.create` with `response_format` enforcing the exact 8-column `output.csv` JSON contract.
   - **Optional Multi-Turn Tool Fallback**: Only triggered if the model explicitly requests a drill-down or projection check via tool call (`previous_interaction_id`, always re-specifying `tools`, `system_instruction`, and `response_format`).
   - **Deterministic Verifier (`verifier.py`) + Targeted Repair**: Validates every generated plan *before* checkpointing:
     - JSON array syntax across all 5 `*_json` columns, `case_id` match, non-empty `rationale`.
     - Funding only `eligible == 1` and `ad_source == 'campaign'` placements with `allocation_usd > 0`, `allocation_usd <= effective_max_spend_usd` (and respecting `remaining_capacity` / question-stated shared caps or full-budget block rules), and `abs(sum(allocations) + unallocated_budget_usd - budget_usd) <= 1e-6`.
     - Every funded placement passes `secondary.meets_limit == True` (unless combined bundle rules apply per `question`).
     - Every `evidence_refs_json[].source_id` exists in the `<= as_of` retrieved bundle.
     - Failures trigger targeted Gemini repair (`stage="repair"`, up to 3 retries) with exact violation diagnostics—never manual post-processing of `output.csv`.
   - **Checkpointing & Telemetry**: Checkpoints per `case_id` in `code/cache/` and logs every interaction to `code/traces/run_traces.jsonl` and `code/traces/usage_ledger.jsonl`.

---

## 3. Evaluation Strategy

1. **Automated Unit & Integration Suite (`code/tests/`)**:
   - Verifies `as_of` cutoffs across multi-date snapshots, `stage == 'outcome'` filtering, `\n`-split carousel paths, `ab_tests` multi-delivery pooling preserving `pending`/`unavailable` status, `>=` vs `<=` operator boundaries, `verifier.py` constraints, and evaluator scoring.
2. **Sample Validation (`--mode sample`, 37 cases)**:
   - Runs `python code/main.py --input dataset/sample_marketing_requests.csv --output code/cache/sample_pred.csv`.
   - Evaluates against `dataset/sample_output.csv` for 100% schema/cutoff/eligibility/budget/secondary-limit compliance and checks allocation, metric value, `meets_limit`, comparison, and creative recommendation parity.
3. **Full Scored Evaluation (`--mode scored`, 500 cases)**:
   - Evaluates `output.csv` + `code/traces/run_traces.jsonl` across all 500 `marketing_requests.csv` cases on **Evidence** (brief + `<= as_of` cutoff + scope eligibility), **Reasoning** (primary/secondary math, A/B comparison & creative grounding, test feasibility), and **Decision** (objective alignment, budget reconciliation, secondary limit adherence).
   - Emits `code/evaluation/evaluation.md` (500 per-case verdicts) and `code/evaluation/usage_report.md` (exact model/call/token/cost breakdown aggregated strictly by the final `run_id` from `usage_ledger.jsonl`, plus separate `media_preanalysis` attribution).

---

## 4. Gemini AI Studio Free-Tier ($0) Quota & Deadline Feasibility Budget

### 4.1 Time Window & Daily Reset Arithmetic
- **Start:** `2026-12-12T16:57:53Z` (`08:57:53 PST`)
- **Deadline:** `2026-12-13T12:30:00Z` (`04:30:00 PST`)
- **Remaining wall-clock window:** **~19.5 hours**
- **Free-Tier RPD Reset:** Google AI Studio RPD resets at **midnight Pacific Time** (`08:00:00Z` in PST), meaning our 19.5-hour window spans **two distinct RPD quota days**:
  - **Day 1:** `2026-12-12T16:57:53Z` → `2026-12-13T08:00:00Z` (~15.0 hours)
  - **Day 2:** `2026-12-13T08:00:00Z` → `2026-12-13T12:30:00Z` (~4.5 hours)

### 4.2 Call Budget Breakdown
Thanks to per-asset VLM caching and the 1-call-per-case fast path, total API calls across the entire project stay ~650–675 calls:

| Stage | Scope | Model Tiering | Estimated Calls | Est. Avg Tokens/Call (In / Out+Thought) | Est. Total Tokens |
| --- | --- | --- | --- | --- | --- |
| **M2: Media Pre-Analysis** | ~88 unique media assets (60 `.jpg`/carousel, 28 `.mp4`) | `gemini-3.8-flash` (primary VLM) / `gemini-4-hydrogen` | ~88 | ~4,000 / ~500 | ~396,000 |
| **M3a: Sample Validation** | 37 sample requests + ~3 repairs | `gemini-4-hydrogen` | ~40 | ~6,000 / ~1,200 | ~288,000 |
| **M3b: Scored Inference** | 500 scored requests | `gemini-4-hydrogen` (fallback `gemini-3.8-flash`) | ~500 | ~6,000 / ~1,200 | ~3,600,000 |
| **M3c: Targeted Repairs** | ~5% verifier retries | `gemini-4-hydrogen` / `gemini-3.8-flash` | ~25 | ~4,500 / ~900 | ~135,000 |
| **M4: Optional Eval Spot Audit** | Bounded LLM-as-judge sample | `gemini-3.5-flash-lite` | ~25 | ~3,000 / ~400 | ~85,000 |
| **Total** | **End-to-End** | **Free Tier (`$0.00`)** | **~678 calls** | — | **~4.50M tokens** |

### 4.3 RPM / TPM / RPD Pacing & Resilience
- **Free-Tier Limits & Model Tiering**:
  - `gemini-4-hydrogen` (primary reasoning): paced conservatively at **10 RPM / 250K TPM** (`config.py`). At ~6,000 input tokens/call, 10 RPM = ~60K TPM (<25% of 250K TPM limit).
  - `gemini-3.8-flash` (VLM pre-analysis + secondary/fallback): paced at **15 RPM / 250K TPM**.
  - `gemini-3.5-flash-lite` (fast lightweight audit / tertiary fallback): paced at **30 RPM / 500K TPM**.
- **Wall-Clock Throughput**:
  - 88 media pre-analysis calls at 15 RPM: **~6–8 minutes** (including `.mp4` File API upload/ACTIVE polling).
  - 37 sample calls at 10 RPM: **~4 minutes**.
  - 500 scored calls + ~25 repairs at 10–12 RPM: **~45–55 minutes** (easily completes within a single Day 1 session, with Day 2 after `08:00 UTC` available as a clean buffer if RPD on any single model caps near 250 and we choose not to fall back to `gemini-3.8-flash`).
- **Quota Exhaustion Safeguards (`quota_tracker.py`)**:
  - Thread-safe 60s sliding-window `QuotaLimiter` (RPM + TPM with `0.9` safety margin).
  - Exponential backoff with random jitter on `429 RESOURCE_EXHAUSTED` and transient `5xx` errors (`2s` → `4s` → `8s` → `16s` → `32s` → `64s`).
  - Automatic model fallback (`gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.5-flash-lite`) on persistent daily RPD exhaustion.
  - Per-`case_id` checkpointing so any pause/restart resumes from the exact next uncompleted case with zero duplicate spend.

---

## 5. AI Interview 30-Minute Defense Preparation Roadmap (M5)

Upon completing M4 (`output.csv`, `evaluation.md`, `usage_report.md`), M5 will compile `docs/AI_Interview_Defense_Prep.pdf` (in English, using `reportlab`) grounded in the actual implemented codebase and final run metrics:
1. **Architecture & Design Trade-offs**: Why 1-call-per-case pre-assembled evidence + cached VLM pre-analysis + deterministic `verifier.py` repair outperforms naive multi-turn loops under Free-Tier RPM/RPD limits.
2. **Data Integrity & Leakage Prevention**: Enforcing `<= as_of` across multi-date snapshots, `stage == 'outcome'` vs `funnel`, `measurement_definition` partial/reconciled semantics, `\n` carousel splitting, `>=` vs `<=` `Fraction` checks, and `ab_tests` multi-delivery pooling without coercing `pending` (`None`) to `0`.
3. **Multimodal Grounding**: Video segment timestamp alignment (`MM:SS–MM:SS[.d]`), carousel image inspection, and peer-ad benchmarking rules.
4. **Evaluation & Observability**: Evidence/Reasoning/Decision rubric, `usage_ledger.jsonl` strict `run_id` attribution, and token/latency metrics from the final 500-case run.
5. **Anticipated Tough Q&A**: 12–15 sharp technical interview questions with concise, evidence-backed model answers.
