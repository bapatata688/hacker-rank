# Token Usage and Cost Analysis

- **Generated (UTC):** `2026-12-12T20:06:00Z`
- **Model Provider:** `Google Gemini AI Studio` (`google-genai` Interactions API)
- **Pricing Tier:** `Free Tier` (`$0.00` estimated spend)
- **Target Run ID:** `scored_final_v1`
- **Ledger Source:** `C:/Users/Usuario/Projects/hackerrank/hackerrank-orchestrate-december26/code/traces/usage_ledger.jsonl`
- **Requests in Run:** `500` (distinct cases logged in ledger: `500`)

## Overall Run Totals & Per-Request Averages

| Metric | Total | Average per Request (`total / 500`) |
| --- | --- | --- |
| **Model Calls** | 667 | 1.33 |
| **Input Tokens** | 4,857,556 | 9,715.11 |
| **Output Tokens** | 827,606 | 1,655.21 |
| **Thought Tokens** | 2,577,868 | 5,155.74 |
| **Cached Tokens** | 1,176,932 | 2,353.86 |
| **Total Tokens** | 8,263,030 | 16,526.06 |
| **Estimated Cost (USD)** | `$0.00` | `$0.0000` |

## Breakdown by Model

| Provider | Model | Calls | Input Tokens | Output Tokens | Thought Tokens | Cached Tokens | Total Tokens | Latency (ms) | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Google Gemini AI Studio | `gemini-3.1-flash-lite` | 405 | 2,735,154 | 451,531 | 1,283,148 | 1,090,830 | 4,469,833 | 4,776,864.68 | `$0.00` |
| Google Gemini AI Studio | `gemini-3.5-flash-lite` | 261 | 2,118,969 | 375,361 | 1,289,806 | 86,102 | 3,784,136 | 6,188,364.32 | `$0.00` |
| Google Gemini AI Studio | `gemini-3.6-flash` | 1 | 3,433 | 714 | 4,914 | 0 | 9,061 | 25,536.75 | `$0.00` |

## Breakdown by Stage

| Stage | Calls | Input Tokens | Output Tokens | Thought Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `inference` | 500 | 4,234,757 | 635,238 | 2,098,074 | 821,760 | 6,968,069 | `$0.00` |
| `repair` | 167 | 622,799 | 192,368 | 479,794 | 355,172 | 1,294,961 | `$0.00` |

## Separate Media Pre-Analysis Attribution (`media_preanalysis`)

> Logged under a separate asset-caching stage/run and **excluded** from the per-request inference totals above.

- **Media Pre-Analysis Run ID:** `media_preanalysis_full`
- **Distinct Media Assets Logged:** `77`
- **Calls:** 77 | **Input:** 150,145 | **Output:** 27,519 | **Thought:** 0 | **Total Tokens:** 177,664 | **Est. Cost:** `$0.00`

| Model | Calls | Input Tokens | Output Tokens | Thought Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | 57 | 106,007 | 20,047 | 0 | 126,054 | `$0.00` |
| `gemini-3.8-flash` | 20 | 44,138 | 7,472 | 0 | 51,610 | `$0.00` |
