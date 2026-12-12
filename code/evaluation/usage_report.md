# Token Usage and Cost Analysis

- **Generated (UTC):** `2026-12-12T21:17:37Z`
- **Model Provider:** `Google Gemini AI Studio` (`google-genai` Interactions API)
- **Pricing Tier:** `Free Tier` (`$0.00` estimated spend)
- **Target Run ID:** `scored_final_v1`
- **Ledger Source:** `C:/Users/Usuario/Projects/hackerrank/hackerrank-orchestrate-december26/code/traces/usage_ledger.jsonl`
- **Requests in Run:** `500` (distinct cases logged in ledger: `500`)

## Overall Run Totals & Per-Request Averages

| Metric | Total | Average per Request (`total / 500`) |
| --- | --- | --- |
| **Model Calls** | 681 | 1.36 |
| **Input Tokens** | 4,976,258 | 9,952.52 |
| **Output Tokens** | 844,032 | 1,688.06 |
| **Thought Tokens** | 2,589,610 | 5,179.22 |
| **Cached Tokens** | 1,199,204 | 2,398.41 |
| **Total Tokens** | 8,409,900 | 16,819.80 |
| **Estimated Cost (USD)** | `$0.00` | `$0.0000` |

## Breakdown by Model

| Provider | Model | Calls | Input Tokens | Output Tokens | Thought Tokens | Cached Tokens | Total Tokens | Latency (ms) | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Google Gemini AI Studio | `gemini-3.1-flash-lite` | 415 | 2,814,338 | 462,574 | 1,284,922 | 1,113,102 | 4,561,834 | 4,819,666.77 | `$0.00` |
| Google Gemini AI Studio | `gemini-3.5-flash-lite` | 265 | 2,158,487 | 380,744 | 1,299,774 | 86,102 | 3,839,005 | 6,229,982.63 | `$0.00` |
| Google Gemini AI Studio | `gemini-3.6-flash` | 1 | 3,433 | 714 | 4,914 | 0 | 9,061 | 25,536.75 | `$0.00` |

## Breakdown by Stage

| Stage | Calls | Input Tokens | Output Tokens | Thought Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `inference` | 511 | 4,341,765 | 648,261 | 2,109,192 | 837,108 | 7,099,218 | `$0.00` |
| `repair` | 170 | 634,493 | 195,771 | 480,418 | 362,096 | 1,310,682 | `$0.00` |

## Separate Media Pre-Analysis Attribution (`media_preanalysis`)

> Logged under a separate asset-caching stage/run and **excluded** from the per-request inference totals above.

- **Media Pre-Analysis Run ID:** `media_preanalysis_full`
- **Distinct Media Assets Logged:** `77`
- **Calls:** 77 | **Input:** 150,145 | **Output:** 27,519 | **Thought:** 0 | **Total Tokens:** 177,664 | **Est. Cost:** `$0.00`

| Model | Calls | Input Tokens | Output Tokens | Thought Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | 57 | 106,007 | 20,047 | 0 | 126,054 | `$0.00` |
| `gemini-3.8-flash` | 20 | 44,138 | 7,472 | 0 | 51,610 | `$0.00` |
