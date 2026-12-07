# Test Log

## A. Offline tests (executed — `python -m unittest tests.test_kpis -v`)
Result: **Ran 18 tests — OK (18 pass, 0 fail).** LLM calls are mocked in tests 14–18.

| # | Test input | Expected | Result |
|---|---|---|---|
| 1 | Normal row: spend 1000, imp 10000, clicks 200, conv 10 | CTR 2%, CVR 5%, CPC 5, CPA 100 | PASS |
| 2 | **Zero clicks** (imp 10000, clicks 0) | CTR 0%; CVR, CPC, CPA = N/A | PASS |
| 3 | **Spend but no impressions** (imp 0) | CTR = N/A (no inf/0) | PASS |
| 4 | Clicks but zero conversions | CPA = N/A; CPC and CVR valid | PASS |
| 5 | Zero spend | CPC/CPA = 0 (valid, not N/A) | PASS |
| 6 | Empty DataFrame | Clear "file is empty" error | PASS |
| 7 | Wrong columns (`foo`,`bar`) | Error naming missing columns | PASS |
| 8 | Header-only CSV | Clear error | PASS |
| 9 | Non-numeric spend + negative clicks | Both rows dropped, warning shown | PASS |
| 10 | Sorting with an N/A row | Ascending CPA, N/A last | PASS |
| 11 | Channel KPIs | Uses summed counts, not mean of ratios | PASS |
| 12 | Bundled sample CSV | ≥60 rows, has both edge cases, no `inf` | PASS |
| 13 | LLM payload | Compact, no `NaN`, ≤5 best/worst rows | PASS |
| 14 | Summary > 200 words (mock) | 1 retry then clear error | PASS |
| 15 | Summary ≤ 200 words (mock) | Accepted | PASS |
| 16 | Outline with 4 slides vs 5 slides (mock) | 4 → error, 5 → accepted | PASS |
| 17 | Budget text naming unknown channel (mock) | Rejected; real channel accepted | PASS |
| 18 | Missing API key | Clear `GROQ_API_KEY` message | PASS |

## B. Live-model tests (TO RUN by you with a real GROQ_API_KEY — not run when this project was generated)
Mark PASS/FAIL after checking the output against the pandas tables on screen.

| # | Check | Result |
|---|---|---|
| L1 | Sample CSV → summary ≤200 words, names real campaign IDs | ☐ |
| L2 | Summary quotes best/worst CPA exactly as in table | ☐ |
| L3 | Summary mentions zero-conversion campaigns without inventing a CPA | ☐ |
| L4 | Budget advice cites exact channel figures; no invented ₹ amounts | ☐ |
| L5 | Slide outline has exactly 5 slides | ☐ |
| L6 | Invalid API key → clear error in UI (no crash) | ☐ |
| L7 | Report + slide `.md` downloads open and contain disclaimer | ☐ |

## C. Prompt improvement experiment (ONE change) — TO FILL after running
* **Baseline:** `prompts/archive/executive_summary_v1.txt` (one-line instruction, no N/A rule).
* **Change:** replaced by current `prompts/executive_summary.txt` — adds explicit word target,
  "quote numbers exactly", "mention zero-conversion campaigns (N/A)", and "no new calculations".
* **How to test:** run the sample CSV 3 times with v1 (temporarily copy it over the current file), then
  3 times with the current prompt. Count: (a) summaries >200 words, (b) numbers that differ from the
  pandas table, (c) invented/zero CPA for N/A campaigns.

| Metric (3 runs each) | v1 | current |
|---|---|---|
| Over 200 words | _ / 3 | _ / 3 |
| Misquoted numbers | _ | _ |
| N/A handled correctly | _ / 3 | _ / 3 |

**Honest conclusion:** _write whether it helped, stayed the same, or got worse — report it either way._
