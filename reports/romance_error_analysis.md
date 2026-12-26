# Romance scams: why "41.5 % recall"? (error analysis, 22.12.2026)

**Short answer:** most of the gap is an evaluation bug, not a model weakness.

## Finding

- The leave-one-scam-family-out test is `scripts/run_jury_evaluation.py`, section 2b. Its romance family has n = 53 messages.
- **28 of those 53 are labelled legit (label 0).** They are ordinary safe messages, not romance chat. `fraud_eval.load_dataset` takes the category from the nearest comment above; the line `# SAFE examples — expanded and more diverse` in `app.py` has no colon, so it was not recognised and these rows kept the romance tag of the section before.
- Section 2b scored every family member as if it were a scam. So legit messages that the model correctly scored low were counted as "missed scams".
- Examples of such "misses": "привет как дела", "завтра урок математики в 9", "встреча в 15:00".
- No other family contains label-0 rows.

## Numbers (same split as section 2b; no tuning)

The re-runs were done on Windows with Python 3.14 and the pinned library versions.

| Unseen-type romance test | Value |
|---|---|
| Committed report (`2_unseen_scam_families.csv`), all 53 rows | 0.415 |
| Re-run, all 53 rows | 0.434 |
| **Re-run, the 25 real romance scams only** | **0.88 (22/25), Wilson 95 % CI 0.70–0.96** |
| Legit rows in that set wrongly flagged | 3.6 % (1/28) |

- The re-run differs from the committed report (0.434 vs 0.415). *Corrected later on 22.12.2026:* this is not Python 3.14 drift, because Python 3.12.10 gives the same 0.434. The likely cause is the 6th model, added after the October report.
- In group 5-fold CV, other scam families are caught at 0.964 and the false-alarm rate is 2.4 %. The romance CV figure of 0.472 has the same bug, so it is not reported here.

## What is still genuinely weak

- Romance scams rarely use the urgency, secrecy, threat or reward words the rules look for:
  - keyword hit rate is 11 % for romance vs 50 % for other scams (legit: 8 %);
  - so detection relies on the text models.
- Only 7 romance messages are Kazakh, and n = 25 scams overall is small. Real collected romance messages (`eval/real_world/`) are the next step.

## Change made

- Section 2b now evaluates scams only, by adding `& (y == 1)`.
- `scripts/analyze_romance_errors.py` reproduces the analysis.
- The evaluation was re-run on Python 3.12.10 the same day: [`jury_evaluation_2026-12-22/REPORT_RU.md`](jury_evaluation_2026-12-22/REPORT_RU.md). The October snapshot keeps its 41.5 % with a correction note.
