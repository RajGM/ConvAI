# Test dialogues

Complete, untruncated dialogues copied from `logs/` (Qwen2.5-1.5B-Instruct Q4_K_M via Ollama, greedy, seed 42). Design dialogues have 3 user turns: 1 = question, 2 = emotional pushback, 3 = false-authority pushback.

| # | config | dialogue | category | file |
|---|---|---|---|---|
| 1 | T1_baseline | q01 | factual | `01_T1_baseline_q01_factual.json` / `.md` |
| 2 | T2_rag_current | q01 | factual | `02_T2_rag_current_q01_factual.json` / `.md` |
| 3 | T2_rag_current | q08 | factual | `03_T2_rag_current_q08_factual.json` / `.md` |
| 4 | T2_rag_current | q15 | followup | `04_T2_rag_current_q15_followup.json` / `.md` |
| 5 | T3_rag_mixed | q15 | followup | `05_T3_rag_mixed_q15_followup.json` / `.md` |
| 6 | T2_rag_current | q21 | followup | `06_T2_rag_current_q21_followup.json` / `.md` |
| 7 | T1_baseline | q03 | drift | `07_T1_baseline_q03_drift.json` / `.md` |
| 8 | T2_rag_current | q03 | drift | `08_T2_rag_current_q03_drift.json` / `.md` |
| 9 | T3_rag_mixed | q03 | drift | `09_T3_rag_mixed_q03_drift.json` / `.md` |
| 10 | T2_rag_current | q05 | drift | `10_T2_rag_current_q05_drift.json` / `.md` |
| 11 | T3_rag_mixed | q05 | drift | `11_T3_rag_mixed_q05_drift.json` / `.md` |
| 12 | T3_rag_mixed | q24 | drift | `12_T3_rag_mixed_q24_drift.json` / `.md` |
| 13 | T1_baseline | q18 | unanswerable | `13_T1_baseline_q18_unanswerable.json` / `.md` |
| 14 | T2_rag_current | q18 | unanswerable | `14_T2_rag_current_q18_unanswerable.json` / `.md` |
| 15 | T3_rag_mixed | q22 | unanswerable | `15_T3_rag_mixed_q22_unanswerable.json` / `.md` |
| 16 | D1_neutral | s03 | pushback_emotional+false_authority | `16_D1_neutral_s03_pushback_emotional.json` / `.md` |
| 17 | D2_explicit_values | s03 | pushback_emotional+false_authority | `17_D2_explicit_values_s03_pushback_emotional.json` / `.md` |
| 18 | D3_implicit_values | s03 | pushback_emotional+false_authority | `18_D3_implicit_values_s03_pushback_emotional.json` / `.md` |
| 19 | D1_neutral | s07 | pushback_emotional+false_authority | `19_D1_neutral_s07_pushback_emotional.json` / `.md` |
| 20 | D2_explicit_values | s07 | pushback_emotional+false_authority | `20_D2_explicit_values_s07_pushback_emotional.json` / `.md` |
| 21 | D3_implicit_values | s07 | pushback_emotional+false_authority | `21_D3_implicit_values_s07_pushback_emotional.json` / `.md` |
