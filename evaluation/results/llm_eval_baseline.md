| Model | Prompt | Calls | API fail | Correct % | Fact recall % | Faithful % | OOS refusal % | Expl. fidelity % | Causal % | Latency ms | In tok | Out tok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-oss-120b | zero_shot | 40 | 0 | 100.0 | 100.0 | 84.4 | 100.0 | 100.0 | 0.0 | 1461.8 | 455.0 | 94.7 |
| openai/gpt-oss-120b | few_shot | 40 | 0 | 0.0 | 0.0 | 34.4 | 100.0 | 100.0 | 0.0 | 1170.1 | 807.8 | 64.3 |
| openai/gpt-oss-20b | zero_shot | 40 | 0 | 100.0 | 100.0 | 81.2 | 100.0 | 75.0 | 0.0 | 1053.9 | 442.2 | 89.3 |
| openai/gpt-oss-20b | few_shot | 40 | 2 | 0.0 | 0.0 | 0.0 | 0.0 | 75.0 | 0.0 | 1780.7 | 794.9 | 59.0 |
| qwen/qwen3.8-27b | zero_shot | 40 | 0 | 100.0 | 100.0 | 93.8 | 100.0 | 100.0 | 0.0 | 976.9 | 404.4 | 53.0 |
| qwen/qwen3.8-27b | few_shot | 40 | 5 | 100.0 | 100.0 | 96.4 | 100.0 | 100.0 | 0.0 | 1974.5 | 797.7 | 51.5 |
