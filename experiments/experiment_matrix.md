# 实验矩阵

| ID | Phase | 方法 | 状态 | 脚本 |
|---|---|---|---|---|
| E01 | 0/1 | Direct LLM | 完成 EM=11.72%（N=128） | `scripts/05_run_baseline.sh direct` |
| E02 | 0/1 | Naive RAG | 完成 EM=32.03%（N=128） | `scripts/05_run_baseline.sh rag` |
| E03 | 0/1 | Search-R1 (w/o RL) | 完成 EM=33.59%（官方 Harness，N=128） | `scripts/05_run_e03.sh` |
| Smoke | 0 | GRPO 5-step | 待跑 | `scripts/06_run_smoke_grpo.sh` |
| Smoke-G | 0 | GiGPO 5-step | 可选 | `scripts/06b_run_smoke_gigpo.sh` |
| E04 | 1 | Search-R1 + GRPO | 进行中/已有 ckpt 评测 | `scripts/06_run_e04.sh`（细则 `method_e03_e04.md`） |
| E05 | 2.1 | Similarity GiGPO | 方案已编码，待修脚本后开训 | `scripts/phase1_train_gigpo.sh`（细则 **`method_e05.md`**） |
| E07–E10 | 2.2 | Evidence Reward | 未开始 | TBD |
| E11–E14 | 3 | Retrieval variants | 未开始 | TBD |
