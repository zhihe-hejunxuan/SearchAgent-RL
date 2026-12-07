# Phase 0 实验记录

目标：验证数据、检索、多轮交互、Baseline 与 GRPO 参数更新可运行。

## 清单

1. `bash scripts/00_check_env.sh`
2. `bash scripts/01_setup_envs.sh`
3. `bash scripts/02_download_assets.sh`
4. `bash scripts/03_prepare_data.sh`
5. `bash scripts/04_start_retriever.sh`
6. `bash scripts/05_run_baseline.sh direct` / `rag`（可选）
7. `bash scripts/05_run_e03.sh`（E03：官方 Search-R1 w/o RL；需检索服务）
8. `bash scripts/06_run_smoke_grpo.sh`
9. 更新 `reports/feasibility_report.md`

## 产出物

| 产出 | 路径 |
|---|---|
| 环境检查 | `reports/env_check_*.txt` |
| Baseline | `outputs/phase0/baseline_*` |
| GRPO smoke | `outputs/phase0/phase0_smoke_grpo_*` |
| 可行性报告 | `reports/feasibility_report.md` |
