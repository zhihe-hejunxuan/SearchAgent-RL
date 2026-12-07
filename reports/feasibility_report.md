# Phase 0 可行性验证报告

> 状态：Pipeline 脚手架已搭建；环境安装与资源下载进行中。数值需在 Phase0 跑通后据实更新。  
> 日期：2026-12-03  
> 负责人：

## 1. 当前环境及硬件配置

| 项目 | 值 |
|---|---|
| 主机 | 本机（8×H20 共享节点） |
| GPU | 8× NVIDIA H20 96GB（本项目仅用 0–3） |
| Driver / CUDA | 550.163.01 / 12.4 |
| 系统内存 | 2.0 TiB |
| 磁盘 `/data5` | 3.5T，可用约 3.4T |
| 训练框架 | verl-agent（`third_party/verl-agent`） |
| 参考代码 | Search-R1（`third_party/Search-R1`） |
| Conda Root | `/data5/hejx/envs/miniconda3` |
| 训练环境 | conda `verl-agent`（安装中） |
| 检索环境 | conda `retriever`（待安装） |
| 基础模型 | Qwen2.5-3B-Instruct |
| 训练方式 | LoRA |
| GPU 分配 | Train 0–2 / Retriever 3 |

### GPU 0–3 实测空闲（2026-12-03 初检）

| GPU | Free Mem | 备注 |
|---|---|---|
| 0 | ~46 GB | 已有其他任务占用 |
| 1 | ~57 GB | 已有其他任务占用 |
| 2 | ~77 GB | 相对空闲 |
| 3 | ~74 GB | 计划给检索服务 |

## 2. 数据集获取和处理情况

| 资源 | 路径 | 状态 | 规模 |
|---|---|---|---|
| nq_hotpotqa_train | `data/raw/nq_hotpotqa_train` | | |
| searchR1 parquet | `data/processed/searchR1_processed_direct` | | |
| Phase0 train/test | `data/processed/phase0` | | |
| wiki-18 corpus | `data/retrieval/wiki18_e5/wiki-18.jsonl` | | |
| e5 Flat index | `data/retrieval/wiki18_e5/e5_Flat.index` | | |

随机种子：`42`  
Train / Eval 样本数：`256` / `128`（Phase0）

## 3. 模型及训练框架选择

- **Policy**：Qwen2.5-3B-Instruct + LoRA（rank=64）
- **RL Framework**：verl-agent
- **Algorithm（smoke）**：GRPO；可选 GiGPO similarity=0.9
- **Rollout Engine**：vLLM
- **Retrieval**：E5-base-v2 + FAISS Flat（官方 wiki-18）
- **为何选 verl-agent**：同一框架可直接对照 GRPO 与 GiGPO，减少框架差异变量

## 4. 已完成的功能

- [x] conda 训练/检索环境安装
- [x] 模型与检索语料下载
- [x] Search Environment HTTP 服务可调用
- [x] Direct / Naive RAG / ReAct Baseline
- [x] 多轮搜索轨迹可视化样例
- [ ] GRPO smoke：前向 / 反向 / 参数更新
- [ ] Reward 分布与 Effective Group Ratio 统计

## 5. Baseline 实验结果

已完成（2026-12-03，N=128，Qwen2.5-3B-Instruct，未训练）。详细见 `reports/phase0_baseline_results.md`。

| Method | N | EM | F1 | Avg Search Turns | 耗时 |
|---|---:|---:|---:|---:|---:|
| E01 Direct | 128 | 11.72% | 18.29% | 0.00 | 10.2 min |
| E02 Naive RAG | 128 | **32.03%** | 38.05% | 1.00 | 29.9 min |
| E03 ReAct | 128 | 7.03% | 12.83% | 0.27 | 83.9 min |

要点：RAG ≫ Direct ≫ Prompt-ReAct；未训练多轮 Agent 几乎不会有效搜索，RL 必要性明确。

结果目录：`outputs/phase0/baseline_20261203_085950/`

## 6. 典型多轮搜索轨迹

粘贴 1–2 条 ReAct / smoke rollout 轨迹（含 `<think>` / `<search>` / `<information>` / `<answer>`）。

```text
(待填)
```

## 7. Reward 分布与有效奖励组比例

| 指标 | 值 |
|---|---|
| Mean Reward | |
| Reward Variance | |
| Effective Group Ratio | |
| 全 0 / 全 1 组占比 | |

说明：若 Effective Group Ratio 过低，GRPO 相对优势信号不足，需调整采样温度 / group size / 数据难度。

## 8. 显存占用及 Rollout 效率

| 指标 | 值 |
|---|---|
| Retriever Peak Mem (GPU3) | |
| Train Peak Mem / GPU | |
| Rollout Throughput (traj/s) | |
| Smoke 5-step 墙钟时间 | |
| 主要瓶颈 | 检索 / 生成 / 更新 / 数据 IO |

## 9. 当前存在的问题

1.
2.
3.

## 10. 对后续正式训练的配置建议

基于 Phase0 实测，建议 Phase1（E04 GRPO）初始配置：

| 配置项 | 建议 |
|---|---|
| Model | Qwen2.5-3B-Instruct + LoRA |
| Train samples | 1000–3000 |
| Group size | |
| Max turns | 4 |
| Top-K | 3 |
| Train GPUs | 0–2 |
| Retriever GPU | 3 |
| Batch / micro-batch | |
| 是否需要 SFT 冷启动 | 是 / 否（依据格式错误率与有效组比例） |

## 附录

- 环境检查日志：`reports/env_check_*.txt`
- 训练日志：`logs/`
- 配置：`configs/env.sh`, `configs/phase0.yaml`
