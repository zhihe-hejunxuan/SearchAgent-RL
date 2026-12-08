# SearchAgent-RL

基于 **Agentic RL** 的自主搜索多轮推理智能体实验项目：让小参数量语言模型在开放域 / 多跳问答任务上学会「何时搜索、如何生成查询、如何根据检索结果多轮推理、何时停止并作答」。

统一训练框架优先采用 [verl-agent](https://github.com/langfengQ/verl-agent)（支持 GRPO / GiGPO），检索与数据流程对齐 [Search-R1](https://github.com/PeterGriffinJin/Search-R1)。

- 基础模型：**Qwen2.5-3B-Instruct**
- RL 算法：GRPO（E04）、Similarity-based GiGPO（E05）
- 检索：E5-base-v2 稠密检索 + Wikipedia-2018 FAISS Flat，Top-K=3
- 评测口径：N=128（PopQA/TriviaQA/2Wiki/HotpotQA/MuSiQue/NQ 混测子集），seed=42，greedy，`max_turns=4`

**E04（Search-R1 + GRPO）训练曲线**：答案 EM 稳步提升（→ 0.5），熵随训练下降，单步耗时约 300–410s。曲线按训练阶段拼接（6-GPU → 5-GPU r40 → 5-GPU r55），红色标记为 checkpoint 保存点。

<p align="center">
  <img src="assets/e04_training_curves.png" alt="E04 training curves" width="80%">
</p>

**E05（Search-R1 + Similarity GiGPO）训练曲线**：答案 EM 从 ~0.27 稳步升至 ~0.42 并收敛，熵从 ~1.2 降到 ~0.5，单步耗时约 450s。红色标记为 checkpoint 保存点（每 5 步）。

<p align="center">
  <img src="assets/e05_training_curves.png" alt="E05 training curves" width="80%">
</p>

---

## 核心结果

| 实验 | 方法 | 训练 step | Overall EM | F1 |
|------|------|:---------:|-----------:|-----:|
| **E01** | Direct LLM（无检索） | — | 11.72% | 18.29% |
| **E02** | Naive RAG（固定单轮检索） | — | 32.03% | 38.05% |
| **E03** | Search-R1 w/o RL（官方 Harness） | — | 33.59% | 39.97% |
| **E04** | Search-R1 + **GRPO** | 100（训练持续中） | 35.94% | 41.98% |
| **E05** | Search-R1 + **Similarity GiGPO** | 200（训练持续中） | **39.06%** | **46.60%** |

相对提升（EM 百分点）：

| 对比 | ΔEM |
|------|----:|
| E02 − E01（检索是否必要） | **+20.3** |
| E03 − E01（官方多轮 Harness） | **+21.9** |
| E04 − E03（GRPO 是否有效） | **+2.35** |
| E05 − E04（GiGPO vs GRPO） | **+3.12** |
| E05 − E03（GiGPO vs 未训练） | **+5.47** |

**Agent 行为（N=128 官方 Harness）**：

| 实验 | 搜索使用率 | 平均搜索轮数 | 合法动作率 |
|------|-----------:|-------------:|-----------:|
| E04 GRPO @g100 | 99.2% | 1.38 | 96.1% |
| E05 GiGPO @g200 | **70.3%** | **0.78** | 97.8% |

> 关键发现：GiGPO（E05）在 **EM 更高（+3.12pp）** 的同时，搜索使用率从 99.2% 降到 70.3%、平均搜索轮数从 1.38 降到 0.78——即学会了「在已有知识时跳过搜索」，以更少的检索获得更好的答案。E05 在 g50→g200 训练过程中 EM 从 33.6% 单调升至 39.1%，搜索率同步下降，二者呈明显的效率-准确率权衡。

> 口径说明：所有实验共用同一基础模型（Qwen2.5-3B-Instruct）、官方 Search-R1 Prompt/Harness、检索器（E5+wiki-18 Top-K=3）与 `max_turns=4`，评测集 N=128、seed=42、greedy。E04 在全局步 100 处取 ckpt、E05 在全局步 200 处取 ckpt，二者训练均持续中（结果非最终）。分数据集明细见 [`reports/e01_e03_results.md`](reports/e01_e03_results.md)，E04 评测见 `outputs/e04/e04_eval_r55_g100_mgpu/e04_summary.json`，E05 评测见 `outputs/e05/e05_eval/global_step_200/e03_summary.json`。

---

## 方法简介

| 实验 | 方法 | 说明 |
|------|------|------|
| E01 | Direct LLM | 不使用任何外部检索，直接生成答案 |
| E02 | Naive RAG | 固定单轮检索，拼接 Top-K 文档后作答 |
| E03 | Search-R1 (w/o RL) | 原始 Instruct 模型 + 官方 Search-R1 Prompt / Agent Harness，不训练 |
| E04 | Search-R1 + GRPO | 与 E03 同协议，仅增加 GRPO 训练（结果奖励 + Episode-level Advantage） |
| E05 | Similarity GiGPO | 在 GRPO 基础上引入 Step-level Advantage（相似度分组），多轮信用分配 |

- E03/E04 协议细则：[`method_e03_e04.md`](method_e03_e04.md)
- E05 算法、代码锚点与超参：[`method_e05.md`](method_e05.md) · [`E05_implementation_spec.md`](E05_implementation_spec.md)
- 总实验方案（含 Phase 2 奖励塑形 / Phase 3 检索优化规划）：[`method.md`](method.md)

---

## 目录结构

```text
SearchAgent_RL/
├── configs/                  # 环境变量、Phase0/E05 配置
├── scripts/                  # Phase0/1 可执行流水线（含 E05 启动与绘图）
├── src/
│   ├── agent/                # 多轮搜索 Agent
│   ├── eval/                 # 评估 Harness、指标、Baseline
│   ├── reward/               # 答案奖励（EM/F1 + normalize）
│   ├── utils/                # 归一化等工具
│   └── e05_adapter/          # E05 GiGPO 运行时 monkeypatch（对齐 Search-R1 协议）
├── experiments/              # 实验矩阵
├── reports/                  # 结果与可行性报告
├── patches/                  # 第三方框架的本地修改补丁
│   ├── verl-agent.patch
│   └── Search-R1.patch
├── method*.md                # 各实验方案与实现说明
├── data/  models/  outputs/  logs/   # 均不入库（见 .gitignore）
└── third_party/              # 上游仓库（clone + 打补丁，见下）
```

---

## 复现指南

### 0) 拉取第三方框架（不入库）

本项目训练栈依赖两个上游仓库，固定 commit，并施加本地补丁：

```bash
# verl-agent（GRPO/GiGPO 训练框架）
git clone https://github.com/langfengQ/verl-agent.git third_party/verl-agent
git -C third_party/verl-agent checkout 20bd331bdbc9026a5668e11362178e10ab7400c8
git -C third_party/verl-agent apply ../../patches/verl-agent.patch

# Search-R1（E03/E04 官方 Harness 与 veRL 训练栈）
git clone https://github.com/PeterGriffinJin/Search-R1.git third_party/Search-R1
git -C third_party/Search-R1 checkout 598e61b
git -C third_party/Search-R1 apply ../../patches/Search-R1.patch
```

> `src/e05_adapter/` 通过 `E05_ADAPTER_CONFIG` 环境变量在运行时对齐 Search-R1 协议，无需改动 GiGPO 核心实现。

### 1) 安装环境

```bash
bash scripts/00_check_env.sh        # 环境检查
bash scripts/01_setup_envs.sh       # 创建 verl-agent / retriever conda 环境
bash scripts/02_download_assets.sh  # 下载模型 / wiki18 索引 / QA 数据
bash scripts/03_prepare_data.sh     # 预处理 parquet
```

### 2) 启动检索服务

```bash
bash scripts/04_start_retriever.sh  # 默认 GPU3，E5 + wiki-18，Top-K=3
```

### 3) Baseline 与训练

```bash
# E01 / E02
bash scripts/05_run_baseline.sh direct
bash scripts/05_run_baseline.sh rag

# E03（Search-R1 w/o RL，官方 Harness）
bash scripts/05_run_e03.sh

# E04（Search-R1 + GRPO）
bash scripts/06_run_e04.sh          # 细则见 method_e03_e04.md

# E05（Similarity GiGPO）
bash scripts/run_e05_gigpo.sh train configs/e05_aligned_runtime.json

# 评估 E04
bash scripts/07_eval_e04_multigpu.sh
```

一键 Phase0：`bash scripts/run_phase0.sh all`

---

## 实验编号对照

| ID | Phase | 方法 | 状态 | 脚本 |
|----|-------|------|------|------|
| E01 | 0/1 | Direct LLM | ✅ EM 11.72% | `scripts/05_run_baseline.sh direct` |
| E02 | 0/1 | Naive RAG | ✅ EM 32.03% | `scripts/05_run_baseline.sh rag` |
| E03 | 0/1 | Search-R1 (w/o RL) | ✅ EM 33.59% | `scripts/05_run_e03.sh` |
| E04 | 1 | Search-R1 + GRPO | ✅ EM 35.94% @g100 | `scripts/06_run_e04.sh` |
| E05 | 2.1 | Similarity GiGPO | ✅ EM 39.06% @g200 | `scripts/run_e05_gigpo.sh` · `scripts/08_eval_e05.sh` |
| E07–E10 | 2.2 | Evidence Reward | 未开始 | TBD |
| E11–E14 | 3 | Retrieval variants | 未开始 | TBD |

---

## 参考

- Search-R1 — *Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*（COLM 2025）· [arXiv:2503.09516](https://arxiv.org/abs/2503.09516)
- GiGPO — *Group-in-Group Policy Optimization for LLM Agent Training*（NeurIPS 2025）· [arXiv:2505.10978](https://arxiv.org/abs/2505.10978)
- 框架：`verl-agent` · `Search-R1`
