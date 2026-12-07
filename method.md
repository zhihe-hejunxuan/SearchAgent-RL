# SearchAgent-RL 实验方案

注意实验只允许使用GPU 0~3；我没有其他GPU的使用权

> **E03 / E04 细则以 [`method_e03_e04.md`](method_e03_e04.md) 为准。**  
> **E05（Similarity GiGPO）细则以 [`method_e05.md`](method_e05.md) 为准。**  
> E03 = Search-R1 (w/o RL)：官方 Prompt + 官方 Agent Harness，不训练。  
> 旧的自定义 ReAct Prompt 基线已废弃，不得再作为 E03。

## 1. 项目背景与任务目标

本项目旨在构建一个基于 Agentic RL 的自主搜索与多轮推理智能体（Search Agent），通过强化学习训练小参数量语言模型，使其能够自主完成以下任务：

- 根据用户问题判断是否需要搜索外部知识。
- 根据当前推理状态生成有效的搜索 Query。
- 根据检索结果进行多轮推理和查询改写。
- 判断当前获取的信息是否充分，自主结束搜索并生成答案。

项目主要参考 Search-R1（COLM 2025）和 GiGPO（NeurIPS 2025），在完成基础复现后，进一步探索多轮信用分配、检索信息增益奖励及搜索效率优化。

本项目不以发表论文或追求 SOTA 为目标，主要目标是：

1. 跑通完整的 Agentic RL 多轮强化学习训练流程。
2. 验证小参数量模型经过强化学习后，能够取得明显的性能提升。
3. 探索不同强化学习算法、奖励函数和检索策略对模型性能的影响。
4. 形成具备完整实验结果、技术深度和实际业务背景的独立项目。

## 2. 参考论文与开源项目

### 2.1 Search-R1

Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning

- 发表会议：COLM 2025
- 论文：https://arxiv.org/abs/2503.09516
- 官方代码：https://github.com/PeterGriffinJin/Search-R1

主要参考内容：

- Search Agent 的多轮交互机制。
- 搜索环境及检索服务构建。
- 搜索与推理交替进行的 Rollout 机制。
- Observation Token Masking。
- 基于结果奖励的强化学习训练。

### 2.2 GiGPO

Group-in-Group Policy Optimization for LLM Agent Training

- 发表会议：NeurIPS 2025
- 论文：https://arxiv.org/abs/2505.10978
- 官方代码：https://github.com/langfengQ/verl-agent

主要参考内容：

- Episode-level Advantage。
- Step-level Advantage。
- Multi-turn Credit Assignment。
- Similarity-based GiGPO。
- 多轮环境交互强化学习训练框架。

优先考虑使用 verl-agent 作为统一训练框架，在同一框架下完成 GRPO 和 GiGPO 的对照实验，减少不同代码框架带来的实验变量。

正式实施前，请阅读两个项目的官方代码及 README，确认当前版本的功能、依赖关系和训练配置，不要直接假设所有模块均可兼容。

## 3. 数据集

### 3.1 训练与测试数据

沿用 Search-R1 的开放域问答和多跳问答任务。

| 数据集 | 任务类型 | 用途 |
|---|---|---|
| Natural Questions（NQ） | 开放域知识问答 | 训练、测试 |
| HotpotQA | 多跳知识问答 | 训练、测试 |
| 2WikiMultiHopQA | 跨实体多跳推理 | 泛化测试 |
| MuSiQue | 复杂组合式推理 | 泛化测试 |
| TriviaQA | 开放域知识问答 | 可选泛化测试 |
| Bamboogle | 困难知识检索 | 可选泛化测试 |

优先使用 Search-R1 官方已经处理好的训练数据：

https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train

其他测试数据及预处理方式优先参考 Search-R1、verl-agent 官方仓库。

相关原始数据集：

- HotpotQA：https://hotpotqa.github.io/
- Natural Questions：https://github.com/google-research-datasets/natural-questions
- 2WikiMultiHopQA：https://github.com/Alab-NII/2wikimultihop
- MuSiQue：https://github.com/StonyBrookNLP/musique

其中，HotpotQA 作为本项目的核心实验数据集。该数据集提供 Supporting Facts 标注，能够支持最终答案评价及中间检索过程评价。

需要额外获取 HotpotQA 原始 Supporting Facts 标注，并与 Search-R1 处理后的数据建立对应关系，以支持后续的证据奖励实验。

### 3.2 检索语料库

优先使用 Search-R1 官方提供的 Wikipedia 2018 检索语料及索引。

检索语料、预构建索引的下载链接和启动方式以 Search-R1 官方仓库为准。

考虑以下检索方案：

- BM25 稀疏检索。
- E5 + FAISS 稠密检索。
- CPU HNSW 近似向量检索。
- 后续可拓展 Hybrid Retrieval 和 Reranker。

初期优先使用官方已有的检索方案，尽量避免自行构建完整 Wikipedia 向量索引。

如果完整语料库超出本地存储或内存限制，可以构建小规模语料库用于 Smoke Test，但必须明确区分小规模环境实验与完整语料库实验，不得直接与原论文指标比较。

### 3.3 数据处理要求

- 严格区分训练集、验证集和测试集。
- 记录数据集版本、样本数量及随机种子。
- 禁止使用测试集答案或 Supporting Facts 指导训练和检索。
- 保留原始问题、标准答案、问题类型及支持证据等信息。
- 第一阶段可以抽取部分训练数据进行可行性验证，后续根据实验结果扩大训练规模。

## 4. 模型与训练框架

### 4.1 基础模型

优先选择：

**Qwen2.5-3B-Instruct**

https://huggingface.co/Qwen/Qwen2.5-3B-Instruct

低算力备选模型：

**Qwen2.5-1.5B-Instruct**

https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

优先使用 Qwen2.5 系列，是为了与 Search-R1 和 GiGPO 原论文保持一致，便于对照实验结果。

后续可以根据实际训练情况探索 Qwen3 系列，但暂时不将模型选型作为主要实验变量。

### 4.2 训练框架

| 模块 | 推荐方案 |
|---|---|
| Policy Model | Qwen2.5-3B-Instruct |
| RL Framework | verl-agent |
| RL Algorithm | GRPO、GiGPO |
| Parameter-efficient Training | LoRA |
| Rollout Engine | 优先使用框架支持的 vLLM |
| Retrieval | BM25 / E5 / FAISS |
| Training Monitor | TensorBoard / WandB |
| Evaluation | Python |

第一阶段采用直接 RL 训练，不预先进行 SFT。

如果模型出现严重的格式错误、工具调用失败或有效奖励组比例过低，再考虑通过少量高质量轨迹进行 SFT 冷启动。

## 5. 系统架构与交互流程

整个系统包含三个核心模块：

### Module 1：Policy Model

负责：

- 问题理解与推理。
- 搜索 Query 生成。
- 根据 Observation 继续推理。
- 搜索终止决策。
- 最终答案生成。

### Module 2：Search Environment

负责：

- 解析模型生成的搜索 Query。
- 调用检索器。
- 返回 Top-K 相关文档。
- 将检索结果注入模型上下文。

初期保持检索器冻结，仅训练 Policy Model。

### Module 3：Agentic RL Trainer

负责：

- Multi-turn Rollout。
- Trajectory Management。
- Reward Calculation。
- Advantage Estimation。
- Policy Update。

整体交互流程如下：

```text
User Question
      |
      v
Policy Model
      |
      v
Reasoning + Action
      |
      +-- Search(query)
      |       |
      |       v
      |   Search Environment
      |       |
      |       v
      |   Observation
      |       |
      |       +----> Policy Model
      |
      +-- Answer(result)
              |
              v
       Trajectory Reward
              |
              v
       GRPO / GiGPO
              |
              v
        Policy Update
```

模型输出格式严格沿用 Search-R1 官方 Prompt / Harness（见 `method_e03_e04.md`）：

```xml
<think>Reasoning process</think>
<search>Search query</search>
<information>Retrieved documents</information>
<think>Further reasoning</think>
<answer>Final answer</answer>
```

其中，`information` 由搜索环境提供，而非 Policy Model 自行生成。

E03/E04 实施约束：

1. 直接读取官方数据中的 `prompt` 字段，不另行包装 System Prompt。
2. 复用官方动作解析、Invalid Action 纠错文本、Observation 拼接与 Final Rollout（`do_search=False`）。
3. 必须正确实现 Observation Masking，环境返回的 Token 不参与 Policy Loss。
4. 评估使用 greedy decoding（`do_sample=False`），与官方评估一致。

## 6. 实验方案

### Phase 0：可行性验证

正式开展实验前，先验证数据、环境、模型及训练框架能否正常运行。

主要任务：

1. 下载模型、训练数据和检索语料。
2. 搭建 Search Environment。
3. 跑通模型的多轮搜索交互。
4. 测试原始模型在 NQ 和 HotpotQA 上的表现。
5. 测试多轮 Rollout 的显存占用及运行速度。
6. 测试 GRPO 训练是否能够正常完成前向传播、反向传播及参数更新。
7. 统计初始 Reward 分布和 Effective Group Ratio。

建议初始配置：

| 配置项 | 建议值 |
|---|---|
| Model | Qwen2.5-3B / 1.5B |
| Training Samples | 128～256 |
| Evaluation Samples | 100～200 |
| Rollout Group Size | 4～8 |
| Max Search Turns | 4 |
| Retrieval Top-K | 3 |
| Single-step Response Length | 256～512 |
| Training Method | LoRA |
| RL Algorithm | GRPO |

以上参数仅作为初始参考，请根据实际硬件和训练框架进行调整。

尤其关注同一问题采样的多条轨迹是否存在奖励差异。若所有轨迹奖励均相同，GRPO 将缺乏有效的相对优化信号。

本阶段需要输出可行性验证报告，明确当前配置、显存占用、Rollout 吞吐量、初始准确率以及主要瓶颈。

### Phase 1：Search-R1 基础复现

**实验目标：验证 Agentic RL 能够显著提升小参数量模型的自主搜索与多轮推理能力。**

#### 1. Baseline

| 实验编号 | 方法 | 说明 |
|---|---|---|
| E01 | Direct LLM | 不使用外部检索 |
| E02 | Naive RAG | 固定单轮检索后生成答案 |
| E03 | Search-R1 (w/o RL) | 原始 Instruct + **官方 Search-R1 Agent Harness/Prompt**，不训练 |
| E04 | Search-R1 (GRPO) | 与 E03 完全相同的 Harness/Prompt/检索环境，仅增加 GRPO 训练 |

E03 与 E04 必须共用完全相同的基础模型初始化、官方 Prompt、Agent Harness、检索器及 `max_turns=4`；唯一核心变量是 Policy 是否经过 GRPO。详细协议以 `method_e03_e04.md` 为准，禁止自写 ReAct Prompt 替代官方 Search-R1 Prompt。

#### 2. Reward

第一阶段优先沿用 Search-R1 官方奖励实现，以最终答案正确性作为主要奖励信号。

简化形式：

```python
def answer_reward(prediction, ground_truth):
    pred = normalize_answer(prediction)
    gold = normalize_answer(ground_truth)
    return float(pred == gold)
```

实际实现需要支持多个合法答案、答案归一化及官方评价规则。

GRPO 对同一个问题采样 G 条完整交互轨迹，根据组内奖励计算 Episode-level Advantage。

```python
advantages = (
    rewards - rewards.mean()
) / (rewards.std(unbiased=False) + eps)
```

上述代码仅用于说明核心逻辑，正式训练优先复用 verl-agent 的实现。

#### 3. 实验要求

- 记录训练前后的 EM、F1 和搜索行为变化。
- 绘制 Reward、Entropy、KL Divergence 等训练曲线。
- 分析 RL 是否改善了 Query Generation、多轮检索和最终回答能力。
- 保存训练完成后的模型权重。
- 在独立测试集上验证模型效果。

初步使用 1,000～3,000 条训练数据，根据实际收敛情况扩大数据规模。

### Phase 2：Agentic RL 优化

在 Phase 1 取得有效结果后，开展以下三个方向的实验。

#### 2.1 基于 GiGPO 的多轮信用分配

**实验目标：解决普通 GRPO 难以区分不同搜索步骤贡献的问题。**

普通 GRPO 主要根据整条轨迹的奖励计算 Advantage，而 GiGPO 进一步计算 Step-level Advantage。

核心思想：

```python
advantage = (
    episode_advantage
    + omega * step_advantage
)
```

对于搜索任务，不同轨迹中的环境状态通常难以完全相同。因此，优先复现 GiGPO 原论文中的 Similarity-based GiGPO。

重点阅读官方实现，确认：

- 搜索状态的定义。
- 状态相似度计算方法。
- Step-level Group 构建方式。
- Step-level Advantage 计算方法。
- Episode-level 与 Step-level Advantage 的融合方式。
- Advantage 与模型生成 Token 的对应关系。

对照实验：

| 实验编号 | 方法 |
|---|---|
| E04 | GRPO |
| E05 | Similarity-based GiGPO |
| E06（可选） | 基于 Embedding 的状态相似度分组 |

E04 和 E05 应从相同的初始模型出发，在相同的数据、检索环境和训练预算下进行独立训练，而不是在 GRPO 已训练模型上继续训练 GiGPO 后直接比较。

**E05 完整算法、代码锚点、锁定超参与已知脚本偏差见 [`method_e05.md`](method_e05.md)。** E05 训练栈为 verl-agent（GiGPO 实现所在）；E04 为 Search-R1 官方 veRL。评测必须统一走 E03 Harness 协议。

E06 属于拓展实验，暂时不作为必要任务。

#### 2.2 基于检索信息增益的 Reward Shaping

**实验目标：利用中间检索过程提供更丰富的训练信号。**

仅依赖最终答案奖励，存在以下问题：

- 模型可能检索到了正确证据，但最终回答错误。
- 模型可能未进行有效检索，仅凭自身知识得到正确答案。
- 模型可能反复搜索相同内容，产生冗余交互。

利用 HotpotQA 的 Supporting Facts 标注，计算每一步搜索带来的新增证据覆盖率。

核心逻辑：

```python
def evidence_coverage(retrieved_evidence, gold_evidence):
    gold = set(gold_evidence)

    if not gold:
        return 0.0

    return len(
        set(retrieved_evidence) & gold
    ) / len(gold)


def information_gain(previous, current, gold):
    return (
        evidence_coverage(current, gold)
        - evidence_coverage(previous, gold)
    )
```

其中，`current` 为截至当前步骤累计获得的证据集合。

上述代码假设检索结果与标准证据已映射到统一的证据 ID。实际需要解决 Wikipedia 文档标题、段落、句子与 Supporting Facts 之间的对应问题。

可以先实现文档级证据匹配，再进一步探索句子级匹配。

初始奖励函数：

```python
total_reward = (
    answer_reward
    + alpha * sum(step_gain_rewards)
)
```

进一步考虑两种不同的奖励使用方式：

- 方案 A：将累计信息增益加入 Trajectory Reward。
- 方案 B：将单步信息增益作为过程奖励，参与 Step-level Advantage 或 Return 的计算。

注意，方案 A 中累计信息增益实际上等价于最终证据覆盖率，不能将其直接视为真正的步骤级信用分配。

对照实验：

| 实验编号 | 方法 |
|---|---|
| E07 | GRPO + Answer Reward |
| E08 | GRPO + Answer Reward + Evidence Reward |
| E09 | GiGPO + Answer Reward |
| E10 | GiGPO + Answer Reward + Step-level Evidence Reward |

重点分析证据奖励能否改善：

- 最终答案准确率。
- 支持证据召回率。
- 有效搜索步骤比例。
- 困难任务的学习效率。
- 训练过程中的奖励稀疏性。

标准证据仅允许用于训练奖励和离线评价，不允许直接注入模型输入或检索过程。

具体 Reward 权重、证据匹配方式及过程奖励计算方法，可以根据预实验结果进一步确定。

#### 2.3 搜索效率优化

**实验目标：在保持答案准确率的同时，降低无效搜索和推理成本。**

探索如下复合奖励：

```python
total_reward = (
    answer_reward
    + alpha * evidence_reward
    - beta * search_count
    - gamma * invalid_action_count
)
```

可考虑的奖励项：

| Reward | 作用 |
|---|---|
| Answer Reward | 最终答案正确性 |
| Evidence Reward | 有效证据覆盖 |
| Information Gain | 新增有效信息 |
| Search Cost | 搜索次数及交互成本 |
| Invalid Action Penalty | 非法工具调用 |
| Repetition Penalty | 重复或冗余检索 |

不要一次性加入全部奖励项，应通过控制变量实验判断每种奖励的实际价值。

尤其需要关注搜索成本惩罚是否导致模型提前终止搜索，或者倾向于直接猜测答案。

### Phase 3：搜索与检索算法优化

本阶段作为项目拓展，主要用于学习搜索召回、排序算法及检索环境与 Agent 策略之间的关系。

前期不需要训练 Retriever 或 Reranker。

首先固定已经训练完成的 Policy Model，对比：

| 实验编号 | 检索方式 |
|---|---|
| E11 | BM25 |
| E12 | Dense Retrieval（E5 / BGE） |
| E13 | Hybrid Retrieval |
| E14 | Hybrid Retrieval + Cross-Encoder Reranker |

如果检索器优化具有明显收益，可以进一步开展：

- Hard Negative Mining。
- Embedding Model Fine-tuning。
- Reranker Fine-tuning。
- 在新检索环境下重新进行 Agentic RL 训练。

分析检索质量提升是否能够转化为最终任务准确率提升，以及 Policy Model 是否对特定检索器产生依赖。

本阶段优先级低于 Phase 1 和 Phase 2。

## 7. 实验评价指标

### 7.1 任务效果

| 指标 | 含义 |
|---|---|
| Exact Match（EM） | 最终答案完全匹配率 |
| Answer F1 | 最终答案 Token 级匹配程度 |
| Supporting Facts Recall | 标准支持证据召回率 |
| Evidence Coverage | 累计证据覆盖率 |
| Recall@K | 检索召回能力 |
| NDCG@K | 检索排序质量 |

检索评价指标仅在具备可信相关性标注的数据集上计算。

### 7.2 Agent 行为指标

| 指标 | 含义 |
|---|---|
| Average Search Turns | 平均搜索次数 |
| Valid Action Rate | 合法动作比例 |
| Repeated Search Rate | 重复搜索比例 |
| Effective Search Rate | 获得新增有效证据的搜索比例 |
| Average Generated Tokens | 平均生成 Token 数量 |
| Search Latency | 搜索耗时 |
| End-to-end Latency | 端到端推理耗时 |

### 7.3 RL 训练指标

| 指标 | 含义 |
|---|---|
| Mean Reward | 平均奖励 |
| Reward Variance | 奖励方差 |
| Effective Group Ratio | 存在组内奖励差异的比例 |
| Policy Entropy | 策略探索程度 |
| KL Divergence | 策略偏移程度 |
| Policy Loss | 策略训练损失 |
| Rollout Throughput | 轨迹采样效率 |
| Peak GPU Memory | 峰值显存占用 |

除了最终准确率，需要重点分析训练过程及 Agent 行为变化。

## 8. 原论文参考结果

GiGPO 原论文使用 Qwen2.5-3B-Instruct，在搜索增强问答任务上取得如下结果：

| Method | NQ | HotpotQA | 2Wiki | MuSiQue |
|---|---:|---:|---:|---:|
| R1-Instruct | 27.0 | 23.7 | 29.2 | 7.2 |
| Search-R1 | 34.1 | 32.4 | 31.9 | 10.3 |
| GiGPO | 42.0 | 36.9 | 37.0 | 12.6 |

七个问答数据集的平均 EM：

| Method | Average EM |
|---|---:|
| R1-Instruct | 27.1% |
| Search-R1 | 32.5% |
| GiGPO | 42.1% |

注意：

- R1-Instruct 已经过无搜索强化学习，并非未经训练的原始模型。
- 上述结果仅用于参考任务可训练性及算法收益。
- 本项目不要求达到论文的绝对指标。
- 正式比较前，需要核对原论文的模型版本、评价口径、检索语料和训练配置。

本项目更关注在独立测试集上，RL 模型相对于同配置未训练 Agent 的真实提升。

## 9. 实施要求

按照以下优先级推进：

| 优先级 | 任务 |
|---|---|
| P0 | 环境搭建与可行性验证 |
| P0 | 原始模型 Baseline 评估 |
| P0 | Search-R1 + GRPO 基础复现 |
| P0 | GiGPO 复现与算法对比 |
| P1 | Evidence Reward / Information Gain Reward |
| P1 | 搜索效率优化 |
| P1 | 跨数据集泛化实验 |
| P2 | Hybrid Retrieval / Reranker |
| P2 | Embedding / Reranker 微调 |

具体要求：

1. 优先复用官方代码，不需要从零编写强化学习训练框架。
2. 根据实际硬件条件调整模型规模、训练方式、Rollout Group Size、上下文长度和并行环境数量。
3. 不需要一开始就实现全部优化方案。
4. 所有实验需要保存配置、日志、模型权重及评估结果。
5. 对照实验尽量控制基础模型、训练数据和训练预算等变量。
6. 如果发现当前实验设计存在技术问题，可以提出修改建议，并说明原因。
7. 所有结果必须来源于真实实验，不得将原论文结果当成本项目结果。

## 10. 当前需要执行的任务

现阶段请优先完成 Phase 0，不要立即开始大规模强化学习训练。

具体包括：

1. 调研 Search-R1 和 verl-agent 官方代码，明确多轮搜索环境和 GRPO、GiGPO 的实现方式。
2. 检查当前硬件、CUDA、PyTorch、vLLM 及训练框架兼容性。
3. 获取训练数据、测试数据、模型权重及检索语料。
4. 搭建并验证 Search Environment。
5. 跑通 Qwen2.5-3B 或 1.5B 的多轮搜索推理。
6. 完成小规模 Baseline 评估。
7. 完成小规模 Rollout 和 GRPO 参数更新测试。
8. 分析初始奖励分布、有效奖励组比例、显存占用及训练速度。

完成后生成 `feasibility_report.md`，至少包含：

- 当前环境及硬件配置。
- 数据集获取和处理情况。
- 模型及训练框架选择。
- 已完成的功能。
- Baseline 实验结果。
- 典型多轮搜索轨迹。
- Reward 分布与有效奖励组比例。
- 显存占用及 Rollout 效率。
- 当前存在的问题。
- 对后续正式训练的配置建议。

根据可行性验证结果，再决定 Phase 1 的正式训练配置及后续优化方案。