# **SearchAgent-RL：E03 与 E04 实验方案**

## **1. 实验目标**

本实验旨在复现 Search-R1（COLM 2025）原论文中的 **Qwen2.5-3B-Instruct + GRPO** 实验，验证小参数量语言模型能否通过多轮环境交互强化学习，显著提升自主搜索与知识推理能力。

设置以下两个实验组：

| 实验编号 | 实验名称               | 基础模型                | Agent Harness | 参数更新 |
| ---- | ------------------ | ------------------- | ------------- | ---- |
| E03  | Search-R1 (w/o RL) | Qwen2.5-3B-Instruct | Search-R1     | 无    |
| E04  | Search-R1 (GRPO)   | Qwen2.5-3B-Instruct | Search-R1     | GRPO |

**E03 和 E04 共用完全相同的 Agent Harness、Prompt、搜索环境和评估流程，唯一核心实验变量为 Policy Model 是否经过 GRPO 训练。**

E04 对应 Search-R1 原论文 Section 5.1、Table 3 中的 `Search-R1-instruct (GRPO)` 实验，E03 则是用于衡量强化学习收益的训练前对照组。

当前阶段不进行任何算法创新，尽可能复用原论文的数据、模型、代码和超参数配置。

## **2. 参考论文与代码**

### **2.1 参考论文**

**Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning**

- 发表会议：COLM 2025
- [论文 PDF](https://arxiv.org/pdf/2503.09516?utm_source=chatgpt.com)
- [论文 HTML](https://arxiv.org/html/2503.09516?utm_source=chatgpt.com)
- [官方代码仓库](https://github.com/PeterGriffinJin/Search-R1?utm_source=chatgpt.com)

重点阅读以下章节：

| 章节           | 内容                               |
| ------------ | -------------------------------- |
| Section 3.1  | RL with a Search Engine          |
| Section 3.2  | Multi-turn Search Engine Calling |
| Section 3.3  | Training Template                |
| Section 3.4  | Reward Modeling                  |
| Section 4.1  | Datasets                         |
| Section 5.1  | PPO vs. GRPO                     |
| Appendix B.2 | Experimental Settings            |
| Appendix F   | PPO 与 GRPO 的训练动态                 |

### **2.2 官方代码选择**

优先使用 Search-R1 官方仓库内的 veRL 实现，不额外引入其他强化学习框架。

**训练脚本应优先参考作者专门用于论文复现的 v0.2 版本：**

[Search-R1/scripts/nq_hotpotqa/v0.2/train_grpo.sh](https://github.com/PeterGriffinJin/Search-R1/blob/main/scripts/nq_hotpotqa/v0.2/train_grpo.sh?utm_source=chatgpt.com)

官方实验记录明确说明，v0.2 对应 Search-R1 第一篇论文，并修复了 Retrieved Token Masking 和 GRPO Sample Indexing 等问题。

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com+1



重点关注以下文件：

| 文件                                       | 功能                        |
| ---------------------------------------- | ------------------------- |
| `scripts/nq_hotpotqa/v0.2/train_grpo.sh` | GRPO 实验配置                 |
| `scripts/nq_hotpotqa/evaluate.sh`        | 官方评估入口                    |
| `search_r1/llm_agent/generation.py`      | Agent Harness 与多轮 Rollout |
| `search_r1/llm_agent/tensor_helper.py`   | Token 拼接、Padding、Mask     |
| `search_r1/search/retrieval_server.py`   | 检索服务                      |
| `verl/trainer/main_ppo.py`               | 强化学习训练入口                  |
| `verl/trainer/ppo/ray_trainer.py`        | RL 训练及评估流程                |
| `verl/trainer/ppo/core_algos.py`         | GRPO Advantage 与策略损失      |
| `verl/trainer/config/ppo_trainer.yaml`   | 默认训练配置                    |
| `verl/utils/reward_score/qa_em.py`       | EM Reward                 |
| `verl/utils/dataset/rl_dataset.py`       | 数据加载与 Prompt Tokenization |

实施时记录 Git Commit Hash，避免不同代码版本造成实验配置不一致。

## **3. 数据集与检索环境**

### **3.1 训练数据**

完全沿用 Search-R1 官方提供的训练数据，不重新构造训练样本。

**数据集：** [PeterJinGo/nq_hotpotqa_train](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train?utm_source=chatgpt.com)

| 数据集                   | 任务类型    | 用途    |
| --------------------- | ------- | ----- |
| Natural Questions（NQ） | 开放域知识问答 | RL 训练 |
| HotpotQA              | 多跳知识问答  | RL 训练 |

官方合并训练集约包含 17 万条样本，已经完成 Prompt 构建、标准答案整理以及 veRL 所需的数据格式转换。

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Datasets at Hugging Face



下载方式：

```
huggingface-cli download \
    --repo-type dataset \
    PeterJinGo/nq_hotpotqa_train \
    --local-dir data/nq_hotpotqa_train
```

预期获得：

```
data/nq_hotpotqa_train/
├── train.parquet
└── test.parquet
```

每条数据的主要字段如下：

| 字段               | 含义                  |
| ---------------- | ------------------- |
| `id`             | 样本 ID               |
| `question`       | 原始问题                |
| `golden_answers` | 标准答案列表              |
| `data_source`    | 数据集来源               |
| `prompt`         | 官方 Search-R1 Prompt |
| `reward_model`   | 规则奖励及标准答案           |
| `extra_info`     | 样本索引等辅助信息           |

重点要求：

- 直接使用官方数据集中的 `prompt` 字段。
- 不重新设计 Prompt。
- 不生成额外的 CoT 或搜索轨迹。
- 不进行 SFT 数据构建。
- 标准答案仅用于 Reward 计算及离线评估。

### **3.2 测试数据**

沿用原论文中的七个测试数据集。

| 数据集             | 任务类型     | 泛化类型          |
| --------------- | -------- | ------------- |
| NQ              | 开放域问答    | In-domain     |
| TriviaQA        | 事实知识问答   | Out-of-domain |
| PopQA           | 长尾实体知识问答 | Out-of-domain |
| HotpotQA        | 多跳问答     | In-domain     |
| 2WikiMultiHopQA | 跨实体推理    | Out-of-domain |
| MuSiQue         | 组合式多跳推理  | Out-of-domain |
| Bamboogle       | 困难多跳检索   | Out-of-domain |

E03 和 E04 必须使用完全相同的测试样本、样本顺序和评估规则。

开发阶段可以使用固定子集进行快速验证，正式评估则优先使用官方完整测试集。

### **3.3 检索环境**

采用 Search-R1 官方预构建的 Wikipedia 检索环境。

| 配置项             | 实验设置                             |
| --------------- | -------------------------------- |
| Corpus          | Wikipedia 2018                   |
| Retriever       | `intfloat/e5-base-v2`            |
| Vector Index    | FAISS Flat Index                 |
| Retrieval Top-K | 3                                |
| 检索器参数           | 冻结                               |
| 检索服务            | FastAPI                          |
| 服务地址            | `http://127.0.0.1:8000/retrieve` |

官方检索资源：

- [Wikipedia 2018 Corpus](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus?utm_source=chatgpt.com)
- [E5 FAISS Index](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index?utm_source=chatgpt.com)
- [E5-base-v2](https://huggingface.co/intfloat/e5-base-v2?utm_source=chatgpt.com)

下载并处理语料及索引：

```
SAVE_PATH=/path/to/retrieval_data

python scripts/download.py \
    --save_path $SAVE_PATH

cat $SAVE_PATH/part_aa \
    $SAVE_PATH/part_ab \
    > $SAVE_PATH/e5_Flat.index

gzip -d $SAVE_PATH/wiki-18.jsonl.gz
```

随后修改官方 `retrieval_launch.sh` 中的语料和索引路径，启动检索服务。

```
bash retrieval_launch.sh
```

上述数据、模型和索引均为官方实现所使用的资源。

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com+2



检索服务启动后，使用以下请求验证其是否能够正常运行：

```
curl -X POST \
  http://127.0.0.1:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["Interstellar film director"],
    "topk": 3,
    "return_scores": true
  }'
```

在整个实验中，保持 Retriever 冻结，不进行 Embedding 微调、Reranker 训练或其他搜索算法优化。

## **4. 基础模型**

E03 和 E04 均使用：

[**Qwen2.5-3B-Instruct**](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct?utm_source=chatgpt.com)

模型下载：

```
huggingface-cli download \
    Qwen/Qwen2.5-3B-Instruct \
    --local-dir models/Qwen2.5-3B-Instruct
```

| 模型组件                | E03        | E04           |
| ------------------- | ---------- | ------------- |
| Policy Model        | 原始 Qwen 权重 | 原始 Qwen 权重初始化 |
| Reference Model     | 不需要        | 原始 Qwen 权重，冻结 |
| Critic Model        | 不需要        | 不需要           |
| Neural Reward Model | 不需要        | 不需要           |
| Retriever           | 冻结         | 冻结            |
| 额外 SFT              | 无          | 无             |
| GRPO                | 无          | 有             |

E04 直接从官方 Instruct 权重开始强化学习，不进行任务相关的 SFT 冷启动，也不使用已经训练好的 Search-R1 Checkpoint 作为初始化权重。

## **5. 整体系统架构**

E03 与 E04 共享同一个 Agent Harness，E04 在此基础上增加强化学习训练闭环。

系统包含四个核心模块。

| 模块                 | 功能                             | 是否复用官方实现 |
| ------------------ | ------------------------------ | -------- |
| Policy Model       | 推理、生成 Query、回答                 | 是        |
| Agent Harness      | 管理多轮生成与环境交互                    | 是        |
| Search Environment | 检索及返回文档                        | 是        |
| RL Trainer         | Reward、Advantage、Policy Update | 是        |

## **6. Prompt 设计**

### **6.1 Prompt 获取方式**

严格使用 Search-R1 原论文 Table 1 对应的官方 Prompt，不自行改写。

官方实现位置：

[Search-R1/scripts/data_process/nq_search.py](https://github.com/PeterGriffinJin/Search-R1/blob/main/scripts/data_process/nq_search.py?utm_source=chatgpt.com)

其中 `make_prefix()` 函数定义了原始模板。

由于官方发布的 Parquet 数据已经包含完整 Prompt，因此实际训练和评估时直接读取数据集中的 `prompt` 字段即可，无需重新调用数据预处理脚本。

Prompt 主要规定以下行为：

| 标签                               | 功能           | 生成主体               |
| -------------------------------- | ------------ | ------------------ |
| `<think>...</think>`             | 根据当前信息进行推理   | Policy Model       |
| `<search>...</search>`           | 自主生成检索 Query | Policy Model       |
| `<information>...</information>` | 提供搜索结果       | Search Environment |
| `<answer>...</answer>`           | 输出简短最终答案     | Policy Model       |

原论文刻意只约束交互格式，不强制搜索、不规定推理方法，也不要求模型执行反思等特定策略，以便通过 RL 自主学习这些行为。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org+1



### **6.2 Chat Template**

由于使用的是 Qwen2.5-3B-Instruct，需要按照官方数据加载方式应用模型自身的 Chat Template。

官方实现位于：

`verl/utils/dataset/rl_dataset.py`

核心调用方式：

```
tokenizer.apply_chat_template(    sample["prompt"],    tokenize=False,    add_generation_prompt=True,)
```

不要手动添加另一套 System Prompt，也不要将已经格式化后的 Prompt 再次包装。

E03 和 E04 必须使用相同的 Tokenizer、Chat Template 和 Generation Prompt。

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com



## **7. Agent Harness 详细设计**

### **7.1 核心目标**

Agent Harness 不承担搜索决策和推理任务，只负责管理模型与外部环境之间的交互。

具体包括：

| 组件                    | 职责                        |
| --------------------- | ------------------------- |
| Generation Manager    | 调用 Policy Model 生成文本      |
| Action Parser         | 识别 Search / Answer Action |
| Tool Executor         | 调用检索服务                    |
| Observation Processor | 格式化和截断检索结果                |
| Context Manager       | 拼接历史推理、动作及反馈              |
| Termination Manager   | 管理交互预算及终止条件               |
| Trajectory Manager    | 保存完整轨迹及 Token 来源          |
| Loss Mask Manager     | 标记环境生成的 Token             |

优先使用官方 `LLMGenerationManager`，不引入 LangChain、LangGraph 或其他 Agent 框架。

### **7.2 完整交互流程**

正常交互循环结束后，官方代码还会对未完成的轨迹执行一次 final rollout。

### **7.3 Step 1：初始化 Context**

将 Search-R1 官方 Prompt 经过 Qwen Chat Template 处理后，作为模型的初始输入。

\\[ s_0=\operatorname{ChatTemplate}(P(x)) \\]

其中 \\(x\\) 为用户问题，\\(P\\) 为 Search-R1 Prompt。

初始状态不包含任何检索结果。

模型可以自主决定直接回答，或者先进行搜索。

### **7.4 Step 2：模型生成推理及动作**

Policy Model 根据当前 Context 生成新的文本片段。

\\[ y_t\sim\pi\_\theta(\cdot\mid s_t) \\]

生成内容通常包括：

```
<think>
Reasoning about the question and available evidence.
</think>
<search>search query</search>
```

或者：

```
<think>
The available information is sufficient.
</think>
<answer>final answer</answer>
```

按照原论文 Algorithm 1，在搜索结束标签、答案结束标签或 EOS 等条件出现时结束当前生成片段。

实际实现优先复用官方 `_postprocess_responses()`，保持原有的输出截断逻辑，不自行改变动作解析优先级。

### **7.5 Step 3：Action Parser**

官方 Harness 支持两类有效动作：

| Action | 处理方式             |
| ------ | ---------------- |
| Search | 提取 Query 并调用搜索服务 |
| Answer | 提取答案并终止当前轨迹      |

无法识别有效动作时，进入 Invalid Action 分支。

对应官方函数：

- `_postprocess_responses()`
- `postprocess_predictions()`
- `execute_predictions()`

不额外增加工具种类，不改变动作空间。

### **7.6 Step 4：执行 Search Action**

当模型生成 Search Action 后：

1. 提取搜索标签内部的 Query。
2. 将 Query 发送给 E5 检索服务。
3. 获取 Top-3 检索文档。
4. 按官方格式拼接文档标题及内容。
5. 使用 Tokenizer 对 Observation 进行编码。
6. 按 `max_obs_length=500` 截断 Observation。

核心链路：

```
Query
  ↓
E5 Query Encoder
  ↓
Query Embedding
  ↓
FAISS Flat Index
  ↓
Top-3 Documents
  ↓
Formatted Observation
```

环境返回的内容由外部程序包装为：

```
<information>
Document 1: ...
Document 2: ...
Document 3: ...
</information>
```

这里不调用额外的 LLM 进行文档精炼、摘要或重新排序。

### **7.7 Step 5：更新 Context**

将本轮模型输出和环境 Observation 拼接到历史上下文。

\\[ s\_{t+1}=s_t\oplus y_t\oplus o_t \\]

例如：

**第一次模型输入**

Prompt + Question

**第二次模型输入**

Prompt + Question

\+ Think₁ + Search₁

\+ Information₁

**第三次模型输入**

Prompt + Question

\+ Think₁ + Search₁

\+ Information₁

\+ Think₂ + Search₂

\+ Information₂

上下文逐轮累积，并遵循官方 Token 长度及截断规则。

对应官方函数：

- `_process_next_obs()`
- `_update_rolling_state()`
- `_update_right_side()`

不能在每次检索之后重新启动独立问答，也不能只保留最新一次搜索结果。

### **7.8 Step 6：Invalid Action Handling**

如果模型未生成可识别的 Search 或 Answer Action，则按照官方代码注入纠错提示，要求模型重新尝试。

具体纠错文本直接复用 `execute_predictions()` 中的官方实现。

不额外设计 Format Reward，也不对非法动作额外添加数值惩罚。

### **7.9 Step 7：终止条件**

原论文设置最大 Action Budget 为 4。

论文复现脚本对应：

```
max_turns=4
```

需要特别注意，官方 `run_llm_loop()` 在正常循环结束之后，还会对未完成的轨迹执行一次 **Final Rollout**。

Final Rollout 中不再执行真实搜索，即 `do_search=False`。

因此，官方实现中的 `max_turns=4` 并不简单等价于模型最多调用四次生成函数，而是常规交互循环之外还可能存在最后一次生成。

直接复用官方实现，确保 E03、E04 的生成预算与终止规则一致。

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com+2



### **7.10 完整交互示例**

以下是用于解释 Harness 的自拟示例，并非真实模型运行日志。

用户问题：

```
In which country was the director of
Interstellar born?
```

Turn 1 · Policy Model

```
<think>First identify the director.</think>
<search>Interstellar film director</search>
```

Environment Observation

```
<information>
Interstellar was directed by
Christopher Nolan.
</information>
```

Turn 2 · Policy Model

```
<think>Find Nolan's birthplace.</think>
<search>Christopher Nolan birthplace</search>
```

Environment Observation

```
<information>
Christopher Nolan was born in
London, England.
</information>
```

Turn 3 · Policy Model

```
<think>The birthplace identifies the country.</think>
<answer>United Kingdom</answer>
```

Search Count

**2**

Outcome Reward（假设标准答案匹配）

## **1.0**

E03 和 E04 均采用这种交互方式。

## **8. E03：Search-R1 (w/o RL)**

### **8.1 实验目标**

评估原始 Qwen2.5-3B-Instruct 在 Search-R1 Agent Harness 下的自主搜索与推理能力，获得强化学习训练前的性能基线。

### **8.2 实验配置**

| 配置项                    | 参数                      |
| ---------------------- | ----------------------- |
| Model                  | Qwen2.5-3B-Instruct     |
| Model Weights          | Hugging Face 原始权重       |
| Prompt                 | Search-R1 官方 Prompt     |
| Agent Harness          | 官方 LLMGenerationManager |
| Retriever              | E5-base-v2              |
| Corpus                 | Wikipedia 2018          |
| Retrieval Top-K        | 3                       |
| Max Turns              | 4                       |
| Max Start Length       | 2048                    |
| Max Prompt Length      | 4096                    |
| Max Response Length    | 500                     |
| Max Observation Length | 500                     |
| Evaluation Sampling    | Greedy Decoding         |
| 每题评估轨迹数                | 1                       |
| 参数更新                   | 无                       |

官方评估代码将 `do_sample=False`，并通过 `LLMGenerationManager` 执行多轮搜索，因此 E03 直接沿用这一机制。

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com



### **8.3 实验实施步骤**

**Step 1：加载原始模型。**

直接加载 `Qwen/Qwen2.5-3B-Instruct`。

**Step 2：运行官方 Agent Harness。**

对测试集中的每个问题进行自主搜索与推理，直到合法回答或耗尽交互预算。

**Step 3：提取最终答案。**

使用官方 `qa_em.py` 中的答案提取及归一化方法。

**Step 4：计算指标。**

统计七个测试数据集各自的 EM，以及七个数据集的宏平均 EM。

**Step 5：保存完整轨迹。**

记录每次模型生成、搜索 Query、检索结果、最终回答及奖励。

### **8.4 官方评估入口**

直接使用：

[Search-R1/scripts/nq_hotpotqa/evaluate.sh](https://github.com/PeterGriffinJin/Search-R1/blob/main/scripts/nq_hotpotqa/evaluate.sh?utm_source=chatgpt.com)

指定原始模型路径，并保持：

```
trainer.val_only=true
trainer.val_before_train=true
max_turns=4
retriever.topk=3
```

该脚本只进行评估，不开展参数更新。

也可以直接使用 E04 的 GRPO 训练入口，设置 `val_only=true`，从而避免额外初始化不必要的训练组件，但必须确认评估路径与官方一致。

### **8.5 E03 输出结果**

除最终准确率外，还需要记录 Agent 行为指标。

| 指标                         | 含义             |
| -------------------------- | -------------- |
| EM                         | 最终答案准确率        |
| Answer F1                  | 答案 Token 匹配程度  |
| Search Usage Rate          | 至少调用一次搜索的样本比例  |
| Average Search Count       | 平均搜索次数         |
| Valid Action Rate          | 有效动作比例         |
| Invalid Action Rate        | 非法动作比例         |
| Answer Completion Rate     | 成功输出答案标签的比例    |
| Average Generated Tokens   | 平均模型生成 Token 数 |
| Average Observation Tokens | 平均环境反馈 Token 数 |

其中 EM 为原论文的核心评价指标，其他指标主要用于本项目的行为分析，不改变模型训练目标。

## **9. E04：Search-R1 (GRPO)**

### **9.1 实验目标**

完全沿用 Search-R1 原论文的多轮强化学习方法，训练 Qwen2.5-3B-Instruct 自主完成以下任务：

- 判断是否需要搜索。
- 生成有效的搜索 Query。
- 利用检索信息进行推理。
- 根据已有信息决定后续搜索。
- 在获得充分信息后生成最终答案。

不对 GRPO 本身进行算法修改。

### **9.2 RL 训练框架**

采用 Search-R1 官方仓库内基于 veRL 实现的强化学习框架。

每个训练问题独立采样五条完整 Agent Trajectory，再执行组内 Advantage 估计。

框架主要组成：

| 模块                   | 实现方式                       |
| -------------------- | -------------------------- |
| RL Orchestration     | veRL + Ray                 |
| Actor Training       | PyTorch + FSDP             |
| Rollout Engine       | vLLM                       |
| Reference Model      | Frozen Qwen2.5-3B-Instruct |
| Reward               | Rule-based EM              |
| Advantage Estimation | GRPO                       |
| Policy Loss          | Clipped Policy Objective   |
| KL Regularization    | Low-variance KL            |
| Critic               | 不使用                        |

## **10. E04 强化学习完整训练流程**

### **10.1 Step 1：采样 Training Batch**

从 NQ + HotpotQA 训练集中采样一批问题。

原论文 Batch Size 为 512。

对每个问题，根据 GRPO 的 Group Size，将其扩展成五个独立的 Agent Rollout 实例。

\\[ G=5 \\]

同一个问题的五条轨迹使用相同的初始 Prompt，但独立进行随机采样、搜索和推理。

官方实现通过 `n_agent` 控制多轨迹扩展：

```
actor_rollout_ref.rollout.n_agent=5
```

需要注意，官方代码中的 `n_agent` 是多轮 Agent 轨迹数量，不应错误地同时将普通 vLLM 单轮采样数量 `n` 也设为 5，否则可能产生额外的采样倍增。

官方 `ray_trainer.py` 会在执行多轮 Agent Loop 之前扩展 Batch，并使用样本索引维护 GRPO 分组关系。

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com



### **10.2 Step 2：Multi-turn Rollout**

对每一个问题生成五条完整交互轨迹。

\\[ \tau_i=(y\_{i,1},o\_{i,1},\ldots,y\_{i,T_i}) \\]

其中：

- \\(y\_{i,t}\\)：Policy Model 第 \\(t\\) 轮生成的推理与动作。
- \\(o\_{i,t}\\)：Search Environment 返回的 Observation。
- \\(T_i\\)：该轨迹的实际交互轮数。

训练采样配置：

```
Temperature = 1.0
Top-p = 1.0
Group Size = 5
Max Turns = 4
Retrieval Top-K = 3
```

每条轨迹可以具有不同的搜索次数和推理过程。

### **10.3 Step 3：Reward Calculation**

完全沿用 Search-R1 的 Rule-based Outcome Reward。

\\[ R_i=\operatorname{EM}(a_i,a\_{\text{gold}}) \\]

奖励取值：

\\[ R_i= \begin{cases} 1,& \text{最终答案匹配任意合法标准答案}\\\ 0,& \text{否则} \end{cases} \\]

答案归一化包括大小写、标点、英文冠词和空白字符处理。

不使用过程奖励，不使用搜索次数惩罚，不额外设计格式奖励。

**必须复用官方奖励函数：**

`verl/utils/reward_score/qa_em.py`

这里有一个重要实现细节：

官方 RewardManager 会将有效 Prompt 和完整 Response 拼接后传入 `extract_solution()`。官方 Prompt 本身包含一组答案示例标签，因此答案提取函数要求匹配到至少两组完整答案标签，然后取最后一组作为模型答案。

如果只将模型 Response 传给原版函数，而没有传入 Prompt，即使模型正常输出一组答案标签，也可能被判定为未生成有效答案。

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com+1



因此，不要自行改变 RewardManager 的输入范围。

### **10.4 Step 4：GRPO Advantage Estimation**

对于同一个问题的五条轨迹，计算组内相对奖励。

\\[ A_i= \frac{R_i-\operatorname{mean}(R_1,\ldots,R_G)} {\operatorname{std}(R_1,\ldots,R_G)+\epsilon} \\]

例如，假设五条轨迹获得以下奖励：

同一问题的五条 Rollout

Trajectory 1

0

Trajectory 2

1

Trajectory 3

1

Trajectory 4

0

Trajectory 5

0

**组内平均 Reward**

**0.4**

成功轨迹获得正 Advantage，失败轨迹获得负 Advantage。

在标准 GRPO 下，一条完整轨迹的有效生成 Token 使用相同的 Outcome-level Advantage。

不计算 Step-level Advantage，不引入 GiGPO。

实际标准差计算、数值稳定项以及特殊分组处理均采用官方：

```
compute_grpo_outcome_advantage()
```

不自行重新实现 GRPO Advantage。

### **10.5 Step 5：Retrieved Token Loss Masking**

多轮搜索轨迹包含两种不同来源的 Token：

\<think>Reasoning 1\</think>

Mask = 1

\<search>Query 1\</search>

Mask = 1

\<information>Documents 1\</information>

Mask = 0

\<think>Reasoning 2\</think>

Mask = 1

\<search>Query 2\</search>

Mask = 1

\<information>Documents 2\</information>

Mask = 0

\<think>Reasoning 3\</think>

Mask = 1

\<answer>Final Answer\</answer>

Mask = 1

Mask = 1：参与策略优化。Mask = 0：保留在上下文中，但不直接参与 Policy Loss。

需要区分：

| Mask                      | 功能                  |
| ------------------------- | ------------------- |
| Attention Mask            | 决定模型可见的上下文 Token    |
| Retrieved Token Loss Mask | 决定哪些 Token 参与强化学习损失 |

检索文档必须对模型可见，但不能被当作模型自主采样的动作进行策略优化。

开启官方配置：

```
actor_rollout_ref.actor.state_masking=true
```

包括检索内容和环境注入的纠错文本在内，均应按照官方信息 Mask 的处理方式进行标记。

### **10.6 Step 6：Policy Loss**

采用原版 GRPO Clipped Policy Objective。

定义新旧 Policy 的概率比值：

\\[ \rho\_{i,t}(\theta)= \frac{\pi\_\theta(y\_{i,t}\mid s\_{i,t})} {\pi\_{\theta\_{\text{old}}}(y\_{i,t}\mid s\_{i,t})} \\]

简化的策略优化项为：

\\[ \mathcal L\_{\mathrm{clip}} =-\mathbb E\_{i,t} \left[ \min\left( \rho\_{i,t}A_i, \operatorname{clip}(\rho\_{i,t}, 1-\epsilon,1+\epsilon)A_i \right) \right] \\]

其中：

\\[ \epsilon=0.2 \\]

实际计算需要结合 Retrieved Token Loss Mask，只对有效 Policy Token 进行损失聚合。

### **10.7 Step 7：KL Regularization**

Reference Model 使用未训练的 Qwen2.5-3B-Instruct，训练过程中保持冻结。

整体优化目标包含 KL 正则项：

\\[ \mathcal L= \mathcal L\_{\mathrm{clip}} +\beta\mathcal L\_{\mathrm{KL}} \\]

其中：

\\[ \beta=0.001 \\]

采用官方脚本指定的 Low-variance KL 实现：

```
actor_rollout_ref.actor.use_kl_loss=true
actor_rollout_ref.actor.kl_loss_coef=0.001
actor_rollout_ref.actor.kl_loss_type=low_var_kl
```

上述公式用于说明训练核心机制。实际 Loss Reduction、Mask、Entropy 及其他默认项，应以选定版本的 veRL Actor 实现和最终解析后的配置为准，不自行替换损失函数。

### **10.8 Step 8：Policy Update**

执行以下步骤：

```
Collect Multi-turn Trajectories
             ↓
Compute Old Policy Log Probabilities
             ↓
Compute Reference Log Probabilities
             ↓
Calculate EM Rewards
             ↓
Calculate Group Advantage
             ↓
Apply Retrieved Token Mask
             ↓
Calculate Policy Loss + KL Loss
             ↓
Backward + Optimizer Step
             ↓
Synchronize Updated Policy to Rollout Engine
             ↓
Next Training Batch
```

更新 Policy Model 后，使用新策略继续采样多轮搜索轨迹。

## **11. E04 完整训练配置**

以下以原论文 Appendix B.2 为目标配置，代码参数参考 v0.2 官方训练脚本。

### **11.1 模型及 RL 配置**

| 参数                           | 原论文目标配置             |
| ---------------------------- | ------------------- |
| Model                        | Qwen2.5-3B-Instruct |
| Fine-tuning                  | 全参数微调               |
| RL Algorithm                 | GRPO                |
| Learning Rate                | 1e-6                |
| Learning Rate Warmup Ratio   | 0.285               |
| Training Steps               | 500                 |
| Train Batch Size             | 512                 |
| PPO Mini Batch Size          | 256                 |
| PPO Micro Batch Size         | 64                  |
| Group Size                   | 5                   |
| Clip Ratio                   | 0.2                 |
| KL Coefficient               | 0.001               |
| Reference Model              | 原始模型，冻结             |
| Critic                       | 无                   |
| Outcome Reward               | Exact Match         |
| Retrieved Token Loss Masking | True                |

### **11.2 Rollout 配置**

| 参数                           | 配置   |
| ---------------------------- | ---- |
| Max Turns                    | 4    |
| Max Start Length             | 2048 |
| Max Prompt Length            | 4096 |
| Max Response Length          | 500  |
| Max Observation Length       | 500  |
| Retrieval Top-K              | 3    |
| Rollout Temperature          | 1.0  |
| Rollout Top-p                | 1.0  |
| Rollout Tensor Parallel Size | 1    |
| vLLM GPU Memory Utilization  | 0.6  |

其中 `Max Start Length=2048` 来自官方复现脚本，其余主要配置与论文附录一致。

### **11.3 工程配置**

| 参数                          | 原论文或官方实现           |
| --------------------------- | ------------------ |
| GPU                         | 8 × H100           |
| Nodes                       | 1                  |
| Distributed Training        | FSDP               |
| Gradient Checkpointing      | True               |
| Parameter Offload           | True               |
| Gradient Offload            | True               |
| Optimizer Offload           | True               |
| Reference Parameter Offload | True               |
| Remove Padding              | True               |
| Rollout Engine              | vLLM               |
| Logging                     | WandB              |
| Checkpoint Interval         | 100 Steps          |
| Evaluation Interval         | 100 Steps（v0.2 脚本） |

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org+1

### **11.4 需要明确的论文与官方代码差异**

作者公开的 v0.2 训练脚本与最终论文中的部分实验配置并不完全一致。

| 配置                 | 论文 Appendix B.2 | v0.2 公开脚本  | 本实验目标       |
| ------------------ | --------------- | ---------- | ----------- |
| Training Steps     | 500             | 1005       | 500         |
| Model              | 3B-Instruct 实验组 | 默认 7B-Base | 3B-Instruct |
| Max Turns / Budget | 4               | 4          | 4           |
| Group Size         | 5               | 5          | 5           |
| Top-p              | 1.0             | 脚本未显式覆盖    | 显式设置 1.0    |
| Warmup Ratio       | 0.285           | 0.285      | 0.285       |

当前仓库默认 YAML 中的 Top-p 为 0.95，因此不能只依赖脚本中的默认继承值。

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com+1



本实验以正式论文配置为目标，使用官方 v0.2 实现，显式修改必要的模型及超参数设置。

不重新实现底层强化学习算法。

### **11.5 训练脚本需要修改的关键配置**

从官方 v0.2 脚本复制一份实验配置，只修改必要参数。

```
export BASE_MODEL='Qwen/Qwen2.5-3B-Instruct'
export EXPERIMENT_NAME='search-r1-grpo-3b-instruct'
export DATA_DIR='data/nq_hotpotqa_train'
```

核心参数覆盖如下：

```
algorithm.adv_estimator=grpo

actor_rollout_ref.model.path=$BASE_MODEL
actor_rollout_ref.actor.optim.lr=1e-6
actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285

actor_rollout_ref.actor.use_kl_loss=true
actor_rollout_ref.actor.kl_loss_coef=0.001
actor_rollout_ref.actor.kl_loss_type=low_var_kl

actor_rollout_ref.actor.clip_ratio=0.2
actor_rollout_ref.actor.state_masking=true

actor_rollout_ref.rollout.n_agent=5
actor_rollout_ref.rollout.temperature=1.0
actor_rollout_ref.rollout.top_p=1.0

data.max_start_length=2048
data.max_prompt_length=4096
data.max_response_length=500
data.max_obs_length=500

trainer.total_training_steps=500
trainer.save_freq=100
trainer.test_freq=100

max_turns=4
retriever.topk=3
```

上述为需要确认或覆盖的核心配置，并非完整独立训练脚本。其余参数保留官方 v0.2 脚本及 YAML 配置。

## **12. 低算力环境适配原则**

原论文使用 8 张 H100，因此需要先检查实际硬件是否能够运行官方配置。

### **12.1 不允许修改的核心内容**

| 内容                      | 要求      |
| ----------------------- | ------- |
| 任务定义                    | 保持      |
| Prompt                  | 保持      |
| Agent Harness           | 保持      |
| EM Reward               | 保持      |
| GRPO Advantage          | 保持      |
| Retrieved Token Masking | 保持      |
| KL Loss                 | 保持      |
| 检索语料                    | 优先保持    |
| Retriever               | 优先保持    |
| Group Size              | 优先保持为 5 |
| Max Turns               | 优先保持为 4 |

### **12.2 允许调整的工程配置**

| 配置项                     | 调整原则                |
| ----------------------- | ------------------- |
| GPU 数量                  | 根据实际设备              |
| Micro Batch Size        | 优先减小                |
| Mini Batch Size         | 根据显存调整              |
| Gradient Accumulation   | 用于维持合理有效 Batch Size |
| Rollout 并行数量            | 根据显存调整              |
| vLLM Memory Utilization | 根据显存调整              |
| CPU Offload             | 优先保留                |
| 训练数据规模                  | 初期允许使用子集            |
| Training Steps          | 预实验允许减少             |
| LoRA                    | 全参数训练无法运行时采用        |

如果需要修改 Group Size、Token Budget、微调方式或检索器，则必须记录这些变化，并将结果标记为资源受限复现，而不是完全复现原论文。

### **12.3 软件环境**

官方 README 提供的原始环境参考：

| 组件         | 官方版本  |
| ---------- | ----- |
| Python     | 3.9   |
| PyTorch    | 2.4.0 |
| CUDA Wheel | cu121 |
| vLLM       | 0.6.3 |
| veRL       | 仓库内版本 |

[image](https://www.google.com/s2/favicons?domain=https://raw.githubusercontent.com\&sz=32)

raw\.githubusercontent.com

实际安装之前，需要检查当前 GPU 架构、驱动及 CUDA 兼容性。若旧版 PyTorch 或 vLLM 不支持当前硬件，可以进行必要的依赖升级，但应尽量保持原有 Agent 与 RL 算法行为不变。

## **13. 实验实施顺序**

### **01**

**准备官方代码与软件环境**

下载 Search-R1、确定代码版本、安装依赖并检查硬件兼容性。

### **02**

**准备数据和模型**

下载官方训练测试数据、Qwen 模型、Wikipedia 语料和 E5 索引。

### **03**

**启动 Search Environment**

验证检索服务、Top-K、文档 ID 及检索结果。

### **04**

**验证 Agent Harness**

使用原始模型测试直接回答、单次搜索、多次搜索、非法动作和终止条件。

### **05**

**完成 E03 评估**

使用原始模型完成训练前的测试集评估并保存轨迹。

### **06**

**GRPO Smoke Test**

检查五轨迹采样、Reward、Advantage、Loss Mask、反向传播及权重更新。

### **07**

**正式开展 E04 训练**

尽可能沿用论文配置训练，记录所有训练日志并定期保存 Checkpoint。

### **08**

**完成 E04 评估**

使用与 E03 完全相同的评估流程评价训练后的模型。

### **09**

**训练前后对比分析**

统计 EM 提升、搜索行为变化、训练稳定性及资源开销。

其中，Step 6 需要重点检查以下问题：

| 检查项                    | 验收标准                    |
| ---------------------- | ----------------------- |
| Group Sampling         | 每个问题恰好对应五条轨迹            |
| Group Indexing         | Batch 重排后分组关系仍然正确       |
| Multi-turn Rollout     | 模型能够真实调用检索服务            |
| Reward Extraction      | 能正确提取模型最终答案             |
| Reward Calculation     | 正确答案得 1，错误答案得 0         |
| Advantage              | 存在奖励差异时能产生有效 Advantage  |
| Observation Mask       | 检索 Token 不直接参与策略损失      |
| Backward               | 正常计算梯度，无 NaN            |
| Policy Update          | Actor 权重确实发生变化          |
| Weight Synchronization | Rollout Engine 使用更新后的权重 |

通过 Smoke Test 后再进行正式训练。

## **14. 实验评价与结果分析**

### **14.1 原论文参考结果**

E04 对应原论文 Table 3 中的 Qwen2.5-3B-Instruct + GRPO 实验。

| 数据集             | E03（待测） | E04（待测） | 原论文 E04 参考结果 |
| --------------- | ------- | ------- | ------------ |
| NQ              | —       | —       | 39.7%        |
| TriviaQA        | —       | —       | 56.5%        |
| PopQA           | —       | —       | 39.1%        |
| HotpotQA        | —       | —       | 33.1%        |
| 2WikiMultiHopQA | —       | —       | 31.0%        |
| MuSiQue         | —       | —       | 12.4%        |
| Bamboogle       | —       | —       | 23.2%        |
| **Average EM**  | —       | —       | **33.6%**    |

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org

### **Search-R1 3B-Instruct + GRPO 原论文结果**

NQ

39.7%

TriviaQA

56.5%

PopQA

39.1%

HotpotQA

33.1%

2Wiki

31.0%

MuSiQue

12.4%

Bamboogle

23.2%

**七数据集平均 EM**

# **33.6%**

以上为原论文结果，不是本项目已经取得的实验结果。

### **14.2 核心评价指标**

原论文核心指标为 EM：

\\[ \mathrm{EM}=\frac{1}{N}\sum\_{i=1}^{N} \operatorname{EM}(a_i,a_i^\*) \\]

七个数据集的平均 EM 采用宏平均：

\\[ \mathrm{Avg.EM} =\frac{1}{7}\sum\_{j=1}^{7}\mathrm{EM}\_j \\]

强化学习带来的实际性能提升定义为：

\\[ \Delta\mathrm{EM} =\mathrm{EM}\_{E04}-\mathrm{EM}\_{E03} \\]

同时报告相对提升：

\\[ \mathrm{Relative\ Improvement} =\frac{\mathrm{EM}\_{E04}-\mathrm{EM}\_{E03}} {\mathrm{EM}\_{E03}}\times100\\% \\]

当 E03 指标为零时，不计算相对提升。

### **14.3 Agent 行为对比**

| 指标                         | E03 | E04 | 变化 |
| -------------------------- | --- | --- | -- |
| Average EM                 | —   | —   | —  |
| Answer F1                  | —   | —   | —  |
| Search Usage Rate          | —   | —   | —  |
| Average Search Count       | —   | —   | —  |
| Valid Action Rate          | —   | —   | —  |
| Invalid Action Rate        | —   | —   | —  |
| Zero-search Rate           | —   | —   | —  |
| Answer Completion Rate     | —   | —   | —  |
| Average Generated Tokens   | —   | —   | —  |
| Average Observation Tokens | —   | —   | —  |

重点分析强化学习是否改善了：

- 搜索时机与搜索频率。
- Query 的有效性。
- 多轮搜索及推理能力。
- 工具调用格式遵循能力。
- 最终任务准确率。

### **14.4 RL 训练曲线**

E04 训练过程中应记录：

| 指标                    | 用途           |
| --------------------- | ------------ |
| Train Mean Reward     | 判断学习效果       |
| Validation EM         | 判断泛化表现       |
| Reward Variance       | 分析奖励差异       |
| Effective Group Ratio | 分析有效 GRPO 信号 |
| Policy Loss           | 监控策略训练       |
| Policy Entropy        | 监控探索程度       |
| KL Divergence         | 监控策略偏移       |
| Gradient Norm         | 检查训练稳定性      |
| Response Length       | 分析轨迹长度       |
| Valid Search Count    | 分析搜索行为       |
| Peak GPU Memory       | 记录显存开销       |
| Rollout Throughput    | 记录采样效率       |

其中，有效奖励组比例定义为：

\\[ P\_{\mathrm{effective}}= \frac{1}{M}\sum\_{j=1}^{M} \mathbb I\left(\operatorname{Var}(R_j)>0\right) \\]

该指标仅用于分析，不引入 Dynamic Sampling，不改变 GRPO 的训练数据分布。

### **14.5 Checkpoint 选择**

Search-R1 原论文指出，GRPO 相比 PPO 收敛较快，但可能出现 Reward Collapse。

因此遵循论文 Appendix B.2 的规则：

- 每隔 100 Steps 保存一次 Checkpoint。
- 训练未坍缩时，评估最终 Checkpoint。
- 训练发生坍缩时，根据训练 Reward 曲线选择最近一次稳定 Checkpoint。
- 不根据最终测试集最高 EM 挑选模型。
- 记录最终使用的 Checkpoint Step 和选择原因。

这样可以避免测试集选择偏差，并尽可能保持与论文一致的评估方式。

## **15. 实验交付要求**

完成 E03 和 E04 后，需要保存以下实验产物：

| 产物                 | 内容                                |
| ------------------ | --------------------------------- |
| Experiment Config  | 完整解析后的训练与评估配置                     |
| Environment Record | GPU、CUDA、PyTorch、vLLM、Git Commit  |
| E03 Results        | 原始模型测试集指标                         |
| E04 Results        | RL 后模型测试集指标                       |
| Training Logs      | 完整强化学习日志                          |
| Model Checkpoints  | 训练期间及最终模型权重                       |
| Agent Trajectories | 训练前后完整搜索交互轨迹                      |
| Comparison Tables  | E03 与 E04 对照结果                    |
| Training Figures   | Reward、Entropy、KL、Search Count 曲线 |
| Experiment Report  | 实验结果、资源开销、问题与结论                   |

最终报告建议命名为：

`search_r1_reproduction_report.md`

报告需要明确说明：

1. E03 和 E04 的实际实验配置。
2. 是否成功复现完整 Search-R1 训练链路。
3. 相比原论文进行了哪些必要的工程适配。
4. 强化学习前后各数据集的真实指标变化。
5. 模型搜索行为及典型交互轨迹的变化。
6. 是否出现训练坍缩及采用的 Checkpoint。
7. 当前实验的局限性。

## **16. 当前实验范围与限制**

本阶段只完成以下两个实验：

## **E03**

**Search-R1 (w/o RL)**

Qwen2.5-3B-Instruct

&#x20;官方 Prompt

&#x20;官方 Harness

&#x20;官方 Retriever

&#x20;强化学习

## **E04**

**Search-R1 (GRPO)**

Qwen2.5-3B-Instruct

&#x20;官方 Prompt

&#x20;官方 Harness

&#x20;官方 Retriever

&#x20;官方 GRPO

暂时不开展：

- SFT 冷启动。
- GiGPO。
- Information Gain Reward。
- Evidence Reward。
- Search Cost Penalty。
- Dynamic Sampling。
- Retriever / Reranker 微调。
- Multi-Agent。
- 自定义 Prompt 或 Harness 优化。

**当前唯一核心目标是成功复现 Search-R1 原版 GRPO 方法，并通过 E03 与 E04 的对照实验，获得可靠的 Agentic RL 训练收益。**

本方案已经根据正式论文及官方 v0.2 复现脚本核对。其中论文与公开脚本存在的训练步数、默认模型及 Top-p 配置差异已明确标注。Prompt 要求直接读取官方数据而非手工转写，以避免格式差异。目前尚未实际运行代码，因此硬件兼容性、显存占用及原论文 Checkpoint 的精确训练配置仍需在实施时验证。