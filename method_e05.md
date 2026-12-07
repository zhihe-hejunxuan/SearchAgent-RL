# SearchAgent-RL：E05 实验方案（Similarity-based GiGPO）

> **文档用途**：单独提交复核时的**唯一**材料。本文自包含：算法规格、完整核心代码、目标超参、已知偏差与评测协议均已内嵌，不依赖仓库其他文件。  
> **实验地位**：Phase 2.1 — 多轮信用分配；相对 E04（GRPO）的算法对照，**非**在 E04 权重上继续训。  
> **状态**：方案已编码；正式大规模训练前须按 §11 修正草稿配置。

---

## 0. 一句话定义

**E05** = 与 E03/E04 **相同**的基础模型初始化（`Qwen2.5-3B-Instruct`）、**相同**的检索语料/服务、**相同**的最终评测协议（官方 Prompt + EM / N=128 / seed=42 / greedy），但训练算法换为 **verl-agent 中的 Similarity-based GiGPO**（`algorithm.adv_estimator=gigpo` + `enable_similarity=True`）。

| 实验 | 训练框架 | Advantage | 是否更新参数 | 评测协议 |
|------|----------|-----------|--------------|----------|
| E03 | — | — | 否 | Search-R1 Harness / greedy / N=128 |
| E04 | **Search-R1** 官方 veRL | **GRPO**（仅 episode） | 是（full FT） | 同上 |
| E05 | **verl-agent** | **GiGPO**（episode + step，相似度分组） | 是 | 同上（**训练栈不同，评测必须对齐**） |

> **复核要点**：E04 与 E05 **训练代码栈不同**（Search-R1 vs verl-agent）。这是 GiGPO 实现位置决定的硬约束。对照公平性依赖：同一初始化、同一检索、同一评测协议；算法差异是唯一主变量。

---

## 1. 实验目标与假设

### 1.1 目标

1. 复现 GiGPO（NeurIPS 2025）在搜索增强问答上的 **Similarity-based** 变体。
2. 验证相对 **同预算 GRPO（E04）**：step-level credit assignment 是否改善 EM / 多轮搜索行为。
3. 相对 **E03（未 RL）** 报告绝对收益。

### 1.2 核心假设

普通 GRPO 只对整条轨迹给一个 outcome reward，再在同问题的 G 条轨迹间做相对优势；**难以区分**「哪一步搜索」贡献更大。GiGPO 在 episode 优势之外，按 **anchor observation（环境状态文本）** 把不同轨迹的同一步骤聚成 step-group，再算 step-level 优势并加权融合。

### 1.3 非目标

- 不在 E04 checkpoint 上继续训 GiGPO 后直接对比。
- 不把论文绝对 Avg EM（42.1%）当作本仓库达标线。
- 本阶段不做 Evidence Reward（E07–E10）与 Embedding 相似度分组（E06）。

---

## 2. 参考论文与公式映射

### 2.1 论文

**Group-in-Group Policy Optimization for LLM Agent Training**  
- arXiv: https://arxiv.org/abs/2505.10978  
- 官方实现仓库: https://github.com/langfengQ/verl-agent  
- 本实验 vendored 提交（实施时再核对）：`20bd331bdbc9026a5668e11362178e10ab7400c8`

| 论文 | 含义 | 本文 §13 函数名 |
|------|------|-----------------|
| Eq.3 | Episode-level 相对优势 | `episode_norm_reward` |
| Eq.5 | Step 折扣回报 \(G_t=\sum_{k=t}^{T}\gamma^{k-t} r_k\) | `compute_step_discounted_returns` |
| Eq.6 | Anchor state 分组 | `build_step_group` |
| Eq.7 | Step-level 相对优势 | `step_norm_reward` |
| Eq.8 | 联合优势 \(A = A^{ep} + \omega A^{step}\) | `compute_gigpo_outcome_advantage` |

---

## 3. 算法规格（必须与 §13 代码一致）

### 3.1 输入字段

每个训练样本（一步决策）至少包含：

| 字段 | 位置 | 含义 |
|------|------|------|
| `token_level_rewards` | batch | 由 episode outcome（及 optional penalty）展开到 token |
| `step_rewards` | batch | 由 `compute_step_discounted_returns` 得到的逐步折扣回报 |
| `response_mask` | batch | 有效生成 token mask |
| `anchor_obs` | non_tensor | **纯文本**环境状态（无 history 装饰），用于 step 分组 |
| `uid` / `index` | non_tensor | 同一问题的 episode group id |
| `traj_uid` / `traj_index` | non_tensor | 轨迹 id |
| `rewards` | non_tensor | 环境逐步即时奖励（搜索中间步通常为 0，终局为 EM∈{0,1}） |
| `active_masks` | non_tensor | 轨迹内有效步 |

### 3.2 Episode-level advantage（Eq.3）

对同一 `uid` 下各轨迹 outcome score \(R_i=\sum_t token\_level\_rewards_{i,t}\)：

\[
A^{ep}_i =
\begin{cases}
R_i - \mu_{uid} & \text{mode=mean\_norm} \\
\dfrac{R_i - \mu_{uid}}{\sigma_{uid}+\epsilon} & \text{mode=mean\_std\_norm}
\end{cases}
\]

再广播到该步全部 response token，并乘 `response_mask`。

### 3.3 Step discounted return（Eq.5）

对每条轨迹，从末步向前：

\[
G_t = r_t + \gamma G_{t+1},\quad G_{T+1}=0
\]

其中 \(r_t\) 来自环境 `rewards`。搜索任务：**中间步 \(r_t=0\)**，终局 \(r_T\in\{0,1\}\)（EM）。因此 \(G_t=\gamma^{T-t} r_T\)。

默认 **`algorithm.gamma=0.95`**（官方 Search 配置）。

Trainer 在 `adv_estimator==gigpo` 时注入 `step_rewards`（完整逻辑见 §13.5）。

### 3.4 Anchor state grouping（Eq.6）— Similarity 变体

**状态定义**：`anchor_obs` 为文本 observation（问题 / 检索返回后的状态文本等，**不含**额外 history 包装）。

**Exact mode**（`enable_similarity=False`）：同一 `uid` 内，对完全相同的 obs 聚为一簇。

**Similarity mode**（E05 必须开启）：同一 `uid` 内在线聚类：

```text
are_similar(a, b) := SequenceMatcher(None, a, b).ratio() >= similarity_thresh
```

- 使用 Python `difflib.SequenceMatcher`（**字符级**序列比，非 embedding）。
- `similarity_thresh ∈ (0,1)`；官方 Search 配置用 **0.9**。
- 新 obs 与已有簇代表 `rep` 比较，命中则并入，否则新建簇；每簇分配 UUID → `step_group_uid`。

### 3.5 Step-level advantage（Eq.7）

在同一 `step_group_uid` 内，对 `step_rewards` 做与 episode 相同的 mean / mean-std 归一化，再广播到 token。

### 3.6 联合优势（Eq.8）

\[
A = A^{ep} + \omega\, A^{step}
\]

- \(\omega =\) `algorithm.gigpo.step_advantage_w`（官方 Search：**1.0**）
- `mode`：官方 Search 用 **`mean_std_norm`**（`remove_std=False`）

### 3.7 Invalid action penalty（verl-agent 额外项）

官方 Search 配置开启：

- `actor.use_invalid_action_penalty=True`
- `invalid_action_penalty_coef=0.01`

从终局 token reward 与 `step_rewards` 同时扣减（完整逻辑见 §13.6）。E05 应保持开启，与官方一致。

### 3.8 与 GRPO 的差异清单（复核检查表）

| 项目 | GRPO（E04 / Search-R1） | GiGPO（E05 / verl-agent） |
|------|-------------------------|---------------------------|
| Advantage | 仅 episode group norm | episode + step（按状态分组） |
| Step return | 无 | \(\gamma\)-折扣 |
| 状态分组 | 无 | exact 或 similarity |
| 训练入口 | Search-R1 `main_ppo` | verl-agent `main_ppo` |
| Agent 循环 | Search-R1 llm_agent | verl-agent SearchEnv + rollout |
| Group 大小配置键 | `rollout.n_agent` | `env.rollout.n` |
| Observation masking | Search-R1 `state_masking` | verl-agent 自有 loss/mask 路径（需单独确认） |

---

## 4. 环境与奖励

### 4.1 交互协议

与 Search-R1 语义对齐（skyrl SearchEnv）：

1. 模型可输出 `<search>query</search>` → 环境调用检索 → 观测包在 `<information>...</information>`。
2. 模型输出 `<answer>...</answer>` 或达到 `max_turns` → episode 结束。
3. **仅终局**调用 `compute_score`：从对话中提取最后一个 `<answer>`，与 `ground_truth["target"]` 做 normalize 后 EM。

完整奖励与 EM 代码见 §13.7–§13.8。

### 4.2 检索

- 服务：本仓库检索服务，默认 `http://127.0.0.1:8000/retrieve`
- 索引：wiki-18 E5 Flat（与 E03/E04 相同）
- `topk` 默认 **3**（与 E03/E04 对齐）

### 4.3 `max_steps` / `history_length`

官方 Search 配置：

- `env.max_steps=4`（≡ E03/E04 `max_turns=4`）
- `env.history_length=4`
- `env.rollout.n=5`（group size G=5）

---

## 5. 数据与初始化

### 5.1 初始化（硬约束）

- **模型**：`Qwen2.5-3B-Instruct` 官方权重。
- **禁止**从 E04 GRPO checkpoint 初始化后再声称「E04 vs E05」。
- 可选：与 E04 相同的随机种子策略；记录 `env.seed`。

### 5.2 训练数据（硬约束建议）

| 应用 | 必须使用 | 禁止 |
|------|----------|------|
| E05 训练 | Search-R1 官方 parquet：`data/raw/nq_hotpotqa_train/train.parquet`（含官方 prompt） | `data/processed/phase0/*.parquet`（历史改写 prompt，**已导致旧 GRPO 脚本废弃**） |
| 正式评测 | 与 E03 相同抽样：官方 `test.parquet`，`max_samples=128`，`seed=42`，greedy | 仅用训练日志 `critic/score/mean` 代替测集 EM |

> 当前本仓库 E05 **草稿训练命令**仍默认使用 `processed/phase0/*.parquet` —— **这是已知缺陷，正式 E05 必须改掉**（见 §11）。

### 5.3 评测协议（与 E01–E04 对齐）

正式 Overall EM 必须走与 E03 相同的 Agent Harness：

- `max_samples=128`
- `seed=42`
- 解码：**greedy**（temperature=0）
- 报告：Overall EM、F1、search_usage_rate、avg_search_turns、valid_action_rate
- 对照表至少包含：E01 / E02 / E03 / E04(best ckpt) / E05

多卡分片评测时按样本 shard 后聚合，结果应与单卡一致（均值）。

---

## 6. 锁定超参（本仓库 E05 「目标配置」）

下列配置以 **verl-agent 官方 Search+GiGPO 参考命令**为母本（完整命令见 §13.9），缩放到 **Qwen2.5-3B-Instruct**，并与 E04 对齐可控变量。

### 6.1 算法（不可随意改）

| 键 | 目标值 | 来源 |
|----|--------|------|
| `algorithm.adv_estimator` | `gigpo` | 官方 |
| `algorithm.gamma` | `0.95` | 官方 Search |
| `algorithm.gigpo.step_advantage_w` | `1.0` | 官方 |
| `algorithm.gigpo.mode` | `mean_std_norm` | 官方 Search |
| `algorithm.gigpo.enable_similarity` | `True` | **E05 定义** |
| `algorithm.gigpo.similarity_thresh` | `0.9` | 官方 Search |
| `algorithm.use_kl_in_reward` | `False` | 官方 |
| `actor.use_kl_loss` | `True` | 官方 |
| `actor.kl_loss_coef` | `0.001` | 官方 |
| `actor.kl_loss_type` | `low_var_kl` | 官方 |
| `actor.entropy_coeff` | `0` | 官方 |
| `actor.use_invalid_action_penalty` | `True` | 官方 |
| `actor.invalid_action_penalty_coef` | `0.01` | 官方 |

### 6.2 与 E04 对齐的可控变量

| 变量 | E04（已跑） | E05 目标 |
|------|-------------|----------|
| 初始化 | Instruct | **相同** |
| Group size G | 5 | **5**（`env.rollout.n`） |
| max turns | 4 | **4**（`env.max_steps`） |
| lr | 1e-6 | **1e-6** |
| 检索 | wiki-18 E5 topk=3 | **相同** |
| 训练数据 | 官方 nq_hotpotqa parquet | **相同** |
| 评测 | harness N=128 seed=42 greedy | **相同** |

### 6.3 工程默认（可按 GPU 调整，但必须记录）

| 键 | 建议起点 | 备注 |
|----|----------|------|
| `actor.optim.lr_warmup_steps_ratio` | 官方 Search `0.1`；或与 E04 对齐 `0.285` | **二选一必须写进 run_config**；推荐先官方 0.1 |
| `data.train_batch_size` | 官方 256；本机可降到 64/60 | 需满足并行与 G 整除约束 |
| `data.max_prompt_length` | 4096 | 官方 |
| `data.max_response_length` | 512 | 官方 Search（E04 Search-R1 为 500 — 差异需记录） |
| `env.history_length` | 4 | 官方 |
| `trainer.total_epochs` | 1（官方）或换算等价 step 预算 | 与 E04 的 step 预算对齐方式必须明确 |
| LoRA | 官方 7B Search 为 **全量**；本仓库草稿开了 LoRA | **正式 E05 建议全量 FT**，与 E04 一致；若显存不够再 LoRA 并降级声明「非严格对照」 |
| `rollout.name` | `vllm` | verl-agent 训练环境 |
| `gpu_memory_utilization` | 0.5–0.6 | 视共享节点空闲显存 |

### 6.4 官方算法关键片段（摘自官方 Search 配置）

```bash
algorithm.adv_estimator=gigpo
algorithm.gamma=0.95
algorithm.gigpo.step_advantage_w=1.0
algorithm.gigpo.mode=mean_std_norm
algorithm.gigpo.enable_similarity=True
algorithm.gigpo.similarity_thresh=0.9
env.env_name=search
env.max_steps=4
env.rollout.n=5
env.history_length=4
env.search.search_url='http://127.0.0.1:8000/retrieve'
```

完整官方参考命令见 §13.9（面向 7B；**勿直接当本仓库 3B 命令**）。

---

## 7. 训练流程（逻辑）

```text
for each training batch of questions:
  1. 对每个问题采样 G 条多轮轨迹（env.search ↔ LLM）
  2. 逐步记录 rewards（中间 0 / 终局 EM）、anchor_obs、traj_uid、uid
  3. 若 GiGPO:
       step_rewards = discount(rewards, gamma)
  4. 可选 invalid_action_penalty 修正 token reward 与 step_rewards
  5. compute_gigpo_outcome_advantage → advantages
  6. PPO/GRPO-style policy update（use_kl_loss）
  7. 定期 save / val
```

伪代码（优势部分，等价于 §13.1–§13.4）：

```python
def gigpo_advantage(token_level_rewards, step_rewards, response_mask,
                    anchor_obs, uid, traj_uid, *,
                    omega=1.0, mode="mean_std_norm",
                    enable_similarity=True, similarity_thresh=0.9, eps=1e-6):
    remove_std = (mode != "mean_std_norm")
    A_ep = episode_norm_reward(token_level_rewards, response_mask, uid, traj_uid,
                               eps, remove_std)
    step_gid = build_step_group(anchor_obs, uid, enable_similarity, similarity_thresh)
    A_step = step_norm_reward(step_rewards, response_mask, step_gid, eps, remove_std)
    return A_ep + omega * A_step
```

---

## 8. 本仓库启动配置（当前草稿 vs 目标）

### 8.1 正式 E05 目标命令骨架（修复 §11 后）

```bash
# 环境：verl-agent conda；检索服务先就绪；训卡与检索卡隔离
# 数据：官方 parquet（不是 phase0）
TRAIN_DATA="<RAW>/nq_hotpotqa_train/train.parquet"
VAL_DATA="<RAW>/nq_hotpotqa_train/test.parquet"
MODEL="<Qwen2.5-3B-Instruct>"

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=gigpo \
  algorithm.gamma=0.95 \
  algorithm.gigpo.step_advantage_w=1.0 \
  algorithm.gigpo.mode=mean_std_norm \
  algorithm.gigpo.enable_similarity=True \
  algorithm.gigpo.similarity_thresh=0.9 \
  data.train_files="${TRAIN_DATA}" \
  data.val_files="${VAL_DATA}" \
  actor_rollout_ref.model.path="${MODEL}" \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.use_invalid_action_penalty=True \
  actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
  algorithm.use_kl_in_reward=False \
  env.env_name=search \
  env.max_steps=4 \
  env.rollout.n=5 \
  env.history_length=4 \
  env.search.search_url="http://127.0.0.1:8000/retrieve" \
  trainer.experiment_name=e05_gigpo_sim0.9_qwen25_3b \
  # … 其余工程 knobs 按 §6；默认不要开 LoRA …
```

每次 run 必须落盘 run_config（Git commit、GPU 列表、全部 Hydra overrides）。

### 8.2 当前草稿命令（含已知偏差，§11）

以下为仓库现有 E05 草稿实际发出的 Hydra 覆盖项（**在修复前不得称为合格 E05 主结果**）：

```bash
# 草稿偏差摘要：
# - 数据：processed/phase0/*.parquet（应改为官方 raw parquet）
# - group_size：默认 4（应改为 5）
# - 启用 LoRA rank=64（正式对照建议全量 FT）
# - max_response_length=512；warmup=0.1

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    data.train_files="<PROCESSED>/phase0/train.parquet" \
    data.val_files="<PROCESSED>/phase0/test.parquet" \
    data.train_batch_size=64 \
    data.val_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="<Qwen2.5-3B-Instruct>" \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=mean_std_norm \
    algorithm.gigpo.enable_similarity=True \
    algorithm.gigpo.similarity_thresh=0.9 \
    env.env_name=search \
    env.max_steps=4 \
    env.rollout.n=4 \
    env.history_length=4 \
    env.search.search_url="http://127.0.0.1:8000/retrieve" \
    trainer.critic_warmup=0 \
    trainer.total_epochs=1 \
    trainer.val_before_train=True
```

---

## 9. 日志与选 ckpt

建议监控：

| 指标 | 含义 |
|------|------|
| episode reward / EM proxy | 终局正确率（训练 batch，噪声大） |
| `Avg size of step-level group` | `build_step_group` 打印；过小则相似度分组失效 |
| entropy / kl_loss | 坍缩与偏移 |
| invalid action rate | 格式/工具调用质量 |
| step time / GPU mem | 工程稳定性 |

**选 ckpt**：不要迷信单步 train score 尖峰（E04 上曾出现尖峰评测更差）。优先：

1. 验证集 / harness EM；
2. 平滑后的 reward + 稳定 entropy；
3. step-group 平均大小合理（明显 >1）。

---

## 10. 成功标准（本项目）

1. Smoke：无 OOM/崩溃，loss/reward 有限步更新。
2. 正式：在 **E03 同协议** 下 Overall EM **显著高于 E03（33.59%）**。
3. 对照：相对 E04 最优 ckpt，报告 ΔEM；若不及 E04，分析 step-group 统计与搜索轮数，而非只报一个数。
4. 文档：配置、commit、GPU、数据路径可复现。

论文参考（不可当作本仓库结果）：GiGPO Avg EM 42.1%（多数据集宏平均，设定不同）。

---

## 11. 已知偏差与修复清单（复核重点）

| # | 现状 | 风险 | 修复 |
|---|------|------|------|
| 1 | 草稿使用 `processed/phase0/*.parquet` | Prompt 可能非官方 Search-R1 → **与 E03/E04 不可比** | 改为官方 raw `nq_hotpotqa_train/*.parquet` |
| 2 | 草稿默认 `env.rollout.n=4` | 与 E04 的 G=5、官方 Search G=5 不一致 | E05 强制 `env.rollout.n=5` |
| 3 | 草稿启用 LoRA rank=64 | 与 E04 full FT 不对等 | 正式跑关闭 LoRA；不够显存再声明降级 |
| 4 | E04 在 Search-R1，E05 在 verl-agent | 框架差引入隐蔽变量 | 评测统一用 E03 harness；训练侧尽量对齐超参并写明框架差 |
| 5 | `max_response_length` 512 vs E04 的 500 | 轻微生成预算差 | 记录；可选改为 500 |
| 6 | `warmup` 0.1 vs E04 0.285 | 优化轨迹不同 | 选一种并在报告固定 |
| 7 | 共享节点 OOM | 外来进程占卡 | 训卡与检索卡物理隔离；VLLM util 留余量 |

---

## 12. 待决事项（启动正式训练前勾选）

- [ ] 确认 verl-agent commit 并写入 run_config  
- [ ] 训练数据改为官方 raw parquet，并抽样检查 prompt 含 `<search>` / `<answer>` / `Question:`  
- [ ] 锁定 G=5、max_steps=4、sim_thresh=0.9、gamma=0.95、ω=1.0、mode=mean_std_norm  
- [ ] 决定 full FT vs LoRA，并更新对照声明  
- [ ] 决定 warmup 0.1 vs 0.285  
- [ ] 与 E04 对齐「等价训练预算」口径（steps / tokens / epochs）  
- [ ] 评测协议演练通过（N=128 / seed=42 / greedy）  
- [ ] 检索服务与训练 GPU 无争用  

---

## 13. 核心代码全文（复核对照）

以下均摘自本仓库 vendored **verl-agent**（commit `20bd331…`）。复核时以本节代码为准。

### 13.1 GiGPO 核心：`compute_gigpo_outcome_advantage` 及全部辅助函数

```python
# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.  (Apache-2.0)
# Source module: gigpo/core_gigpo.py

import numpy as np
import torch
from collections import defaultdict, Counter
from verl import DataProto
import uuid

from difflib import SequenceMatcher
from typing import Sequence, List, Dict, Any


def to_hashable(x):
    """Convert an object into a hashable type (used for clustering/grouping)."""
    if isinstance(x, (int, float, str, bool)):
        return x
    elif isinstance(x, (np.integer, np.floating)):
        return x.item()
    elif isinstance(x, np.ndarray):
        return tuple(x.flatten())
    elif isinstance(x, (list, tuple)):
        return tuple(to_hashable(e) for e in x)
    elif isinstance(x, dict):
        return tuple(sorted((k, to_hashable(v)) for k, v in x.items()))
    else:
        raise TypeError(f"Unsupported type: {type(x)}")


def summarize_group_size(group_size: list):
    counts = Counter(group_size)
    total = sum(counts.values())
    max_size = max(counts)
    summary = {}
    for size in range(1, max_size + 1):
        cnt = counts.get(size, 0)
        prop = cnt / total if total > 0 else 0
        summary[size] = (cnt, prop)
    print("Summary of step-level group sizes:")
    print("Size | Count | Proportion")
    print("-------------------------")
    for size, (cnt, prop) in summary.items():
        if prop:
            print(f"{size:>4} | {cnt:>5} | {prop:>9.2%}")


def are_similar(a: str, b: str, threshold: float = 0.95) -> bool:
    """
    Check whether two text observations are similar enough.
    Returns True if SequenceMatcher ratio >= threshold.
    """
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError(
            "Only text-based observations are supported for similarity-based GiGPO in this version."
        )
    return SequenceMatcher(None, a, b).ratio() >= threshold


def compute_step_discounted_returns(batch: DataProto, gamma: float):
    """Compute discounted returns for each trajectory. (Eq. 5)"""
    rewards = batch.non_tensor_batch['rewards'].astype(np.float32)
    traj_uids = batch.non_tensor_batch['traj_uid']
    active_masks = batch.non_tensor_batch['active_masks'].astype(np.float32)
    returns_by_traj = {}
    unique_traj_uids = np.unique(traj_uids)
    for uid in unique_traj_uids:
        traj_indices = np.where(traj_uids == uid)[0]
        traj_rewards = rewards[traj_indices]
        traj_active_masks = active_masks[traj_indices]
        assert traj_active_masks.all(), "active_masks should be all 1s for the same trajectory"
        traj_returns = np.zeros_like(traj_rewards)
        running_return = 0
        for t in reversed(range(len(traj_rewards))):
            running_return = traj_rewards[t] + gamma * running_return
            traj_returns[t] = running_return
        returns_by_traj[uid] = traj_returns

    all_returns = np.zeros_like(rewards)
    for i, uid in enumerate(traj_uids):
        traj_indices = np.where(traj_uids == uid)[0]
        idx_in_traj = np.where(traj_indices == i)[0][0]
        all_returns[i] = returns_by_traj[uid][idx_in_traj]

    all_returns = torch.tensor(
        all_returns, dtype=torch.float32, device=batch.batch['input_ids'].device
    )
    return all_returns


def compute_gigpo_outcome_advantage(
    token_level_rewards: torch.Tensor,
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    anchor_obs: np.array,
    index: np.array,
    traj_index: np.array,
    epsilon: float = 1e-6,
    step_advantage_w: float = 1.0,
    mode: str = "mean_norm",
    enable_similarity: bool = False,
    similarity_thresh: float = 0.95,
):
    """Compute the advantages for GiGPO (https://arxiv.org/abs/2505.10978)."""
    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Eq. 3
    episode_advantages = episode_norm_reward(
        token_level_rewards, response_mask, index, traj_index, epsilon, remove_std
    )
    # Eq. 6
    step_group_uids = build_step_group(
        anchor_obs, index, enable_similarity, similarity_thresh
    )
    # Eq. 7
    step_advantages = step_norm_reward(
        step_rewards, response_mask, step_group_uids, epsilon, remove_std
    )
    # Eq. 8
    scores = episode_advantages + step_advantage_w * step_advantages
    return scores, scores


def episode_norm_reward(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.array,
    traj_index: np.array,
    epsilon: float = 1e-6,
    remove_std: bool = True,
    compute_mean_std_cross_steps: bool = True,
):
    """Episode-level advantage using mean / mean-std normalization."""
    response_length = token_level_rewards.shape[-1]
    scores = token_level_rewards.sum(dim=-1)

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}
    seen_pairs = set()
    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            if (index[i], traj_index[i]) in seen_pairs:
                continue
            id2score[index[i]].append(scores[i])
            if not compute_mean_std_cross_steps:
                seen_pairs.add((index[i], traj_index[i]))

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return episode_advantages


def build_step_group(
    anchor_obs: np.array,
    index: np.array,
    enable_similarity: bool = False,
    similarity_thresh: float = 0.95,
    summarize: bool = False,
):
    """
    Group observations by episode uid, then cluster within each uid.
    Exact mode: identical obs. Similarity mode: SequenceMatcher >= thresh.
    """
    if enable_similarity:
        assert 0.0 < similarity_thresh < 1.0, (
            "When enabling similarity-based step-level group, "
            "similarity_thresh should be in (0, 1)"
        )

    step_group_uids = np.empty(len(anchor_obs), dtype=object)
    unique_indices = np.unique(index)
    group_size: List[int] = []

    for idx in unique_indices:
        if not enable_similarity:
            indices = np.where(index == idx)[0]
            obs_group = anchor_obs[indices]
            clusters = defaultdict(list)
            for i, obs in enumerate(obs_group):
                clusters[to_hashable(obs)].append(indices[i])
            for obs, original_indices in clusters.items():
                uid = str(uuid.uuid4())
                group_size.append(len(original_indices))
                for original_idx in original_indices:
                    step_group_uids[original_idx] = uid
        else:
            locs = np.where(index == idx)[0]
            obs_group = anchor_obs[locs]
            clusters: List[Dict[str, Any]] = []
            for obs, loc in zip(obs_group, locs):
                placed = False
                for cluster in clusters:
                    if are_similar(obs, cluster["rep"], similarity_thresh):
                        cluster["locs"].append(loc)
                        placed = True
                        break
                if not placed:
                    clusters.append({"rep": obs, "locs": [loc]})
            for cluster in clusters:
                uid = str(uuid.uuid4())
                group_size.append(len(cluster["locs"]))
                for loc in cluster["locs"]:
                    step_group_uids[loc] = uid

    if None in step_group_uids or np.any(step_group_uids == None):
        missing_indices = np.where(step_group_uids == None)[0]
        raise ValueError(
            f"Failed to assign UIDs to all observations. Missing at indices: {missing_indices}"
        )

    if summarize:
        summarize_group_size(group_size)
    print(f"Avg size of step-level group: {np.mean(group_size)}")
    return step_group_uids


def step_norm_reward(
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.array,
    epsilon: float = 1e-6,
    remove_std: bool = True,
):
    """Step-level advantage using mean / mean-std normalization within step groups."""
    response_length = response_mask.shape[-1]
    scores = step_rewards.clone()

    id2score = defaultdict(list)
    id2mean = {}
    id2std = {}

    with torch.no_grad():
        bsz = scores.shape[0]
        for i in range(bsz):
            id2score[index[i]].append(scores[i])

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.tensor(1.0)
            elif len(id2score[idx]) > 1:
                id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
                id2std[idx] = torch.std(torch.tensor([id2score[idx]]))
            else:
                raise ValueError(f"no score in prompt index: {idx}")
        for i in range(bsz):
            if remove_std:
                scores[i] = scores[i] - id2mean[index[i]]
            else:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask

    return step_advantages
```

### 13.2 Trainer：注入 `step_rewards`

```python
# From verl/trainer/ppo/ray_trainer.py (training loop excerpt)

if self.config.algorithm.adv_estimator == AdvantageEstimator.GiGPO:
    step_rewards_tensor = core_gigpo.compute_step_discounted_returns(
        batch=batch,
        gamma=self.config.algorithm.gamma,
    )
    batch.batch['step_rewards'] = step_rewards_tensor
```

### 13.3 Trainer：调用 GiGPO advantage

```python
# From verl/trainer/ppo/ray_trainer.py :: compute_advantage

elif adv_estimator == AdvantageEstimator.GiGPO:
    advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(
        token_level_rewards=data.batch['token_level_rewards'],
        step_rewards=data.batch['step_rewards'],
        response_mask=data.batch['response_mask'],
        anchor_obs=data.non_tensor_batch['anchor_obs'],
        index=data.non_tensor_batch['uid'],
        traj_index=data.non_tensor_batch['traj_uid'],
        step_advantage_w=step_advantage_w,
        mode=gigpo_mode,
        enable_similarity=gigpo_enable_similarity,
        similarity_thresh=gigpo_similarity_thresh,
    )
    data.batch['advantages'] = advantages
    data.batch['returns'] = returns
```

### 13.4 yaml 默认值（注意：官方 Search 命令会覆盖这些默认）

```yaml
# From verl/trainer/config/ppo_trainer.yaml (excerpt)
actor_rollout_ref:
  actor:
    use_invalid_action_penalty: True
    invalid_action_penalty_coef: 0.1   # Search 官方命令覆盖为 0.01

algorithm:
  gamma: 1.0                           # Search 官方命令覆盖为 0.95
  adv_estimator: gae                   # Search 官方命令覆盖为 gigpo
  gigpo:
    step_advantage_w: 1.0
    mode: "mean_norm"                  # Search 官方命令覆盖为 mean_std_norm
    enable_similarity: False           # Search / E05 覆盖为 True
    similarity_thresh: 0.95            # Search / E05 覆盖为 0.9
```

### 13.5 Invalid action penalty

```python
# From verl/trainer/ppo/ray_trainer.py

def apply_invalid_action_penalty(data: DataProto, invalid_action_penalty_coef=float):
    reward_tensor = data.batch['token_level_scores']
    if 'step_rewards' in data.batch.keys():
        step_rewards = data.batch['step_rewards']
    for i in range(len(data)):
        data_item = data[i]
        prompt_ids = data_item.batch['prompts']
        prompt_length = prompt_ids.shape[-1]
        valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()

        action_valids = data_item.non_tensor_batch['is_action_valid'].astype(np.float32)
        action_invalids = torch.tensor(
            1 - action_valids, dtype=torch.float32, device=prompt_ids.device
        ).squeeze(0)
        reward_tensor[i, valid_response_length - 1] -= (
            invalid_action_penalty_coef * action_invalids
        )
        if 'step_rewards' in data.batch.keys():
            step_rewards[i] -= invalid_action_penalty_coef * action_invalids

    valid_action_ratio = np.mean(
        data.non_tensor_batch['is_action_valid'].astype(np.float32)
    ).item()
    metrics = {'episode/valid_action_ratio': valid_action_ratio}
    return data, metrics
```

调用处：

```python
if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
    batch, invalid_metrics = apply_invalid_action_penalty(
        batch,
        invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
    )
    metrics.update(invalid_metrics)
```

### 13.6 SearchEnv：交互与终局奖励

```python
# From agent_system/.../skyrl_gym/envs/search/env.py (excerpt)

class SearchEnv(BaseTextEnv):
    def _parse_action(self, action: str) -> List[Optional[str]]:
        match = None
        if "<search>" in action and "</search>" in action:
            match = re.search(r"<search>(.*?)</search>", action, re.DOTALL)
        return [match.group(1)] if match else [None]

    def _get_reward(self, action: str, done: bool) -> float:
        if done:
            chat_history_str = "".join([item["content"] for item in self.chat_history])
            return compute_score(chat_history_str, self.ground_truth)
        else:
            # No reward for intermediate steps for Search tasks
            return 0

    def _is_done(self, action: str) -> bool:
        if self.turns >= self.max_turns:
            return True
        return "<answer>" in action and "</answer>" in action

    def _execute_tool(self, tool_group_name: str, tool_name: str, tool_input: Any) -> str:
        tool_output = super()._execute_tool(tool_group_name, tool_name, tool_input)
        if len(tool_output) > 0:
            return "\n<information>" + tool_output + "</information>\n"
        else:
            return None
```

### 13.7 EM 评分函数

```python
# From agent_system/.../skyrl_gym/envs/search/utils.py
# Adapted from Search-R1 qa_em.py

import re
import string


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer == normalized_prediction:
            score = 1
            break
    return score


def extract_solution(solution_str):
    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)
    if len(matches) < 1:
        return None
    return matches[-1].group(1).strip()


def compute_score(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    answer = extract_solution(solution_str=solution_str)
    if answer is None:
        return 0
    else:
        if em_check(answer, ground_truth["target"]):
            return score
        else:
            return format_score
```

### 13.8 官方 Search+GiGPO 参考命令（7B，完整）

```bash
# verl-agent official example (Qwen2.5-7B-Instruct). Do NOT run as-is for our 3B E05.
# Key algorithm/env knobs are the E05 target; model size / n_gpus / batch differ.

set -x
ENGINE=${1:-vllm}

train_data_size=256
val_data_size=512
group_size=5

mode="mean_std_norm"
enable_similarity=True
similarity_thresh=0.9

TRAIN_DATA="$HOME/data/searchR1_processed_direct/train.parquet"
VAL_DATA="$HOME/data/searchR1_processed_direct/test.parquet"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    data.train_files=$TRAIN_DATA \
    data.val_files=$VAL_DATA \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-7B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=512 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode=$mode \
    algorithm.gigpo.enable_similarity=$enable_similarity \
    algorithm.gigpo.similarity_thresh=$similarity_thresh \
    env.env_name=search \
    env.seed=0 \
    env.max_steps=4 \
    env.rollout.n=$group_size \
    env.history_length=4 \
    env.search.search_url='http://127.0.0.1:8000/retrieve' \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='verl_agent_search' \
    trainer.experiment_name='gigpo_sim0.9_qwen2.5_7b_instruct' \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.total_epochs=1 \
    trainer.val_before_train=False
```

---

## 14. 文档地位

- 本文是 **E05 唯一权威细则**（单独提交复核时不依赖其他仓库文件）。
- 若与仓库旧注释 / 草稿命令冲突，**以本文 §6 目标配置 + §13 代码为准**；草稿偏差见 §8.2 / §11。

---

## 15. 变更记录

| 日期 | 说明 |
|------|------|
| 2026-12-07 | 初版：编码 E05 算法、代码锚点、目标超参、已知脚本偏差与评测协议 |
| 2026-12-07 | 改为自包含：删除脚本路径依赖；内嵌 core_gigpo / trainer / SearchEnv / EM / 官方与草稿命令全文 |

---

**复核者检查口令（建议逐条打勾）**

1. E05 是否从 Instruct 独立开训（非 E04 续训）？  
2. `enable_similarity=True` 且 `similarity_thresh=0.9`？  
3. Advantage 是否为 \(A^{ep}+\omega A^{step}\)，\(\omega=1\)，`mean_std_norm`？  
4. 训练数据是否官方 Search-R1 prompt parquet（非 phase0）？  
5. 评测是否 E03 harness、N=128、seed=42、greedy？  
6. 所有偏离官方 / 偏离 E04 的地方是否在报告中显式声明？  
