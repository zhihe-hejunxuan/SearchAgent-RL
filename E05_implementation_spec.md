# SearchAgent-RL：E05 完整实施规范（Search-R1-compatible Similarity-based GiGPO）

**用途：** 直接交给 Coding Agent 的独立执行文档。本文包含实验定义、唯一技术路线、配置获取、数据转换代码、Harness/Reward 适配规范、启动代码、测试及交付要求。无需读取任何历史实验方案或复核文档。

**状态：** 代码修改与验收阶段；正式 E05 训练须在验收通过且获得独立 GPU 使用许可后启动。

## 1. 任务目标与执行边界

修改现有 E05 实现，使 E05 与已经开展的 E04（Search-R1 + GRPO）尽可能一致。E05 从与 E04 相同的原始 Qwen2.5-3B-Instruct 权重独立训练，不从 E04 checkpoint 续训。

唯一实施路线：**使用 E04 实际配置与 Search-R1 交互语义作为基准，在现有 verl-agent 中保留官方 GiGPO 信用分配及 step-wise 样本组织，仅适配数据、交互、奖励和通用训练配置。** 不再照搬官方 GiGPO Search 示例的非算法专属超参。保留 E05 的 200 rollout iterations 预算；除预算及 GiGPO 必需的实现差异外，不主动增加变量。

本文是 E05 唯一实施规范。现有 E05 代码仅作为修改对象，不作为配置或算法规格的另一来源。不要新增第二套实现、E06 或额外 GRPO 训练。不要修改 E04 代码、训练进程、checkpoint、检索服务或共享 GPU 分配。先完成代码及小规模测试，正式训练需另行确认资源。

### 1.1 实验定义与成功口径

| 项目 | E04 | E05 |
|---|---|---|
| 初始模型 | Qwen2.5-3B-Instruct 原始权重 | 同一 revision 的原始权重 |
| 训练方法 | Search-R1 + GRPO | Search-R1-compatible Similarity-based GiGPO |
| 训练框架 | Search-R1 内置 veRL | 固定版本 verl-agent |
| 环境 | E04 实际 Search-R1 检索环境 | 相同 |
| 奖励 | 终局 EM | 相同，只有回报分配方式改变 |
| 优势 | Episode-level | Episode-level + Step-level |
| 训练预算 | 实际完成的 iterations | 200 rollout iterations |
| 最终评估 | E03/E04 已保存的同一测试文件和评估器 | 相同 |

实验目标是评估 GiGPO 细粒度信用分配机制在尽量相同的 Search-R1 任务设置中的效果，不是重新设计搜索 Agent，也不是将 E04 的已训模型进一步优化。E03 已有参考 EM 为 33.59%（六数据集混测、N=128），E04/E05 的实际结果须读取真实评估产物，不能填入论文指标或预期值。E04/E05 若预算不同或优化实现仍有差异，不进行严格单因素因果归因。

### 1.2 执行顺序

1. 检查 E04 实际运行配置、数据、模型和评估产物，固定版本及 SHA256。
2. 在独立 E05 checkout 和 Python 环境内完成数据转换及唯一兼容 adapter。
3. 对齐 E04 的 Prompt、生成、终止、奖励与通用优化配置。
4. 执行不占训练 GPU 的确定性 fixture 和 GiGPO 算法测试。
5. 经授权执行两个 iteration 的真实 smoke，验证训练及导出。
6. 提交配置、diff、测试报告和是否可正式开训的结论；获得授权后才运行正式 200 iterations。

## 2. 先锁定 E04 的真实实验配置

从 E04 实际训练目录读取 Hydra resolved config、启动脚本、数据清单、训练日志、模型 revision、Git commit 与评估配置；不要用论文参数或历史计划值替代实际值。输出 `reports/e04_e05_alignment.yaml`，包含来源路径、实际值、E05 值和差异理由。

必须对齐：

| 模块 | E05 唯一要求 |
|---|---|
| 模型和 tokenizer | E04 初始原始权重与 revision，禁止 E04 后训练权重 |
| 微调 | E04 的 full FT；不使用 LoRA |
| 训练问题、答案、过滤规则 | E04 实际训练文件与样本集合；不额外划分或删除训练样本 |
| Retriever | E04 同一服务地址、E5、wiki-18 Flat、Top-K、返回格式 |
| Prompt / Chat Template | E04 实际输入 Token，而非仅文字相似 |
| 搜索/答案解析、异常动作反馈 | E04 原实现 |
| 搜索预算、Final Rollout、长度截断 | E04 原实现 |
| Outcome reward | E04 实际 EM 及答案提取输入、归一化规则 |
| 额外非法动作奖励 | 关闭（以 E04 无此项为基准） |
| Rollout | G、temperature、top-p、top-k、EOS、采样配置与 E04 一致 |
| 优化 | LR、warmup 规则、clip、KL、entropy、optimizer、weight decay 等与 E04 一致 |
| Batch | 每 iteration 的问题数、轨迹数与 E04 一致；核对 mini-batch 语义 |
| 评测 | E03/E04 实际固定评估文件、原 Harness、greedy、答案评估逻辑 |

若 E04 实际 G、LR、采样参数等与计划值不符，以实际值为准。若实际不是 full FT、存在额外奖励/penalty 或 KL 机制不能等价映射，则记录冲突并停止正式开训，不擅自选另一种方案。若发现 E04 的 reward 或评测有 bug，报告，不只修 E05 后继续声称公平比较。

## 3. 保留官方 GiGPO 实现，不改核心算法

使用独立 E05 checkout 和 Python 环境，确认 `verl` 与 `gigpo` 的 import 路径都指向该 checkout，不执行会覆盖未提交修改的 reset。沿用固定上游 commit `20bd331bdbc9026a5668e11362178e10ab7400c8` 的 `gigpo/core_gigpo.py`。不得重新实现或修改以下函数：

- `compute_step_discounted_returns`
- `episode_norm_reward`
- `build_step_group` / `are_similar`
- `step_norm_reward`
- `compute_gigpo_outcome_advantage`

固定配置（唯一正式配置）：

```yaml
algorithm:
  adv_estimator: gigpo
  gamma: 0.95
  use_kl_in_reward: false  # 若 E04 实际使用不同 KL 机制，先核对并报告
  gigpo:
    step_advantage_w: 1.0
    mode: mean_std_norm
    enable_similarity: true
    similarity_thresh: 0.9
  filter_groups:
    enable: false
```

### 3.1 算法规格（与官方函数逐项对应）

每个有效 step row 必须含 `uid`（问题实例组）、`traj_uid`（唯一轨迹）、`step_index`（轨迹内顺序）、`anchor_obs`（动作前状态文本）、`rewards`（即时奖励）、`active_masks`、`token_level_rewards`（广播后的 episode outcome 写入有效 response 末端）、`response_mask` 及生成 token。Trainer 在重排或裁剪之前调用 `compute_step_discounted_returns` 产生 `step_rewards`，再由 `compute_gigpo_outcome_advantage` 计算 `advantages` 和 `returns`（保持官方接口）。

- Episode reward：每条轨迹 R = sum(r_t)，中间搜索奖励为 0，终局 r_T = EM ∈ {0,1}。将 R 广播到轨迹的所有有效 step rows；每个 row 的 token reward sum 都应等于 R，而不是仅等于该步即时奖励。
- Episode advantage：在同 uid 内按官方 `episode_norm_reward` 做 mean/std 标准化，A_ep = (R − mean)/(std + eps)。官方默认 `compute_mean_std_cross_steps=True`，统计单位为有效 step rows，长轨迹权重较高。不得改为每轨迹等权。
- Step return：G_t = r_t + 0.95 × G_(t+1)，末尾 G_(T+1)=0；例如 [0,0,1] → [0.9025,0.95,1]。
- Step grouping：同一 uid 内按 `SequenceMatcher(None, a, b).ratio() >= 0.9` 与已有簇代表比较，命中第一个簇即加入，否则创建新簇。不同 uid 不得合并。
- Step advantage：在 step group 内计算 A_step = (G_t − group_mean)/(group_std + eps)，单元素组为零，相同回报组为零。标准差、epsilon、边界处理按官方实现。
- Joint advantage：A = A_ep + 1.0 × A_step，广播到该步有效 Policy response token。保持官方 loss reduction 和 step-wise DataProto 接口，不另写 GRPO/GiGPO 核心损失。

### 3.2 保留的算法及必要工程差异

保留官方 `SequenceMatcher` 默认行为、同 uid 内 first-match 聚类、singleton step advantage=0、默认按有效 step 行统计 episode mean/std（不是每条轨迹等权）。保留 step-wise rollout / response loss mask，这是 GiGPO 实现需要的样本表示。不要强制同 turn 分组、改 embedding 相似度、增加 Evidence Reward 或改 gamma。联合优势为 `A_episode + 1.0 * A_step`。

## 4. 修改数据转换：保留 E04 原 Prompt

在 `scripts/prepare_e05_aligned_data.py` 建立唯一转换器。不使用裸问题或新 system prompt 替换原始 prompt，不单方面从 E04 训练集留出验证集。使用 E04 实际训练 parquet（若 E04 使用筛选子集则使用相同子集）。保留原行、标准答案、source、prompt 和顺序；仅增加 verl-agent SearchEnv 所需的环境字段。转换器唯一实现如下，保存为 `scripts/prepare_e05_aligned_data.py`：

```python
import argparse
import hashlib
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    src, dst = Path(args.source), Path(args.output)
    if dst.exists():
        raise FileExistsError(dst)
    table = pq.read_table(src)
    rows = table.to_pylist()
    if not rows:
        raise ValueError('empty dataset')
    envs, extras = [], []
    for i, row in enumerate(rows):
        q = row['question']
        source = row['data_source']
        prompt = row['prompt']
        gt = row['reward_model']['ground_truth']
        target = gt['target']
        assert isinstance(q, str) and q.strip(), i
        assert isinstance(prompt, list) and prompt, i
        assert all(isinstance(m['content'], str) for m in prompt), i
        assert isinstance(target, str) or (
            isinstance(target, list) and target and
            all(isinstance(a, str) for a in target)), i
        env = {'ground_truth': gt, 'question': q, 'data_source': source}
        extra = dict(row.get('extra_info') or {})
        extra.update({'e04_row_index': i, 'question': q,
                      'need_tools_kwargs': True,
                      'tools_kwargs': {'search': {'create_kwargs': env}}})
        envs.append(env)
        extras.append(extra)
    for name, values in [('env_kwargs', envs), ('extra_info', extras)]:
        col = pa.array(values)
        pos = table.schema.get_field_index(name)
        table = (table.set_column(pos, name, col) if pos >= 0
                 else table.append_column(name, col))
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst)
    result = pq.read_table(dst)
    for name in ('question', 'prompt', 'reward_model', 'data_source'):
        assert result[name].equals(table[name]), name
    assert result.num_rows == len(rows)
    h = hashlib.sha256()
    with src.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    dst.with_suffix('.manifest.json').write_text(json.dumps({
        'source': str(src.resolve()), 'source_sha256': h.hexdigest(),
        'rows': len(rows), 'output': str(dst.resolve())
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
```

以上转换器按 Search-R1 Parquet 中 `question`、`data_source`、`prompt`、`reward_model.ground_truth.target` 的已知 schema 编写。若真实 E04 数据 schema 不同，先检查实际字段与上游 SearchEnv reset 签名，并报告具体不匹配；不得静默丢样本、修改答案或恢复旧裸问题 Prompt。验证实际 loader 能读出原 prompt 和 env_kwargs，不能只验证 parquet 写入成功。

对 E04 实际训练文件执行以下命令（变量必须填写真实绝对路径）：

```bash
python scripts/prepare_e05_aligned_data.py \
  --source "$E04_TRAIN_PARQUET" \
  --output "$E05_DATA_DIR/train.parquet"
```

如果 E04 使用多个文件，保持文件顺序并逐个转换，将全部输出按相同顺序写入 `data.train_files`。如果 E04 在加载时筛选样本，复用实际筛选规则并比对最终有效样本 ID，不用重新抽样替代。如果 trainer 必须读取 `data.val_files`，使用 E04 实际 val 文件的同样 schema 转换结果；若该文件是最终测试集，则禁止训练中调用它选模，禁用 trainer validation。若 E04 存在真正独立的验证集，则允许按相同策略监控，不改变训练集。gold answer 只传入环境奖励接口，不得出现在实际 policy prompt 中。

## 5. 修改 Harness：保留 step-wise 训练表示，但复用 Search-R1 交互语义

### 5.1 修改位置与唯一实现路线

在 E05 独立 checkout 内修改：

- `agent_system/multi_turn_rollout/rollout_loop.py`：`TrajectoryCollector.preprocess_single_sample`、`vanilla_multi_turn_loop` 的 Search 分支。
- `agent_system/environments/env_manager.py`：Search 环境适配分支（保留官方 anchor 定义）。
- SearchEnv 的 reset / step / reward 路径：按实际固定 commit 定位，确保不再用原四步终止和独立答案解析覆盖 E04 行为。

从 E04 **实际版本** `search_r1/llm_agent/generation.py` 和 `tensor_helper.py` 提取/复用其纯 Token 处理、动作截断、解析、检索文本格式和环境执行逻辑（保留版权）。在 E05 建立唯一的 Search-R1 compatibility adapter。不要在同一 Python 进程混装两份 `verl` 或导入 E04 的 `DataProto`；只复用无框架耦合的辅助逻辑，将 E05 自身的 DataProto 用作训练接口。

官方 verl-agent 逐步构造新的 user message，并调用 chat template；Search-R1 则在上一轮的 token 序列后追加模型输出与环境 observation。因此仅修改 `SEARCH_TEMPLATE` 不足以对齐。

### 5.2 初始 Prompt 与后续输入

- 初次生成：直接使用原 E04 prompt messages，并按 E04 的 tokenizer 参数、chat template、初始截断与 padding 规则构造 input_ids、attention_mask、position_ids。
- 每个 traj_uid 保存独立 rolling token state；保留生成的 think、search、answer、invalid 文本及真实 observation。每次追加必须使用 E04 的 `_postprocess_responses`、`_process_next_obs`、`_update_rolling_state` 语义（以实际 checkout 为准）。
- Search 分支 `preprocess_single_sample` 直接消费 rolling token state，构造 step-wise input；不再调用原来的 `SEARCH_TEMPLATE` / `SEARCH_TEMPLATE_NO_HIS` / `SearchMemory` 重建搜索历史；不对完整历史再次 apply_chat_template，不将文本 decode/re-encode 当作 token concat 的替代。
- 保留 E04 的右侧/左侧截断方式、初始 max_start_length、max_prompt_length、max_obs_length、每次生成 max_response_length。尤其不要误将 E04 的 500 token 单次生成预算当作整条轨迹预算。
- 复用 E04 的 response 后处理优先级（包括同时出现 search/answer 或不完整标签时的原行为）；训练 row 的 response、mask 和 logprob 输入必须对应**后处理后的有效动作 token**，不能继续使用被截断的尾部 token。old/reference logprob 应对实际用于训练的 token 重新计算或正确对齐。

### 5.3 正常循环与 Final Rollout

采用 E04 实际 max_turns 个正常轮次；若仍未完成，再追加一次禁用真实检索的 final rollout（若 E04 实际代码不存在 final rollout，则按真实代码，不人为增加）。不要将 `env.max_steps=4` 直接视作等价。将 E05 外层最大步数设为 E04 的正常轮数 + final 轮数，并在适配层明确最后一步 `do_search=False`；如实际 E04 为 4+1，则 E05 外层为 5，允许搜索的正常步为前 4。

具体流程：

```text
reset:
    initial_tokens = E04 tokenizer + official prompt
    anchor = raw question
for each allowed policy generation (normal turns + final if active):
    collect active trajectories only, record pre-action anchor and rolling tokens
    sample with E04 generation config
    apply E04 response truncation and action parsing
    execute E04 action handling; final round cannot issue actual retrieval
    for each active trajectory:
        save step row: actual prompt/response tensors, uid, traj_uid, step index,
                       anchor_obs, active_masks, is_action_valid
        append actual policy response to trajectory buffer
        on normal search/invalid: append E04 formatted and truncated observation
        on answer or exhausted budget: mark terminal and calculate E04 outcome EM
        otherwise: update rolling token state and raw anchor for the next step
    intermediate reward = 0; terminal reward = E04 EM
return original verl-agent collector interface with active step rows and metadata
```

未终止轨迹在最终预算耗尽时统一结束，按 E04 的 reward 规则评分；不要自动替模型生成答案或额外搜索。已终止轨迹不再参与工具调用和训练。若 final 输出仍为 search，不能真实调用 Retriever。保留 E04 非法动作文本反馈而不施加数值 penalty。

### 5.4 Anchor 与样本组织（GiGPO 特有部分，不与 E04 强行统一）

- 保留原始 GiGPO Search 的 anchor 语义：首步为原问题，后续为当前动作之前的环境 observation 文本，不拼接完整 history、不加入答案或 reward。使用实际注入环境反馈对应的原始 observation（保留官方 anchor 文本边界，具体格式记录）；不以 rolling prompt 作为 anchor。
- uid 代表同一个采样问题实例，traj_uid 唯一标识一条轨迹，step_index 为轨迹内真实执行顺序。每个问题 G 条轨迹；按原始 rollout 顺序计算 discounted return，不能先重排再计算。
- 每个有效 step 为独立训练 row；历史推理与检索结果作为 prompt/context 对当前动作可见，但不得直接进入该行的 policy/KL/entropy loss。只对本步模型生成的有效 response token 计算损失。Observation/纠错文本/padding 均不能进入 response loss。
- 保留官方 collector 的 episode reward 广播、`reward_manager=episode`、step return 和 GiGPO advantage 分发。核对 `adjust_batch` 对 step rows 的裁剪和分组影响；不要静默丢失真实 step 或把 padding 当真实行。官方必要的 step-wise 聚合差异记录在报告中。

### 5.5 Reward 对齐

禁用原 SearchEnv 的独立 `extract_solution` 作为训练奖励来源。直接复用 E04 实际 `qa_em.py` 及 RewardManager 的输入构建规则，使用该条轨迹的初始 prompt 与整条有效 response/observation token buffer（保留 E04 原有累计输出截断、decode 及答案示例标签语义）。不能将 step row 的 prompt + 当前 answer 直接代替整条轨迹，也不能只给官方要求包含初始示例标签的提取器传单个 response。

每条 trajectory 仅一次终局 EM，所有中间即时 reward=0；再按官方 GiGPO 广播 episode reward 并计算 gamma 折扣 step return。关闭 invalid action penalty，不引入 format reward、search cost 或其他奖励。对正常 answer、缺失 answer、错误 answer、带示例标签、含环境文本中的 answer 标签、预算耗尽等 fixture，要求 E04/E05 reward 完全一致。若 E04 既有提取规则出现伪成功，报告缺陷，不单边修复后声称对齐。

## 6. 唯一启动配置与运行入口

### 6.1 配置来源及映射

在 E05 项目中生成 `configs/e05_aligned_runtime.json`。该文件是实际 E04 配置映射及 E05 adapter 配置的机器可读产物，不是可凭历史计划填入的参数表。先生成 §2 的对照报告，再根据固定 commit 的 Hydra schema 映射；每个键需有实际来源。不得把未知项留给默认值，也不得复制 E04 的 checkpoint/resume 路径。

| 配置模块 | 映射规则 |
|---|---|
| `data.train_files` / `data.val_files` | §4 转换后的绝对路径或路径列表 |
| `data.train_batch_size` | E04 实际每次 rollout 的问题数（不是扩展后的轨迹数） |
| `data.val_batch_size` | E04 实际验证 batch 或仅用于 loader 初始化的兼容值 |
| `data.max_prompt_length` / `data.max_response_length` | E04 对应有效长度；验证截断前后实际 token |
| `data.return_raw_chat` | True，保证原 prompt messages 可供 adapter 使用 |
| `data.filter_overlong_prompts` / `data.truncation` | E04 实际过滤及截断行为；无等价键时由 adapter 实现 |
| `actor_rollout_ref.model.path` | E04 原始模型路径及 revision |
| `actor_rollout_ref.actor.optim.*` | E04 实际 LR、warmup、scheduler、weight decay、Adam 等；检查绝对 warmup 步数随预算变化 |
| `actor_rollout_ref.actor.*` | E04 实际 clip、KL、entropy、gradient clipping、PPO epochs、loss 等可映射项 |
| `actor_rollout_ref.rollout.*` | E04 实际 sampling、temperature、top-p、top-k、EOS/stop、TP、vLLM 等；n 固定为 1，外层负责 G |
| `actor_rollout_ref.ref.*` | 与 E04 一致的冻结参考模型，logprob 与设备策略 |
| `env.rollout.n` | E04 实际 G |
| `env.max_steps` | E04 常规轮数 + 实际 final rollout 轮数 |
| `env.search.search_url` / `env.search.topk` | E04 实际检索地址与 Top-K |
| `env.seed`、训练/采样种子 | 对齐实际 E04；记录框架不同导致的随机序列差异 |
| `trainer.total_epochs` | 正式模式需足够执行 200 次 rollout iterations，不因 1 epoch 提前终止；根据有效样本数、drop_last、问题 batch 计算并实测确认 |
| GPU、microbatch、offload | 仅使用授权资源；在不改变正式问题 batch/G 前提下调整 |

E04 `max_start_length`、`max_obs_length`、累计 response buffer 长度、Final Rollout 等无同名 Hydra 键的设置放入 adapter 配置（由实际实现显式读取），不要假造 Hydra 键。E04 的 `algorithm.use_kl_in_reward` 应按实际 KL 使用方式映射，若原框架为 actor KL loss 且 reward 不含 KL，则为 False。任何无法对齐的通用参数都需说明，不能默默使用 verl-agent 默认值。

**Batch 特别要求：** E04 mini-batch 的样本单位通常为完整 trajectory，E05 为 step row；不得仅复制相同数字宣称等价。保持每 iteration 问题数、G 一致，核对实际 optimizer updates、有效 policy token 数、loss reduction、gradient accumulation、PPO epochs。保留 GiGPO 必需的 step-wise 聚合差异并披露。若显存/整除约束不满足，停止正式训练并报告，禁止偷偷改用 LoRA 或降低正式 batch。

### 6.2 运行配置文件格式

`configs/e05_aligned_runtime.json` 必须包含以下字段。下面仅展示字段类型及含义，不是可直接运行的配置数据；所有路径和映射值由 Coding Agent 从实际 E04 产物及授权资源填充。

| JSON 字段 | 类型 / 内容 |
|---|---|
| `upstream_dir` | E05 独立 verl-agent checkout 的绝对路径 |
| `e04_config` | E04 resolved config 的绝对路径 |
| `adapter_config` | E05 adapter 读取的配置文件绝对路径，含 E04 token/终止/reward 规则 |
| `output_dir` | E05 新运行目录的绝对路径，不允许覆盖历史运行 |
| `gpu_ids` | 已授权且不占 E04/检索的 GPU ID 字符串数组 |
| `mapped_overrides` | 字符串数组；完整 E04 通用参数 Hydra overrides，包含 §6.1 各项（固定项由脚本统一设置，不在此重复） |
| `smoke_overrides` | 字符串数组；只覆盖小 batch、microbatch/mini-batch、logprob batch 等工程值，不得修改算法、Prompt、Retriever、G 或模型 |

映射报告需逐项记录 E04 来源值、E05 目标值、转换规则及未对齐项。启动代码只消费真实映射配置，不凭空生成 E04 参数。

### 6.3 唯一启动代码

保存为 `scripts/run_e05_gigpo.sh`，在独立 E05 环境中调用。该入口不包含额外算法选项；`smoke` 与 `train` 共用一个 adapter，唯一算法设置完全相同。执行前须完成 §5 adapter 集成，确保它读取 `E05_ADAPTER_CONFIG`。执行 `train` 需用户明确授权，不因 smoke 成功自动启动。

```bash
#!/usr/bin/env bash
set -euo pipefail
MODE=${1:?usage: run_e05_gigpo.sh smoke|train CONFIG.json}
CONFIG=${2:?runtime config JSON required}
exec python - "$MODE" "$CONFIG" <<'PYLAUNCH'
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

mode, config_path = sys.argv[1:]
if mode not in ('smoke', 'train'):
    raise SystemExit('invalid mode')
c = json.loads(Path(config_path).read_text())
repo = Path(c['upstream_dir']).resolve(strict=True)
e04_cfg = Path(c['e04_config']).resolve(strict=True)
adapter = Path(c['adapter_config']).resolve(strict=True)
root = Path(c['output_dir'])
if not root.is_absolute():
    raise ValueError('output_dir must be absolute')
run = root / mode
ids = [str(x) for x in c['gpu_ids']]
if not ids or len(set(ids)) != len(ids) or not all(x.isdigit() for x in ids):
    raise ValueError('invalid authorized GPU list')
commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
if commit != '20bd331bdbc9026a5668e11362178e10ab7400c8':
    raise RuntimeError('unexpected verl-agent commit')

# Explicit E04-derived mappings: no fallback to historical planned values.
def parse_args(values):
    result = {}
    for value in values:
        key, sep, val = value.partition('=')
        if not sep or not key or key in result or key.startswith(('+', '~')):
            raise ValueError(f'invalid or duplicate override: {value}')
        result[key] = val
    return result

mapped = parse_args(c['mapped_overrides'])
required = {
    'data.train_files', 'data.val_files', 'data.train_batch_size',
    'data.val_batch_size', 'data.max_prompt_length', 'data.max_response_length',
    'data.return_raw_chat', 'data.filter_overlong_prompts', 'data.truncation',
    'actor_rollout_ref.model.path', 'actor_rollout_ref.actor.optim.lr',
    'actor_rollout_ref.actor.ppo_mini_batch_size',
    'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu',
    'actor_rollout_ref.actor.use_kl_loss',
    'actor_rollout_ref.actor.kl_loss_coef', 'actor_rollout_ref.actor.kl_loss_type',
    'actor_rollout_ref.actor.entropy_coeff', 'actor_rollout_ref.actor.clip_ratio',
    'actor_rollout_ref.rollout.temperature', 'actor_rollout_ref.rollout.top_p',
    'actor_rollout_ref.rollout.top_k',
    'actor_rollout_ref.rollout.tensor_model_parallel_size',
    'actor_rollout_ref.rollout.gpu_memory_utilization',
    'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu',
    'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu',
    'algorithm.use_kl_in_reward', 'env.rollout.n', 'env.max_steps',
    'env.seed', 'env.search.search_url', 'env.search.topk', 'trainer.total_epochs',
}
missing = required - mapped.keys()
if missing:
    raise ValueError(f'missing explicit E04 mapping: {sorted(missing)}')
if mapped['data.return_raw_chat'].lower() != 'true':
    raise ValueError('adapter requires original prompt messages')

# Algorithm settings are fixed; separate validation is executed by E04 evaluator.
fixed = {
    'algorithm.adv_estimator': 'gigpo',
    'algorithm.gamma': '0.95',
    'algorithm.gigpo.step_advantage_w': '1.0',
    'algorithm.gigpo.mode': 'mean_std_norm',
    'algorithm.gigpo.enable_similarity': 'True',
    'algorithm.gigpo.similarity_thresh': '0.9',
    'algorithm.filter_groups.enable': 'False',
    'actor_rollout_ref.actor.use_invalid_action_penalty': 'False',
    'actor_rollout_ref.actor.invalid_action_penalty_coef': '0.0',
    'actor_rollout_ref.model.lora_rank': '0',
    'actor_rollout_ref.rollout.n': '1',
    'actor_rollout_ref.rollout.name': 'vllm',
    'reward_model.enable': 'False',
    'reward_model.reward_manager': 'episode',
    'env.env_name': 'search',
    'trainer.critic_warmup': '0',
    'trainer.n_gpus_per_node': str(len(ids)),
    'trainer.nnodes': '1',
    'trainer.total_training_steps': '2' if mode == 'smoke' else '200',
    'trainer.save_freq': '2' if mode == 'smoke' else '50',
    'trainer.test_freq': '-1',
    'trainer.val_before_train': 'False',
    'trainer.resume_mode': 'disable',
    'trainer.project_name': 'SearchAgent-RL',
    'trainer.experiment_name': f'e05_gigpo_aligned_{mode}',
    'trainer.default_local_dir': json.dumps(str(run / 'checkpoints')),
    'trainer.logger': '[console]',
}
conflicts = fixed.keys() & mapped.keys()
if conflicts:
    raise ValueError(f'remove duplicate fixed keys from mapped_overrides: {sorted(conflicts)}')

if mode == 'smoke':
    smoke = parse_args(c['smoke_overrides'])
    allowed = {
        'data.train_batch_size', 'data.val_batch_size',
        'actor_rollout_ref.actor.ppo_mini_batch_size',
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu',
        'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu',
        'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu',
    }
    if smoke.keys() - allowed:
        raise ValueError('smoke may only reduce batch-related engineering settings')
    if 'data.train_batch_size' not in smoke:
        raise ValueError('provide explicit small smoke question batch')
    if not (0 < int(smoke['data.train_batch_size']) <= int(mapped['data.train_batch_size'])):
        raise ValueError('invalid smoke batch')
    mapped.update(smoke)
args = [f'{k}={v}' for k, v in {**mapped, **fixed}.items()]

# The caller must verify GPU authorization and E04/retriever isolation first.
run.mkdir(parents=True, exist_ok=False)
shutil.copy2(config_path, run / 'runtime.json')
shutil.copy2(e04_cfg, run / 'e04_resolved_config.yaml')
shutil.copy2(adapter, run / 'adapter_config.snapshot')
(run / 'commit.txt').write_text(commit + '\n')
(run / 'overrides.json').write_text(json.dumps(args, indent=2))
env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(ids),
           E05_ADAPTER_CONFIG=str(adapter),
           PYTHONPATH=str(repo) + (os.pathsep + os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
with (run / 'upstream_diff.patch').open('w') as f:
    subprocess.run(['git', 'diff', 'HEAD'], cwd=repo, stdout=f, check=True)
with (run / 'requirements.txt').open('w') as f:
    subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=f, check=True)
# Fail before starting trainer if imports or authorized visible GPU count are wrong.
probe = """import pathlib, sys, torch, verl, gigpo.core_gigpo as core
repo = pathlib.Path(sys.argv[1]).resolve()
for mod in (verl, core):
    assert pathlib.Path(mod.__file__).resolve().is_relative_to(repo), mod.__file__
assert torch.cuda.device_count() == int(sys.argv[2])
"""
subprocess.run([sys.executable, '-c', probe, str(repo), str(len(ids))],
               cwd=repo, env=env, check=True)
base = [sys.executable, '-m', 'verl.trainer.main_ppo']
with (run / 'resolved_config.yaml').open('w') as f:
    subprocess.run(base + ['--cfg', 'job', '--resolve'] + args,
                   cwd=repo, env=env, stdout=f, check=True)
# Do not launch if preflight has not been independently completed.
with (run / 'train.log').open('w') as log:
    proc = subprocess.Popen(base + args, cwd=repo, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
        log.flush()
    raise SystemExit(proc.wait())
PYLAUNCH
```

**启动前硬性检查：** `bash -n`、固定 commit 的 schema、adapter 集成、resolved config 和 §8 A/B 验收。上述启动器中的 Hydra 键以固定 commit 为核对对象；如果真实版本缺少等价键、字段语义不同或配置不能解析，停止并报告具体源码位置，不能把错误键删除后直接采用默认值。实际 tokenizer、model revision、检索 API、数据 manifest、GPU 占用与 CUDA 兼容性也要在启动前检查。启动器只负责执行已对齐的真实配置，不替代 §5 的适配开发和验收。

运行方式：

```bash
# 完成 CPU/fixture 验收且得到独立 GPU 授权后：
bash scripts/run_e05_gigpo.sh smoke configs/e05_aligned_runtime.json

# smoke 全部通过、报告提交并再次得到正式训练授权后：
bash scripts/run_e05_gigpo.sh train configs/e05_aligned_runtime.json
```

内置 trainer validation 在该入口中关闭，防止反复使用最终测试集；如有 E04 已使用的独立验证集，使用统一外部评估器进行相同口径监控。不得将训练集留出或测试集用于单方面选模。正式 200 iterations 若受数据量或 epochs 限制提前终止，应记录为未完成目标预算，不隐瞒。

## 7. 统一评估和选模

使用 E03/E04 已实际保存的固定 128 条测试文件（校验 SHA256 与样本 ID 顺序），不重新抽样、不更换检索环境；原 Search-R1 评估 Harness、greedy、EM/F1、行为指标完全不变。E05 checkpoint 导出 HF 权重后交由同一评估器运行。

默认正式结果使用第 200 iteration checkpoint。每 50 iteration 保存权重。若坍缩，按预先声明的训练曲线稳定性规则使用最近稳定 checkpoint 并记录原因。若 E04 存在独立验证集，可统一用于监控，不新增 E05 独享的训练留出。固定测试集不得作为选模依据；若 E04 历史 best 依据该测试集选出，明确记录这一限制。没有独立验证集时以训练监控选模，不在固定测试集上反复挑选。报告实际完成 iteration、采样问题数、真实轨迹数、有效 step 数、policy token 数、optimizer updates 和训练时长；200 iterations 与 E04 的差异是允许的预算差异，不声称同预算。

## 8. 验收：先做确定性对齐测试，再做 GiGPO Smoke Test

### A. Harness 对齐（不训练）

使用 E04 实际代码为 oracle，固定一组问题、脚本化模型输出、固定检索 mock 响应。对 E04 与 E05 adapter 逐轮比较去 padding 的 input_ids、attention mask、position IDs（按同有效序列）、后处理 response_ids、实际 Query、Observation token IDs、终止状态与终局 EM。要求一致。至少覆盖：直接答；一轮和多轮搜索；非法输出后恢复；同一输出中出现多类标签；超过 observation/prompt 长度；正常轮次耗尽后 final answer；final search 不发生真实检索；多轨迹不同终止时间。再对真实 Retriever 做少量请求验证格式一致。不能仅凭同一份 Prompt 文本判定通过。

### B. GiGPO 核心（不训练）

使用固定 synthetic batch：gamma=0.95，奖励 `[0,0,1]` 对应 `[0.9025,0.95,1]`；同题同 anchor 且不同回报应产生正负 step advantage；singleton、同回报组为零；跨 uid 不聚类。确认 `A_joint = A_episode + A_step`，episode reward 正确广播，环境 token/padding 不计 loss，非法动作 penalty 关闭。保留官方核心函数，不为通过测试修改其 normalization 逻辑。

### C. 两个 iteration 的真实 smoke（有独立授权资源时）

用与正式实现完全相同的 adapter 和算法，只缩小问题 batch、步数和日志间隔；从原始模型开始。检查真实 rollout 的 uid/traj_uid、anchor、step 顺序、终局 reward、step group size、有效奖励组比例、mask、有限 loss/梯度、actor 权重更新、reference 冻结、rollout 权重同步和 HF checkpoint 导出。保存一条完整真实轨迹及每一步的奖励、advantage（脱敏）。Smoke checkpoint 不作为正式 E05 初始化。无空闲授权 GPU 时停止于 CPU/fixture 测试，标记未执行 smoke，不影响 E04。

## 9. 必须交付

1. 将本实施规范写入项目的正式 E05 文档（例如 `docs/method_e05.md`），并保留原官方 GiGPO 核心代码及版权。
2. 唯一 E05 数据转换器、Search-R1 compatibility adapter、修正的 `run_e05_gigpo.sh` 与必要的 trainer/env 集成代码。禁用旧入口，不删除历史实验产物。
3. `reports/e04_e05_alignment.yaml`：实际配置逐项对照、来源及差异原因。
4. `reports/e05_alignment_report.md`：确定性对齐测试、GiGPO 测试、smoke 结果、未通过项及能否正式开训的结论。
5. git diff、实际 resolved YAML、data manifest、日志、样例轨迹；未跑的指标留空，不虚构。

最终实验定位：E05 = Search-R1-compatible Similarity-based GiGPO。允许保留 step-level discounted return、anchor similarity grouping、joint advantage、官方 episode normalization 和 step-wise rollout/loss aggregation 等实现差异，以及训练预算差异。其余应尽量统一。即使通过所有测试，跨框架优化及 step-wise 聚合差异仍意味着不是严格的单一 Advantage 因果消融。不要宣称为 GiGPO 原论文完全同配置复现，也不新增训练实验来证明这一点。

## 10. 核对依据

- GiGPO 论文（算法原理及 Search QA 设置）：https://arxiv.org/abs/2505.10978
- Search-R1 论文（检索环境、交互及 EM）：https://arxiv.org/abs/2503.09516
- Search-R1 交互实现（最终以 E04 实际 commit 为准）：https://github.com/PeterGriffinJin/Search-R1/blob/main/search_r1/llm_agent/generation.py
- verl-agent 固定 commit rollout：https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/agent_system/multi_turn_rollout/rollout_loop.py
- verl-agent 固定 commit env manager：https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/agent_system/environments/env_manager.py
- GiGPO 核心：https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/gigpo/core_gigpo.py


## 11. 实施前限制说明

本文为独立的静态实施规范，不包含任何已完成 E05 训练结果。固定版本的 GiGPO 核心由官方仓库复用，数据转换及启动入口提供唯一代码；Harness adapter 的具体实现需基于 Coding Agent 能读取的 E04 实际源码和固定版本 verl-agent 接口完成，本文已给出完整行为规格及验收标准，不将未经验证的框架适配伪装成可运行补丁。实际 E04 resolved config、训练数据筛选与 GPU 授权尚未提供，因此参数映射由 Coding Agent 从真实运行产物提取，不允许用历史计划填补。
