# Phase 0 Baseline 实验结果

- 时间：2026-12-03
- 模型：Qwen2.5-3B-Instruct（未 RL 训练）
- 评测集：`data/processed/phase0/test.parquet`，**N=128**，seed=42
- 检索：本地 E5 + wiki-18（GPU 2,3），Top-K=3
- 原始产物：`outputs/phase0/baseline_20261203_085950/`

> **重要更正（E03）**  
> 下表中的 “ReAct Prompt” **不是** 合格的 E03。  
> 原因：使用了自写 System Prompt，且未复用官方 Search-R1 Harness（动作截断、Invalid Action、Final Rollout、官方 `prompt` 字段）。  
> 请以 `method_e03_e04.md` 为准，用 `bash scripts/05_run_e03.sh` **重新跑 E03**。  
> E01 Direct / E02 Naive RAG 结果仍可参考。

## 1. 总览

| 方法 | EM | F1 | 耗时 | 平均搜索轮数 | 平均生成 Token |
|---|---:|---:|---:|---:|---:|
| E01 Direct | **11.72%** | 18.29% | 10.2 min | 0.00 | 29.5 |
| E02 Naive RAG | **32.03%** | 38.05% | 29.9 min | 1.00 | 68.2 |
| E03 ReAct Prompt | **7.03%** | 12.83% | 83.9 min | 0.27 | 235.9 |

结论（Phase0 摸底）：

1. **检索有效**：RAG 相对 Direct，EM +20.3 个百分点。
2. **未训练的 ReAct 不可用**：格式/工具调用差，平均几乎不搜索（0.27 轮），EM 反而低于 Direct。
3. **RL 空间明确**：E03（同协议多轮搜索）远弱于 E02，说明“会不会搜、怎么搜”需要训练；这正是后续 GRPO/GiGPO 的价值。

## 2. 分数据集 EM

| 数据源 | N | Direct | RAG | ReAct |
|---|---:|---:|---:|---:|
| PopQA | 36 | 2.8% | **30.6%** | 5.6% |
| TriviaQA | 26 | 19.2% | **50.0%** | 19.2% |
| 2WikiMultiHopQA | 25 | 24.0% | **32.0%** | 4.0% |
| HotpotQA | 24 | 8.3% | **25.0%** | 0.0% |
| MuSiQue | 9 | 0.0% | **11.1%** | 11.1% |
| NQ | 8 | 12.5% | **25.0%** | 0.0% |

RAG 在单跳（TriviaQA/PopQA）收益最大；多跳仍偏低，符合“需要多轮搜索策略”的预期。

## 3. 两两对比（相对 Direct）

| 对比 | 变好 | 变差 |
|---|---:|---:|
| RAG vs Direct | 33 | 7 |
| ReAct vs Direct | 8 | 14 |

- 三方法全对：0
- 三方法全错：77 / 128（60%）——难题仍多，后续 RL 有提升空间

## 4. ReAct 失败原因（观察）

- 平均搜索轮数仅 **0.27**，多数题直接瞎答或格式错误。
- 合法动作率 96.3%，但常不按协议产出有效 `<search>` / `<answer>`。
- 样例：对 “2012 summer olympics” 抽出答案变成字面量 `final answer`。
- 生成很长（约 236 token），耗时长但信息增益低。

## 5. 样例

**Direct 正确**
- Q: where was the summer olympics held in 2012?
- Pred: London ✓

**RAG 相对 Direct 典型收益**
- 冷门实体题（PopQA）靠检索补知识，EM 从 2.8% → 30.6%

**ReAct 错误**
- 同上 olympics 题，未有效作答（格式崩坏）

## 6. 下一步建议

1. 进入 `06_run_smoke_grpo.sh`：验证多轮 rollout + GRPO 更新。
2. Phase1 对照应以 **E02/E03 为下界**，目标超过 RAG，并显著超过 Prompt-ReAct。
3. ReAct prompt 可先小修格式约束，但 Phase0 不必卡在这里；优先验证 RL 可训练性。
4. 正式评测建议固定 HotpotQA/NQ 子集口径，避免与论文表直接比绝对数（本 Phase0 混测集且仅 128 条）。
