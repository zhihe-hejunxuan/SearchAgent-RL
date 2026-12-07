# Search-R1 / verl-agent 调研笔记（Phase 0）

## 结论（用于本项目）

优先使用 **verl-agent** 作为统一训练框架：

- 原生支持 **GRPO** 与 **Similarity-based GiGPO**
- 内置 Search 环境（对接 Search-R1 检索协议）
- 支持 LoRA、vLLM rollout、invalid action penalty
- 与 Search-R1 共享数据 / 检索语料生态，便于对照

Search-R1 仓库主要作为：

- 检索服务与 wiki-18 索引参考
- Prompt / `<search>` / `<answer>` 协议参考
- Observation masking 与奖励规则参考

## Search-R1 关键点

- 基于 veRL；支持 PPO / GRPO / reinforce
- 检索服务独立启动：`http://127.0.0.1:8000/retrieve`
- 官方语料：`PeterJinGo/wiki-18-e5-index` + `PeterJinGo/wiki-18-corpus`
- 官方训练数据：`PeterJinGo/nq_hotpotqa_train`
- Observation（`<information>`）由环境注入，需 masking

## verl-agent Search 关键点

安装：

```bash
cd agent_system/environments/env_package/search/third_party && pip install -e .
pip install gym==0.26.2
```

数据：

```bash
python examples/data_preprocess/preprocess_search_r1_dataset.py --local_dir ...
```

训练入口：

- GiGPO Search：`examples/gigpo_trainer/run_search.sh`
- 官方默认：Qwen2.5-7B、8 GPU、group_size=5、max_steps=4
- Similarity GiGPO：`enable_similarity=True`, `similarity_thresh=0.9`

本项目适配：

- 模型改为 **Qwen2.5-3B-Instruct + LoRA**
- 训练 GPU **0–2**，检索 GPU **3**
- Phase0 group_size=4，smoke `total_training_steps=5`

## 信用分配差异

| 算法 | Advantage |
|---|---|
| GRPO | Episode-level group relative advantage |
| GiGPO | Episode-level + Step-level（相似状态分组） |

Search 任务状态难以完全相同，故优先 **similarity-based GiGPO**。

## 风险与注意事项

1. 检索服务与训练需分环境：`faiss-gpu` 与训练栈易冲突。
2. 完整 wiki-18 + e5 Flat index 体积很大，下载耗时长。
3. GPU 0–3 上已有其他进程占用，需监控空闲显存。
4. 若初始 Effective Group Ratio 过低，GRPO 难学，需调温度/数据/奖励。
5. 官方 Search 脚本未直接提供 GRPO 版本；本仓库 `scripts/06_run_smoke_grpo.sh` / `phase1_train_grpo.sh` 由 GiGPO search 配置改写。
