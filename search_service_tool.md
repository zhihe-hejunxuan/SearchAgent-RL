# Search-R1 远程 CPU 检索服务器部署操作文档

服务器在211.159.225.178，应该是开放了443端口，用户是ubuntu，密码是NYxkn95skgB99w.

## 一、任务目标

请直接连接已经租用的腾讯云 CPU 服务器，完成 Search-R1 原版检索服务的部署、CPU 适配、启动和测试。

本次任务是一个独立的基础设施部署任务，不涉及 Search-R1 的强化学习训练。

### 核心目标

在腾讯云服务器上部署：

- Wikipedia 2018 完整检索语料。
- Search-R1 官方 E5-base-v2 Retriever。
- Search-R1 官方预构建 FAISS Flat Index。
- 原版 Top-K = 3 检索机制。
- 兼容 Search-R1 官方接口的 FastAPI 检索服务。

服务器不使用 GPU，所有模型推理和向量检索均使用 CPU。

最终需要通过 HTTP API，让本地 GPU 训练服务器能够远程调用该检索服务。

### 必须遵守的原则

1. 不重新计算 Wikipedia 文档 Embedding。
2. 不重新构建 FAISS 索引。
3. 不更换 Retriever。
4. 不更换检索语料。
5. 不使用 HNSW、PQ 或 BM25 替代 Flat Index。
6. 不修改 Search-R1 Prompt、Agent Harness、Reward 和 GRPO 训练代码。
7. 不在 CPU 服务器上安装完整的 veRL、vLLM、FlashAttention 等训练依赖。
8. 只对官方检索服务进行必要的 CPU 设备适配。
9. 所有数据、代码和服务配置均应保留，支持重启后自动恢复。

如果遇到资源不足、下载失败、代码兼容性问题，不要擅自更换实验方法，先记录问题并分析原因。

---

## 二、服务器连接与环境检查

### 2.1 连接服务器

优先使用现有 SSH 配置和密钥连接服务器。

如果当前没有服务器连接信息，请向用户索取：

- 服务器公网 IP 或 SSH Host Alias。
- SSH 用户名。
- SSH 端口。
- SSH 密钥位置。

不要要求用户直接在聊天记录中粘贴服务器密码或私钥。

### 2.2 检查硬件配置

连接成功后，执行：

```bash
uname -a
lscpu
free -h
lsblk -f
df -hT
ip addr
```

重点确认：

| 项目 | 预期配置 |
|---|---|
| CPU | 16 vCPU |
| RAM | 128 GB |
| GPU | 无需 GPU |
| 系统 | Ubuntu 22.04 |
| 系统盘 | 约 50 GB |
| 数据盘 | 约 250 GB |
| 网络 | 能够访问 Hugging Face |

实际配置以服务器检查结果为准。

另外执行：

```bash
nvidia-smi
```

如果没有 GPU 或 CUDA 环境，属于正常情况，不需要安装 NVIDIA 驱动。

### 2.3 检查数据盘

首先识别数据盘：

```bash
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS
```

确认数据盘是否已经挂载。

如果已经挂载，优先使用现有挂载路径。

如果尚未挂载：

- 确认对应磁盘是新购置的数据盘。
- 检查是否已有文件系统。
- 不得在未确认磁盘为空的情况下执行格式化。
- 必要时向用户确认后再进行格式化及挂载。

建议将数据盘挂载到：

```text
/data
```

最终目录结构：

```text
/data/search-r1/
├── data/
│   ├── e5_Flat.index
│   ├── wiki-18.jsonl
│   └── download/
├── models/
│   └── e5-base-v2/
├── cache/
│   └── huggingface/
├── logs/
└── benchmarks/
```

代码仓库放在：

```text
/opt/Search-R1/
```

Python 环境放在：

```text
/opt/search-r1-venv/
```

在下载数据前检查：

```bash
df -h /data
```

需要确保有足够空间完成索引分片下载、索引合并和语料解压。

预计下载及临时合并阶段会同时存在索引分片和最终索引，因此不能只按照最终 64.6GB 的索引文件预留空间。

---

## 三、获取 Search-R1 官方代码

官方仓库：

https://github.com/PeterGriffinJin/Search-R1

首先检查当前训练项目是否已经存在 Search-R1 仓库。

如果本地训练仓库已经确定版本，优先使用相同 Git Commit。

如果不存在，则在服务器上克隆：

```bash
cd /opt

git clone https://github.com/PeterGriffinJin/Search-R1.git

cd Search-R1

git rev-parse HEAD
```

将 Git Commit Hash 记录到部署报告中。

本次主要使用以下文件：

```text
Search-R1/
├── scripts/
│   └── download.py
├── search_r1/
│   └── search/
│       └── retrieval_server.py
├── retrieval_launch.sh
└── requirements.txt
```

特别注意：

本次不要直接执行官方的 `retrieval_launch.sh`，因为其中包含 `--faiss_gpu` 参数。

实际使用的启动脚本需要单独创建。

---

## 四、创建 CPU 检索环境

官方 README 建议将 Retriever 和 RL Training 分别部署在独立 Python 环境中。

本次仅安装检索服务需要的依赖。

官方环境参考 Python 3.10，使用独立虚拟环境。

### 4.1 创建 Python 环境

检查 Python 3.10：

```bash
python3.10 --version
```

创建环境：

```bash
python3.10 -m venv /opt/search-r1-venv

source /opt/search-r1-venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
```

如果系统没有 Python 3.10，先安装对应版本，不要直接修改系统默认 Python。

### 4.2 安装 CPU 版依赖

安装 CPU 版 PyTorch：

```bash
pip install torch==2.4.0 \
  --index-url https://download.pytorch.org/whl/cpu
```

安装其他依赖：

```bash
pip install \
  numpy==1.26.4 \
  transformers<4.48 \
  datasets \
  huggingface_hub \
  faiss-cpu==1.8.0 \
  fastapi \
  "uvicorn[standard]" \
  tqdm \
  pandas
```

如果 faiss-cpu 对当前 Python 或系统环境存在兼容性问题，优先使用 Conda-forge 安装对应 CPU 版本，不要安装 GPU 版本的 FAISS。

本次不需要安装：

- vLLM
- FlashAttention
- veRL
- Ray
- WandB
- faiss-gpu
- pyserini（本次使用 Dense E5 Retriever，不使用 BM25）

注意 transformers 版本保持在 Search-R1 官方要求的 4.48 以下。

### 4.3 检查依赖

```bash
python - <<'PY'
import torch
import faiss
import transformers
import datasets

print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("FAISS:", faiss.__version__)
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)

assert not torch.cuda.is_available()
PY
```

验收要求：

- PyTorch 正常导入。
- FAISS 正常导入。
- CUDA 不可用。
- 所有依赖不存在版本冲突。

保存：

```bash
pip freeze > /data/search-r1/logs/requirements-lock.txt
```

---

## 五、下载原版 Wikipedia 2018 检索数据

这是本次任务最重要的数据准备环节。

### 5.1 官方数据来源

E5 Flat Index：

https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index

Wikipedia 2018 Corpus：

https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus

E5 Model：

https://huggingface.co/intfloat/e5-base-v2

官方数据下载脚本：

```text
Search-R1/scripts/download.py
```

该脚本会下载：

```text
part_aa
part_ab
wiki-18.jsonl.gz
```

其中前两个文件是官方 E5 Flat Index 的分片。

### 5.2 配置 Hugging Face 缓存目录

避免将大型文件下载到系统盘。

```bash
export HF_HOME=/data/search-r1/cache/huggingface
export HF_HUB_CACHE=/data/search-r1/cache/huggingface/hub

mkdir -p /data/search-r1/data/download
```

将环境变量写入服务用户的环境配置或后续 systemd 配置中。

### 5.3 下载索引和语料

```bash
cd /opt/Search-R1

source /opt/search-r1-venv/bin/activate

python scripts/download.py \
  --save_path /data/search-r1/data/download
```

如果下载中断，先检查已经完成的文件和 Hugging Face 缓存，尽可能断点续传，不要重复下载完整文件。

下载后检查：

```bash
ls -lh /data/search-r1/data/download/
```

确认以下三个文件存在：

```text
part_aa
part_ab
wiki-18.jsonl.gz
```

### 5.4 合并 FAISS Index

必须严格按照官方顺序合并：

```bash
cd /data/search-r1/data/download

cat part_aa part_ab > /data/search-r1/data/e5_Flat.index
```

不要使用可能包含其他文件的宽泛通配符。

检查：

```bash
ls -lh /data/search-r1/data/e5_Flat.index
```

预期索引文件约为 64.6GB。

### 5.5 解压 Wikipedia 语料

```bash
gzip -dk /data/search-r1/data/download/wiki-18.jsonl.gz

mv /data/search-r1/data/download/wiki-18.jsonl \
   /data/search-r1/data/wiki-18.jsonl
```

检查：

```bash
ls -lh /data/search-r1/data/wiki-18.jsonl
```

注意：

- 不得重新切分语料。
- 不得过滤文档。
- 不得重新排序文档。
- 不得修改文档 ID。
- 不得将 JSONL 转换为其他排序方式。

FAISS Index 中的向量位置与 Wikipedia Corpus 中的文档位置必须保持一致。

### 5.6 检查 Index

使用 FAISS 加载索引：

```bash
python - <<'PY'
import faiss

path = "/data/search-r1/data/e5_Flat.index"

index = faiss.read_index(path)

print("Index type:", type(index))
print("Vector count:", index.ntotal)
print("Vector dimension:", index.d)

assert index.d == 768
assert index.ntotal > 0

print("FAISS index loaded successfully.")
PY
```

记录：

- 索引类型。
- 向量总量。
- 向量维度。
- 文件大小。
- 加载耗时。
- 峰值内存。

如果无法成功加载，不要重新构建索引，先排查文件是否下载完整及分片合并是否正确。

### 5.7 下载 E5 模型

使用 huggingface_hub：

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="intfloat/e5-base-v2",
    local_dir="/data/search-r1/models/e5-base-v2"
)
PY
```

检查模型文件完整性，并确认能够在 CPU 上加载。

模型权重不需要重新训练。

---

## 六、将官方 Retriever 适配为 CPU 运行

官方文件：

```text
search_r1/search/retrieval_server.py
```

注意：官方原始代码存在 CUDA 硬编码，不能直接在纯 CPU 环境中运行。

必须进行最小化修改。

### 6.1 修改目标

保留以下原始行为：

- E5 Query Prefix。
- Mean Pooling。
- L2 Normalization。
- Query Max Length = 256。
- FAISS Flat Index。
- Inner Product 检索。
- Top-K = 3。
- Wikipedia 文档 ID 映射。
- 官方 Observation 返回格式。

仅修改设备相关代码。

### 6.2 修改 Model Loading

原版代码：

```python
model.cuda()
```

改为：

```python
model.to(device)
```

其中：

```python
device = torch.device("cpu")
```

在 `load_model()` 和 `Encoder` 中统一传递 device。

### 6.3 修改 Input Tensor

原版代码：

```python
inputs = {k: v.cuda() for k, v in inputs.items()}
```

改为：

```python
inputs = {
    k: v.to(self.device)
    for k, v in inputs.items()
}
```

确保模型和输入 Tensor 均运行在 CPU。

### 6.4 修改 FP16 配置

官方原始脚本中：

```python
retrieval_use_fp16=True
```

CPU 环境必须改为：

```python
retrieval_use_fp16=False
```

使用 FP32 运行 E5。

不要对 CPU 强制执行模型 half()。

### 6.5 保持 FAISS CPU 检索

官方 DenseRetriever 中：

```python
self.index = faiss.read_index(self.index_path)
```

保留。

确保：

```python
config.faiss_gpu = False
```

不要调用：

```python
faiss.index_cpu_to_all_gpus(...)
```

也不要引入 HNSW、PQ 或其他近似索引。

### 6.6 修改 CUDA Cache

官方代码存在：

```python
torch.cuda.empty_cache()
```

将其改为仅在 CUDA 可用时调用，或者在 CPU 路径中直接跳过。

避免 CPU 环境依赖 CUDA 初始化。

### 6.7 增加 CPU 线程配置

在程序初始化时增加：

```python
torch.set_num_threads(12)

faiss.omp_set_num_threads(12)
```

线程数通过环境变量配置，允许后续测试 8、12、16 三种设置。

不要同时创建多个检索服务进程，以免重复加载约 65GB 的索引。

### 6.8 检索 Batch Size

官方代码默认：

```python
retrieval_batch_size=512
```

CPU 环境先将其设为 64，后续根据吞吐量测试结果调整。

该参数用于控制批量 Query Encoding，不改变 Top-K 或检索算法。

### 6.9 修改原则

请将所有修改集中在设备适配部分。

创建补丁：

```text
/data/search-r1/logs/retrieval_server_cpu.patch
```

保留官方原始文件的 Git Commit 和修改前后差异。

不得重写整个 Retrieval Server。

---

## 七、启动检索服务

### 7.1 创建启动脚本

在：

```text
/opt/Search-R1/retrieval_launch_cpu.sh
```

创建启动脚本。

参考：

```bash
#!/usr/bin/env bash

set -euo pipefail

INDEX_PATH=/data/search-r1/data/e5_Flat.index

CORPUS_PATH=/data/search-r1/data/wiki-18.jsonl

MODEL_PATH=/data/search-r1/models/e5-base-v2

cd /opt/Search-R1

export CUDA_VISIBLE_DEVICES=""

export OMP_NUM_THREADS=12
export MKL_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=1

export TOKENIZERS_PARALLELISM=false

export HF_HOME=/data/search-r1/cache/huggingface

exec /opt/search-r1-venv/bin/python \
  search_r1/search/retrieval_server.py \
  --index_path "$INDEX_PATH" \
  --corpus_path "$CORPUS_PATH" \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model "$MODEL_PATH"
```

不要添加 `--faiss_gpu`。

脚本中的模型设备必须使用 CPU。

### 7.2 创建独立系统用户

建议创建：

```text
searchr1
```

作为检索服务运行用户。

确保该用户具有：

- 读取 FAISS Index 的权限。
- 读取 Wikipedia Corpus 的权限。
- 读取 E5 模型的权限。
- 写入 Hugging Face Cache 和日志目录的权限。

不建议使用 root 用户长期运行检索服务。

### 7.3 创建 systemd 服务

创建：

```text
/etc/systemd/system/search-r1-retriever.service
```

参考配置：

```ini
[Unit]
Description=Search-R1 CPU Retriever
After=network-online.target
Wants=network-online.target

[Service]
Type=simple

User=searchr1
Group=searchr1

WorkingDirectory=/opt/Search-R1

Environment=CUDA_VISIBLE_DEVICES=
Environment=HF_HOME=/data/search-r1/cache/huggingface
Environment=OMP_NUM_THREADS=12
Environment=MKL_NUM_THREADS=12
Environment=OPENBLAS_NUM_THREADS=1
Environment=TOKENIZERS_PARALLELISM=false

ExecStart=/opt/Search-R1/retrieval_launch_cpu.sh

Restart=on-failure
RestartSec=15

TimeoutStartSec=0
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
```

注意确保启动脚本对服务用户可执行。

启动：

```bash
sudo systemctl daemon-reload

sudo systemctl enable search-r1-retriever

sudo systemctl start search-r1-retriever
```

查看状态：

```bash
sudo systemctl status search-r1-retriever
```

查看日志：

```bash
sudo journalctl \
  -u search-r1-retriever \
  -f
```

由于 FAISS Index 较大，首次启动需要一定时间。

必须确认服务完成索引加载后再进行 API 测试。

---

## 八、配置网络与远程访问

### 8.1 API 地址

官方服务默认：

```text
http://SERVER_IP:8000/retrieve
```

服务需要监听：

```text
0.0.0.0:8000
```

不能只监听 127.0.0.1，否则远程训练服务器无法访问。

### 8.2 腾讯云安全组

不要直接向全网开放 8000 端口。

优先方案：

如果本地 GPU 训练服务器和腾讯云检索服务器处于同一 VPC：

- 使用内网 IP。
- 安全组只允许训练服务器对应的内网 IP 或可信安全组访问 TCP 8000。

如果两台服务器不在同一 VPC：

- 使用公网 IP 或安全隧道。
- 安全组仅允许 GPU 训练服务器的固定公网出口 IP 访问 TCP 8000。

SSH 22 端口也只允许可信管理 IP 访问。

如果使用 UFW，先检查现有规则，避免错误修改导致 SSH 断连。

### 8.3 不要泄露 API

当前官方 `/retrieve` 接口没有认证机制。

因此不能将 8000 端口无保护地暴露到公网。

本次优先使用腾讯云安全组进行访问控制。

---

## 九、API 功能验收

### 9.1 本机测试

官方接口：

```http
POST /retrieve
```

请求：

```json
{
  "queries": [
    "Who directed Interstellar?"
  ],
  "topk": 3,
  "return_scores": true
}
```

执行：

```bash
curl -X POST \
  http://127.0.0.1:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "queries": [
      "Who directed Interstellar?"
    ],
    "topk": 3,
    "return_scores": true
  }'
```

预期返回结构：

```json
{
  "result": [
    [
      {
        "document": {
          "title": "...",
          "text": "...",
          "..."
        },
        "score": 0.85
      }
    ]
  ]
}
```

实际字段以官方 Corpus 和 Server 返回结果为准。

验收要求：

- HTTP 状态码 200。
- 返回三个检索文档。
- 每篇文档包含可用的标题和正文。
- 返回相似度分数。
- 无 CUDA 报错。
- 无内存溢出。

### 9.2 多 Query 测试

请求：

```json
{
  "queries": [
    "Who directed Interstellar?",
    "Where was Christopher Nolan born?",
    "What is reinforcement learning?"
  ],
  "topk": 3,
  "return_scores": true
}
```

确认每个 Query 均返回对应的 Top-3 文档。

### 9.3 CPU 资源检查

运行：

```bash
free -h

top

ps aux | grep retrieval_server

sudo systemctl status search-r1-retriever
```

记录：

- 服务启动峰值 RAM。
- 服务稳定运行 RAM。
- CPU 平均使用率。
- 单次 Query 延迟。
- Batch Query 延迟。
- 是否发生 Swap。
- 是否出现 OOM。

---

## 十、检索性能与一致性测试

这是正式接入 E03、E04 前必须完成的环节。

### 10.1 准备测试 Query

从 NQ 和 HotpotQA 中抽取 200～500 条问题。

如果已有 GPU Retriever，优先使用 GPU Retriever 真实生成的 Search Query 作为测试输入。

测试 Query 应固定并保存：

```text
/data/search-r1/benchmarks/queries.jsonl
```

### 10.2 CPU 检索性能测试

测试以下 Batch Size：

| Batch Size | 测试目标 |
|---|---|
| 1 | 单条查询延迟 |
| 8 | 小批量检索 |
| 32 | 中等批量检索 |
| 64 | RL Rollout |
| 128 | 高并发压力测试 |

每组至少重复运行三次，记录：

- Average Latency。
- P50 Latency。
- P95 Latency。
- QPS。
- CPU Utilization。
- Peak RAM。

测试时不要同时运行大量无关任务。

### 10.3 与原 GPU Retriever 对比

如果当前 GPU Retriever 可以访问，使用完全相同的 Query 分别请求 GPU 和 CPU 服务。

比较：

| 指标 | 说明 |
|---|---|
| Top-1 Agreement | 第一篇文档是否相同 |
| Top-3 Overlap | 三篇文档集合的重合情况 |
| Top-3 Order Agreement | 文档顺序是否完全一致 |
| Similarity Score Difference | 相似度数值差异 |

文档匹配必须使用原始 Corpus 的稳定文档 ID。

如果返回数据没有独立 ID，则根据原始文档内容计算稳定 Hash。

注意：

GPU 版本可能使用 FP16，而 CPU 版本使用 FP32，因此少量排序差异是可以预期的。

不要为了强行得到完全相同的结果而修改 E5、Index 或检索算法。

如果没有 GPU Retriever 的访问地址，则记录该项为暂未测试，不要虚构一致性结果。

---

## 十一、与 Search-R1 训练服务器连接

检索服务器部署成功后，提供以下信息给用户：

```text
Retriever Endpoint:
http://SERVER_IP:8000/retrieve

Retriever Type:
E5 Dense Retriever

Corpus:
Wikipedia 2018

Index:
FAISS Flat

Top-K:
3

Device:
CPU

Precision:
FP32
```

在本地 GPU 训练服务器上执行远程测试：

```bash
curl -X POST \
  http://SERVER_IP:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "queries": [
      "Who directed Interstellar?"
    ],
    "topk": 3,
    "return_scores": true
  }'
```

确认远程请求成功。

正式开展 E03、E04 时，使用：

```bash
retriever.url="http://SERVER_IP:8000/retrieve"

retriever.topk=3
```

不要提前修改 E03、E04 的其他训练配置。

---

## 十二、服务稳定性与数据保护

完成部署后，必须确保：

1. 服务器重启后检索服务能够自动启动。
2. 服务异常退出后能够自动重启。
3. 不会在每次重启时重新下载模型和数据。
4. 不会在每次 API 请求时重新加载索引。
5. 不会重复启动多个 FAISS 进程。
6. 不会将 Index 和 Corpus 放在系统盘。
7. 不会将端口 8000 无保护地暴露给公网。
8. 不会因为下载临时文件导致数据盘空间耗尽。

确认服务能够正常运行后，可以删除下载临时文件：

```text
part_aa
part_ab
wiki-18.jsonl.gz
```

但必须先确认：

- 最终 e5_Flat.index 完整。
- wiki-18.jsonl 完整。
- FAISS 能够正常加载。
- API 已经成功返回文档。

保留最终 Index、Corpus 和 E5 模型。

---

## 十三、最终交付物

完成部署后，在服务器上生成：

```text
/data/search-r1/logs/
├── deployment_report.md
├── hardware_info.txt
├── software_versions.txt
├── requirements-lock.txt
├── git_commit.txt
├── retrieval_server_cpu.patch
├── retrieval_server_config.txt
├── benchmark_results.csv
├── gpu_cpu_comparison.csv
└── api_test.json
```

其中 `gpu_cpu_comparison.csv` 如果没有 GPU 基准数据，可以记录为未测试。

### deployment_report.md 必须包括

1. 实际服务器硬件配置。
2. 数据盘挂载情况。
3. Python 及依赖版本。
4. Search-R1 Git Commit。
5. Index 下载及加载结果。
6. Wikipedia Corpus 加载结果。
7. E5 CPU 适配内容。
8. API 服务地址。
9. systemd 服务状态。
10. 腾讯云安全组配置。
11. 检索速度及资源占用。
12. GPU/CPU 检索一致性测试结果。
13. 当前存在的问题及解决建议。

### 最终验收标准

- [ ] 服务器硬件及磁盘检查完成。
- [ ] CPU Python 环境创建完成。
- [ ] 官方 Wikipedia 2018 数据下载完成。
- [ ] 官方 E5 Flat Index 合并完成。
- [ ] Index 维度及向量数量检查通过。
- [ ] E5-base-v2 下载完成。
- [ ] 官方 Retrieval Server CPU 适配完成。
- [ ] CPU-only 检索服务成功启动。
- [ ] 本机 `/retrieve` 测试成功。
- [ ] 多 Query 测试成功。
- [ ] GPU 训练服务器能够远程调用。
- [ ] 腾讯云安全组完成访问限制。
- [ ] systemd 自动启动配置完成。
- [ ] 性能报告生成完成。

## 十四、任务边界

本次只负责检索服务器部署。

不要：

- 开始 E03 评估。
- 开始 E04 GRPO 训练。
- 修改训练数据。
- 修改 Search-R1 Prompt。
- 修改 Agent Harness。
- 修改 Reward。
- 替换 Retriever。
- 引入 HNSW、BM25 或商业搜索 API。
- 修改本地训练服务器上的其他环境。

完成部署后，向用户提交：

1. 检索服务实际访问地址。
2. 服务器部署报告。
3. CPU 检索服务修改补丁。
4. 检索性能测试结果。
5. 远程 API 验收结果。
6. 目前是否可以开始 E03 实验的明确结论。

如果出现阻塞问题，先报告问题、原因和可选处理方式，不要擅自改变实验方案。