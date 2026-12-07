#!/usr/bin/env python3
"""Minimal CPU-device adaptation for Search-R1 retrieval_server.py."""
from pathlib import Path
import sys

path = Path(sys.argv[1] if len(sys.argv) > 1 else "/opt/Search-R1/search_r1/search/retrieval_server.py")
text = path.read_text()

old_load = """def load_model(model_path: str, use_fp16: bool = False):
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    model.cuda()
    if use_fp16: 
        model = model.half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    return model, tokenizer"""

new_load = """def load_model(model_path: str, use_fp16: bool = False, device=None):
    if device is None:
        device = torch.device("cpu")
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    model.to(device)
    if use_fp16 and device.type == "cuda":
        model = model.half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    return model, tokenizer"""

if old_load not in text:
    raise SystemExit("load_model block not found")
text = text.replace(old_load, new_load)

old_enc_init = """    def __init__(self, model_name, model_path, pooling_method, max_length, use_fp16):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16

        self.model, self.tokenizer = load_model(model_path=model_path, use_fp16=use_fp16)
        self.model.eval()"""

new_enc_init = """    def __init__(self, model_name, model_path, pooling_method, max_length, use_fp16, device=None):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self.device = device if device is not None else torch.device("cpu")

        self.model, self.tokenizer = load_model(model_path=model_path, use_fp16=use_fp16, device=self.device)
        self.model.eval()"""

if old_enc_init not in text:
    raise SystemExit("Encoder init not found")
text = text.replace(old_enc_init, new_enc_init)

text = text.replace(
    "inputs = {k: v.cuda() for k, v in inputs.items()}",
    "inputs = {k: v.to(self.device) for k, v in inputs.items()}",
)

text = text.replace(
    "        del inputs, output\n        torch.cuda.empty_cache()",
    "        del inputs, output\n        if torch.cuda.is_available():\n            torch.cuda.empty_cache()",
)
text = text.replace(
    "            del batch_emb, batch_scores, batch_idxs, query_batch, flat_idxs, batch_results\n            torch.cuda.empty_cache()",
    "            del batch_emb, batch_scores, batch_idxs, query_batch, flat_idxs, batch_results\n            if torch.cuda.is_available():\n                torch.cuda.empty_cache()",
)

old_encoder = """        self.encoder = Encoder(
            model_name = self.retrieval_method,
            model_path = config.retrieval_model_path,
            pooling_method = config.retrieval_pooling_method,
            max_length = config.retrieval_query_max_length,
            use_fp16 = config.retrieval_use_fp16
        )"""
new_encoder = """        self.encoder = Encoder(
            model_name = self.retrieval_method,
            model_path = config.retrieval_model_path,
            pooling_method = config.retrieval_pooling_method,
            max_length = config.retrieval_query_max_length,
            use_fp16 = config.retrieval_use_fp16,
            device = torch.device("cpu"),
        )"""
if old_encoder not in text:
    raise SystemExit("Encoder ctor not found")
text = text.replace(old_encoder, new_encoder)

old_main = """    config = Config(
        retrieval_method = args.retriever_name,  # or "dense"
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=True,
        retrieval_batch_size=512,
    )

    # 2) Instantiate a global retriever so it is loaded once and reused.
    retriever = get_retriever(config)"""

new_main = """    # CPU thread configuration (overridable via env)
    cpu_threads = int(os.environ.get("RETRIEVAL_CPU_THREADS", "12"))
    torch.set_num_threads(cpu_threads)
    faiss.omp_set_num_threads(cpu_threads)

    config = Config(
        retrieval_method = args.retriever_name,  # or "dense"
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=False,
        retrieval_batch_size=int(os.environ.get("RETRIEVAL_BATCH_SIZE", "64")),
    )

    # 2) Instantiate a global retriever so it is loaded once and reused.
    retriever = get_retriever(config)"""

if old_main not in text:
    raise SystemExit("main config block not found")
text = text.replace(old_main, new_main)

path.write_text(text)
print(f"patched {path}")
