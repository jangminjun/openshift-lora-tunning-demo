#!/usr/bin/env python3
"""MoE expert 라우팅 분석 (시나리오 2 §6.3) — GPU Job 안에서 실행 (HF Transformers 오프라인).

mixed-eval 의 도메인별 입력을 base 와 '해당 도메인 어댑터 적용 모델'에 통과시켜
레이어별 router(mlp.gate) top-k expert 선택 빈도를 센다. 라우터 가중치는 학습 때 동결했으므로
분포 변화는 attention/expert LoRA 가 바꾼 hidden state 에서 나온다.

입력 : s3://<models>/<base_prefix>/, s3://<datasets>/<dataset_key>, s3://<lora-adapters>/<adapter>/<version>/
출력 : s3://<results>/<out_prefix>/counts.json  {condition: {domain: [[layer][expert] 빈도]}}
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def ensure(pkg: str):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--target", "/tmp/pylib", pkg])
        sys.path.insert(0, "/tmp/pylib")


ensure("boto3")
import boto3  # noqa: E402
import torch  # noqa: E402
from botocore.config import Config as BotoConfig  # noqa: E402


def s3():
    return boto3.client("s3", endpoint_url=os.environ["AWS_S3_ENDPOINT"], aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
                        config=BotoConfig(s3={"addressing_style": "path"}))


def download_prefix(bucket: str, prefix: str, dest: Path) -> Path:
    c, p = s3(), prefix.rstrip("/") + "/"
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=p):
        for o in page.get("Contents", []):
            f = dest / o["Key"][len(p):]
            if o["Key"].endswith("/") or (f.exists() and f.stat().st_size == o["Size"]):
                continue
            f.parent.mkdir(parents=True, exist_ok=True)
            c.download_file(bucket, o["Key"], str(f))
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", required=True, help="domain=adapter/version,... 예: sql-gen=sql-gen/v1")
    ap.add_argument("--dataset-key", default="mixed-eval/eval.jsonl")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--per-domain", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--work", default="/work")
    a = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work = Path(a.work)
    b_models, b_data = os.environ.get("BUCKET_MODELS", "models"), os.environ.get("BUCKET_DATASETS", "datasets")
    b_ad, b_res = os.environ.get("BUCKET_ADAPTERS", "lora-adapters"), os.environ.get("BUCKET_RESULTS", "results")
    model_dir = download_prefix(b_models, os.environ.get("BASE_MODEL_PREFIX", "qwen3-30b-a3b-instruct-2507"), work / "model")
    data_file = work / "eval.jsonl"
    s3().download_file(b_data, a.dataset_key, str(data_file))
    rows = [json.loads(l) for l in data_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    adapters = dict(x.split("=", 1) for x in a.adapters.split(",") if x)

    by_domain: dict[str, list[dict]] = {}
    for r in rows:
        if len(by_domain.setdefault(r["domain"], [])) < a.per_domain:
            by_domain[r["domain"]].append(r)

    tok = AutoTokenizer.from_pretrained(model_dir)
    n_gpu = torch.cuda.device_count()
    size = sum(f.stat().st_size for f in Path(model_dir).glob("*.safetensors")) / 2**30
    per_gpu = f"{size / max(n_gpu, 1) * 1.10 + 0.5:.1f}GiB"  # 앞 GPU 부터 채우지 않도록 고르게 분배
    print(f"max_memory per GPU: {per_gpu} x {n_gpu}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto",
                                                 max_memory={i: per_gpu for i in range(n_gpu)})
    model.eval()
    cfg = model.config
    n_exp = getattr(cfg, "num_experts", None) or getattr(cfg, "n_routed_experts")
    top_k = cfg.num_experts_per_tok
    gates = [(n, m) for n, m in model.named_modules() if n.endswith("mlp.gate")]
    n_layers = len(gates)
    print(f"layers={n_layers} experts={n_exp} top_k={top_k}", flush=True)

    current = {"counts": None}

    def make_hook(layer: int):
        def hook(_m, _inp, out):
            cands = out if isinstance(out, (tuple, list)) else (out,)
            logits = next((t for t in cands if torch.is_tensor(t) and t.is_floating_point() and t.shape[-1] == n_exp), None)
            if logits is None or current["counts"] is None:
                return
            idx = logits.reshape(-1, n_exp).float().topk(top_k, dim=-1).indices.flatten()
            current["counts"][layer] += torch.bincount(idx, minlength=n_exp).cpu()
        return hook

    for i, (_n, m) in enumerate(gates):
        m.register_forward_hook(make_hook(i))

    def run(m, recs) -> list[list[int]]:
        current["counts"] = torch.zeros(n_layers, n_exp, dtype=torch.long)
        with torch.no_grad():
            for r in recs:
                msgs = [x for x in r["messages"] if x["role"] != "assistant"]
                ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", truncation=True,
                                              max_length=a.max_len)
                if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                    ids = ids["input_ids"]
                m(input_ids=ids.to(model.device))
        c, current["counts"] = current["counts"], None
        return c.tolist()

    result: dict = {"meta": {"layers": n_layers, "experts": n_exp, "top_k": top_k, "adapters": adapters,
                             "per_domain": {d: len(v) for d, v in by_domain.items()}}, "base": {}, "adapter": {}}
    for d, recs in by_domain.items():
        print(f"[base] {d}", flush=True)
        result["base"][d] = run(model, recs)

    peft_model = None
    for d, ref in adapters.items():
        if d not in by_domain:
            continue
        path = download_prefix(b_ad, ref, work / "adapters" / ref.replace("/", "_"))
        name = ref.replace("/", "_").replace("-", "_")
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(model, str(path), adapter_name=name)
        else:
            peft_model.load_adapter(str(path), adapter_name=name)
        peft_model.set_adapter(name)
        peft_model.eval()
        print(f"[adapter {ref}] {d}", flush=True)
        result["adapter"][d] = run(peft_model, by_domain[d])

    out = work / "counts.json"
    out.write_text(json.dumps(result), encoding="utf-8")
    s3().upload_file(str(out), b_res, f"{a.out_prefix}/counts.json")
    print(f"uploaded s3://{b_res}/{a.out_prefix}/counts.json", flush=True)


if __name__ == "__main__":
    main()
