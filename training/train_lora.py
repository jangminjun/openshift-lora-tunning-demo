#!/usr/bin/env python3
"""Qwen3-30B-A3B(MoE) LoRA 학습 — PyTorchJob 안에서 실행.

입력 : s3://<models>/<base_prefix>/, s3://<datasets>/<dataset_key>
출력 : s3://<lora-adapters>/<adapter>/<version>/ (adapter_config.json, adapter_model.safetensors, metadata.json)

이미지: RHOAI training-hub-universal-cuda (transformers 5.x, peft 0.19, trl 1.7)
GPU  : device_map=auto 로 GPU 여러 장에 모델을 나눠 올린다 (bf16, 양자화 없음).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def ensure(pkg: str, import_name: str | None = None):
    try:
        __import__(import_name or pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--target", "/tmp/pylib", pkg])
        sys.path.insert(0, "/tmp/pylib")


ensure("boto3")
import boto3  # noqa: E402
import torch  # noqa: E402
from botocore.config import Config as BotoConfig  # noqa: E402

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]


def s3():
    return boto3.client("s3", endpoint_url=os.environ["AWS_S3_ENDPOINT"],
                        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
                        config=BotoConfig(s3={"addressing_style": "path"}))


def download_prefix(bucket: str, prefix: str, dest: Path) -> None:
    c = s3()
    p = prefix.rstrip("/") + "/"
    objs = [o for page in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=p)
            for o in page.get("Contents", []) if o["Key"] != p]
    total = sum(o["Size"] for o in objs) / 2**30
    print(f"download s3://{bucket}/{p} ({len(objs)} files, {total:.1f} GiB) -> {dest}", flush=True)
    n, done, t0 = 0, 0.0, time.time()
    for i, o in enumerate(objs, 1):
        f = dest / o["Key"][len(p):]
        done += o["Size"] / 2**30
        if f.exists() and f.stat().st_size == o["Size"]:
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        c.download_file(bucket, o["Key"], str(f))
        n += 1
        if o["Size"] > 100 * 2**20:  # 큰 파일(가중치 샤드)마다 진행률
            print(f"  [{i}/{len(objs)}] {done:.1f}/{total:.1f} GiB ({time.time() - t0:.0f}s)", flush=True)
    print(f"downloaded {n} files in {time.time() - t0:.0f}s", flush=True)


def upload_dir(src: Path, bucket: str, prefix: str) -> None:
    c = s3()
    for f in sorted(src.rglob("*")):
        if f.is_file():
            c.upload_file(str(f), bucket, f"{prefix}/{f.relative_to(src).as_posix()}")
    print(f"uploaded {src} -> s3://{bucket}/{prefix}/", flush=True)


def prefix_exists(bucket: str, prefix: str) -> bool:
    return s3().list_objects_v2(Bucket=bucket, Prefix=prefix + "/", MaxKeys=1).get("KeyCount", 0) > 0


def balanced_max_memory(model_dir, n_gpu: int, headroom: float = 1.10) -> str:
    """device_map=auto 는 앞 GPU 부터 채운다 → 가중치를 GPU 수로 고르게 나누도록 장당 상한을 계산.
    나머지 메모리는 활성값·LoRA·옵티마이저 몫 (L4 24GB × 4 에서 장당 약 16GiB 가중치)."""
    size = sum(f.stat().st_size for f in Path(model_dir).glob("*.safetensors")) / 2**30
    return f"{size / max(n_gpu, 1) * headroom + 0.5:.1f}GiB"


def expert_targets(model) -> dict:
    """MoE expert 레이어의 LoRA 대상 찾기.

    - transformers 4.x: mlp.experts 가 ModuleList[MLP(gate_proj, up_proj, down_proj)] → target_modules
    - transformers 5.x: mlp.experts 가 3D 파라미터(gate_up_proj, down_proj)를 가진 단일 모듈 → target_parameters
    라우터(mlp.gate)는 대상에서 제외한다.
    """
    for name, mod in model.named_modules():
        if name.endswith("mlp.experts"):
            if isinstance(mod, torch.nn.ModuleList):
                sub = {n.split(".")[-1] for n, m in mod[0].named_modules() if isinstance(m, torch.nn.Linear)}
                print(f"[experts] ModuleList 구조, Linear: {sorted(sub)}", flush=True)
                return {"target_modules": sorted(sub)}
            params = [n for n, _ in mod.named_parameters(recurse=False)]
            print(f"[experts] fused 구조 ({type(mod).__name__}), params: {params}", flush=True)
            return {"target_parameters": [f"mlp.experts.{p}" for p in params]}
    print("[experts] MoE expert 모듈을 찾지 못함 → attention 만 학습", flush=True)
    return {}


def load_rows(path: Path, limit: int, seed: int) -> list[dict]:
    import random
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def to_prompt_completion(rows: list[dict]) -> list[dict]:
    """대화형 prompt/completion 형식 → TRL 이 completion(assistant) 토큰에만 loss 를 계산."""
    out = []
    for r in rows:
        msgs = r["messages"]
        out.append({"prompt": [m for m in msgs if m["role"] != "assistant"],
                    "completion": [m for m in msgs if m["role"] == "assistant"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--base-prefix", default=os.environ.get("BASE_MODEL_PREFIX", "qwen3-30b-a3b-instruct-2507"))
    ap.add_argument("--base-model-id", default=os.environ.get("BASE_MODEL_ID", "Qwen/Qwen3-30B-A3B-Instruct-2507"))
    ap.add_argument("--dataset-key", required=True, help="datasets 버킷 안의 train jsonl 키")
    ap.add_argument("--num-samples", type=int, default=0, help="0 = 전체")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--target", default="attn,experts", help="attn | attn,experts")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-gpu-mem", default="auto", help="GPU 당 가중치 상한. auto = 가중치 크기 / GPU 수 (+10%)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--work", default="/work")
    a = ap.parse_args()

    b_models = os.environ.get("BUCKET_MODELS", "models")
    b_data = os.environ.get("BUCKET_DATASETS", "datasets")
    b_adapt = os.environ.get("BUCKET_ADAPTERS", "lora-adapters")
    out_prefix = f"{a.adapter_name}/{a.version}"
    if prefix_exists(b_adapt, out_prefix) and not a.overwrite:
        sys.exit(f"s3://{b_adapt}/{out_prefix} 가 이미 있습니다 (버전은 불변). 새 버전을 쓰거나 --overwrite.")

    work = Path(a.work)
    model_dir, out_dir = work / "base", work / "adapter"
    t0 = time.time()
    download_prefix(b_models, a.base_prefix, model_dir)
    data_file = work / "train.jsonl"
    s3().download_file(b_data, a.dataset_key, str(data_file))
    rows = load_rows(data_file, a.num_samples, a.seed)
    data_sha = hashlib.sha256(data_file.read_bytes()).hexdigest()
    print(f"train rows: {len(rows)} (download {time.time() - t0:.0f}s)", flush=True)

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(model_dir)
    n_gpu = torch.cuda.device_count()
    per_gpu = a.max_gpu_mem if a.max_gpu_mem != "auto" else balanced_max_memory(model_dir, n_gpu)
    print(f"max_memory per GPU: {per_gpu}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto",
        max_memory={i: per_gpu for i in range(n_gpu)}, attn_implementation="sdpa")
    model.config.use_cache = False
    print(f"model loaded on {n_gpu} GPU(s), device map sample: {list(getattr(model, 'hf_device_map', {}).items())[:3]}", flush=True)

    targets = {"target_modules": list(ATTN)}
    if "experts" in a.target:
        et = expert_targets(model)
        if "target_modules" in et:
            targets["target_modules"] += et["target_modules"]
        if "target_parameters" in et:
            targets["target_parameters"] = et["target_parameters"]
    dropout = 0.0 if "target_parameters" in targets else a.lora_dropout  # ParamWrapper 는 dropout 미지원
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=dropout, bias="none",
                      task_type="CAUSAL_LM", **targets)
    print(f"LoRA config: {targets}", flush=True)

    ds = Dataset.from_list(to_prompt_completion(rows))
    report_to = ["mlflow"] if os.environ.get("MLFLOW_TRACKING_URI") else "none"
    cfg = SFTConfig(
        output_dir=str(work / "ckpt"), num_train_epochs=a.epochs, learning_rate=a.lr,
        per_device_train_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_accum,
        lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=True, logging_steps=5, save_strategy="no",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=a.max_seq_len, completion_only_loss=True, report_to=report_to,
        # TRL 1.7 기본 "chunked_nll" 은 device_map 으로 여러 GPU 에 나눈 모델에서 라벨/hidden 장치가 달라 실패
        # → 표준 nll (transformers 손실이 라벨을 logits 장치로 옮김)
        loss_type="nll",
        run_name=f"{a.adapter_name}-{a.version}", seed=a.seed, dataloader_num_workers=2)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lcfg)
    trainer.model.print_trainable_parameters()
    t1 = time.time()
    result = trainer.train()
    train_s = time.time() - t1

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out_dir)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    meta = {
        "adapter": a.adapter_name, "version": a.version, "base_model": a.base_model_id,
        "base_model_uri": f"s3://{b_models}/{a.base_prefix}",
        "dataset": {"uri": f"s3://{b_data}/{a.dataset_key}", "sha256": data_sha, "samples": len(rows)},
        "lora": {"r": a.lora_r, "alpha": a.lora_alpha, "dropout": dropout, **targets},
        "train": {"epochs": a.epochs, "lr": a.lr, "max_seq_len": a.max_seq_len, "batch_size": a.batch_size,
                  "grad_accum": a.grad_accum, "gpus": n_gpu, "train_seconds": round(train_s)},
        "metrics": {"train_loss": round(result.training_loss, 4), "first_loss": losses[0] if losses else None,
                    "last_loss": losses[-1] if losses else None},
        "loss_curve": losses,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    upload_dir(out_dir, b_adapt, out_prefix)
    print("DONE", json.dumps(meta["metrics"]), flush=True)


if __name__ == "__main__":
    main()
