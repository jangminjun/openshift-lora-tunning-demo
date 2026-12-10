#!/usr/bin/env python3
"""Hugging Face 모델을 MinIO(S3)로 1회 미러링하는 Job 스크립트."""
import os
import subprocess
import sys
from pathlib import Path

for pkg in ("boto3", "huggingface_hub"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--target", "/tmp/pylib", pkg])
        sys.path.insert(0, "/tmp/pylib")

import boto3  # noqa: E402
from boto3.s3.transfer import TransferConfig  # noqa: E402
from botocore.config import Config  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

model_id = os.environ["MODEL_ID"]
bucket = os.environ.get("BUCKET_MODELS", "models")
prefix = os.environ["MODEL_PREFIX"]
dest = Path(os.environ.get("WORK", "/work")) / "model"

print(f"download {model_id} -> {dest}", flush=True)
snapshot_download(model_id, local_dir=dest, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"],
                  max_workers=8)

c = boto3.client("s3", endpoint_url=os.environ["AWS_S3_ENDPOINT"], aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                 aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                 region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"), config=Config(s3={"addressing_style": "path"}))
tc = TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=64 << 20, max_concurrency=16)
files = sorted(f for f in dest.rglob("*") if f.is_file() and ".cache" not in f.parts)
for i, f in enumerate(files, 1):
    key = f"{prefix}/{f.relative_to(dest).as_posix()}"
    c.upload_file(str(f), bucket, key, Config=tc)
    print(f"[{i}/{len(files)}] s3://{bucket}/{key}", flush=True)
print("DONE", flush=True)
