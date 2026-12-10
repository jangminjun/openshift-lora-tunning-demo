"""MinIO(S3) 입출력 헬퍼."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from .config import CFG

_TRANSFER = TransferConfig(multipart_threshold=64 * 1024 * 1024, multipart_chunksize=64 * 1024 * 1024, max_concurrency=8)


def client():
    return boto3.client(
        "s3",
        endpoint_url=CFG.s3_endpoint,
        aws_access_key_id=CFG.s3_access_key,
        aws_secret_access_key=CFG.s3_secret_key,
        region_name=CFG.s3_region,
        config=BotoConfig(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def ensure_buckets(names: Iterable[str]) -> None:
    c = client()
    existing = {b["Name"] for b in c.list_buckets().get("Buckets", [])}
    for n in names:
        if n not in existing:
            c.create_bucket(Bucket=n)
            print(f"bucket created: {n}")


def exists(bucket: str, key: str) -> bool:
    try:
        client().head_object(Bucket=bucket, Key=key)
        return True
    except ClientError:
        return False


def prefix_exists(bucket: str, prefix: str) -> bool:
    r = client().list_objects_v2(Bucket=bucket, Prefix=prefix.rstrip("/") + "/", MaxKeys=1)
    return r.get("KeyCount", 0) > 0


def list_prefixes(bucket: str, prefix: str = "") -> list[str]:
    """prefix 바로 아래의 '디렉터리' 이름 목록."""
    p = prefix.rstrip("/") + "/" if prefix else ""
    r = client().list_objects_v2(Bucket=bucket, Prefix=p, Delimiter="/")
    return [cp["Prefix"][len(p):].rstrip("/") for cp in r.get("CommonPrefixes", [])]


def upload_file(local: str | Path, bucket: str, key: str) -> None:
    client().upload_file(str(local), bucket, key, Config=_TRANSFER)


def download_file(bucket: str, key: str, local: str | Path) -> Path:
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    client().download_file(bucket, key, str(local), Config=_TRANSFER)
    return local


def upload_dir(local_dir: str | Path, bucket: str, prefix: str) -> int:
    local_dir = Path(local_dir)
    n = 0
    for f in sorted(local_dir.rglob("*")):
        if f.is_file():
            upload_file(f, bucket, f"{prefix.rstrip('/')}/{f.relative_to(local_dir).as_posix()}")
            n += 1
    return n


def download_dir(bucket: str, prefix: str, local_dir: str | Path) -> int:
    c = client()
    local_dir = Path(local_dir)
    p = prefix.rstrip("/") + "/"
    n = 0
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=p):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(p):]
            if rel:
                download_file(bucket, obj["Key"], local_dir / rel)
                n += 1
    return n


def put_json(bucket: str, key: str, data) -> None:
    client().put_object(Bucket=bucket, Key=key, Body=json.dumps(data, ensure_ascii=False, indent=2).encode())


def get_json(bucket: str, key: str):
    return json.loads(client().get_object(Bucket=bucket, Key=key)["Body"].read())


def put_jsonl(bucket: str, key: str, rows: list[dict]) -> None:
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    client().put_object(Bucket=bucket, Key=key, Body=body.encode())


def get_jsonl(bucket: str, key: str) -> list[dict]:
    body = client().get_object(Bucket=bucket, Key=key)["Body"].read().decode()
    return [json.loads(l) for l in body.splitlines() if l.strip()]


# ---- 로컬 jsonl ----
def write_jsonl(path: str | Path, rows: list[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def env_for_pods() -> dict[str, str]:
    """Job/Pod 에 넘길 S3 환경변수 (Secret 대신 직접 넘길 때만 사용)."""
    return {k: os.environ[k] for k in ("AWS_S3_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION") if k in os.environ}
