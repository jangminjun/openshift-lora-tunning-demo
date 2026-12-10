"""어댑터 S3 버전 관리 + vLLM 런타임 로드 (adapter-sync 사이드카 경유)."""
from __future__ import annotations

import requests

from . import s3
from .config import CFG


def versions(adapter: str) -> list[str]:
    vs = [v for v in s3.list_prefixes(CFG.bucket_adapters, adapter) if v.startswith("v")]
    return sorted(vs, key=lambda v: int(v[1:]) if v[1:].isdigit() else 0)


def next_version(adapter: str) -> str:
    vs = versions(adapter)
    return f"v{int(vs[-1][1:]) + 1}" if vs else "v1"


def metadata(adapter: str, version: str) -> dict:
    return s3.get_json(CFG.bucket_adapters, f"{adapter}/{version}/metadata.json")


def set_latest(adapter: str, version: str) -> None:
    s3.put_json(CFG.bucket_adapters, f"{adapter}/latest.json", {"version": version})


def served_name(adapter: str, version: str) -> str:
    return f"{adapter}-{version}"


def load(adapter: str, version: str, timeout: int = 900) -> dict:
    """사이드카가 S3 에서 내려받아 vLLM /v1/load_lora_adapter 를 호출한다."""
    r = requests.post(f"{CFG.adapter_sync_url}/adapters",
                      json={"name": served_name(adapter, version), "s3_prefix": f"{adapter}/{version}"}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def unload(adapter: str, version: str) -> dict:
    r = requests.delete(f"{CFG.adapter_sync_url}/adapters/{served_name(adapter, version)}", timeout=120)
    r.raise_for_status()
    return r.json()


def loaded() -> list[str]:
    r = requests.get(f"{CFG.adapter_sync_url}/adapters", timeout=30)
    r.raise_for_status()
    return r.json().get("loaded", [])
