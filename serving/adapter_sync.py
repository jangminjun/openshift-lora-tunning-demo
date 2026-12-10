#!/usr/bin/env python3
"""adapter-sync 사이드카: S3 의 LoRA 어댑터를 내려받아 같은 파드의 vLLM 에 런타임 로드.

POST   /adapters            {"name": "ocp-helper-v2", "s3_prefix": "ocp-helper/v2"}
DELETE /adapters/<name>
GET    /adapters            → {"loaded": [...]}
GET    /healthz
환경변수 AUTOLOAD="name=prefix,name=prefix" 면 vLLM 기동 후 자동 로드.
표준 라이브러리 + boto3 만 사용.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import boto3
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--target", "/tmp/pylib", "boto3"])
    sys.path.insert(0, "/tmp/pylib")
    import boto3
from botocore.config import Config

VLLM = os.environ.get("VLLM_LOCAL_URL", "http://127.0.0.1:8080")
ROOT = Path(os.environ.get("ADAPTER_DIR", "/mnt/adapters"))
BUCKET = os.environ.get("BUCKET_ADAPTERS", "lora-adapters")
LOCK = threading.Lock()
LOADED: dict = {}


def s3():
    return boto3.client("s3", endpoint_url=os.environ["AWS_S3_ENDPOINT"], aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"), config=Config(s3={"addressing_style": "path"}))


def vllm_post(path: str, body: dict) -> tuple[int, str]:
    req = urllib.request.Request(f"{VLLM}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def vllm_ready() -> bool:
    try:
        with urllib.request.urlopen(f"{VLLM}/health", timeout=5) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def download(prefix: str) -> Path:
    dest = ROOT / prefix
    tmp = ROOT / ".tmp" / prefix
    shutil.rmtree(tmp, ignore_errors=True)
    c, p, n = s3(), prefix.rstrip("/") + "/", 0
    for page in c.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=p):
        for o in page.get("Contents", []):
            rel = o["Key"][len(p):]
            if rel:
                (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
                c.download_file(BUCKET, o["Key"], str(tmp / rel))
                n += 1
    if n == 0:
        raise FileNotFoundError(f"s3://{BUCKET}/{p} 비어 있음")
    shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(dest)
    return dest


def is_3d_moe_adapter(path: Path) -> bool:
    try:
        cfg = json.loads((path / "adapter_config.json").read_text())
    except (OSError, ValueError):
        return False
    return any("experts" in t for t in (cfg.get("target_parameters") or []))


def load(name: str, prefix: str) -> dict:
    with LOCK:
        t0 = time.time()
        path = download(prefix)
        if name in LOADED:
            vllm_post("/v1/unload_lora_adapter", {"lora_name": name})
        body = {"lora_name": name, "lora_path": str(path)}
        if is_3d_moe_adapter(path):
            # PEFT target_parameters(mlp.experts.gate_up_proj/down_proj) 로 학습한 expert LoRA 는 3D(fused) 레이아웃.
            # vLLM 은 --enable-mixed-moe-lora-format 과 이 플래그가 함께 있어야 2D 로 변환해 로드한다.
            body["is_3d_lora_weight"] = True
        code, msg = vllm_post("/v1/load_lora_adapter", body)
        if code != 200:
            raise RuntimeError(f"vLLM load 실패 {code}: {msg}")
        LOADED[name] = prefix
        return {"name": name, "path": str(path), "seconds": round(time.time() - t0, 1)}


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/healthz":
            return self._send(200, {"ok": True})
        if self.path == "/adapters":
            return self._send(200, {"loaded": sorted(LOADED), "detail": LOADED})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/adapters":
            return self._send(404, {"error": "not found"})
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        try:
            self._send(200, load(body["name"], body["s3_prefix"]))
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": str(e)})

    def do_DELETE(self):
        name = self.path.rsplit("/", 1)[-1]
        code, msg = vllm_post("/v1/unload_lora_adapter", {"lora_name": name})
        LOADED.pop(name, None)
        self._send(200 if code == 200 else 500, {"name": name, "vllm": msg})

    def log_message(self, fmt, *args):
        sys.stdout.write("%s %s\n" % (self.command, self.path))
        sys.stdout.flush()


def autoload():
    spec = os.environ.get("AUTOLOAD", "").strip()
    if not spec:
        return
    while not vllm_ready():
        time.sleep(10)
    for item in spec.split(","):
        name, prefix = item.split("=", 1)
        try:
            print("autoload", load(name.strip(), prefix.strip()), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"autoload 실패 {name}: {e}", flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=autoload, daemon=True).start()
    print("adapter-sync listening :8090", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8090), H).serve_forever()
