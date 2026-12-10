"""adapter-router: OpenAI 호환 프록시 (시나리오 2, Mixture-of-LoRA-Experts).

POST /v1/chat/completions
  - model == "auto" : 마지막 user 메시지를 분류 → 어댑터 선택 → (system 이 없으면) 도메인 시스템 프롬프트 주입 → vLLM
  - 그 외           : 그대로 vLLM 에 전달 (구성 A/B/D)
  - 응답 헤더: x-selected-adapter, x-router-domain, x-router-confidence, x-router-latency-ms
  - 요청 헤더 x-router-mode: llm 이면 base 모델 자가 분류 사용 (비교용)
POST /v1/classify  {"text": ..., "mode": "tfidf|llm"}
GET  /v1/models, /healthz, POST /reload (S3 학습 데이터로 분류기 재학습)

환경변수: VLLM_URL, ROUTER_DATA_KEY(datasets 버킷), ADAPTER_MAP(JSON 라벨→서빙 이름), FALLBACK, THRESHOLD
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import boto3
import httpx
from botocore.config import Config
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

import classifier

HERE = Path(__file__).parent
VLLM = os.environ.get("VLLM_URL", "http://qwen3-moe-predictor:8080").rstrip("/")
DATA_KEY = os.environ.get("ROUTER_DATA_KEY", "router/train.jsonl")
BUCKET = os.environ.get("BUCKET_DATASETS", "datasets")
ADAPTER_MAP: dict = json.loads(os.environ.get("ADAPTER_MAP", "{}"))
FALLBACK = os.environ.get("FALLBACK", "base")
THRESHOLD = float(os.environ.get("THRESHOLD", "0.6"))
DOMAIN_SYSTEM: dict = json.loads((HERE / "domains.json").read_text(encoding="utf-8"))
LLM_PROMPT = (HERE / "router_llm.txt").read_text(encoding="utf-8")
LABELS = ["ocp-helper", "sql-gen", "json-extract", "summarize-ko", "general"]

app = FastAPI(title="adapter-router")
client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))
STATE: dict = {"model": None, "n": 0}


def _train_from_s3() -> None:
    s3 = boto3.client("s3", endpoint_url=os.environ["AWS_S3_ENDPOINT"], aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                      aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                      region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
                      config=Config(s3={"addressing_style": "path"}))
    body = s3.get_object(Bucket=BUCKET, Key=DATA_KEY)["Body"].read().decode("utf-8")
    rows = [json.loads(l) for l in body.splitlines() if l.strip()]
    STATE["model"] = classifier.train([r["text"] for r in rows], [r["label"] for r in rows])
    STATE["n"] = len(rows)
    print(f"router classifier trained on {len(rows)} rows", flush=True)


@app.on_event("startup")
async def startup() -> None:
    _train_from_s3()


@app.get("/healthz")
async def healthz():
    return {"ok": STATE["model"] is not None, "train_rows": STATE["n"], "adapter_map": ADAPTER_MAP,
            "fallback": FALLBACK, "threshold": THRESHOLD}


@app.post("/reload")
async def reload():
    _train_from_s3()
    return {"ok": True, "train_rows": STATE["n"]}


async def _llm_label(text: str) -> tuple[str, float]:
    body = {"model": "base", "temperature": 0, "max_tokens": 8,
            "messages": [{"role": "system", "content": LLM_PROMPT}, {"role": "user", "content": text[:4000]}]}
    r = await client.post(f"{VLLM}/v1/chat/completions", json=body)
    out = r.json()["choices"][0]["message"]["content"].strip().lower()
    return next((l for l in LABELS if l in out), "general"), 1.0


async def _classify(text: str, mode: str) -> dict:
    t0 = time.perf_counter()
    if mode == "llm":
        label, conf = await _llm_label(text)
        probs = {}
    else:
        label, conf, probs = classifier.predict(STATE["model"], text)
    if label == "general" or conf < THRESHOLD:
        adapter = FALLBACK
    else:
        adapter = ADAPTER_MAP.get(label, FALLBACK)
    return {"domain": label, "confidence": round(conf, 4), "adapter": adapter, "probs": probs,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


@app.post("/v1/classify")
async def classify(req: Request):
    b = await req.json()
    return await _classify(b["text"], b.get("mode", "tfidf"))


@app.get("/v1/models")
async def models():
    r = await client.get(f"{VLLM}/v1/models")
    d = r.json()
    d.setdefault("data", []).append({"id": "auto", "object": "model", "owned_by": "adapter-router"})
    return d


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    headers = {}
    if body.get("model") == "auto":
        msgs = body.get("messages", [])
        text = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
        c = await _classify(text if isinstance(text, str) else json.dumps(text, ensure_ascii=False),
                            req.headers.get("x-router-mode", "tfidf"))
        body["model"] = c["adapter"]
        if c["domain"] in DOMAIN_SYSTEM and not any(m.get("role") == "system" for m in msgs):
            body["messages"] = [{"role": "system", "content": DOMAIN_SYSTEM[c["domain"]]}] + msgs
        headers = {"x-selected-adapter": c["adapter"], "x-router-domain": c["domain"],
                   "x-router-confidence": str(c["confidence"]), "x-router-latency-ms": str(c["latency_ms"])}

    if body.get("stream"):
        upstream = await client.send(client.build_request("POST", f"{VLLM}/v1/chat/completions", json=body), stream=True)

        async def gen():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
        return StreamingResponse(gen(), status_code=upstream.status_code, media_type="text/event-stream", headers=headers)
    r = await client.post(f"{VLLM}/v1/chat/completions", json=body)
    return Response(content=r.content, status_code=r.status_code, media_type="application/json", headers=headers)


@app.exception_handler(Exception)
async def err(_req: Request, exc: Exception):
    return JSONResponse({"error": str(exc)}, status_code=500)
