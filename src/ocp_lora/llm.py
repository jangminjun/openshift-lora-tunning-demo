"""vLLM(OpenAI 호환) 클라이언트. 외부 의존성 없이 requests 만 사용."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import requests

from .config import CFG


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    ttft_s: float | None = None
    error: str | None = None


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    if CFG.vllm_api_key:
        h["Authorization"] = f"Bearer {CFG.vllm_api_key}"
    return h


def list_models(url: str | None = None) -> list[str]:
    r = requests.get(f"{url or CFG.vllm_url}/v1/models", headers=_headers(), timeout=30)
    r.raise_for_status()
    return [m["id"] for m in r.json()["data"]]


def chat(messages: list[dict], model: str = "base", temperature: float = 0.0, max_tokens: int = 1024,
         url: str | None = None, retries: int = 2, stream: bool = False, timeout: int = 300,
         extra: dict | None = None, return_headers: bool = False):
    """한 번의 chat completion. stream=True 면 TTFT 를 측정한다."""
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if extra:
        body.update(extra)
    endpoint = f"{url or CFG.vllm_url}/v1/chat/completions"
    last_err = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            if not stream:
                r = requests.post(endpoint, headers=_headers(), json=body, timeout=timeout)
                r.raise_for_status()
                d = r.json()
                u = d.get("usage") or {}
                res = ChatResult(d["choices"][0]["message"]["content"] or "", u.get("prompt_tokens", 0),
                                 u.get("completion_tokens", 0), time.time() - t0)
                return (res, dict(r.headers)) if return_headers else res
            body_s = dict(body, stream=True, stream_options={"include_usage": True})
            ttft, parts, usage = None, [], {}
            with requests.post(endpoint, headers=_headers(), json=body_s, timeout=timeout, stream=True) as r:
                r.raise_for_status()
                hdrs = dict(r.headers)
                for line in r.iter_lines():
                    if not line or not line.startswith(b"data: "):
                        continue
                    data = line[6:]
                    if data == b"[DONE]":
                        break
                    d = json.loads(data)
                    if d.get("usage"):
                        usage = d["usage"]
                    for ch in d.get("choices", []):
                        delta = ch.get("delta", {}).get("content")
                        if delta:
                            if ttft is None:
                                ttft = time.time() - t0
                            parts.append(delta)
            res = ChatResult("".join(parts), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                             time.time() - t0, ttft)
            return (res, hdrs) if return_headers else res
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            time.sleep(2 * (attempt + 1))
    res = ChatResult("", error=last_err)
    return (res, {}) if return_headers else res


def batch(fn: Callable, items: list, workers: int = 16, desc: str = "") -> list:
    """items 각각에 fn 을 병렬 적용 (순서 유지). 진행률은 tqdm 이 있으면 표시."""
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover
        tqdm = None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = ex.map(fn, items)
        if tqdm:
            it = tqdm(it, total=len(items), desc=desc)
        return list(it)


def parse_json_block(text: str):
    """모델 출력에서 JSON(배열/객체)을 추출."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    for opener, closer in (("[", "]"), ("{", "}")):
        s, e = t.find(opener), t.rfind(closer)
        if s != -1 and e > s:
            try:
                return json.loads(t[s:e + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"JSON 파싱 실패: {text[:200]}")
