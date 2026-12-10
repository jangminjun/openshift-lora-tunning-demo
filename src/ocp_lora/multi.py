"""시나리오 2 평가: 구성 A~D 품질 비교, 라우터 정확도, 부하 테스트, 라우터 배포."""
from __future__ import annotations

import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from . import k8s, llm, scoring
from .config import CFG, repo_root
from .datagen_multi import DOMAINS, ROUTER_LABELS, db_path, router_domains_config, user_text

PRIMARY = {"ocp-helper": "형식 준수", "sql-gen": "실행 정확도", "json-extract": "필드 정확도", "summarize-ko": "사실 포함률"}


# ---------------------------------------------------------------- 채점
def score_record(rec: dict, answer: str) -> dict:
    """도메인별 채점 + 대표 지표(primary, 0~1)."""
    d = rec["domain"]
    if d == "ocp-helper":
        s = scoring.score_ocp(answer, rec["expected"])
        s["primary"] = float(s["format"])
    elif d == "sql-gen":
        s = scoring.score_sql(answer, rec["gold_sql"], str(db_path(rec["db_id"])))
        s["primary"] = float(s["match"])
    elif d == "json-extract":
        s = scoring.score_json(answer, rec["gold"])
        s["primary"] = s["field_acc"]
    elif d == "summarize-ko":
        s = scoring.score_summary(answer, rec["key_terms"])
        s["primary"] = s["fact_recall"]
    else:
        s = {"primary": None}
    return s


# ---------------------------------------------------------------- 구성 A~D
def conditions(adapters: dict[str, str], multitask: str) -> dict:
    """adapters={domain: 서빙 이름}. 반환: 구성 이름 → (url, model 선택 함수)."""
    return {
        "A. base": (CFG.vllm_url, lambda rec: "base"),
        "B. multi-task": (CFG.vllm_url, lambda rec: multitask),
        "C. routed": (CFG.router_url, lambda rec: "auto"),
        "D. oracle": (CFG.vllm_url, lambda rec: adapters[rec["domain"]]),
    }


def run(records: list[dict], conds: dict, workers: int = 16, max_tokens: int = 1024) -> list[dict]:
    """모든 구성에 같은 메시지(도메인 시스템 프롬프트 포함)를 보낸다. 차이는 가중치(어댑터)뿐."""
    jobs = [(name, rec) for name in conds for rec in records]

    def one(job):
        name, rec = job
        url, pick = conds[name]
        msgs = [m for m in rec["messages"] if m["role"] != "assistant"]
        r, hdr = llm.chat(msgs, model=pick(rec), url=url, temperature=0.0, max_tokens=max_tokens, stream=True,
                          return_headers=True)
        return {"id": rec["id"], "domain": rec["domain"], "condition": name, "question": user_text(rec),
                "answer": r.content, "error": r.error, "latency_s": round(r.latency_s, 3),
                "ttft_s": round(r.ttft_s, 3) if r.ttft_s else None,
                "selected": hdr.get("x-selected-adapter"), "router_domain": hdr.get("x-router-domain"),
                "router_conf": float(hdr["x-router-confidence"]) if hdr.get("x-router-confidence") else None,
                "score": score_record(rec, r.content) if not r.error else None}
    return llm.batch(one, jobs, workers=workers, desc="mixed-eval")


def summarize(rows: list[dict]):
    """구성 × 도메인 대표 지표 표."""
    import pandas as pd
    out = []
    for cond in dict.fromkeys(r["condition"] for r in rows):
        row = {"구성": cond}
        vals = []
        for d in DOMAINS:
            xs = [r["score"]["primary"] for r in rows if r["condition"] == cond and r["domain"] == d and r["score"]]
            v = round(sum(xs) / len(xs), 3) if xs else None
            row[f"{d} ({PRIMARY[d]})"] = v
            if v is not None:
                vals.append(v)
        row["평균"] = round(sum(vals) / len(vals), 3) if vals else None
        out.append(row)
    return pd.DataFrame(out).set_index("구성")


def router_report(rows: list[dict], cond: str = "C. routed"):
    """routed 구성의 라우터 판정 정확도와 혼동 행렬."""
    import pandas as pd
    rs = [r for r in rows if r["condition"] == cond and r.get("router_domain")]
    acc = sum(r["router_domain"] == r["domain"] for r in rs) / max(1, len(rs))
    cm = pd.crosstab(pd.Series([r["domain"] for r in rs], name="정답"),
                     pd.Series([r["router_domain"] for r in rs], name="라우터 판정"))
    return round(acc, 3), cm


# ---------------------------------------------------------------- 라우터 분류기 비교 (오프라인)
def _classifier_module():
    p = str(repo_root() / "router")
    if p not in sys.path:
        sys.path.insert(0, p)
    import classifier  # noqa: PLC0415
    return classifier


KEYWORDS = [
    ("summarize-ko", ["요약", "정리해", "세 줄", "3줄", "핵심만"]),
    ("json-extract", ["json", "JSON", "뽑아", "추출", "구조화", "필드"]),
    ("sql-gen", ["몇 건", "몇 명", "몇 개", "합계", "평균", "집계", "조회", "상위", "비율", "목록"]),
    ("ocp-helper", ["파드", "pod", "노드", "oc ", "CrashLoop", "OOM", "PVC", "오퍼레이터", "에러", "오류", "안 돼", "실패"]),
]


def keyword_classify(text: str) -> str:
    for label, kws in KEYWORDS:
        if any(k in text for k in kws):
            return label
    return "general"


def llm_classify(text: str) -> str:
    from .prompts import load_prompt
    r = llm.chat([{"role": "system", "content": load_prompt("router_llm")}, {"role": "user", "content": text[:4000]}],
                 model="base", temperature=0.0, max_tokens=8)
    out = r.content.strip().lower()
    return next((lab for lab in ROUTER_LABELS if lab in out), "general")


def compare_classifiers(train: list[dict], test: list[dict]):
    """TF-IDF+LR vs LLM 자가 분류 vs 키워드 규칙: 정확도와 1건당 지연."""
    import pandas as pd
    clf_mod = _classifier_module()
    model = clf_mod.train([r["text"] for r in train], [r["label"] for r in train])
    texts, gold = [r["text"] for r in test], [r["label"] for r in test]
    res = []
    for name, fn in [("TF-IDF + LR", lambda t: clf_mod.predict(model, t)[0]), ("LLM 자가 분류", llm_classify),
                     ("키워드 규칙", keyword_classify)]:
        t0 = time.time()
        pred = llm.batch(fn, texts, workers=8, desc=name) if name.startswith("LLM") else [fn(t) for t in texts]
        el = time.time() - t0
        res.append({"분류기": name, "정확도": round(sum(p == g for p, g in zip(pred, gold)) / len(gold), 3),
                    "1건당 지연(ms)": round(el / len(texts) * 1000 * (8 if name.startswith("LLM") else 1), 1)})
    return pd.DataFrame(res).set_index("분류기")


# ---------------------------------------------------------------- 라우터 배포
def deploy_router(adapter_map: dict[str, str], fallback: str, threshold: float = 0.6,
                  data_key: str = "router/train.jsonl") -> None:
    """adapter_map={라벨: 서빙 이름}. general 라벨과 신뢰도 미달은 fallback 으로."""
    root = repo_root()
    k8s.apply({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "adapter-router-code"}, "data": {
        "app.py": (root / "router/app.py").read_text(encoding="utf-8"),
        "classifier.py": (root / "router/classifier.py").read_text(encoding="utf-8"),
        "domains.json": json.dumps(router_domains_config(), ensure_ascii=False, indent=1),
        "router_llm.txt": (root / "data/prompts/router_llm.txt").read_text(encoding="utf-8"),
    }})
    objs = k8s.render_manifest("router/router.yaml", PYTHON_IMAGE=CFG.python_image, VLLM_URL=CFG.vllm_url,
                               ROUTER_DATA_KEY=data_key, ADAPTER_MAP=json.dumps(adapter_map),
                               FALLBACK=fallback, THRESHOLD=threshold)
    for o in objs:  # 설정이 바뀌면 파드를 다시 띄우도록 annotation 갱신
        if o["kind"] == "Deployment":
            o["spec"]["template"]["metadata"].setdefault("annotations", {})["demo/restarted-at"] = str(int(time.time()))
    k8s.apply(objs)


def wait_router(timeout_s: int = 600) -> bool:
    return k8s.wait_deployment_ready("app=adapter-router", timeout_s=timeout_s)


def classify(text: str, mode: str = "tfidf") -> dict:
    r = requests.post(f"{CFG.router_url}/v1/classify", json={"text": text, "mode": mode}, timeout=60)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- 부하 테스트 (간이)
def loadtest(requests_: list[tuple[str, str, list[dict]]], concurrency: int, max_tokens: int = 256) -> dict:
    """requests_=[(url, model, messages)]. 동시성 고정으로 전부 보내고 처리량·TTFT·지연을 잰다."""
    lock, ttfts, lats, toks, errs = threading.Lock(), [], [], [0], [0]

    def one(req):
        url, model, msgs = req
        r = llm.chat(msgs, model=model, url=url, temperature=0.0, max_tokens=max_tokens, stream=True, retries=0)
        with lock:
            if r.error:
                errs[0] += 1
                return
            lats.append(r.latency_s)
            toks[0] += r.completion_tokens
            if r.ttft_s:
                ttfts.append(r.ttft_s)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        list(ex.map(one, requests_))
    wall = time.time() - t0

    def pct(xs, q):
        xs = sorted(xs)
        return round(xs[min(len(xs) - 1, int(len(xs) * q))], 3) if xs else None
    return {"동시성": concurrency, "요청": len(requests_), "오류": errs[0], "출력 tokens/s": round(toks[0] / wall, 1),
            "TTFT p50": pct(ttfts, 0.5), "TTFT p95": pct(ttfts, 0.95), "지연 p50": pct(lats, 0.5), "지연 p95": pct(lats, 0.95)}
