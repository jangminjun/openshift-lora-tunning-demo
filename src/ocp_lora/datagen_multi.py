"""시나리오 2 데이터 생성: sql-gen-ko / json-extract-ko / summarize-ko / multi-task / mixed-eval / router.

교사 = vLLM 에 올린 base 모델 (자기 증류). 모든 함수는 워크벤치(CPU)에서 실행한다.
로컬 작업 디렉터리: <repo>/outputs/ (git 에서 제외)
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import itertools
import json
import random
import re
import sqlite3
import zipfile
from datetime import date, timedelta
from pathlib import Path

import requests

from . import llm, scoring
from .config import CFG, repo_root
from .prompts import load_prompt, load_yaml, render

WORK = repo_root() / "outputs"
DEMO_NOW = "2026-12-10 09:00"

DOMAINS = ["ocp-helper", "sql-gen", "json-extract", "summarize-ko"]
ROUTER_LABELS = DOMAINS + ["general"]          # general → multi-task 폴백
DATASET_KEYS = {
    "ocp-helper": "ocp-helper-ko",
    "sql-gen": "sql-gen-ko",
    "json-extract": "json-extract-ko",
    "summarize-ko": "summarize-ko",
}

SYSTEM = {
    "ocp-helper": CFG.ocp_system_prompt,
    "sql-gen": "당신은 사내 데이터 조회 도우미입니다. 아래 스키마의 SQLite 쿼리만 출력하세요.",
    "json-extract": "당신은 장애 티켓 정보 추출기입니다. 지정된 JSON 스키마로만 출력하세요.",
    "summarize-ko": "당신은 사내 문서 요약기입니다.",
}


def json_schema_text() -> str:
    return (repo_root() / "data/json_extract/schema.json").read_text(encoding="utf-8").strip()


def system_prompt(domain: str, schema: str | None = None) -> str:
    s = SYSTEM[domain]
    if domain == "sql-gen":
        s += f"\n<schema>\n{schema or shop_schema()}\n</schema>"
    elif domain == "json-extract":
        s += f"\n<schema>\n{json_schema_text()}\n</schema>"
    return s


def _msgs(domain: str, user: str, answer: str | None = None, schema: str | None = None) -> list[dict]:
    m = [{"role": "system", "content": system_prompt(domain, schema)}, {"role": "user", "content": user}]
    if answer is not None:
        m.append({"role": "assistant", "content": answer})
    return m


def _download(url: str, dest: Path, sha256: str | None = None) -> Path:
    if dest.exists() and (not sha256 or _sha256(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if sha256 and _sha256(tmp) != sha256:
        tmp.unlink()
        raise ValueError(f"체크섬 불일치: {url}")
    tmp.rename(dest)
    return dest


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ======================================================================== SQL
SPIDER_KO = "https://huggingface.co/datasets/huggingface-KREW/spider-ko/resolve/main/{split}.csv"
SPIDER_DB_ZIP = "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip"
SPIDER_DB_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"


def fetch_spider_ko() -> tuple[list[dict], list[dict]]:
    """spider-ko train / validation (CC BY-SA 4.0). 컬럼: db_id, query, question, question_ko."""
    out = []
    for split in ("train", "validation"):
        p = _download(SPIDER_KO.format(split=split), WORK / "spider-ko" / f"{split}.csv")
        with open(p, encoding="utf-8") as f:
            out.append([r for r in csv.DictReader(f) if r.get("question_ko")])
    return out[0], out[1]


def fetch_spider_dbs() -> dict[str, Path]:
    """Spider 원본 SQLite DB (206MB zip, 체크섬 검증) → {db_id: sqlite 경로}."""
    z = _download(SPIDER_DB_ZIP, WORK / "spider_data.zip", SPIDER_DB_SHA256)
    root = WORK / "spider_db"
    if not any(root.rglob("*.sqlite")):
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():  # 경로 탈출 방지
                if ".." in Path(m.filename).parts or m.filename.startswith("/"):
                    continue
                zf.extract(m, root)
    dbs: dict[str, Path] = {}
    for p in sorted(root.rglob("*.sqlite")):
        if p.stem == p.parent.name and "__MACOSX" not in p.parts:
            dbs.setdefault(p.stem, p)  # database/ 가 test_database/ 보다 먼저 정렬됨
    return dbs


def ddl(db_path: str | Path) -> str:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
                           "AND name NOT LIKE 'sqlite_%'").fetchall()
    finally:
        con.close()
    return "\n".join(re.sub(r"\s+", " ", r[0]).strip() + ";" for r in rows)


def _sql_ok(db: Path, sql: str) -> bool:
    try:
        scoring.exec_sql(str(db), sql)
        return True
    except Exception:  # noqa: BLE001
        return False


def spider_records(rows: list[dict], dbs: dict[str, Path], n: int, seed: int, split: str) -> list[dict]:
    """DB 별 균형 샘플링 + 정답 SQL 실행 검증 → chat 레코드."""
    rng = random.Random(seed)
    by_db: dict[str, list[dict]] = {}
    for r in rows:
        if r["db_id"] in dbs:
            by_db.setdefault(r["db_id"], []).append(r)
    for v in by_db.values():
        rng.shuffle(v)
    picked: list[dict] = []
    for r in itertools.chain.from_iterable(itertools.zip_longest(*by_db.values())):  # 라운드 로빈
        if r is None:
            continue
        if _sql_ok(dbs[r["db_id"]], r["query"]):
            picked.append(r)
        if len(picked) >= n:
            break
    schemas = {d: ddl(p) for d, p in dbs.items() if d in by_db}
    out = []
    for i, r in enumerate(picked):
        sql = r["query"].strip().rstrip(";") + ";"
        rec = {"id": f"sql-spider-{split}-{i:04d}", "domain": "sql-gen", "source": "spider-ko", "db_id": r["db_id"],
               "gold_sql": r["query"], "messages": _msgs("sql-gen", r["question_ko"], sql, schemas[r["db_id"]])}
        if split != "train":
            rec["messages"] = rec["messages"][:2]
        out.append(rec)
    return out


# ---- 쇼핑몰 DB
def shop_db() -> Path:
    p = WORK / "shop.sqlite"
    if not p.exists():
        spec = importlib.util.spec_from_file_location("build_shop_db", repo_root() / "data/sql/build_shop_db.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        WORK.mkdir(parents=True, exist_ok=True)
        mod.build(str(p))
    return p


def shop_schema() -> str:
    return ddl(shop_db())


SHOP_HOLDOUT = {"cancel_rate_month", "no_order_customers"}  # 학습 제외 → 쇼핑몰 평가 전용
_VALS = {
    "region": ["서울", "경기", "부산", "대구", "인천", "광주", "대전", "제주"],
    "grade": ["VIP", "골드", "실버", "일반"],
    "status": ["결제완료", "결제실패", "배송중", "배송완료", "취소", "반품"],
    "category": ["전자기기", "의류", "식품", "도서", "생활용품"],
    "n": [3, 5, 10], "year": [2024, 2025, 2026], "month": list(range(1, 13)),
}


def _fill(tpl: dict, rng: random.Random) -> dict:
    v = {k: rng.choice(c) for k, c in _VALS.items()}
    v["month2"] = f"{v['month']:02d}"
    d1 = date(2025, 1, 1) + timedelta(days=rng.randint(0, 690))
    v.update(d1=d1.isoformat(), d2=(d1 + timedelta(days=rng.choice([2, 6, 13]))).isoformat())
    return {"sql": tpl["sql"].format(**v), "seed_questions": [q.format(**v) for q in tpl["questions"]], "pattern": tpl["id"]}


def gen_shop(n_train: int = 300, n_eval: int = 10, seed: int = 11, workers: int = 16) -> tuple[list[dict], list[dict]]:
    """템플릿 SQL → 실행 검증 → 교사 질문화 → 역검증(질문만 보고 SQL 재작성, 결과 일치) → 채택."""
    rng = random.Random(seed)
    db, schema = shop_db(), shop_schema()
    tpls = load_yaml("sql/shop_templates.yaml")
    cands, seen = [], set()
    for _ in range(n_train * 2):
        t = rng.choice(tpls)
        c = _fill(t, rng)
        if c["sql"] in seen:
            continue
        seen.add(c["sql"])
        try:
            res = scoring.exec_sql(str(db), c["sql"])
        except Exception:  # noqa: BLE001
            continue
        if res and res != [(0,)] and res != [(None,)]:
            cands.append(c)

    def questions(c):
        r = llm.chat([{"role": "user", "content": render(load_prompt("teacher_sql"), n=3, schema=schema, sql=c["sql"])}],
                     temperature=0.8, max_tokens=400)
        try:
            qs = [q for q in llm.parse_json_block(r.content) if isinstance(q, str)]
        except ValueError:
            qs = []
        return [dict(c, question=q) for q in qs + c["seed_questions"][:1]]

    def verify(q):
        r = llm.chat(_msgs("sql-gen", q["question"], schema=schema), temperature=0.0, max_tokens=400)
        return dict(q, verified=scoring.score_sql(r.content, q["sql"], str(db))["match"])

    qs = [q for lst in llm.batch(questions, cands, workers=workers, desc="쇼핑몰 질문화") for q in lst]
    qs = [q for q in llm.batch(verify, qs, workers=workers, desc="역검증") if q["verified"]]
    rng.shuffle(qs)
    train_q = [q for q in qs if q["pattern"] not in SHOP_HOLDOUT][:n_train]
    eval_q = [q for q in qs if q["pattern"] in SHOP_HOLDOUT][:n_eval]
    fmt = lambda s: s.strip().rstrip(";") + ";"  # noqa: E731
    train = [{"id": f"sql-shop-{i:04d}", "domain": "sql-gen", "source": "shop", "pattern": q["pattern"], "db_id": "shop",
              "gold_sql": q["sql"], "messages": _msgs("sql-gen", q["question"], fmt(q["sql"]), schema)}
             for i, q in enumerate(train_q)]
    evals = [{"id": f"sql-shop-eval-{i:03d}", "domain": "sql-gen", "source": "shop", "pattern": q["pattern"], "db_id": "shop",
              "gold_sql": q["sql"], "messages": _msgs("sql-gen", q["question"], schema=schema)}
             for i, q in enumerate(eval_q)]
    return train, evals


def build_sql(n_spider_train: int = 2000, n_spider_eval: int = 50, n_shop: int = 300, workers: int = 16) -> dict:
    tr_rows, dev_rows = fetch_spider_ko()
    dbs = fetch_spider_dbs()
    train = spider_records(tr_rows, dbs, n_spider_train, seed=1, split="train")
    evals = spider_records(dev_rows, dbs, n_spider_eval, seed=2, split="dev")
    shop_train, shop_eval = gen_shop(n_shop, workers=workers)
    train += shop_train
    random.Random(3).shuffle(train)
    manifest = {"dataset": "sql-gen-ko", "sources": {
        "spider-ko": "huggingface-KREW/spider-ko (CC BY-SA 4.0) — 질문 번역본",
        "spider-db": f"{SPIDER_DB_ZIP} sha256={SPIDER_DB_SHA256} (Spider, CC BY-SA 4.0)",
        "shop": "자체 합성 (data/sql/build_shop_db.py, shop_templates.yaml)"},
        "stats": {"train_spider": len(train) - len(shop_train), "train_shop": len(shop_train),
                  "eval_spider_dev": len(evals), "eval_shop": len(shop_eval)}}
    return {"train": train, "eval": evals, "eval_shop": shop_eval, "manifest": manifest}


def db_path(db_id: str) -> Path:
    if db_id == "shop":
        return shop_db()
    return fetch_spider_dbs()[db_id]


# ======================================================================== JSON 추출
STYLES = ["메신저 급보", "이메일", "티켓 시스템 양식", "회의록 발췌"]
EVAL_STYLE = "회의록 발췌"
_CAT_SYMPTOMS = {
    "pod": ["파드 반복 재시작", "CrashLoopBackOff", "ImagePullBackOff", "readiness probe 실패", "OOMKilled"],
    "storage": ["PVC Pending", "볼륨 마운트 실패", "디스크 사용률 95%", "I/O 지연 증가"],
    "network": ["간헐적 503", "DNS 조회 실패", "Route 접속 타임아웃", "TLS 핸드셰이크 오류"],
    "node": ["노드 NotReady", "MemoryPressure", "DiskPressure", "kubelet 응답 없음"],
    "security": ["Forbidden 오류", "SCC 위반으로 파드 생성 거부", "인증서 만료 경고", "서비스 계정 토큰 오류"],
    "operator": ["오퍼레이터 Degraded", "업그레이드 진행 멈춤", "CSV 설치 실패", "CRD 버전 충돌"],
    "gpu": ["GPU 할당 실패", "CUDA out of memory", "nvidia 드라이버 파드 재시작", "GPU 사용률 0%"],
    "other": ["대시보드 접속 느림", "알림 중복 발송", "로그 수집 누락"],
}
_SERVICES = ["payment-api", "order-service", "user-auth", "search-api", "recommend-engine", "inventory-sync",
             "notification-worker", "billing-batch", "llm-gateway", "image-resizer", "settlement-api", "coupon-service"]
_TEAMS = ["결제플랫폼팀", "주문개발팀", "인증보안팀", "검색팀", "추천팀", "물류시스템팀", "AI플랫폼팀", "데이터팀", "SRE팀"]
_NAMES = ["김하늘", "이도윤", "박서연", "최지호", "정민준", "강수아", "조예준", "윤지우", "장서윤", "임현우"]
_CLUSTERS = ["prod-east", "prod-west", "stg-central", "dev-shared", "ai-gpu-01"]
_ACTIONS = ["원인 파악", "긴급 복구", "재기동 승인", "용량 증설 검토", "권한 확인", "로그 분석 지원", "업그레이드 일정 조율",
            "모니터링 알림 설정"]


def gold_ticket(rng: random.Random) -> dict:
    cat = rng.choice(list(_CAT_SYMPTOMS))
    cluster = rng.choice(_CLUSTERS + [None])
    prod = bool(cluster and cluster.startswith("prod"))
    sev = rng.choice(["P1", "P2"] if prod else ["P3", "P4"]) if cluster else rng.choice(["P2", "P3", "P4"])
    svc = rng.choice(_SERVICES)
    ns = rng.choice([f"{'prod' if prod else 'dev'}-{svc.split('-')[0]}", f"{svc.split('-')[0]}-{'prod' if prod else 'dev'}", None])
    day = rng.choice(["2026-12-10", "2026-12-09"])
    hh, mm = rng.randint(0, 8 if day == "2026-12-10" else 23), rng.choice([0, 10, 15, 20, 30, 40, 45, 50])
    return {
        "category": cat, "severity": sev, "service": svc, "namespace": ns, "cluster": cluster,
        "symptoms": rng.sample(_CAT_SYMPTOMS[cat], k=rng.randint(1, min(3, len(_CAT_SYMPTOMS[cat])))),
        "started_at": rng.choice([f"{day}T{hh:02d}:{mm:02d}", None]),
        "requested_action": rng.choice(_ACTIONS),
        "reporter": {"name": rng.choice(_NAMES + [None]), "team": rng.choice(_TEAMS + [None])},
    }


def gen_json_extract(n_train: int = 1500, n_eval: int = 50, seed: int = 21, workers: int = 16, min_acc: float = 0.8) -> dict:
    """정답 JSON 먼저 → 티켓 원문 역생성 → 원문만 보고 재추출해 필드 일치율 ≥ min_acc 만 채택."""
    rng = random.Random(seed)
    need = {"train": n_train, "eval": n_eval}
    specs = []
    for split, n in need.items():
        for _ in range(int(n * 1.5)):
            style = EVAL_STYLE if split == "eval" else rng.choice([s for s in STYLES if s != EVAL_STYLE])
            specs.append({"split": split, "style": style, "gold": gold_ticket(rng)})

    def make(spec):
        r = llm.chat([{"role": "user", "content": render(load_prompt("teacher_json"), style=spec["style"], now=DEMO_NOW,
                                                         gold_json=json.dumps(spec["gold"], ensure_ascii=False, indent=2))}],
                     temperature=0.9, max_tokens=700)
        text = r.content.strip()
        if not text:
            return None
        chk = llm.chat(_msgs("json-extract", text), temperature=0.0, max_tokens=500)
        acc = scoring.score_json(chk.content, spec["gold"])["field_acc"]
        return dict(spec, text=text, verify_acc=acc)

    made = [m for m in llm.batch(make, specs, workers=workers, desc="티켓 역생성") if m]
    ok = [m for m in made if m["verify_acc"] >= min_acc]
    out = {}
    for split, n in need.items():
        rows = [m for m in ok if m["split"] == split][:n]
        out[split] = [{"id": f"jx-{split}-{i:04d}", "domain": "json-extract", "style": m["style"], "gold": m["gold"],
                       "messages": _msgs("json-extract", m["text"],
                                         json.dumps(m["gold"], ensure_ascii=False) if split == "train" else None)}
                      for i, m in enumerate(rows)]
    out["manifest"] = {"dataset": "json-extract-ko", "license": "자체 합성 (역방향 생성)", "eval_style_holdout": EVAL_STYLE,
                       "stats": {"generated": len(made), "accepted": len(ok), "train": len(out["train"]), "eval": len(out["eval"])}}
    return out


# ======================================================================== 요약
def _parse_doc(text: str) -> tuple[list[dict], str] | None:
    if "---" not in text:
        return None
    head, doc = text.split("---", 1)
    try:
        facts = llm.parse_json_block(head)
    except ValueError:
        return None
    facts = [f for f in facts if isinstance(f, dict) and f.get("fact") and f.get("keywords")]
    doc = doc.strip()
    if len(facts) < 5 or not 400 <= len(doc) <= 2500:
        return None
    for f in facts:  # 본문에 실제 등장하는 핵심어만 남긴다
        f["keywords"] = [k for k in f["keywords"] if isinstance(k, str) and k and k in doc]
    if sum(bool(f["keywords"]) for f in facts) < 4:
        return None
    return facts, doc


def summary_user(doc: str) -> str:
    return f"다음 문서를 요약해줘.\n\n<document>\n{doc}\n</document>"


def gen_summarize(n_train: int = 1200, n_eval: int = 50, seed: int = 31, workers: int = 16) -> dict:
    """주제 → (핵심 사실 + 문서) → 3줄 요약. 형식 규칙 + 핵심 사실 3개 이상 포함만 채택. 평가는 홀드아웃 주제."""
    rng = random.Random(seed)
    t = load_yaml("summarize/topics.yaml")
    specs = []
    combos = list(itertools.product(t["subjects"], t["doc_types"]))
    for k in range(int(n_train * 1.4 / len(combos)) + 1):
        specs += [{"split": "train", "subject": s, "doc_type": d, "k": k} for s, d in combos]
    ho = list(itertools.product(t["holdout_subjects"], t["doc_types"]))
    for k in range(int(n_eval * 1.5 / len(ho)) + 1):
        specs += [{"split": "eval", "subject": s, "doc_type": d, "k": k} for s, d in ho]
    rng.shuffle(specs)

    def make(spec):
        r = llm.chat([{"role": "user", "content": render(load_prompt("teacher_summary_doc"), **spec)}],
                     temperature=0.9, max_tokens=2000)
        parsed = _parse_doc(r.content)
        if not parsed:
            return None
        facts, doc = parsed
        terms = [f["keywords"] for f in facts if f["keywords"]]
        if spec["split"] == "eval":
            return dict(spec, facts=facts, doc=doc, terms=terms, summary=None)
        s = llm.chat([{"role": "user", "content": render(load_prompt("teacher_summary"), document=doc)}],
                     temperature=0.2, max_tokens=300).content.strip()
        sc = scoring.score_summary(s, terms)
        if not sc["format"] or sc["fact_recall"] < 0.6:
            return None
        return dict(spec, facts=facts, doc=doc, terms=terms, summary=s)

    made = [m for m in llm.batch(make, specs, workers=workers, desc="문서·요약 생성") if m]
    out = {}
    for split, n in (("train", n_train), ("eval", n_eval)):
        rows = [m for m in made if m["split"] == split][:n]
        out[split] = [{"id": f"sum-{split}-{i:04d}", "domain": "summarize-ko", "doc_type": m["doc_type"],
                       "subject": m["subject"], "key_facts": [f["fact"] for f in m["facts"]], "key_terms": m["terms"],
                       "messages": _msgs("summarize-ko", summary_user(m["doc"]), m["summary"])}
                      for i, m in enumerate(rows)]
    out["manifest"] = {"dataset": "summarize-ko", "license": "자체 합성", "eval_subjects_holdout": t["holdout_subjects"],
                       "stats": {"generated_ok": len(made), "train": len(out["train"]), "eval": len(out["eval"])}}
    return out


# ======================================================================== multi-task / mixed-eval / router
def ocp_records(train: list[dict], evals: list[dict]) -> tuple[list[dict], list[dict]]:
    """시나리오 1 데이터에 domain 라벨을 붙여 재사용 (평가는 도메인 안 질문만)."""
    tr = [dict(r, domain="ocp-helper") for r in train]
    ev = [dict(r, domain="ocp-helper") for r in evals if not r.get("expected", {}).get("no_incident_format")]
    return tr, ev


def build_multitask(trains: dict[str, list[dict]], per_domain: int = 600, seed: int = 41) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for d, rows in trains.items():
        out += rng.sample(rows, min(per_domain, len(rows)))
    rng.shuffle(out)
    return out


def build_mixed_eval(evals: dict[str, list[dict]], per_domain: int = 50, seed: int = 51) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for d, rows in evals.items():
        out += [dict(r, domain=d) for r in rng.sample(rows, min(per_domain, len(rows)))]
    rng.shuffle(out)
    return out


def user_text(rec: dict) -> str:
    return next(m["content"] for m in rec["messages"] if m["role"] == "user")


# 경계 사례: 라우터가 헷갈리도록 의도한 질문 (정답 도메인 포함)
BOUNDARY_TEMPLATES = [
    ("summarize-ko", "이 장애 티켓 내용 세 줄로 정리해줘:\n{ticket}"),
    ("summarize-ko", "아래 장애 보고 핵심만 요약 부탁해요.\n{ticket}"),
    ("json-extract", "이 장애 티켓에서 서비스명이랑 심각도만 뽑아줘:\n{ticket}"),
    ("json-extract", "다음 장애 신고를 정해진 양식(JSON)으로 구조화해줘.\n{ticket}"),
    ("ocp-helper", "이 티켓 상황 어떻게 해결해야 해?\n{ticket}"),
    ("ocp-helper", "{ticket}\n조치 방법 알려주세요."),
    ("ocp-helper", "주문 테이블 조회 쿼리 돌리는 배치 파드가 OOMKilled로 죽어요"),
    ("ocp-helper", "데이터 조회 API 파드가 CrashLoopBackOff 상태예요. 로그에 DB connection refused"),
    ("sql-gen", "장애 때문에 오늘 새벽 결제실패 주문이 얼마나 생겼는지 집계해줘"),
    ("sql-gen", "지난달 반품된 주문 수랑 취소된 주문 수 각각 알려줘"),
    ("summarize-ko", "지난주 장애 회고 문서 요약해줘:\n{doc}"),
    ("general", "쿠버네티스 처음인데 파드가 뭐예요?"),
    ("general", "SQL이랑 NoSQL 차이를 쉽게 설명해줘"),
    ("general", "JSON 형식이 뭔지 예시로 알려줘"),
]


def build_router_set(trains: dict[str, list[dict]], general_texts: list[str], evals: dict[str, list[dict]],
                     per_domain: int = 200, seed: int = 61) -> tuple[list[dict], list[dict]]:
    """라우터 학습셋: 도메인별 user 메시지 + general(도메인 밖) + 경계 사례. 경계 사례 평가셋도 함께 반환."""
    rng = random.Random(seed)
    train = []
    for d, rows in trains.items():
        for r in rng.sample(rows, min(per_domain, len(rows))):
            train.append({"text": user_text(r), "label": d})
    train += [{"text": t, "label": "general"} for t in rng.sample(general_texts, min(per_domain, len(general_texts)))]
    tickets = [user_text(r) for r in evals.get("json-extract", [])] or ["payment-api 파드가 새벽부터 계속 재시작합니다."]
    docs = [user_text(r).split("<document>")[-1].split("</document>")[0].strip()[:600] for r in evals.get("summarize-ko", [])] \
        or ["지난 12월 3일 결제 API 장애 회고입니다."]
    boundary = []
    for i in range(40):
        label, tpl = BOUNDARY_TEMPLATES[i % len(BOUNDARY_TEMPLATES)]
        boundary.append({"text": tpl.format(ticket=rng.choice(tickets), doc=rng.choice(docs)), "label": label, "boundary": True})
    rng.shuffle(boundary)
    train += boundary[:20]
    rng.shuffle(train)
    return train, boundary[20:]


# ======================================================================== 라이브 데모 (§4.4)
DEMO_TICKET = ("결제플랫폼팀 김하늘입니다. 오늘 새벽 2시 40분쯤부터 prod-east 클러스터 payment-api가\n"
               "계속 재시작해요. 네임스페이스는 prod-payment, 로그에 DB connection refused 찍히고\n"
               "503도 간헐적으로 납니다. 결제 실패 건이 늘고 있어서 원인 파악 먼저 부탁드려요.")
DEMO_MULTI = [
    ("T1", "summarize-ko", f"{DEMO_TICKET}\n\n이 티켓 세 줄로 요약해줘"),
    ("T2", "json-extract", f"{DEMO_TICKET}\n\n이 티켓을 JSON으로 정리해줘"),
    ("T3", "ocp-helper", f"{DEMO_TICKET}\n\n이거 어떻게 해결해?"),
    ("T4", "sql-gen", "오늘 02:40~03:30 사이 결제실패 주문이 몇 건이야?"),
    ("T5", "json-extract", f"이 장애 티켓에서 서비스명이랑 심각도만 뽑아줘:\n{DEMO_TICKET}"),
    ("T6", "summarize-ko", "지난주 장애 회고 문서 요약해줘:\n12월 3일 14:10부터 45분간 결제 API가 중단됐습니다. "
                           "cert-manager 서비스 계정 권한이 바뀌면서 인증서 자동 갱신이 실패했고, 만료 알림이 없어 "
                           "고객 신고로 처음 인지했습니다. 권한을 원복해 14:55에 복구했으며, 만료 7일 전 알림을 추가하기로 했습니다."),
    ("T7", "general", "쿠버네티스 처음인데 파드가 뭐예요?"),
]
DEMO_T4_GOLD = ("SELECT COUNT(*) FROM orders WHERE status = '결제실패' "
                "AND ordered_at BETWEEN '2026-12-10 02:40:00' AND '2026-12-10 03:30:59'")


def router_domains_config() -> dict:
    """라우터 ConfigMap 용: 도메인별 시스템 프롬프트 (sql-gen 은 쇼핑몰 스키마 포함)."""
    return {d: system_prompt(d) for d in DOMAINS}
