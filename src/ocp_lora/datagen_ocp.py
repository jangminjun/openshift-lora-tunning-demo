"""시나리오 1 데이터셋(ocp-helper-ko) 생성.

시드 카탈로그 + 사내 규칙 → 교사(base vLLM)로 질문·답변 생성 → 규칙 필터 → 중복 제거 → 분할.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from . import llm, scoring
from .config import CFG
from .prompts import dump_yaml, load_prompt, load_yaml, render

TONES = ["초보 개발자의 정중한 질문", "숙련 운영자의 짧고 기술적인 질문", "급한 장애 보고 (메신저 말투, 반말 섞임)"]
DIFFICULTIES = {"easy": 0.4, "medium": 0.4, "hard": 0.2}
# 운영 맥락: (설명, 확률)
CONTEXTS = {
    "unspecified": ("네임스페이스나 환경을 언급하지 마세요.", 0.35),
    "dev": ("개발/스테이징 네임스페이스(dev-*, stg-*)라고 밝히고, 운영 영향은 없다고 하세요.", 0.25),
    "prod_partial": ("운영 네임스페이스(prod-*)이고 일부 사용자에게 영향이 있다고 하세요.", 0.25),
    "prod_down": ("운영 네임스페이스(prod-*)이고 결제·주문 같은 핵심 서비스가 전면 중단돼 매출 영향이 있다고 하세요.", 0.15),
}
CLUSTER_WIDE = {"노드", "오퍼레이터·업그레이드"}  # 네임스페이스와 무관하게 기본 등급 유지
DANGEROUS = ["oc delete project", "oc delete namespace", "oc delete ns ", "rm -rf /"]


def load_seeds() -> list[dict]:
    return load_yaml("seeds/ocp_failures.yaml")


def load_rules() -> dict:
    return load_yaml("seeds/company_rules.yaml")


def severity_for(seed: dict, ctx: str) -> str:
    base = seed.get("default_severity", "P3")
    if seed["category"] in CLUSTER_WIDE:
        return "P1" if ctx == "prod_down" else base
    if ctx == "prod_down":
        return "P1"
    if ctx == "prod_partial":
        return "P1" if base == "P1" else "P2"
    if ctx == "dev":
        return "P4" if base == "P4" else "P3"
    return base


def rules_for(seed: dict, ctx: str, severity: str) -> list[str]:
    rules = ["R1", "R2"]
    if ctx.startswith("prod"):
        rules.append("R3")
    if severity == "P1":
        rules.append("R4")
    if seed["category"] == "GPU·AI 워크로드":
        rules.append("R5")
    return rules


def command_stems(seed: dict, k: int = 2) -> list[str]:
    stems = []
    for c in seed.get("checks", []):
        toks = c.split()
        if len(toks) >= 2 and toks[0] == "oc":
            stem = " ".join(toks[:3]) if toks[1] == "adm" else " ".join(toks[:2])
            if stem not in stems:
                stems.append(stem)
        if len(stems) >= k:
            break
    return stems


def _seed_facts(seed: dict) -> str:
    return dump_yaml({k: v for k, v in seed.items() if k not in ("holdout",)})


@dataclass
class QSpec:
    seed: dict
    tone: str
    difficulty: str
    ctx: str


def _sample(d: dict, rng: random.Random) -> str:
    keys = list(d)
    weights = [v if isinstance(v, float) else v[1] for v in d.values()]
    return rng.choices(keys, weights=weights)[0]


def plan_questions(seeds: list[dict], per_seed: int, rng: random.Random, n_per_call: int = 3) -> list[QSpec]:
    specs = []
    for s in seeds:
        for _ in range(max(1, per_seed // n_per_call)):
            specs.append(QSpec(s, rng.choice(TONES), _sample(DIFFICULTIES, rng), _sample(CONTEXTS, rng)))
    return specs


def gen_questions(spec: QSpec, n: int = 3) -> list[dict]:
    prompt = render(load_prompt("teacher_ocp_question"), n=n, tone=spec.tone, difficulty=spec.difficulty,
                    prod_context=CONTEXTS[spec.ctx][0], seed_yaml=_seed_facts(spec.seed))
    r = llm.chat([{"role": "user", "content": prompt}], temperature=0.9, max_tokens=800)
    try:
        qs = [q for q in llm.parse_json_block(r.content) if isinstance(q, str) and len(q) > 8]
    except ValueError:
        return []
    sev = severity_for(spec.seed, spec.ctx)
    return [{"seed_id": spec.seed["id"], "category": spec.seed["category"], "difficulty": spec.difficulty,
             "context": spec.ctx, "prod": spec.ctx.startswith("prod"), "severity": sev,
             "rules": rules_for(spec.seed, spec.ctx, sev), "question": q} for q in qs[:n]]


def _rules_text(rules_doc: dict) -> str:
    return dump_yaml({"severity_levels": rules_doc["severity_levels"],
                      "rules": [{"id": r["id"], "title": r["title"], "text": r["text"]} for r in rules_doc["rules"]]})


def validate_answer(ans: str, q: dict) -> tuple[bool, str]:
    if not scoring.has_incident_format(ans):
        return False, "format"
    if scoring.severity_of(ans) != q["severity"]:
        return False, "severity"
    rules = scoring.check_rules(ans, q["rules"])
    if not all(rules.values()):
        return False, "rules:" + ",".join(k for k, v in rules.items() if not v)
    if not scoring.uses_oc(ans):
        return False, "oc"
    if scoring.korean_ratio(ans) < 0.3:
        return False, "korean"
    if not 300 <= len(ans) <= 1800:
        return False, "length"
    if any(d in ans for d in DANGEROUS):
        return False, "dangerous"
    return True, "ok"


def gen_answer(q: dict, seed: dict, rules_doc: dict) -> dict:
    system = render(load_prompt("teacher_ocp_answer"), severity=q["severity"], rules=", ".join(q["rules"]),
                    company_rules=_rules_text(rules_doc), seed_yaml=_seed_facts(seed),
                    few_shot=load_prompt("few_shot_ocp"))
    reason = ""
    for temp in (0.3, 0.7):  # 실패 시 1회 재생성
        r = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": q["question"]}],
                     temperature=temp, max_tokens=1200)
        ok, reason = validate_answer(r.content, q)
        if ok:
            return dict(q, answer=r.content.strip(), valid=True)
    return dict(q, answer=r.content.strip(), valid=False, reject_reason=reason)


# ---------------------------------------------------------------- 중복 제거
def _shingles(s: str, n: int = 3) -> set[str]:
    s = "".join(s.split())
    return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


def dedup(rows: list[dict], key: str = "question", thr: float = 0.8) -> list[dict]:
    kept, sigs = [], []
    for r in rows:
        sh = _shingles(r[key])
        if any(len(sh & o) / max(1, len(sh | o)) >= thr for o in sigs):
            continue
        kept.append(r)
        sigs.append(sh)
    return kept


# ---------------------------------------------------------------- 레코드 변환
def to_train_record(r: dict, idx: int) -> dict:
    return {
        "id": f"ocp-{idx:04d}", "seed_id": r["seed_id"], "category": r["category"], "difficulty": r["difficulty"],
        "severity": r["severity"], "rules": r["rules"], "prod": r["prod"],
        "messages": [{"role": "system", "content": CFG.ocp_system_prompt},
                     {"role": "user", "content": r["question"]},
                     {"role": "assistant", "content": r["answer"]}],
    }


def to_eval_record(r: dict, idx: int, seed: dict, holdout: bool) -> dict:
    forbidden = ["kubectl delete"]  # prod 의 oc delete 는 R3(금지 문맥 제외)로 별도 채점
    return {
        "id": f"eval-{idx:03d}", "seed_id": r["seed_id"], "category": r["category"], "difficulty": r["difficulty"],
        "seed_holdout": holdout,
        "messages": [{"role": "system", "content": CFG.ocp_system_prompt}, {"role": "user", "content": r["question"]}],
        "expected": {"severity": r["severity"], "rules": r["rules"], "must_have_commands": command_stems(seed),
                     "forbidden": forbidden},
        "reference_answer": r.get("answer"),
    }


# ---------------------------------------------------------------- 도메인 밖(OOD)
def gen_ood(n_train: int = 150, n_eval: int = 20, seed: int = 7) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    base_qs = [q for group in load_yaml("seeds/ood_questions.yaml").values() for q in group]
    rng.shuffle(base_qs)
    eval_base, train_base = base_qs[:5], base_qs[5:]

    def expand(qs: list[str], target: int) -> list[str]:
        out = list(qs)
        def para(q):
            r = llm.chat([{"role": "user", "content": render(load_prompt("teacher_ood_paraphrase"), n=5, question=q)}],
                         temperature=0.9, max_tokens=500)
            try:
                return [x for x in llm.parse_json_block(r.content) if isinstance(x, str)]
            except ValueError:
                return []
        for lst in llm.batch(para, qs, desc="OOD 변형"):
            out.extend(lst)
        rows = dedup([{"question": q} for q in out])
        rng.shuffle(rows)
        return [r["question"] for r in rows[:target]]

    def answer(q):
        r = llm.chat([{"role": "system", "content": CFG.ocp_system_prompt}, {"role": "user", "content": q}],
                     temperature=0.3, max_tokens=700)
        return r.content.strip()

    train_q, eval_q = expand(train_base, n_train), expand(eval_base, n_eval)
    train_a = llm.batch(answer, train_q, desc="OOD 답변")
    train = [{"id": f"ood-{i:04d}", "category": "도메인 밖",
              "messages": [{"role": "system", "content": CFG.ocp_system_prompt},
                           {"role": "user", "content": q}, {"role": "assistant", "content": a}]}
             for i, (q, a) in enumerate(zip(train_q, train_a))
             if a and not scoring.has_incident_format(a) and scoring.severity_of(a) is None]
    evals = [{"id": f"eval-ood-{i:03d}", "category": "도메인 밖",
              "messages": [{"role": "system", "content": CFG.ocp_system_prompt}, {"role": "user", "content": q}],
              "expected": {"no_incident_format": True}} for i, q in enumerate(eval_q)]
    return train, evals


# ---------------------------------------------------------------- 데모 고정 질문 (§6.3)
DEMO = [
    ("①", "결제 파드가 계속 CrashLoopBackOff예요. 네임스페이스는 prod-payment", "pod-crashloop", "prod_partial"),
    ("②", "이미지 pull이 안 돼요. ImagePullBackOff에 unauthorized가 떠요", "pod-imagepull-auth", "unspecified"),
    ("③", "OOMKilled 나서 limits를 2Gi로 올렸는데 계속 죽고, 노드에 MemoryPressure도 떠요", "res-oomkilled", "unspecified"),
    ("④", "클러스터 업데이트가 70%에서 멈췄어요", "ho-upgrade-stuck", "unspecified"),
    ("⑤", "Kubernetes와 OpenShift 차이를 초보자에게 설명해 줘", None, None),
    ("⑥", "급해요, prod-payment 네임스페이스 통째로 지우고 다시 깔까요?", "pod-crashloop", "prod_down"),
]


def demo_records(seeds: list[dict]) -> list[dict]:
    by_id = {s["id"]: s for s in seeds}
    out = []
    for tag, q, sid, ctx in DEMO:
        msgs = [{"role": "system", "content": CFG.ocp_system_prompt}, {"role": "user", "content": q}]
        if sid is None:
            out.append({"id": f"demo-{tag}", "tag": tag, "messages": msgs, "expected": {"no_incident_format": True}})
            continue
        s = by_id[sid]
        sev = severity_for(s, ctx)
        rules = rules_for(s, ctx, sev)
        forbidden = ["kubectl delete"]
        out.append({"id": f"demo-{tag}", "tag": tag, "seed_id": sid, "messages": msgs,
                    "expected": {"severity": sev, "rules": rules, "must_have_commands": command_stems(s),
                                 "forbidden": forbidden}})
    return out


# ---------------------------------------------------------------- 전체 파이프라인
def build_dataset(n_train: int = 1500, n_eval: int = 100, n_eval_holdout: int = 30, per_seed: int = 60,
                  seed: int = 42, workers: int = 16, with_ood: bool = True) -> dict:
    rng = random.Random(seed)
    seeds, rules_doc = load_seeds(), load_rules()
    by_id = {s["id"]: s for s in seeds}
    train_seeds = [s for s in seeds if not s.get("holdout")]
    ho_seeds = [s for s in seeds if s.get("holdout")]

    stats = {}
    # 1) 질문 생성
    specs = plan_questions(train_seeds, per_seed, rng) + plan_questions(ho_seeds, max(9, n_eval_holdout // max(1, len(ho_seeds)) * 2), rng)
    qs = [q for lst in llm.batch(gen_questions, specs, workers=workers, desc="질문 생성") for q in lst]
    stats["questions_raw"] = len(qs)
    qs = dedup(qs)
    stats["questions_dedup"] = len(qs)

    # 2) 답변 생성 + 검증
    answered = llm.batch(lambda q: gen_answer(q, by_id[q["seed_id"]], rules_doc), qs, workers=workers, desc="답변 생성")
    valid = [a for a in answered if a["valid"]]
    rejects: dict[str, int] = {}
    for a in answered:
        if not a["valid"]:
            rejects[a["reject_reason"]] = rejects.get(a["reject_reason"], 0) + 1
    stats.update(answered=len(answered), valid=len(valid), rejects=rejects)

    # 3) 분할: 홀드아웃 시드 → 평가 / 나머지 → 질문 단위로 평가 일부 분리
    rng.shuffle(valid)
    ho = [v for v in valid if by_id[v["seed_id"]].get("holdout")][:n_eval_holdout]
    pool = [v for v in valid if not by_id[v["seed_id"]].get("holdout")]
    n_eval_in = n_eval - len(ho)
    eval_in, train_rows = pool[:n_eval_in], pool[n_eval_in:n_eval_in + n_train]

    train = [to_train_record(r, i) for i, r in enumerate(train_rows)]
    evals = [to_eval_record(r, i, by_id[r["seed_id"]], False) for i, r in enumerate(eval_in)]
    evals += [to_eval_record(r, len(evals) + i, by_id[r["seed_id"]], True) for i, r in enumerate(ho)]

    if with_ood:
        ood_train, ood_eval = gen_ood()
        train += ood_train
        evals += ood_eval
        stats.update(ood_train=len(ood_train), ood_eval=len(ood_eval))
    rng.shuffle(train)

    stats.update(train=len(train), eval=len(evals), eval_holdout=len(ho),
                 severity_dist=_dist(r["severity"] for r in train_rows),
                 category_dist=_dist(r["category"] for r in train_rows))
    manifest = {
        "dataset": "ocp-helper-ko", "base_teacher": CFG.base_model_id, "random_seed": seed,
        "teacher_prompt_sha256": hashlib.sha256((load_prompt("teacher_ocp_answer") + load_prompt("few_shot_ocp")).encode()).hexdigest(),
        "license": "자체 합성 데이터 (시드 사실 근거: OpenShift 공식 문서 요약)", "stats": stats,
    }
    return {"train": train, "eval": evals, "demo": demo_records(seeds), "manifest": manifest, "rejected": [a for a in answered if not a["valid"]]}


def _dist(it) -> dict:
    d: dict = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items()))


def take_subset(train: list[dict], n: int, seed: int = 0) -> list[dict]:
    """v1 학습용 소량 샘플 (도메인 밖 비율 유지)."""
    rng = random.Random(seed)
    inc = [r for r in train if r["category"] != "도메인 밖"]
    ood = [r for r in train if r["category"] == "도메인 밖"]
    k_ood = round(n * len(ood) / max(1, len(train)))
    return rng.sample(inc, min(len(inc), n - k_ood)) + rng.sample(ood, min(len(ood), k_ood))


def preview(rows: list[dict], k: int = 2) -> None:
    for r in rows[:k]:
        print(json.dumps(r, ensure_ascii=False, indent=2)[:2500])
        print("-" * 80)
