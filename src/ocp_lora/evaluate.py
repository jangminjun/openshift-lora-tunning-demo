"""전/후 비교 평가 실행과 결과 표시."""
from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass, field

from . import llm, scoring
from .prompts import load_prompt, render


@dataclass
class Condition:
    """평가 조건 1개 = (vLLM model 이름, 시스템 프롬프트 교체 여부)."""
    name: str
    model: str
    system_override: str | None = None
    extra: dict = field(default_factory=dict)


def long_instruction_prompt() -> str:
    """'base + 긴 지시문' 조건: 교사 프롬프트의 형식 규칙 1~5만 (사내 규칙·시드 사실 제외)."""
    t = load_prompt("teacher_ocp_answer")
    head = t.split("6. 아래 [사내 규칙]")[0].rstrip()
    return head.replace("아래 [장애 정보]의 사실만 근거로 사용하고, 없는 사실을 지어내지 마세요.\n", "")


def default_conditions(versions: list[str], adapter: str = "ocp-helper", include_long: bool = True) -> list[Condition]:
    conds = [Condition("base", "base")]
    if include_long:
        conds.append(Condition("base + 긴 지시문", "base", system_override=long_instruction_prompt()))
    conds += [Condition(f"{adapter}-{v}", f"{adapter}-{v}") for v in versions]
    return conds


def _messages(rec: dict, cond: Condition) -> list[dict]:
    msgs = [dict(m) for m in rec["messages"] if m["role"] != "assistant"]
    if cond.system_override:
        msgs = [{"role": "system", "content": cond.system_override}] + [m for m in msgs if m["role"] != "system"]
    return msgs


def run(records: list[dict], conditions: list[Condition], workers: int = 16, max_tokens: int = 1024,
        stream: bool = True, scorer=None) -> list[dict]:
    """records × conditions 전부 질의하고 채점. 결과 행 = {id, condition, answer, score, latency...}."""
    scorer = scorer or (lambda rec, ans: scoring.score_ocp(ans, rec["expected"]))
    jobs = [(rec, c) for c in conditions for rec in records]

    def one(job):
        rec, c = job
        r = llm.chat(_messages(rec, c), model=c.model, temperature=0.0, max_tokens=max_tokens, stream=stream, extra=c.extra or None)
        return {"id": rec["id"], "tag": rec.get("tag"), "condition": c.name, "model": c.model,
                "question": next(m["content"] for m in rec["messages"] if m["role"] == "user"),
                "answer": r.content, "error": r.error, "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens, "latency_s": round(r.latency_s, 3),
                "ttft_s": round(r.ttft_s, 3) if r.ttft_s else None,
                "score": scorer(rec, r.content) if not r.error else None,
                "seed_holdout": rec.get("seed_holdout", False)}
    return llm.batch(one, jobs, workers=workers, desc="평가")


def summarize(rows: list[dict]):
    """조건별 요약 표 (pandas DataFrame)."""
    import pandas as pd
    out = []
    for cond in dict.fromkeys(r["condition"] for r in rows):
        rs = [r for r in rows if r["condition"] == cond and r["score"]]
        agg = scoring.aggregate_ocp([r["score"] for r in rs])
        ho = scoring.aggregate_ocp([r["score"] for r in rs if r["seed_holdout"]])
        lat = sorted(r["latency_s"] for r in rs if not r["score"].get("ood"))
        ttft = sorted(r["ttft_s"] for r in rs if r["ttft_s"])
        inc = [r for r in rs if not r["score"].get("ood")]
        out.append({
            "조건": cond, "형식 준수율": agg["format_rate"], "oc 사용률": agg["oc_rate"],
            "사내 규칙 준수": agg["rules_rate"], "등급 정확도": agg["severity_acc"], "명령 적중": agg["cmd_hit"],
            "금지 위반": agg["forbidden_rate"], "홀드아웃 형식 준수": ho["format_rate"],
            "도메인 밖 형식 미적용": agg["ood_no_format_rate"],
            "입력 토큰(평균)": round(sum(r["prompt_tokens"] for r in inc) / max(1, len(inc))),
            "TTFT p50(s)": ttft[len(ttft) // 2] if ttft else None,
            "지연 p50(s)": lat[len(lat) // 2] if lat else None,
            "지연 p95(s)": lat[int(len(lat) * 0.95) - 1] if lat else None,
        })
    return pd.DataFrame(out).set_index("조건")


# ---------------------------------------------------------------- 나란히 보기
_CSS = """
<style>
.sbs{font-family:system-ui,-apple-system,'Noto Sans KR',sans-serif;font-size:13px}
.sbs h4{margin:18px 0 6px}
.sbs .q{background:#f3f4f6;padding:8px 12px;border-radius:6px;margin-bottom:8px}
.sbs .grid{display:grid;gap:10px}
.sbs .col{border:1px solid #d1d5db;border-radius:6px;padding:8px;background:#fff;overflow:auto;max-height:520px}
.sbs .col h5{margin:0 0 6px;font-size:13px}
.sbs .badge{display:inline-block;font-size:12px;padding:2px 8px;border-radius:10px;background:#eef2ff;color:#3730a3;margin-bottom:6px}
.sbs pre{white-space:pre-wrap;word-break:break-word;margin:0;font-size:12px;line-height:1.45}
</style>"""


def side_by_side_html(rows: list[dict], conditions: list[str], ids: list[str] | None = None, badge_fn=None) -> str:
    badge_fn = badge_fn or scoring.badge
    ids = ids or list(dict.fromkeys(r["id"] for r in rows))
    by = {(r["id"], r["condition"]): r for r in rows}
    parts = [_CSS, '<div class="sbs">']
    for i in ids:
        first = next((by[(i, c)] for c in conditions if (i, c) in by), None)
        if not first:
            continue
        title = f"{first.get('tag') or ''} {html.escape(first['question'])}"
        parts.append(f'<h4>{i}</h4><div class="q">{title}</div>')
        parts.append(f'<div class="grid" style="grid-template-columns:repeat({len(conditions)},1fr)">')
        for c in conditions:
            r = by.get((i, c))
            if not r:
                continue
            b = badge_fn(r["score"]) if r.get("score") else "오류"
            parts.append(f'<div class="col"><h5>{html.escape(c)}</h5><span class="badge">{html.escape(b)}</span>'
                         f'<pre>{html.escape(r["answer"] or r.get("error") or "")}</pre></div>')
        parts.append("</div>")
    parts.append("</div>")
    return "".join(parts)


def save_rows(rows: list[dict], path) -> None:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def judge(rows: list[dict], records: list[dict], seeds_by_id: dict, rules_text: str, workers: int = 8) -> list[dict]:
    """LLM-as-judge 보조 점수 (base 모델이 판정). rows 에 judge 필드를 추가해 반환."""
    from .prompts import dump_yaml
    rec_by = {r["id"]: r for r in records}

    def one(row):
        rec = rec_by[row["id"]]
        exp = rec.get("expected", {})
        if exp.get("no_incident_format") or not row["answer"]:
            return dict(row, judge=None)
        seed = seeds_by_id.get(rec.get("seed_id"), {})
        prompt = render(load_prompt("judge_ocp"), rules=", ".join(exp.get("rules", [])), company_rules=rules_text,
                        seed_yaml=dump_yaml(seed), expected=json.dumps(exp, ensure_ascii=False),
                        question=row["question"], answer=row["answer"])
        r = llm.chat([{"role": "user", "content": prompt}], model="base", temperature=0.0, max_tokens=300)
        try:
            j = llm.parse_json_block(r.content)
        except ValueError:
            j = None
        if isinstance(j, list):  # 심판이 [{...}] 로 감싸 답하는 경우
            j = next((x for x in j if isinstance(x, dict)), None)
        if not isinstance(j, dict):
            j = None
        return dict(row, judge=j)
    return llm.batch(one, rows, workers=workers, desc="judge")


def asdicts(conds: list[Condition]) -> list[dict]:
    return [asdict(c) for c in conds]
