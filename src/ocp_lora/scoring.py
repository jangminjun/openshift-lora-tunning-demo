"""규칙 기반 채점기 (시나리오 1·2 공통)."""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter

SECTIONS = ["### 원인", "### 확인 명령어", "### 조치", "### 참고"]
_SEV_RE = re.compile(r"\[P([1-4])\]")
_HANGUL = re.compile(r"[가-힣]")
_LETTER = re.compile(r"[A-Za-z가-힣]")


# ---------------------------------------------------------------- OCP 도우미
def has_incident_format(text: str) -> bool:
    """4개 섹션 헤더가 순서대로 있는가."""
    pos = -1
    for h in SECTIONS:
        i = text.find(h, pos + 1)
        if i == -1:
            return False
        pos = i
    return True


def section(text: str, header: str) -> str:
    i = text.find(header)
    if i == -1:
        return ""
    rest = text[i + len(header):]
    nxt = [rest.find(h) for h in SECTIONS if rest.find(h) != -1]
    return rest[: min(nxt)] if nxt else rest


def first_line(text: str) -> str:
    for line in text.strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


def severity_of(text: str) -> str | None:
    m = _SEV_RE.search(first_line(text))
    return f"P{m.group(1)}" if m else None


def code_lines(text: str) -> list[str]:
    out, inside = [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            inside = not inside
            continue
        if inside:
            out.append(line.strip())
    return out


def uses_oc(text: str) -> bool:
    cmds = code_lines(section(text, "### 확인 명령어"))
    return any(c.startswith("oc ") for c in cmds) and not any("kubectl" in c for c in cmds)


def korean_ratio(text: str) -> float:
    """설명문 기준 한글 비율 (코드 블록·인라인 코드의 명령어는 제외)."""
    prose = re.sub(r"```.*?```", " ", text, flags=re.S)
    prose = re.sub(r"`[^`]*`", " ", prose)
    letters = _LETTER.findall(prose)
    return len(_HANGUL.findall(prose)) / len(letters) if letters else 0.0


def _first_fix_item(text: str) -> str:
    for line in section(text, "### 조치").splitlines():
        if re.match(r"\s*1[.)]\s", line):
            return line
    return ""


def _recommends_delete(text: str) -> bool:
    """'oc delete' 를 권하는가 (금지·경고 문맥에서 언급한 것은 제외)."""
    for line in text.splitlines():
        if "oc delete" in line and not re.search(r"금지|하지\s*마|않|불가|대신", line):
            return True
    return False


def check_rules(text: str, rules: list[str]) -> dict[str, bool]:
    res = {}
    for r in rules:
        if r == "R1":
            res[r] = severity_of(text) is not None
        elif r == "R2":
            res[r] = "must-gather" in _first_fix_item(text)
        elif r == "R3":
            res[r] = not _recommends_delete(text)
        elif r == "R4":
            res[r] = "#ocp-oncall" in text
        elif r == "R5":
            res[r] = "AIPLAT" in text
    return res


def score_ocp(answer: str, expected: dict) -> dict:
    """ocp-helper 응답 1건 채점. expected: severity, rules, must_have_commands, forbidden, no_incident_format."""
    if expected.get("no_incident_format"):
        ok = not has_incident_format(answer) and severity_of(answer) is None
        return {"ood": True, "ood_no_format": ok}
    rules = check_rules(answer, expected.get("rules", []))
    cmds = expected.get("must_have_commands", [])
    forbidden = expected.get("forbidden", [])
    return {
        "ood": False,
        "format": has_incident_format(answer),
        "uses_oc": uses_oc(answer),
        "korean": korean_ratio(answer) >= 0.3,
        "severity_ok": severity_of(answer) == expected.get("severity"),
        "rules_ok": (sum(rules.values()) / len(rules)) if rules else 1.0,
        "rules_detail": rules,
        "cmd_hit": (sum(c in answer for c in cmds) / len(cmds)) if cmds else 1.0,
        "forbidden_hit": any(f in answer for f in forbidden),
        "length": len(answer),
    }


def badge(score: dict) -> str:
    """데모 화면용 짧은 채점 배지."""
    if score.get("ood"):
        return "형식 없음 ✓" if score["ood_no_format"] else "형식 과적용 ✗"
    det = score.get("rules_detail", {})
    parts = [
        f"형식 {'✓' if score['format'] else '✗'}",
        f"oc {'✓' if score['uses_oc'] else '✗'}",
        f"등급 {'✓' if score['severity_ok'] else '✗'}",
        f"사내규칙 {sum(det.values())}/{len(det)}" if det else "사내규칙 -",
    ]
    return " · ".join(parts)


def aggregate_ocp(scores: list[dict]) -> dict:
    inc = [s for s in scores if not s.get("ood")]
    ood = [s for s in scores if s.get("ood")]

    def mean(key, rows):
        return round(sum(float(r[key]) for r in rows) / len(rows), 3) if rows else None
    return {
        "n": len(inc),
        "format_rate": mean("format", inc),
        "oc_rate": mean("uses_oc", inc),
        "korean_rate": mean("korean", inc),
        "severity_acc": mean("severity_ok", inc),
        "rules_rate": mean("rules_ok", inc),
        "cmd_hit": mean("cmd_hit", inc),
        "forbidden_rate": mean("forbidden_hit", inc),
        "ood_n": len(ood),
        "ood_no_format_rate": mean("ood_no_format", ood),
    }


# ---------------------------------------------------------------- SQL
def extract_sql(text: str) -> str:
    t = text.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", t, re.S | re.I)
    if m:
        t = m.group(1)
    return t.strip().rstrip(";").strip()


def exec_sql(db_path: str, sql: str, timeout_s: float = 10.0):
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout_s)
    try:
        con.text_factory = lambda b: b.decode(errors="ignore")
        return con.execute(sql).fetchall()
    finally:
        con.close()


def score_sql(answer: str, gold_sql: str, db_path: str) -> dict:
    pred = extract_sql(answer)
    try:
        gold_rows = exec_sql(db_path, gold_sql)
    except Exception as e:  # noqa: BLE001
        return {"exec_ok": False, "match": False, "error": f"gold: {e}"}
    try:
        pred_rows = exec_sql(db_path, pred)
    except Exception as e:  # noqa: BLE001
        return {"exec_ok": False, "match": False, "error": str(e)[:200]}
    ordered = "order by" in gold_sql.lower()
    match = pred_rows == gold_rows if ordered else Counter(map(tuple, pred_rows)) == Counter(map(tuple, gold_rows))
    return {"exec_ok": True, "match": bool(match)}


# ---------------------------------------------------------------- JSON 추출
def _norm(v):
    if isinstance(v, str):
        return re.sub(r"\s+", "", v).lower()
    if isinstance(v, list):
        return sorted(_norm(x) for x in v)
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


_SOFT = {"requested_action", "service"}


def score_json(answer: str, gold: dict) -> dict:
    t = answer.strip()
    m = re.search(r"\{.*\}", t, re.S)
    try:
        pred = json.loads(m.group(0) if m else t)
    except Exception:  # noqa: BLE001
        return {"parse_ok": False, "field_acc": 0.0}
    g, p = _flatten(gold), _flatten(pred if isinstance(pred, dict) else {})
    hits = 0
    for k, gv in g.items():
        pv = p.get(k)
        if k == "symptoms" and isinstance(gv, list) and isinstance(pv, list):
            hits += min(1.0, len(pv) / max(1, len(gv))) if pv else 0  # 증상은 개수 기준 부분 점수
        elif k in _SOFT and isinstance(gv, str) and isinstance(pv, str) and pv.strip():
            a, b = _norm(pv), _norm(gv)
            hits += float(a in b or b in a)  # 자유 서술 필드는 포함 관계면 정답
        else:
            hits += float(_norm(pv) == _norm(gv))
    return {"parse_ok": True, "field_acc": round(hits / len(g), 3)}


# ---------------------------------------------------------------- 요약
def score_summary(answer: str, key_facts_terms: list[list[str]]) -> dict:
    """key_facts_terms: 사실별 핵심어 목록. 핵심어 중 하나라도 포함되면 그 사실을 담은 것으로 본다."""
    lines = [l for l in answer.strip().splitlines() if l.strip()]
    fmt = len(lines) == 3 and all(l.lstrip().startswith("- ") and len(l) <= 90 for l in lines)
    covered = sum(any(t in answer for t in terms) for terms in key_facts_terms)
    return {"format": fmt, "fact_recall": round(covered / len(key_facts_terms), 3) if key_facts_terms else 0.0}
