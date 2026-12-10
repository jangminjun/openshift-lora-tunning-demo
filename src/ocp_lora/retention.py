"""일반 능력 유지 확인 (KMMLU 일부 과목, 4지선다).

KMMLU (HAERAE-HUB/KMMLU) 는 CC BY-ND 4.0 → 평가 전용으로만 사용하고 재배포하지 않는다.
"""
from __future__ import annotations

import csv
import io
import random
import re

import requests

from . import llm

SUBJECTS = ["Computer-Science", "Information-Technology", "Management", "korean-history"]
_URL = "https://huggingface.co/datasets/HAERAE-HUB/KMMLU/resolve/main/data/{subject}-test.csv"
SYSTEM = "다음 객관식 문제의 정답 번호(1, 2, 3, 4) 하나만 숫자로 답하세요."


def load(subjects=SUBJECTS, n_per_subject: int = 100, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for sub in subjects:
        text = requests.get(_URL.format(subject=sub), timeout=60).text
        items = list(csv.DictReader(io.StringIO(text)))
        for r in rng.sample(items, min(n_per_subject, len(items))):
            rows.append({"subject": sub, "question": r["question"], "choices": [r["A"], r["B"], r["C"], r["D"]],
                         "answer": int(r["answer"])})
    return rows


def _prompt(r: dict) -> list[dict]:
    body = r["question"] + "\n" + "\n".join(f"{i + 1}. {c}" for i, c in enumerate(r["choices"]))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


def evaluate(rows: list[dict], models: list[str], workers: int = 32):
    import pandas as pd
    jobs = [(m, r) for m in models for r in rows]

    def one(job):
        m, r = job
        res = llm.chat(_prompt(r), model=m, temperature=0.0, max_tokens=5)
        g = re.search(r"[1-4]", res.content or "")
        return {"model": m, "subject": r["subject"], "correct": bool(g and int(g.group()) == r["answer"])}
    out = llm.batch(one, jobs, workers=workers, desc="KMMLU")
    df = pd.DataFrame(out).groupby(["model", "subject"])["correct"].mean().unstack()
    df["평균"] = df.mean(axis=1)
    if "base" in df.index:
        df["base 대비(%p)"] = ((df["평균"] - df.loc["base", "평균"]) * 100).round(1)
    return df.round(3)
