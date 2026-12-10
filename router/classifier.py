"""라우터 분류기: 문자 n-gram TF-IDF + 로지스틱 회귀.

한국어는 띄어쓰기·조사 변형이 많아 단어 단위보다 문자 n-gram 이 안정적이다.
학습 데이터 1천여 건 기준 학습 1~2초, 예측 1ms 미만 (CPU). GPU·임베딩 모델 불필요.
워크벤치(오프라인 비교)와 라우터 파드가 같은 코드를 쓴다.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MAX_CHARS = 1500  # 긴 문서는 앞부분 + 끝부분(요청 문장)만 사용


def _clip(t: str) -> str:
    return t if len(t) <= MAX_CHARS else t[:1000] + "\n" + t[-500:]


def train(texts: list[str], labels: list[str]) -> Pipeline:
    m = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2, max_features=200_000)),
        ("lr", LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced")),
    ])
    m.fit([_clip(t) for t in texts], labels)
    return m


def predict(model: Pipeline, text: str) -> tuple[str, float, dict]:
    proba = model.predict_proba([_clip(text)])[0]
    probs = {c: round(float(p), 4) for c, p in zip(model.classes_, proba)}
    label = max(probs, key=probs.get)
    return label, probs[label], probs
