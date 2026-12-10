"""프롬프트 템플릿 로드·렌더링. 템플릿 변수는 {{name}} 형식."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from .config import repo_root


def data_dir() -> Path:
    return repo_root() / "data"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    return (data_dir() / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


def render(template: str, **kw) -> str:
    def sub(m):
        k = m.group(1)
        if k not in kw:
            raise KeyError(f"템플릿 변수 누락: {k}")
        return str(kw[k])
    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def load_yaml(rel: str):
    with open(data_dir() / rel, encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(obj) -> str:
    return yaml.safe_dump(obj, allow_unicode=True, sort_keys=False, width=120)
