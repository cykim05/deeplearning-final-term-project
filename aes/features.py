"""글 수준 수작업 특징. 신경망 인코더 출력 옆에 이어 붙인다 (model.n_feats).

정답 열(expression_2, content_2, *_raters)은 절대 쓰지 않는다. 입력은 text, prompt, keywords뿐이다.
표준화(평균 0, 분산 1)는 train 통계로만 한다 (Standardizer).

GROUPS의 이름으로 켜고 끈다 (configs의 features.groups). 특징 묶음 단위 ablation을 하기 위해서다.
"""
from __future__ import annotations

import re

import numpy


def _sents(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def surface(text, prompt=None, keywords=None):
    """baseline.py의 표면 특징과 같은 6개 (비교 가능하도록)."""
    s, w = _sents(text), text.split()
    n = max(len(s), 1)
    return [numpy.log1p(len(text)), numpy.log1p(n), len(text) / n,
            len(set(w)) / max(len(w), 1), 1 - len(set(s)) / n, len(re.findall(r"\d+", text))]


def repetition(text, prompt=None, keywords=None):
    """반복(구체성 2점의 루브릭 신호): 어절 3-gram 중복 비율, 문장 쌍 최대 문자 겹침."""
    w = text.split()
    tri = list(zip(w, w[1:], w[2:]))
    dup3 = 1 - len(set(tri)) / max(len(tri), 1)
    s = [set(x) for x in _sents(text)]
    best = max((len(a & b) / max(len(a | b), 1) for i, a in enumerate(s) for b in s[i + 1:]), default=0.0)
    return [dup3, best]


def keyword_coverage(text, prompt=None, keywords=None):
    """지시문 핵심어 중 글에 나온 비율, 지시문과 겹치는 문자 2-gram 비율 (처음 보는 지시문용)."""
    kws = [k.split("(")[0].strip() for k in (keywords or []) if k]
    cov = sum(k in text for k in kws) / max(len(kws), 1)
    bg = lambda x: {x[i:i + 2] for i in range(len(x) - 1)}
    pb, tb = bg(prompt or ""), bg(text)
    return [cov, len(pb & tb) / max(len(tb), 1)]


# TODO(S4): Kiwi 기반 어법 특징 (띄어쓰기·오타 교정 전후 편집 거리).
GROUPS = {"surface": surface, "repetition": repetition, "keyword": keyword_coverage}


def compute(df, groups) -> numpy.ndarray:
    rows = []
    for text, prompt, kw in zip(df.text, df.prompt, df.keywords):
        rows.append([v for g in groups for v in GROUPS[g](text, prompt, kw)])
    return numpy.asarray(rows, numpy.float32)


class Standardizer:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return self

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(numpy.float32)
