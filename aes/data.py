"""prepare.py가 만든 JSONL을 읽고 학습용 목표값을 만든다.

목표값 세 가지 (configs의 model.head로 고른다):
- mean:  두 채점자 평균 (1–5, 0.5 단위). 회귀 (MSE).
- soft:  채점자 점수의 분포. [3, 4] → 3점 0.5, 4점 0.5. 5개 범주 소프트 교차 엔트로피.
- 둘 다 1–5 척도를 그대로 쓴다. 정답 열은 입력으로 쓰지 않는다 (과제 규칙).
"""
from __future__ import annotations

from pathlib import Path

import numpy
import pandas as pd

TRAITS = ["expression_2", "content_2"]
N_CLASSES = 5


def load_split(data_dir: Path, split: str) -> pd.DataFrame:
    path = Path(data_dir) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path}가 없습니다. 먼저 python prepare.py --data <AI Hub 폴더>를 실행하세요.")
    return pd.read_json(path, lines=True)


def targets_mean(df: pd.DataFrame, traits=TRAITS) -> numpy.ndarray:
    """(N, n_traits) 두 채점자 평균."""
    return df[list(traits)].to_numpy(numpy.float32)


def targets_soft(df: pd.DataFrame, traits=TRAITS) -> numpy.ndarray:
    """(N, n_traits, 5) 채점자 점수 분포."""
    out = numpy.zeros((len(df), len(traits), N_CLASSES), numpy.float32)
    for j, t in enumerate(traits):
        for i, raters in enumerate(df[t + "_raters"]):
            for r in raters:
                out[i, j, int(round(r)) - 1] += 1.0 / len(raters)
    return out


def rater_disagreement(df: pd.DataFrame, trait: str) -> numpy.ndarray:
    """|채점자1 − 채점자2|. 분석(라벨 노이즈)용."""
    r = numpy.array(df[trait + "_raters"].tolist(), float)
    return numpy.abs(r[:, 0] - r[:, 1])
