"""교재 4장 계층(Embedding, EmbeddingDot, UnigramSampler, NegativeSamplingLoss)의 numpy 구현.

교재 코드와 수식은 같지만, 큰 말뭉치를 CPU에서 돌리기 위해 두 가지를 바꿨다.
1. 희소 기울기: 교재 Embedding.backward는 어휘 크기만 한 dW(V×D)를 0으로 채운 뒤 더한다.
   여기서는 (사용한 행 번호, 그 행의 기울기)만 돌려주고, 갱신할 때 그 행에만 더한다.
   어휘가 3만 개면 한 배치에 수십 MB를 아끼고, 대신 배치 안에서 쓴 행만 건드린다.
2. 벡터화된 네거티브 샘플링: 교재 UnigramSampler는 배치 행마다 np.random.choice를 부른다.
   여기서는 누적 분포에 searchsorted 한 번으로 (B, K)개를 한꺼번에 뽑는다.
"""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Embedding:
    """W의 idx 행을 뽑는다. backward는 (idx, dout) 희소 기울기를 돌려준다."""

    def __init__(self, W: np.ndarray):
        self.W = W
        self.idx = None

    def forward(self, idx):
        self.idx = idx
        return self.W[idx]

    def backward(self, dout):
        return self.idx, dout


class EmbeddingDot:
    """교재 4.2.4: 은닉층 h와 W_out의 idx 행의 내적. h (B, D), idx (B, S) → (B, S)."""

    def __init__(self, W: np.ndarray):
        self.embed = Embedding(W)
        self.cache = None

    def forward(self, h, idx):
        target_W = self.embed.forward(idx)                 # (B, S, D)
        out = np.einsum("bd,bsd->bs", h, target_W)
        self.cache = (h, target_W)
        return out

    def backward(self, dout):                              # dout (B, S)
        h, target_W = self.cache
        dtarget_W = dout[:, :, None] * h[:, None, :]       # (B, S, D)
        dh = np.einsum("bs,bsd->bd", dout, target_W)
        return dh, self.embed.backward(dtarget_W)


class UnigramSampler:
    """교재 4.2.6: P(w)^power 분포에서 부정적 예를 뽑는다."""

    def __init__(self, counts: np.ndarray, power: float = 0.75, seed: int = 0):
        p = np.power(counts.astype(np.float64), power)
        self.cdf = np.cumsum(p / p.sum())
        self.cdf[-1] = 1.0
        self.rng = np.random.default_rng(seed)

    def get_negative_sample(self, target: np.ndarray, sample_size: int) -> np.ndarray:
        u = self.rng.random((len(target), sample_size))
        neg = np.searchsorted(self.cdf, u).astype(np.int32)
        # 정답과 겹친 샘플은 다른 무작위 샘플로 한 번 바꾼다 (원 word2vec은 겹치면 건너뛴다)
        clash = neg == target[:, None]
        if clash.any():
            neg[clash] = np.searchsorted(self.cdf, self.rng.random(clash.sum()))
        return neg


class NegativeSamplingLoss:
    """교재 4.2.7: 정답 1개 + 부정 K개에 대한 이진 교차 엔트로피.

    교재는 정답과 부정을 계층 K+1개로 따로 계산한다. 여기서는 (B, 1+K) 한 번에 계산한다.
    결과는 같다. 손실은 배치 평균이고, backward의 기울기는 배치 합 기준이다
    (원 word2vec의 SGD처럼 표본마다 lr만큼 움직이게 하려는 것이다. Trainer 참고).
    """

    def __init__(self, W_out: np.ndarray, counts: np.ndarray, sample_size: int = 5,
                 power: float = 0.75, seed: int = 0):
        self.sample_size = sample_size
        self.sampler = UnigramSampler(counts, power, seed)
        self.dot = EmbeddingDot(W_out)
        self.cache = None

    def forward(self, h, target):
        neg = self.sampler.get_negative_sample(target, self.sample_size)
        idx = np.concatenate([target[:, None], neg], axis=1)         # (B, 1+K)
        score = self.dot.forward(h, idx)
        label = np.zeros_like(score)
        label[:, 0] = 1.0
        y = sigmoid(score)
        eps = 1e-7
        loss = -(label * np.log(y + eps) + (1 - label) * np.log(1 - y + eps)).sum(axis=1).mean()
        self.cache = (y, label)
        return float(loss)

    def backward(self):
        y, label = self.cache
        return self.dot.backward(y - label)      # dh (B, D), (idx, dW_out rows)
