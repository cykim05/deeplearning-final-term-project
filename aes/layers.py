"""기본 계층. 교재 common/layers.py와 같은 인터페이스(params, grads, forward, backward)를 쓴다.

교재와 다른 점
- 마스크: 글 길이가 모두 다르므로 패딩 위치를 mask (B, T)로 받아 풀링·어텐션에서 뺀다.
- 손실: 1–5 점수 회귀(MSELoss)와 채점자 분포에 대한 소프트 교차 엔트로피(SoftCrossEntropy).
"""
from __future__ import annotations

from .np import np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


class Affine:
    def __init__(self, W, b):
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)]
        self.x = None

    def forward(self, x):
        self.x = x
        W, b = self.params
        return x @ W + b

    def backward(self, dout):
        W, _ = self.params
        self.grads[0][...] = self.x.reshape(-1, self.x.shape[-1]).T @ dout.reshape(-1, dout.shape[-1])
        self.grads[1][...] = dout.reshape(-1, dout.shape[-1]).sum(axis=0)
        return dout @ W.T


class ReLU:
    def __init__(self):
        self.params, self.grads, self.mask = [], [], None

    def forward(self, x):
        self.mask = x <= 0
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        dout = dout.copy()
        dout[self.mask] = 0
        return dout


class Dropout:
    """inverted dropout. train=False면 그대로 통과."""

    def __init__(self, ratio=0.5):
        self.params, self.grads = [], []
        self.ratio, self.train, self.mask = ratio, True, None

    def forward(self, x):
        if self.train and self.ratio > 0:
            self.mask = (np.random.rand(*x.shape) > self.ratio).astype(x.dtype) / (1.0 - self.ratio)
            return x * self.mask
        self.mask = None
        return x

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask


class Embedding:
    """W[idx]. idx는 (B,) 또는 (B, T). freeze=True면 기울기를 만들지 않는다 (사전 학습 벡터 고정 실험)."""

    def __init__(self, W, freeze=False):
        self.params = [W]
        self.grads = [np.zeros_like(W)]
        self.freeze, self.idx = freeze, None

    def forward(self, idx):
        self.idx = idx
        return self.params[0][idx]

    def backward(self, dout):
        dW = self.grads[0]
        dW[...] = 0
        if not self.freeze:
            np.add.at(dW, self.idx.reshape(-1), dout.reshape(-1, dout.shape[-1]))
        return None


class MaskedMeanPool:
    """hs (B, T, H), mask (B, T) → (B, H). 패딩을 뺀 평균."""

    def __init__(self):
        self.params, self.grads, self.cache = [], [], None

    def forward(self, hs, mask):
        n = mask.sum(axis=1, keepdims=True)
        self.cache = (mask, n, hs.shape)
        return (hs * mask[:, :, None]).sum(axis=1) / n

    def backward(self, dout):
        mask, n, shape = self.cache
        return np.broadcast_to((dout / n)[:, None, :], shape) * mask[:, :, None]


class AttentionPool:
    """교재 8장 AttentionWeight + WeightSum. 디코더 은닉 상태 대신 학습하는 질의 벡터 q를 쓴다.

    s_t = hs_t · q,  a = softmax(s, 패딩 제외),  c = Σ_t a_t hs_t
    a는 self.attention에 남겨 두고 분석(어느 토큰을 보고 점수를 매겼나)에 쓴다.
    """

    def __init__(self, q):
        self.params = [q]
        self.grads = [np.zeros_like(q)]
        self.cache, self.attention = None, None

    def forward(self, hs, mask):
        q, = self.params
        s = hs @ q                                         # (B, T)
        s = np.where(mask > 0, s, -1e9)
        a = softmax(s, axis=1) * mask
        self.cache, self.attention = (hs, a), a
        return (hs * a[:, :, None]).sum(axis=1)

    def backward(self, dc):
        hs, a = self.cache
        q, = self.params
        da = (hs * dc[:, None, :]).sum(axis=2)            # (B, T)
        ds = a * (da - (a * da).sum(axis=1, keepdims=True))
        self.grads[0][...] = np.einsum("bt,bth->h", ds, hs)
        return a[:, :, None] * dc[:, None, :] + ds[:, :, None] * q[None, None, :]


class PromptAttentionPool:
    """지시문 조건 어텐션 풀링. 교재 8장 Attention에서 디코더 은닉 상태 h가 하던 '질의' 자리에 지시문 벡터를 넣는다.

    u = q + p Wp            (p: 지시문·핵심어 토큰 임베딩의 평균, 글마다 다름)
    s_t = hs_t · u,  a = softmax(s, 패딩 제외),  c = Σ_t a_t hs_t

    지시문이 같으면 질의도 같으므로, 모델은 "이 지시문에서 무엇이 구체적인 설명인가"를 지시문 벡터로부터 일반화해야 한다.
    처음 보는 지시문에서도 p는 만들 수 있다 (핵심어가 어휘에 있으면).
    """

    def __init__(self, q, Wp):
        self.params = [q, Wp]
        self.grads = [np.zeros_like(q), np.zeros_like(Wp)]
        self.cache, self.attention = None, None

    def forward(self, hs, mask, p):
        q, Wp = self.params
        u = q[None, :] + p @ Wp                            # (B, 2H)
        s = (hs * u[:, None, :]).sum(axis=2)               # (B, T)
        s = np.where(mask > 0, s, -1e9)
        a = softmax(s, axis=1) * mask
        self.cache, self.attention = (hs, a, u, p), a
        return (hs * a[:, :, None]).sum(axis=1)

    def backward(self, dc):
        """→ (dhs, dp)"""
        hs, a, u, p = self.cache
        q, Wp = self.params
        da = (hs * dc[:, None, :]).sum(axis=2)
        ds = a * (da - (a * da).sum(axis=1, keepdims=True))
        du = np.einsum("bt,bth->bh", ds, hs)
        self.grads[0][...] = du.sum(axis=0)
        self.grads[1][...] = p.T @ du
        return a[:, :, None] * dc[:, None, :] + ds[:, :, None] * u[:, None, :], du @ Wp.T


class MSELoss:
    """y (B, K) 예측, t (B, K) 목표. 특성별 가중치 w (K,)."""

    def __init__(self, weights=None):
        self.params, self.grads, self.cache = [], [], None
        self.w = weights

    def forward(self, y, t):
        w = np.ones(y.shape[1], y.dtype) if self.w is None else np.asarray(self.w, y.dtype)
        d = y - t
        self.cache = (d, w)
        return float(((d ** 2) * w).sum(axis=1).mean())

    def backward(self):
        d, w = self.cache
        return 2 * d * w / d.shape[0]


class SoftCrossEntropy:
    """logits (B, K, C), 목표 분포 p (B, K, C). 특성마다 C개 점수에 대한 교차 엔트로피의 합."""

    def __init__(self, weights=None):
        self.params, self.grads, self.cache = [], [], None
        self.w = weights

    def forward(self, logits, p):
        w = np.ones(logits.shape[1], logits.dtype) if self.w is None else np.asarray(self.w, logits.dtype)
        y = softmax(logits, axis=-1)
        self.cache = (y, p, w)
        return float(-(p * np.log(y + 1e-9)).sum(axis=2).dot(w).mean())

    def backward(self):
        y, p, w = self.cache
        return (y - p) * w[None, :, None] / y.shape[0]
