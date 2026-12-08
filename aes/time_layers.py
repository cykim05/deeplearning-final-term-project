"""시계열 계층. 교재 6장 LSTM/TimeLSTM과 같은 식을 쓰고, 양방향과 마스크를 더했다.

교재 TimeLSTM은 길이가 모두 같은 배치(언어 모델)를 가정한다. 글마다 길이가 다르므로
- 오른쪽 패딩: 정방향 LSTM은 패딩이 유효 토큰 뒤에 오므로 그대로 쓰고, 풀링에서 패딩을 뺀다.
- 역방향 LSTM: 글마다 유효 구간만 뒤집어(reverse_index) 같은 TimeLSTM에 넣고 다시 뒤집는다.
  그래서 역방향도 패딩이 아니라 글의 마지막 토큰부터 읽기 시작한다.
"""
from __future__ import annotations

from .layers import Embedding
from .np import np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class TimeEmbedding(Embedding):
    """교재 TimeEmbedding. Embedding이 (B, T) 인덱스를 바로 받으므로 같은 계층으로 충분하다."""


class TimeLSTM:
    """교재 6.3 TimeLSTM (stateful 없음). xs (B, T, D) → hs (B, T, H).
    Wx (D, 4H), Wh (H, 4H), b (4H,), 게이트 순서 f, g, i, o (교재와 같다)."""

    def __init__(self, Wx, Wh, b):
        self.params = [Wx, Wh, b]
        self.grads = [np.zeros_like(Wx), np.zeros_like(Wh), np.zeros_like(b)]
        self.cache = None

    def forward(self, xs):
        Wx, Wh, b = self.params
        B, T, _ = xs.shape
        H = Wh.shape[0]
        hs = np.empty((B, T, H), xs.dtype)
        h = np.zeros((B, H), xs.dtype)
        c = np.zeros((B, H), xs.dtype)
        xw = xs @ Wx + b                                   # 입력 쪽 행렬곱을 시간 축 전체에 한 번에
        cache = []
        for t in range(T):
            A = xw[:, t] + h @ Wh
            f, g, i, o = (sigmoid(A[:, :H]), np.tanh(A[:, H:2 * H]),
                          sigmoid(A[:, 2 * H:3 * H]), sigmoid(A[:, 3 * H:]))
            c_prev, h_prev = c, h
            c = f * c_prev + g * i
            tc = np.tanh(c)
            h = o * tc
            hs[:, t] = h
            cache.append((h_prev, c_prev, f, g, i, o, tc))
        self.cache = (xs, cache)
        return hs

    def backward(self, dhs):
        Wx, Wh, b = self.params
        xs, cache = self.cache
        B, T, H = dhs.shape
        dA_all = np.empty((B, T, 4 * H), dhs.dtype)
        dh = np.zeros((B, H), dhs.dtype)
        dc = np.zeros((B, H), dhs.dtype)
        dWh = np.zeros_like(Wh)
        for t in reversed(range(T)):
            h_prev, c_prev, f, g, i, o, tc = cache[t]
            dh = dh + dhs[:, t]
            ds = dc + dh * o * (1 - tc ** 2)
            dA = np.concatenate([ds * c_prev * f * (1 - f), ds * i * (1 - g ** 2),
                                 ds * g * i * (1 - i), dh * tc * o * (1 - o)], axis=1)
            dA_all[:, t] = dA
            dWh += h_prev.T @ dA
            dh = dA @ Wh.T
            dc = ds * f
        self.grads[0][...] = xs.reshape(-1, xs.shape[-1]).T @ dA_all.reshape(-1, 4 * H)
        self.grads[1][...] = dWh
        self.grads[2][...] = dA_all.sum(axis=(0, 1))
        return dA_all @ Wx.T


def reverse_index(mask):
    """mask (B, T) → idx (B, T). 각 행의 유효 구간 [0, L)을 뒤집고 패딩은 제자리에 둔다.
    idx로 두 번 모으면 원래대로 돌아온다."""
    B, T = mask.shape
    L = mask.sum(axis=1).astype(np.int64)[:, None]
    t = np.arange(T)[None, :]
    return np.where(t < L, L - 1 - t, t)


def gather_time(x, idx):
    """x (B, T, ...)에서 행마다 idx (B, T) 순서로 시간 축을 다시 모은다."""
    return x[np.arange(x.shape[0])[:, None], idx]


class TimeBiLSTM:
    """정방향 + 역방향 TimeLSTM, 출력은 이어 붙인다 (B, T, 2H)."""

    def __init__(self, fwd_params, bwd_params):
        self.fwd, self.bwd = TimeLSTM(*fwd_params), TimeLSTM(*bwd_params)
        self.params = self.fwd.params + self.bwd.params
        self.grads = self.fwd.grads + self.bwd.grads
        self.idx = None

    def forward(self, xs, mask):
        self.idx = reverse_index(mask)
        h_f = self.fwd.forward(xs)
        h_b = gather_time(self.bwd.forward(gather_time(xs, self.idx)), self.idx)
        return np.concatenate([h_f, h_b], axis=2)

    def backward(self, dhs):
        H = dhs.shape[2] // 2
        dx_f = self.fwd.backward(np.ascontiguousarray(dhs[:, :, :H]))
        dx_b = gather_time(self.bwd.backward(gather_time(dhs[:, :, H:], self.idx)), self.idx)
        return dx_f + dx_b
