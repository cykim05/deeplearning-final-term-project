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
    """정방향 + 역방향 LSTM, 출력은 이어 붙인다 (B, T, 2H).

    식은 TimeLSTM 두 개와 같다. 다만 두 방향을 한 시간 루프에서 함께 계산한다:
    은닉 상태를 (2, B, H)로 쌓고 Wh를 (2, H, 4H)로 쌓아 배치 행렬곱 한 번으로 두 방향을 진행한다.
    numpy LSTM은 시간 축 python 루프가 병목이라(GPU에서는 커널 호출 수) 루프 횟수를 절반으로 줄이는 것이 크다.
    결과는 TimeLSTM 두 개를 따로 돌린 것과 같다 (tests/test_gradients.py가 확인).
    """

    def __init__(self, fwd_params, bwd_params):
        self.params = list(fwd_params) + list(bwd_params)      # [Wx_f, Wh_f, b_f, Wx_b, Wh_b, b_b]
        self.grads = [np.zeros_like(p) for p in self.params]
        self.idx = self.cache = None

    def forward(self, xs, mask):
        Wx_f, Wh_f, b_f, Wx_b, Wh_b, b_b = self.params
        B, T, _ = xs.shape
        H = Wh_f.shape[0]
        self.idx = reverse_index(mask)
        xs_b = gather_time(xs, self.idx)
        xw = np.stack([xs @ Wx_f + b_f, xs_b @ Wx_b + b_b])   # (2, B, T, 4H)
        Wh = np.stack([Wh_f, Wh_b])                           # (2, H, 4H)
        hs = np.empty((2, B, T, H), xs.dtype)
        h = np.zeros((2, B, H), xs.dtype)
        c = np.zeros((2, B, H), xs.dtype)
        cache = []
        for t in range(T):
            A = xw[:, :, t] + h @ Wh
            f, g, i, o = (sigmoid(A[..., :H]), np.tanh(A[..., H:2 * H]),
                          sigmoid(A[..., 2 * H:3 * H]), sigmoid(A[..., 3 * H:]))
            c_prev, h_prev = c, h
            c = f * c_prev + g * i
            tc = np.tanh(c)
            h = o * tc
            hs[:, :, t] = h
            cache.append((h_prev, c_prev, f, g, i, o, tc))
        self.cache = (xs, xs_b, Wh, cache)
        return np.concatenate([hs[0], gather_time(hs[1], self.idx)], axis=2)

    def backward(self, dhs):
        Wx_f, Wh_f, b_f, Wx_b, Wh_b, b_b = self.params
        xs, xs_b, Wh, cache = self.cache
        B, T, H2 = dhs.shape
        H = H2 // 2
        d = np.stack([dhs[:, :, :H], gather_time(dhs[:, :, H:], self.idx)])   # (2, B, T, H)
        dA_all = np.empty((2, B, T, 4 * H), dhs.dtype)
        dh = np.zeros((2, B, H), dhs.dtype)
        dc = np.zeros((2, B, H), dhs.dtype)
        dWh = np.zeros_like(Wh)
        WhT = Wh.transpose(0, 2, 1)
        for t in reversed(range(T)):
            h_prev, c_prev, f, g, i, o, tc = cache[t]
            dh = dh + d[:, :, t]
            ds = dc + dh * o * (1 - tc ** 2)
            dA = np.concatenate([ds * c_prev * f * (1 - f), ds * i * (1 - g ** 2),
                                 ds * g * i * (1 - i), dh * tc * o * (1 - o)], axis=2)
            dA_all[:, :, t] = dA
            dWh += h_prev.transpose(0, 2, 1) @ dA
            dh = dA @ WhT
            dc = ds * f
        D = xs.shape[-1]
        for k, (x, Wx) in enumerate(((xs, Wx_f), (xs_b, Wx_b))):
            self.grads[3 * k][...] = x.reshape(-1, D).T @ dA_all[k].reshape(-1, 4 * H)
            self.grads[3 * k + 1][...] = dWh[k]
            self.grads[3 * k + 2][...] = dA_all[k].sum(axis=(0, 1))
        dx_f = dA_all[0] @ Wx_f.T
        dx_b = gather_time(dA_all[1] @ Wx_b.T, self.idx)
        return dx_f + dx_b
