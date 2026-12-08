"""교재 common/optimizer.py의 Adam에 decoupled weight decay(AdamW)와 기울기 노름 클리핑을 더했다."""
from __future__ import annotations

from .np import np


def clip_grads(grads, max_norm):
    total = float(np.sqrt(sum((g ** 2).sum() for g in grads)))   # GPU에서 동기화는 한 번만
    if max_norm and total > max_norm:
        r = max_norm / (total + 1e-6)
        for g in grads:
            g *= r
    return total


class AdamW:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, beta1, beta2, eps, weight_decay
        self.m = self.v = None
        self.t = 0

    def update(self, params, grads, decay_mask=None, lr=None):
        lr = self.lr if lr is None else lr
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, (p, g) in enumerate(zip(params, grads)):
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            if self.wd and (decay_mask is None or decay_mask[k]):
                p -= lr * self.wd * p
            p -= lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)
