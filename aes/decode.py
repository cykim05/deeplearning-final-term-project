"""연속 예측 → 점수 경계 보정 (임계값 맞추기).

evaluate.py는 예측을 floor(x + 0.5)로 반올림한다. 즉 경계가 1.5, 2.5, 3.5, 4.5에 고정돼 있다.
MSE로 학습한 회귀 예측은 평균 쪽으로 몰리므로(극단 점수를 덜 낸다) 이 고정 경계에서 QWK가 손해를 본다.

1. fit: val 예측으로 특성마다 경계 4개를 좌표 탐색으로 맞춘다 (목표: 공식 지표와 같은 '채점자 각각과의 QWK 평균').
2. apply: 연속 예측을 단조 구간 선형 변환해 맞춘 경계가 x.5에 오게 한다. 값이 연속으로 남으므로 mse도 계속 잴 수 있고,
   evaluate.py를 고치지 않고 그대로 쓸 수 있다.

경계는 val로만 맞춘다. val에 과적합되는지는 val을 둘로 나눠 한쪽에서 맞추고 다른 쪽에서 재는 것으로 확인한다 (cross_check).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score

DEFAULT = np.array([1.5, 2.5, 3.5, 4.5])


def _qwk_raters(pred_int, raters):
    return float(np.mean([cohen_kappa_score(pred_int, raters[:, j].astype(int), weights="quadratic", labels=[1, 2, 3, 4, 5])
                          for j in range(raters.shape[1])]))


def _cut(x, th):
    return 1 + np.searchsorted(np.sort(th), x, side="right")


def fit(pred, raters, n_rounds=3, grid=np.linspace(-0.6, 0.6, 49)):
    """pred (N,) 연속 예측, raters (N, 2) 채점자 점수 → 경계 4개 (오름차순)."""
    raters = np.rint(np.asarray(raters, float))
    th = DEFAULT.copy()
    best = _qwk_raters(_cut(pred, th), raters)
    for _ in range(n_rounds):
        for k in range(4):
            lo = th[k - 1] + 0.02 if k else -np.inf
            hi = th[k + 1] - 0.02 if k < 3 else np.inf
            for d in grid:
                cand = th.copy()
                cand[k] = DEFAULT[k] + d
                if not lo <= cand[k] <= hi:
                    continue
                s = _qwk_raters(_cut(pred, cand), raters)
                if s > best + 1e-9:
                    best, th = s, cand
    return th


def apply(pred, th):
    """경계 th가 1.5, 2.5, 3.5, 4.5로 가도록 단조 구간 선형 변환 (양 끝은 기울기 1로 연장)."""
    pred = np.asarray(pred, float)
    xs, ys = np.asarray(th, float), DEFAULT
    out = np.interp(pred, xs, ys)
    out = np.where(pred < xs[0], ys[0] + (pred - xs[0]), out)
    out = np.where(pred > xs[-1], ys[-1] + (pred - xs[-1]), out)
    return np.clip(out, 1, 5)


def cross_check(pred, raters, seed=0, n_splits=10):
    """val을 무작위로 반씩 나눠 한쪽에서 맞춘 경계를 다른 쪽에 적용: (보정 전 QWK, 보정 후 QWK) 평균."""
    raters = np.rint(np.asarray(raters, float))
    rng = np.random.default_rng(seed)
    before, after = [], []
    for _ in range(n_splits):
        idx = rng.permutation(len(pred))
        a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
        for fit_i, ev_i in ((a, b), (b, a)):
            th = fit(pred[fit_i], raters[fit_i])
            before.append(_qwk_raters(_cut(pred[ev_i], DEFAULT), raters[ev_i]))
            after.append(_qwk_raters(_cut(pred[ev_i], th), raters[ev_i]))
    return float(np.mean(before)), float(np.mean(after))
