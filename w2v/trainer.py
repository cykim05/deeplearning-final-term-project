"""학습 루프와 옵티마이저.

교재 Trainer는 Adam으로 V×D 행렬 전체를 매 반복 갱신한다. 어휘가 수만 개면 CPU에서 매우 느리다.
여기서는 배치에서 쓴 행만 갱신한다.

- LazyAdam (기본): 교재와 같은 Adam이지만, 쓴 행의 모멘트만 갱신하고 행마다 따로 편향 보정을 한다.
- SGD: 원 word2vec(Mikolov et al., 2013)처럼 학습률을 선형으로 줄인다.

SGD는 학습 초반에 모든 단어 벡터가 거의 같은 방향을 가리키는 구간을 지난다(평균 코사인 0.99 이상).
gensim(C 구현)도 NSMC 1에폭 뒤에는 이 상태였다가 5에폭쯤 지나서야 빠져나온다.
Adam은 좌표마다 보폭을 맞춰서 이 구간을 금방 지나간다. 자세한 내용은 README의 "학습 중 벡터 붕괴"를 본다.
"""
from __future__ import annotations

import time

import numpy as np


def _dedup(idx, grad, D):
    """같은 행이 배치에 여러 번 나오면 기울기를 합친다 → (고유 행, 합친 기울기)."""
    idx = idx.reshape(-1)
    grad = grad.reshape(len(idx), D)
    uniq, inv = np.unique(idx, return_inverse=True)
    G = np.zeros((len(uniq), D), dtype=np.float32)
    np.add.at(G, inv, grad)
    return uniq, G


class SGD:
    def __init__(self, lr=0.025, decay=True, min_lr_ratio=1e-4):
        self.lr0, self.decay, self.min_lr = lr, decay, lr * min_lr_ratio

    def update(self, W, idx, grad, progress):
        lr = max(self.min_lr, self.lr0 * (1 - progress)) if self.decay else self.lr0
        np.add.at(W, idx.reshape(-1), (-lr * grad).reshape(-1, W.shape[1]).astype(W.dtype))
        return lr


class LazyAdam:
    """교재 common/optimizer.py의 Adam을 행 단위 희소 갱신으로 바꾼 것."""

    def __init__(self, lr=0.005, beta1=0.9, beta2=0.999, eps=1e-8, decay=True):
        self.lr0, self.b1, self.b2, self.eps, self.decay = lr, beta1, beta2, eps, decay
        self.state = {}

    def update(self, W, idx, grad, progress):
        lr = self.lr0 * max(1e-4, 1 - progress) if self.decay else self.lr0
        if id(W) not in self.state:
            self.state[id(W)] = (np.zeros_like(W), np.zeros_like(W), np.zeros(len(W), np.int64))
        m, v, t = self.state[id(W)]
        rows, G = _dedup(idx, grad, W.shape[1])
        t[rows] += 1
        m[rows] = self.b1 * m[rows] + (1 - self.b1) * G
        v[rows] = self.b2 * v[rows] + (1 - self.b2) * G * G
        mhat = m[rows] / (1 - self.b1 ** t[rows])[:, None]
        vhat = v[rows] / (1 - self.b2 ** t[rows])[:, None]
        W[rows] -= (lr * mhat / (np.sqrt(vhat) + self.eps)).astype(W.dtype)
        return lr


OPTIMIZERS = {"adam": LazyAdam, "sgd": SGD}


def subsample(ids: np.ndarray, counts: np.ndarray, t: float, rng) -> np.ndarray:
    """자주 나오는 단어 버리기 (Mikolov et al. 2013b). 원 word2vec C 코드와 같은 식이다."""
    if not t:
        return ids
    f = counts / counts.sum()
    keep = np.minimum(1.0, (np.sqrt(f / t) + 1) * t / f)
    return ids[rng.random(len(ids)) < keep[ids]]


def make_batch(stream: np.ndarray, pos: np.ndarray, window: int):
    """교재 create_contexts_target()을 배치 단위로: pos 위치의 (맥락, 타깃)."""
    offs = np.concatenate([np.arange(-window, 0), np.arange(1, window + 1)])
    return stream[pos[:, None] + offs[None, :]], stream[pos]


def anisotropy(W: np.ndarray, n: int = 1000) -> float:
    """가장 자주 나오는 n개 단어 벡터끼리의 평균 코사인. 1에 가까우면 벡터가 한 방향으로 붕괴한 것이다."""
    U = W[:n] / np.maximum(np.linalg.norm(W[:n], axis=1, keepdims=True), 1e-8)
    S = U @ U.T
    return float((S.sum() - np.trace(S)) / (len(U) * (len(U) - 1)))


class Trainer:
    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self.history = []   # (epoch, step, lr, loss, anisotropy)

    def fit(self, ids, counts, window=5, epochs=3, batch_size=512, sample=1e-4,
            seed=0, log_every=200, log=print):
        rng = np.random.default_rng(seed)
        est_per_epoch = len(subsample(ids, counts, sample, np.random.default_rng(seed)))
        total_steps = max(1, epochs * (est_per_epoch - 2 * window) // batch_size)
        step = 0
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            stream = subsample(ids, counts, sample, rng)     # 에폭마다 다시 뽑는다
            positions = rng.permutation(np.arange(window, len(stream) - window))
            run_loss, run_n = 0.0, 0
            for b in range(0, len(positions) - batch_size + 1, batch_size):
                contexts, target = make_batch(stream, positions[b:b + batch_size], window)
                run_loss += self.model.forward(contexts, target)
                run_n += 1
                progress = min(1.0, step / total_steps)
                for W, idx, grad in self.model.backward():
                    lr = self.optimizer.update(W, idx, grad, progress)
                step += 1
                if step % log_every == 0:
                    avg = run_loss / run_n
                    aniso = anisotropy(self.model.word_vecs)
                    self.history.append((epoch, step, lr, avg, aniso))
                    log(f"| epoch {epoch} | step {step}/{total_steps} | lr {lr:.5f} "
                        f"| loss {avg:.4f} | aniso {aniso:.3f} | {time.time() - t0:.0f}s")
                    run_loss, run_n = 0.0, 0
        return time.time() - t0
