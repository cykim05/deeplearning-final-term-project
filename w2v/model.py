"""교재 4.3의 CBOW와 SkipGram (네거티브 샘플링 버전).

W_in(입력 측 가중치)을 단어 벡터로 쓴다. 교재와 같다.
"""
from __future__ import annotations

import numpy as np

from .layers import Embedding, NegativeSamplingLoss


def init_weights(vocab_size: int, hidden_size: int, seed: int = 0):
    """원 word2vec 초기화: W_in은 U(-0.5/D, 0.5/D), W_out은 0.
    (교재는 0.01 * randn을 쓴다. 큰 어휘에서는 W_out을 0으로 두는 편이 초반 학습이 안정적이다.)
    """
    rng = np.random.default_rng(seed)
    W_in = ((rng.random((vocab_size, hidden_size)) - 0.5) / hidden_size).astype(np.float32)
    W_out = np.zeros((vocab_size, hidden_size), dtype=np.float32)
    return W_in, W_out


class CBOW:
    """맥락 2*window개 단어 벡터의 평균으로 가운데 단어를 맞힌다."""

    def __init__(self, vocab_size, hidden_size, counts, sample_size=5, power=0.75, seed=0):
        self.W_in, self.W_out = init_weights(vocab_size, hidden_size, seed)
        self.in_layer = Embedding(self.W_in)
        self.ns_loss = NegativeSamplingLoss(self.W_out, counts, sample_size, power, seed + 1)
        self.params = [self.W_in, self.W_out]
        self.word_vecs = self.W_in

    def forward(self, contexts, target):             # contexts (B, C), target (B,)
        self.n_ctx = contexts.shape[1]
        h = self.in_layer.forward(contexts).mean(axis=1)
        return self.ns_loss.forward(h, target)

    def backward(self):
        dh, (out_idx, dW_out) = self.ns_loss.backward()
        dctx = np.broadcast_to((dh / self.n_ctx)[:, None, :],
                               (dh.shape[0], self.n_ctx, dh.shape[1]))
        in_idx, dW_in = self.in_layer.backward(dctx)
        # 희소 기울기: [(갱신할 가중치, 행 번호, 그 행의 기울기), ...]
        return [(self.W_in, in_idx, dW_in), (self.W_out, out_idx, dW_out)]


class SkipGram:
    """가운데 단어 하나로 맥락 단어 2*window개를 각각 맞힌다 (교재 4.3.4)."""

    def __init__(self, vocab_size, hidden_size, counts, sample_size=5, power=0.75, seed=0):
        self.W_in, self.W_out = init_weights(vocab_size, hidden_size, seed)
        self.in_layer = Embedding(self.W_in)
        self.ns_loss = NegativeSamplingLoss(self.W_out, counts, sample_size, power, seed + 1)
        self.params = [self.W_in, self.W_out]
        self.word_vecs = self.W_in

    def forward(self, contexts, target):
        B, C = contexts.shape
        self.shape = (B, C)
        h = self.in_layer.forward(np.repeat(target, C))  # (B*C, D): 맥락 하나당 한 쌍
        # 교재는 맥락마다 손실을 더한다. 여기서는 쌍을 펼쳐 평균을 낸 뒤 C를 곱해 같은 값을 만든다.
        return C * self.ns_loss.forward(h, contexts.reshape(-1))

    def backward(self):
        dh, (out_idx, dW_out) = self.ns_loss.backward()
        in_idx, dW_in = self.in_layer.backward(dh)
        return [(self.W_in, in_idx, dW_in), (self.W_out, out_idx, dW_out)]


MODELS = {"cbow": CBOW, "skipgram": SkipGram}
