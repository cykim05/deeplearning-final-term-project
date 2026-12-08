"""AES 모델. 인코더 하나 + 특성별 출력 헤드.

    encoder   bow          TimeEmbedding → 마스크 평균            (교재 4장: 맥락 벡터 평균)
              bilstm       TimeEmbedding → TimeBiLSTM → 마스크 평균  (교재 6장)
              bilstm_attn  TimeEmbedding → TimeBiLSTM → AttentionPool (교재 8장)
    head      mean         특성마다 점수 하나 (MSE, 목표 = 두 채점자 평균)
              soft         특성마다 1–5점 로짓 5개 (소프트 CE, 목표 = 채점자 분포). 예측 = 기대값
    feats     글 수준 수작업 특징 벡터를 풀링 결과 옆에 이어 붙인다 (aes/features.py, 선택)

traits에 특성 두 개를 주면 인코더를 공유하는 다중 과제 모델, 하나만 주면 단일 과제 모델이다.
"""
from __future__ import annotations

import math

from .layers import Affine, AttentionPool, Dropout, MaskedMeanPool, MSELoss, ReLU, SoftCrossEntropy
from .np import np
from .time_layers import TimeBiLSTM, TimeEmbedding

N_CLASSES = 5
SCORES = np.arange(1, N_CLASSES + 1)


def _xavier(rng, shape, dtype):
    return (rng.standard_normal(shape) * math.sqrt(2.0 / sum(shape[:2]))).astype(dtype)


class AESModel:
    def __init__(self, vocab_size, n_traits, encoder="bilstm_attn", head="mean", emb_dim=128,
                 hidden=128, mlp=128, dropout=0.2, n_feats=0, emb_init=None, emb_freeze=False,
                 trait_weights=None, seed=0, dtype="float32"):
        import numpy
        rng = numpy.random.default_rng(seed)
        self.encoder, self.head, self.n_traits, self.n_feats = encoder, head, n_traits, n_feats
        E = emb_init.astype(dtype) if emb_init is not None else (rng.standard_normal((vocab_size, emb_dim)) * 0.1).astype(dtype)
        E[0] = 0
        D = E.shape[1]
        self.emb = TimeEmbedding(np.asarray(E), freeze=emb_freeze)
        self.drop_in = Dropout(dropout)
        layers = [self.emb]
        if encoder == "bow":
            self.rnn, out_dim = None, D
        else:
            def lstm_params():
                Wx = _xavier(rng, (D, 4 * hidden), dtype)
                Wh = numpy.stack([numpy.linalg.qr(rng.standard_normal((hidden, hidden)))[0] for _ in range(4)], 1)
                b = numpy.zeros(4 * hidden, dtype)
                b[:hidden] = 1.0                           # 망각 게이트 편향 1 (Jozefowicz et al., 2015)
                return [np.asarray(Wx), np.asarray(Wh.reshape(hidden, 4 * hidden).astype(dtype)), np.asarray(b)]
            self.rnn = TimeBiLSTM(lstm_params(), lstm_params())
            layers.append(self.rnn)
            out_dim = 2 * hidden
        if encoder == "bilstm_attn":
            self.pool = AttentionPool(np.asarray((rng.standard_normal(out_dim) * 0.1).astype(dtype)))
        else:
            self.pool = MaskedMeanPool()
        layers.append(self.pool)
        k_out = n_traits * (N_CLASSES if head == "soft" else 1)
        self.fc1 = Affine(np.asarray(_xavier(rng, (out_dim + n_feats, mlp), dtype)), np.zeros(mlp, dtype=dtype))
        self.act, self.drop = ReLU(), Dropout(dropout)
        b2 = numpy.zeros(k_out, dtype)
        if head == "mean":
            b2[:] = 3.0                                    # 점수 중앙에서 시작
        self.fc2 = Affine(np.asarray(_xavier(rng, (mlp, k_out), dtype)), np.asarray(b2))
        layers += [self.fc1, self.fc2]
        self.loss = SoftCrossEntropy(trait_weights) if head == "soft" else MSELoss(trait_weights)
        self.params = [p for l in layers for p in l.params]
        self.grads = [g for l in layers for g in l.grads]
        # 편향과 임베딩에는 weight decay를 주지 않는다
        self.decay_mask = [p.ndim == 2 and p is not self.emb.params[0] for p in self.params]

    def set_train(self, flag: bool):
        self.drop_in.train = self.drop.train = flag

    # --- forward ---
    def _logits(self, ids, mask, feats=None):
        x = self.drop_in.forward(self.emb.forward(ids))
        hs = x if self.rnn is None else self.rnn.forward(x, mask)
        z = self.pool.forward(hs, mask)
        if self.n_feats:
            z = np.concatenate([z, feats], axis=1)
        h = self.drop.forward(self.act.forward(self.fc1.forward(z)))
        y = self.fc2.forward(h)
        return y.reshape(len(ids), self.n_traits, N_CLASSES) if self.head == "soft" else y

    def predict(self, ids, mask, feats=None):
        """(B, n_traits) 연속 점수 (1–5)."""
        y = self._logits(ids, mask, feats)
        if self.head == "soft":
            from .layers import softmax
            return (softmax(y, -1) * SCORES).sum(-1)
        return y

    def forward(self, ids, mask, target, feats=None):
        return self.loss.forward(self._logits(ids, mask, feats), target)

    def backward(self):
        d = self.loss.backward()
        if self.head == "soft":
            d = d.reshape(d.shape[0], -1)
        d = self.fc1.backward(self.act.backward(self.drop.backward(self.fc2.backward(d))))
        if self.n_feats:
            d = d[:, :-self.n_feats]
        dhs = self.pool.backward(d)
        dx = dhs if self.rnn is None else self.rnn.backward(dhs)
        self.emb.backward(self.drop_in.backward(dx))

    # --- 저장 ---
    def state(self):
        from .np import to_cpu
        return {f"p{i}": to_cpu(p) for i, p in enumerate(self.params)}

    def load_state(self, st):
        for i, p in enumerate(self.params):
            p[...] = np.asarray(st[f"p{i}"])
