"""AES 모델. 인코더 하나 + 특성별 출력 헤드.

    encoder   bow          TimeEmbedding → 마스크 평균            (교재 4장: 맥락 벡터 평균)
              bilstm       TimeEmbedding → TimeBiLSTM → 마스크 평균  (교재 6장)
              bilstm_attn  TimeEmbedding → TimeBiLSTM → AttentionPool (교재 8장)
    prompt_attn  bilstm_attn의 질의 벡터를 지시문 벡터로 조건화 (PromptAttentionPool). 지시문·핵심어 토큰 임베딩 평균을
                 글 임베딩과 같은 행렬로 만든다 (임베딩 기울기는 두 쓰임을 더한다)
    head      mean         특성마다 점수 하나 (MSE, 목표 = 두 채점자 평균)
              soft         특성마다 1–5점 로짓 5개 (소프트 CE, 목표 = 채점자 분포). 예측 = 기대값
    feats     글 수준 수작업 특징 벡터를 풀링 결과 옆에 이어 붙인다 (aes/features.py, 선택)

traits에 특성 두 개를 주면 인코더를 공유하는 다중 과제 모델, 하나만 주면 단일 과제 모델이다.
"""
from __future__ import annotations

import math

from .layers import (Affine, AttentionPool, Dropout, MaskedMeanPool, MSELoss, PromptAttentionPool, ReLU,
                     SoftCrossEntropy)
from .np import np
from .time_layers import TimeBiLSTM, TimeEmbedding

N_CLASSES = 5
SCORES = np.arange(1, N_CLASSES + 1)


def _xavier(rng, shape, dtype):
    return (rng.standard_normal(shape) * math.sqrt(2.0 / sum(shape[:2]))).astype(dtype)


class AESModel:
    def __init__(self, vocab_size, n_traits, encoder="bilstm_attn", head="mean", emb_dim=128,
                 hidden=128, mlp=128, dropout=0.2, n_feats=0, emb_init=None, emb_freeze=False,
                 trait_weights=None, prompt_attn=False, seed=0, dtype="float32"):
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
        self.prompt_attn = prompt_attn
        if prompt_attn:
            if encoder != "bilstm_attn":
                raise ValueError("prompt_attn은 encoder=bilstm_attn과 함께 쓴다")
            self.pool = PromptAttentionPool(np.asarray((rng.standard_normal(out_dim) * 0.1).astype(dtype)),
                                            np.asarray((rng.standard_normal((D, out_dim)) * 0.1).astype(dtype)))
        elif encoder == "bilstm_attn":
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
    def _prompt_vec(self, pids, pmask):
        """지시문 토큰 임베딩의 마스크 평균 (B, D)."""
        self._pcache = (pids, pmask, pmask.sum(axis=1, keepdims=True))
        E = self.emb.params[0]
        return (E[pids] * pmask[:, :, None]).sum(axis=1) / self._pcache[2]

    def _logits(self, ids, mask, feats=None, pids=None, pmask=None):
        x = self.drop_in.forward(self.emb.forward(ids))
        hs = x if self.rnn is None else self.rnn.forward(x, mask)
        if self.prompt_attn:
            z = self.pool.forward(hs, mask, self._prompt_vec(pids, pmask))
        else:
            z = self.pool.forward(hs, mask)
        if self.n_feats:
            z = np.concatenate([z, feats], axis=1)
        h = self.drop.forward(self.act.forward(self.fc1.forward(z)))
        y = self.fc2.forward(h)
        return y.reshape(len(ids), self.n_traits, N_CLASSES) if self.head == "soft" else y

    def predict(self, ids, mask, feats=None, pids=None, pmask=None):
        """(B, n_traits) 연속 점수 (1–5)."""
        y = self._logits(ids, mask, feats, pids, pmask)
        if self.head == "soft":
            from .layers import softmax
            return (softmax(y, -1) * SCORES).sum(-1)
        return y

    def forward(self, ids, mask, target, feats=None, pids=None, pmask=None):
        return self.loss.forward(self._logits(ids, mask, feats, pids, pmask), target)

    def backward(self):
        d = self.loss.backward()
        if self.head == "soft":
            d = d.reshape(d.shape[0], -1)
        d = self.fc1.backward(self.act.backward(self.drop.backward(self.fc2.backward(d))))
        if self.n_feats:
            d = d[:, :-self.n_feats]
        if self.prompt_attn:
            dhs, dp = self.pool.backward(d)
        else:
            dhs = self.pool.backward(d)
        dx = dhs if self.rnn is None else self.rnn.backward(dhs)
        self.emb.backward(self.drop_in.backward(dx))
        if self.prompt_attn and not self.emb.freeze:
            pids, pmask, n = self._pcache
            dE = (dp / n)[:, None, :] * pmask[:, :, None]
            np.add.at(self.emb.grads[0], pids.reshape(-1), dE.reshape(-1, dE.shape[-1]))

    # --- 저장 ---
    def state(self):
        from .np import to_cpu
        return {f"p{i}": to_cpu(p).copy() for i, p in enumerate(self.params)}   # numpy 백엔드에서도 복사본

    def load_state(self, st):
        for i, p in enumerate(self.params):
            p[...] = np.asarray(st[f"p{i}"])


class _Tower:
    """이중 단위 모델의 한 갈래: TimeEmbedding → (드롭아웃) → TimeBiLSTM → 마스크 평균."""

    def __init__(self, vocab_size, emb_dim, hidden, dropout, rng, dtype):
        import numpy
        E = (rng.standard_normal((vocab_size, emb_dim)) * 0.1).astype(dtype)
        E[0] = 0
        self.emb, self.drop_in = TimeEmbedding(np.asarray(E)), Dropout(dropout)

        def lstm_params():
            Wx = _xavier(rng, (emb_dim, 4 * hidden), dtype)
            Wh = numpy.stack([numpy.linalg.qr(rng.standard_normal((hidden, hidden)))[0] for _ in range(4)], 1)
            b = numpy.zeros(4 * hidden, dtype)
            b[:hidden] = 1.0
            return [np.asarray(Wx), np.asarray(Wh.reshape(hidden, 4 * hidden).astype(dtype)), np.asarray(b)]
        self.rnn, self.pool = TimeBiLSTM(lstm_params(), lstm_params()), MaskedMeanPool()
        self.layers, self.out_dim = [self.emb, self.rnn, self.pool], 2 * hidden

    def forward(self, ids, mask):
        return self.pool.forward(self.rnn.forward(self.drop_in.forward(self.emb.forward(ids)), mask), mask)

    def backward(self, dz):
        self.emb.backward(self.drop_in.backward(self.rnn.backward(self.pool.backward(dz))))


class DualAESModel:
    """이중 단위 모델: 글자 갈래와 단어(어절) 갈래를 한 모델로 함께 학습한다.

    단위 × 특성 교차(어법은 글자에, 구체성은 단어에)를 모델 구조로 옮긴 것이다. 입력은 같은 글의 두 토큰열.
        route = shared  두 갈래의 풀링 벡터(+ 특징)를 이어 붙여 MLP 하나가 두 특성을 낸다 (어느 갈래를 쓸지 학습)
        route = routed  특성 j의 헤드는 갈래 j만 본다 (traits 순서 = [expression_2, content_2] → [글자, 단어])
    헤드는 mean(MSE)만. forward/predict의 ids, mask는 (갈래 a, 갈래 b) 튜플이다.
    """

    def __init__(self, vocab_sizes, n_traits=2, route="shared", emb_dim=128, hidden=128, mlp=128, dropout=0.2,
                 n_feats=0, trait_weights=None, seed=0, dtype="float32", **_):
        import numpy
        if route == "routed" and n_traits != 2:
            raise ValueError("route=routed는 특성 두 개(글자 → 어법, 단어 → 구체성)에만 쓴다")
        rng = numpy.random.default_rng(seed)
        self.head, self.n_traits, self.n_feats, self.route = "mean", n_traits, n_feats, route
        self.towers = [_Tower(v, emb_dim, hidden, dropout, rng, dtype) for v in vocab_sizes]
        self.act, self.drop = ReLU(), Dropout(dropout)
        layers = [l for tw in self.towers for l in tw.layers]

        def head(in_dim, k):
            fc1 = Affine(np.asarray(_xavier(rng, (in_dim + n_feats, mlp), dtype)), np.zeros(mlp, dtype=dtype))
            fc2 = Affine(np.asarray(_xavier(rng, (mlp, k), dtype)), np.asarray(numpy.full(k, 3.0, dtype)))
            return fc1, fc2
        if route == "shared":
            self.heads = [head(sum(tw.out_dim for tw in self.towers), n_traits)]
        else:
            self.heads = [head(tw.out_dim, 1) for tw in self.towers]
            self.acts = [ReLU() for _ in self.heads]
            self.drops = [Dropout(dropout) for _ in self.heads]
        layers += [l for h in self.heads for l in h]
        self.loss = MSELoss(trait_weights)
        self.params = [p for l in layers for p in l.params]
        self.grads = [g for l in layers for g in l.grads]
        embs = {id(tw.emb.params[0]) for tw in self.towers}
        self.decay_mask = [p.ndim == 2 and id(p) not in embs for p in self.params]

    @property
    def emb(self):
        return self.towers[0].emb

    def set_train(self, flag: bool):
        for tw in self.towers:
            tw.drop_in.train = flag
        self.drop.train = flag
        for d in getattr(self, "drops", []):
            d.train = flag

    def _y(self, ids, mask, feats=None):
        zs = [tw.forward(i, m) for tw, i, m in zip(self.towers, ids, mask)]
        cat = (lambda z: np.concatenate([z, feats], axis=1)) if self.n_feats else (lambda z: z)
        if self.route == "shared":
            fc1, fc2 = self.heads[0]
            return fc2.forward(self.drop.forward(self.act.forward(fc1.forward(cat(np.concatenate(zs, axis=1))))))
        return np.concatenate([fc2.forward(d.forward(a.forward(fc1.forward(cat(z)))))
                               for (fc1, fc2), a, d, z in zip(self.heads, self.acts, self.drops, zs)], axis=1)

    def predict(self, ids, mask, feats=None, pids=None, pmask=None):
        return self._y(ids, mask, feats)

    def forward(self, ids, mask, target, feats=None, pids=None, pmask=None):
        return self.loss.forward(self._y(ids, mask, feats), target)

    def backward(self):
        dy = self.loss.backward()
        strip = (lambda d: d[:, :-self.n_feats]) if self.n_feats else (lambda d: d)
        if self.route == "shared":
            fc1, fc2 = self.heads[0]
            dz = strip(fc1.backward(self.act.backward(self.drop.backward(fc2.backward(dy)))))
            sizes = numpy_cumsum([tw.out_dim for tw in self.towers])
            dzs = [dz[:, a:b] for a, b in zip([0] + sizes[:-1], sizes)]
        else:
            dzs = [strip(fc1.backward(a.backward(d.backward(fc2.backward(dy[:, j:j + 1])))))
                   for j, ((fc1, fc2), a, d) in enumerate(zip(self.heads, self.acts, self.drops))]
        for tw, dz in zip(self.towers, dzs):
            tw.backward(dz)

    state = AESModel.state
    load_state = AESModel.load_state


def numpy_cumsum(xs):
    out, s = [], 0
    for x in xs:
        s += x
        out.append(s)
    return out
