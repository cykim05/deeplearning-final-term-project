"""수치 미분으로 직접 쓴 역전파를 확인한다 (교재 1장 기울기 확인과 같은 방법). float64, CPU."""
import numpy as np
import pytest

from aes.models import AESModel, DualAESModel


def numerical_check(model, loss_fn, rtol=1e-4, atol=1e-6, max_checks=40, seed=0):
    rng = np.random.default_rng(seed)
    loss_fn()
    model.backward()
    analytic = [g.copy() for g in model.grads]
    for p, g in zip(model.params, analytic):
        if p is model.emb.params[0] and model.emb.freeze:
            continue
        flat = p.reshape(-1)
        for k in rng.choice(flat.size, size=min(max_checks, flat.size), replace=False):
            old = flat[k]
            h = 1e-6
            flat[k] = old + h; lp = loss_fn()
            flat[k] = old - h; lm = loss_fn()
            flat[k] = old
            np.testing.assert_allclose(g.reshape(-1)[k], (lp - lm) / (2 * h), rtol=rtol, atol=atol)


@pytest.mark.parametrize("encoder", ["bow", "bilstm", "bilstm_attn"])
@pytest.mark.parametrize("head", ["mean", "soft"])
@pytest.mark.parametrize("n_feats", [0, 3])
def test_model_gradients(encoder, head, n_feats):
    rng = np.random.default_rng(1)
    V, B, T, K = 17, 3, 6, 2
    m = AESModel(V, K, encoder=encoder, head=head, emb_dim=5, hidden=4, mlp=6, dropout=0.0,
                 n_feats=n_feats, seed=0, dtype="float64")
    m.set_train(False)
    ids = rng.integers(2, V, (B, T)).astype(np.int32)
    mask = np.ones((B, T))
    mask[0, 4:] = 0; mask[1, 2:] = 0                       # 길이가 다른 글
    ids[mask == 0] = 0
    feats = rng.standard_normal((B, n_feats)) if n_feats else None
    if head == "soft":
        t = rng.random((B, K, 5)); t /= t.sum(-1, keepdims=True)
    else:
        t = rng.uniform(1, 5, (B, K))
    numerical_check(m, lambda: m.forward(ids, mask, t, feats))


def test_padding_invariance():
    """패딩을 더 붙여도 예측이 바뀌지 않아야 한다 (역방향 LSTM과 마스크 확인)."""
    rng = np.random.default_rng(0)
    m = AESModel(20, 2, encoder="bilstm_attn", emb_dim=5, hidden=4, mlp=6, dropout=0.0, dtype="float64")
    m.set_train(False)
    ids = rng.integers(2, 20, (2, 5)).astype(np.int32)
    mask = np.ones((2, 5))
    p1 = m.predict(ids, mask)
    ids2 = np.concatenate([ids, np.zeros((2, 7), np.int32)], 1)
    mask2 = np.concatenate([mask, np.zeros((2, 7))], 1)
    np.testing.assert_allclose(p1, m.predict(ids2, mask2), rtol=1e-10)


@pytest.mark.parametrize("head", ["mean", "soft"])
def test_prompt_attention_gradients(head):
    """지시문 조건 어텐션: 임베딩 기울기가 글과 지시문 두 쓰임에서 모두 들어오는지까지 확인."""
    rng = np.random.default_rng(2)
    V, B, T, P, K = 17, 3, 6, 4, 2
    m = AESModel(V, K, encoder="bilstm_attn", head=head, emb_dim=5, hidden=4, mlp=6, dropout=0.0,
                 prompt_attn=True, seed=0, dtype="float64")
    m.set_train(False)
    ids = rng.integers(2, V, (B, T)).astype(np.int32)
    mask = np.ones((B, T)); mask[0, 3:] = 0
    ids[mask == 0] = 0
    pids = rng.integers(2, V, (B, P)).astype(np.int32)
    pmask = np.ones((B, P)); pmask[1, 2:] = 0
    pids[pmask == 0] = 0
    if head == "soft":
        t = rng.random((B, K, 5)); t /= t.sum(-1, keepdims=True)
    else:
        t = rng.uniform(1, 5, (B, K))
    numerical_check(m, lambda: m.forward(ids, mask, t, None, pids, pmask))


def test_state_is_a_snapshot():
    """조기 종료가 저장한 최고 에폭 가중치가 이후 학습으로 바뀌지 않아야 한다 (numpy 백엔드에서 뷰를 돌려주면 깨진다)."""
    m = AESModel(10, 2, encoder="bilstm", emb_dim=4, hidden=3, mlp=5, dtype="float64")
    st = m.state()
    before = {k: v.copy() for k, v in st.items()}
    for p in m.params:
        p += 1.0
    for k in st:
        np.testing.assert_array_equal(st[k], before[k])


@pytest.mark.parametrize("route", ["shared", "routed"])
@pytest.mark.parametrize("n_feats", [0, 3])
def test_dual_unit_gradients(route, n_feats):
    """이중 단위 모델: 두 갈래(길이가 다른 두 토큰열)와 두 헤드 구성 모두."""
    rng = np.random.default_rng(2)
    B = 3
    m = DualAESModel([13, 11], 2, route=route, emb_dim=4, hidden=3, mlp=5, dropout=0.0, n_feats=n_feats,
                     seed=0, dtype="float64")
    m.set_train(False)
    ids, masks = [], []
    for V, T in ((13, 7), (11, 4)):
        i = rng.integers(2, V, (B, T)).astype(np.int32)
        k = np.ones((B, T)); k[0, T - 2:] = 0; k[2, 1:] = 0
        i[k == 0] = 0
        ids.append(i); masks.append(k)
    feats = rng.standard_normal((B, n_feats)) if n_feats else None
    t = rng.uniform(1, 5, (B, 2))
    numerical_check(m, lambda: m.forward(tuple(ids), tuple(masks), t, feats))
