"""학습 루프: 길이 버킷 배치, AdamW, 기울기 클리핑, val QWK로 조기 종료."""
from __future__ import annotations

import time

import numpy
import pandas as pd

from .np import np, to_cpu, to_gpu
from .optimizer import AdamW, clip_grads
from .vocab import length_buckets, pad_batch


def predict(model, seqs, feats=None, batch_size=64, max_len=None):
    model.set_train(False)
    out = numpy.zeros((len(seqs), model.n_traits), numpy.float32)
    order = numpy.argsort([len(s) for s in seqs])
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size]
        ids, mask = pad_batch([seqs[i] for i in idx], max_len)
        f = to_gpu(feats[idx]) if feats is not None else None
        out[idx] = to_cpu(model.predict(to_gpu(ids), to_gpu(mask), f))
    return out


def val_scores(val_df, pred, traits):
    """공식 evaluate.score로 val QWK·MSE를 잰다 (val에는 unseen 열이 없다)."""
    from evaluate import score
    p = pd.DataFrame({"id": val_df.id, **{t: numpy.clip(pred[:, j], 1, 5) for j, t in enumerate(traits)}})
    return score(val_df[val_df.columns.intersection(["id", *traits, *[t + "_raters" for t in traits]])], p)


def fit(model, train_seqs, train_y, val_seqs, val_df, traits, cfg, log, train_feats=None, val_feats=None):
    t = cfg["train"]
    rng = numpy.random.default_rng(t["seed"])
    opt = AdamW(lr=t["lr"], weight_decay=t.get("weight_decay", 0.0))
    lengths = [min(len(s), t.get("max_len") or 10 ** 9) for s in train_seqs]
    steps_per_epoch = (len(train_seqs) + t["batch_size"] - 1) // t["batch_size"]
    total, warm = steps_per_epoch * t["epochs"], int(steps_per_epoch * t.get("warmup_epochs", 0.5))
    best, best_state, bad, history, step = -1e9, None, 0, [], 0
    for epoch in range(1, t["epochs"] + 1):
        model.set_train(True)
        t0, losses, gnorms = time.time(), [], []
        for idx in length_buckets(lengths, t["batch_size"], rng):
            ids, mask = pad_batch([train_seqs[i] for i in idx], t.get("max_len"))
            f = to_gpu(train_feats[idx]) if train_feats is not None else None
            # 선형 warmup 뒤 코사인 감소
            lr = t["lr"] * (step / max(warm, 1) if step < warm else 0.5 * (1 + numpy.cos(numpy.pi * (step - warm) / max(total - warm, 1))))
            losses.append(model.forward(to_gpu(ids), to_gpu(mask), to_gpu(train_y[idx]), f))
            model.backward()
            gnorms.append(clip_grads(model.grads, t.get("clip", 5.0)))
            opt.update(model.params, model.grads, model.decay_mask, lr=lr)
            step += 1
        pred = predict(model, val_seqs, val_feats, max_len=t.get("max_len"))
        sc = val_scores(val_df, pred, traits)
        qwk = float(numpy.mean([sc[x]["qwk"] for x in traits]))
        row = {"epoch": epoch, "loss": float(numpy.mean(losses)), "grad_norm": float(numpy.median(gnorms)),
               "lr": lr, "sec": round(time.time() - t0, 1), "val_qwk_mean": qwk,
               **{f"val_{k}_{x}": sc[x][k] for x in traits for k in ("qwk", "mse")}}
        history.append(row)
        log(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if qwk > best + t.get("min_delta", 1e-4):
            best, best_state, bad, best_pred = qwk, model.state(), 0, pred
        else:
            bad += 1
            if bad >= t.get("patience", 4):
                log(f"조기 종료: {t.get('patience', 4)} 에폭 동안 val QWK가 늘지 않음")
                break
    model.load_state(best_state)
    return history, best, best_pred
