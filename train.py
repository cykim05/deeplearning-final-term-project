"""모델 하나를 train으로 학습하고 val로 조기 종료한다 → results/runs/<name>/

    python train.py --config configs/bilstm_attn.yaml
    python train.py --config configs/bilstm_attn.yaml --set train.seed=1 --name bilstm_attn_s1
    AES_BACKEND=cupy python train.py --config ...      # GPU

남기는 것: config.yaml, meta.json, train.log, history.csv, val_pred.csv, metrics_val.json,
vocab.json, model.npz(.gitignore). test는 건드리지 않는다. test 예측은 predict.py로 따로 만든다.

data.unit_b를 주면 같은 글을 그 단위로도 토큰화해 이중 단위 모델(aes.models.DualAESModel)을 학습한다
(model.route = shared | routed, 둘째 갈래 어휘는 vocab_b.json).

data.holdout_prompts = [P03, ...]를 주면 그 지시문의 train 글을 통째로 학습에서 빼고 '가짜 unseen' 집합으로 따로 잰다
(holdout_pred.csv, metrics_holdout.json). 처음 보는 지시문에 대한 일반화를 test를 보지 않고 비교하기 위해서다.
선택(조기 종료)은 여전히 val로 한다.
"""
import json

from aes.config import limit_threads, load_config, run_dir

cfg, _ = load_config(description=__doc__)
limit_threads(cfg["train"].get("threads", 8))

import numpy  # noqa: E402
import pandas as pd  # noqa: E402

from aes import pipeline as P  # noqa: E402
from aes.data import targets_mean, targets_soft  # noqa: E402
from aes.trainer import fit  # noqa: E402
from aes.utils import Logger, set_seed, write_run_meta  # noqa: E402
from aes.vocab import Vocab  # noqa: E402


def main():
    out = run_dir(cfg)
    log = Logger(out / "train.log")
    set_seed(cfg["train"]["seed"])
    traits, m = P.traits_of(cfg), cfg["model"]
    train_df, val_df = P.load(cfg, "train"), P.load(cfg, "val")
    tr_tok, va_tok = P.tokens_for(cfg, "train", train_df), P.tokens_for(cfg, "val", val_df)
    unit_b = cfg["data"].get("unit_b")
    if unit_b:
        trb_tok, vab_tok = P.tokens_for(cfg, "train", train_df, unit_b), P.tokens_for(cfg, "val", val_df, unit_b)
    hold = cfg["data"].get("holdout_prompts") or []
    if hold and unit_b:
        raise ValueError("data.holdout_prompts와 data.unit_b는 같이 쓰지 않는다")
    if hold:
        is_h = train_df.prompt_id.isin(hold).to_numpy()
        ho_df, ho_tok = train_df[is_h].reset_index(drop=True), [t for t, h in zip(tr_tok, is_h) if h]
        train_df, tr_tok = train_df[~is_h].reset_index(drop=True), [t for t, h in zip(tr_tok, is_h) if not h]
    vocab = Vocab.build(tr_tok, cfg["data"].get("min_count", 2), cfg["data"].get("max_vocab"))
    vocab.save(out / "vocab.json")
    tr_seq, va_seq = [vocab.encode(d) for d in tr_tok], [vocab.encode(d) for d in va_tok]
    vocab_b = None
    if unit_b:
        vocab_b = Vocab.build(trb_tok, cfg["data"].get("min_count", 2), cfg["data"].get("max_vocab"))
        vocab_b.save(out / "vocab_b.json")
        tr_seq = (tr_seq, [vocab_b.encode(d) for d in trb_tok])
        va_seq = (va_seq, [vocab_b.encode(d) for d in vab_tok])
    y = targets_soft(train_df, traits) if m["head"] == "soft" else targets_mean(train_df, traits)
    feat, n_feats = P.feature_fn(cfg, train_df)
    E, hit = P.embedding_init(cfg, vocab)
    model = P.build_model(cfg, vocab, n_feats, vocab_b, emb_init=E)
    n_params = int(sum(p.size for p in model.params))
    meta = write_run_meta(out, cfg, vocab_size=len(vocab), n_params=n_params, emb_init_coverage=round(hit, 4),
                          n_train=len(train_df), n_val=len(val_df))
    log(f"{cfg['name']}: unit={cfg['data']['unit']}{'+' + unit_b if unit_b else ''} vocab={len(vocab):,} params={n_params:,} "
        f"backend={meta['backend']} emb_init_coverage={hit:.3f}")
    history, best_epoch, pred = fit(model, tr_seq, y, va_seq, val_df, traits, cfg, log,
                              feat(train_df) if feat else None, feat(val_df) if feat else None,
                              None if unit_b else P.prompt_seqs(cfg, train_df, vocab),
                              None if unit_b else P.prompt_seqs(cfg, val_df, vocab))
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    pd.DataFrame({"id": val_df.id, **{t: pred[:, j] for j, t in enumerate(traits)}}).to_csv(out / "val_pred.csv", index=False)
    best_row = history[best_epoch - 1]
    (out / "metrics_val.json").write_text(json.dumps(best_row, indent=1))
    numpy.savez_compressed(out / "model.npz", **model.state())
    if hold:
        from aes.trainer import predict, val_scores
        hp = predict(model, [vocab.encode(d) for d in ho_tok], feat(ho_df) if feat else None,
                     max_len=cfg["train"].get("max_len"), pseqs=P.prompt_seqs(cfg, ho_df, vocab))
        pd.DataFrame({"id": ho_df.id, **{t: hp[:, j] for j, t in enumerate(traits)}}).to_csv(out / "holdout_pred.csv", index=False)
        sc = val_scores(ho_df, hp, traits)
        (out / "metrics_holdout.json").write_text(json.dumps({f"holdout_qwk_{t}": sc[t]["qwk"] for t in traits}, indent=1))
        log("holdout " + " ".join(f"{t}={sc[t]['qwk']:.4f}" for t in traits))
    log(f"best val QWK(mean of traits)={best_row['val_qwk_mean']:.4f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
