"""모델 하나를 train으로 학습하고 val로 조기 종료한다 → results/runs/<name>/

    python train.py --config configs/bilstm_attn.yaml
    python train.py --config configs/bilstm_attn.yaml --set train.seed=1 --name bilstm_attn_s1
    AES_BACKEND=cupy python train.py --config ...      # GPU

남기는 것: config.yaml, meta.json, train.log, history.csv, val_pred.csv, metrics_val.json,
vocab.json, model.npz(.gitignore). test는 건드리지 않는다. test 예측은 predict.py로 따로 만든다.
"""
import json

from aes.config import limit_threads, load_config, run_dir

cfg, _ = load_config(description=__doc__)
limit_threads(cfg["train"].get("threads", 8))

import numpy  # noqa: E402
import pandas as pd  # noqa: E402

from aes import pipeline as P  # noqa: E402
from aes.data import targets_mean, targets_soft  # noqa: E402
from aes.models import AESModel  # noqa: E402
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
    vocab = Vocab.build(tr_tok, cfg["data"].get("min_count", 2), cfg["data"].get("max_vocab"))
    vocab.save(out / "vocab.json")
    tr_seq, va_seq = [vocab.encode(d) for d in tr_tok], [vocab.encode(d) for d in va_tok]
    y = targets_soft(train_df, traits) if m["head"] == "soft" else targets_mean(train_df, traits)
    feat, n_feats = P.feature_fn(cfg, train_df)
    E, hit = P.embedding_init(cfg, vocab)
    model = AESModel(len(vocab), len(traits), encoder=m["encoder"], head=m["head"],
                     emb_dim=m.get("emb_dim", 128), hidden=m.get("hidden", 128), mlp=m.get("mlp", 128),
                     dropout=m.get("dropout", 0.2), n_feats=n_feats, emb_init=E,
                     emb_freeze=m.get("emb_freeze", False), trait_weights=m.get("trait_weights"),
                     seed=cfg["train"]["seed"])
    n_params = int(sum(p.size for p in model.params))
    meta = write_run_meta(out, cfg, vocab_size=len(vocab), n_params=n_params, emb_init_coverage=round(hit, 4),
                          n_train=len(train_df), n_val=len(val_df))
    log(f"{cfg['name']}: unit={cfg['data']['unit']} vocab={len(vocab):,} params={n_params:,} "
        f"backend={meta['backend']} emb_init_coverage={hit:.3f}")
    history, best, pred = fit(model, tr_seq, y, va_seq, val_df, traits, cfg, log,
                              feat(train_df) if feat else None, feat(val_df) if feat else None)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    pd.DataFrame({"id": val_df.id, **{t: pred[:, j] for j, t in enumerate(traits)}}).to_csv(out / "val_pred.csv", index=False)
    best_row = max(history, key=lambda r: r["val_qwk_mean"])
    (out / "metrics_val.json").write_text(json.dumps(best_row, indent=1))
    numpy.savez_compressed(out / "model.npz", **model.state())
    log(f"best val QWK(mean of traits)={best:.4f} at epoch {best_row['epoch']}")


if __name__ == "__main__":
    main()
