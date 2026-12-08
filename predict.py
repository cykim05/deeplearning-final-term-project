"""학습한 실행으로 예측 CSV를 만든다 → results/runs/<name>/pred_<split>.csv

    python predict.py --run results/runs/bilstm_attn --split test

test 예측은 모델 선택이 끝난 뒤(final_eval 단계)에만 만든다.
"""
import argparse
from pathlib import Path

import numpy
import pandas as pd

from aes import pipeline as P
from aes.config import read_yaml
from aes.models import AESModel
from aes.trainer import predict
from aes.vocab import Vocab


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    cfg = read_yaml(args.run / "config.yaml")
    traits, m = P.traits_of(cfg), cfg["model"]
    df = P.load(cfg, args.split)
    vocab = Vocab.load(args.run / "vocab.json")
    seqs = [vocab.encode(d) for d in P.tokens_for(cfg, args.split, df)]
    feat, n_feats = P.feature_fn(cfg, P.load(cfg, "train"))
    model = AESModel(len(vocab), len(traits), encoder=m["encoder"], head=m["head"],
                     emb_dim=m.get("emb_dim", 128), hidden=m.get("hidden", 128), mlp=m.get("mlp", 128),
                     dropout=0.0, n_feats=n_feats, prompt_attn=m.get("prompt_attn", False))
    model.load_state(numpy.load(args.run / "model.npz"))
    pred = predict(model, seqs, feat(df) if feat else None, max_len=cfg["train"].get("max_len"),
                   pseqs=P.prompt_seqs(cfg, df, vocab))
    out = args.run / f"pred_{args.split}.csv"
    pd.DataFrame({"id": df.id, **{t: numpy.clip(pred[:, j], 1, 5) for j, t in enumerate(traits)}}).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
