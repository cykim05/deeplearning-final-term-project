"""학습한 실행으로 예측 CSV를 만든다 → results/runs/<name>/pred_<split>.csv

    python predict.py --run results/runs/bilstm_attn --split test

test 예측은 모델 선택이 끝난 뒤(final_eval 단계)에만 만든다.
"""
import argparse
from pathlib import Path

import numpy
import pandas as pd

from aes import pipeline as P


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    run = P.load_run(args.run)
    cfg = run[0]
    df = P.load(cfg, args.split)
    pred = P.predict_df(run, df, P.tokens_for(cfg, args.split, df))
    out = args.run / f"pred_{args.split}.csv"
    pd.DataFrame({"id": df.id, **{t: numpy.clip(pred[:, j], 1, 5) for j, t in enumerate(P.traits_of(cfg))}}).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
