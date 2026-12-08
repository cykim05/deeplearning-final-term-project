"""실행 수와 학습 시간을 센다 (보고서 Compute 문단용) → results/tables/compute.csv

학습 시간은 각 실행 history.csv의 에폭별 초(sec)를 더한 값이다. 여러 실행이 GPU 하나를 나눠 썼으므로
'GPU 시간'이 아니라 '실행별 학습 시간의 합'이다.

    python analysis/compute_stats.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    rows = []
    for d in sorted((ROOT / "results" / "runs").glob("*/")):
        h = d / "history.csv"
        if h.exists() and (d / "metrics_val.json").exists():
            hist = pd.read_csv(h)
            rows.append({"run": d.name, "stage": d.name.split("__")[0], "epochs": len(hist), "train_hours": hist.sec.sum() / 3600})
    df = pd.DataFrame(rows)
    by = df.groupby("stage").agg(runs=("run", "size"), epochs=("epochs", "sum"), train_hours=("train_hours", "sum")).round(2)
    by.loc["total"] = [len(df), df.epochs.sum(), round(df.train_hours.sum(), 2)]
    by.to_csv(ROOT / "results" / "tables" / "compute.csv")
    print(by.to_string())


if __name__ == "__main__":
    main()
