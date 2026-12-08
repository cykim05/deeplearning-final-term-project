"""점수 경계 보정 그림 (val, 최종 앙상블).

회귀(MSE)로 학습한 예측은 평균 쪽으로 몰린다. 그래서 공식 반올림(x.5 경계)에서는 양 끝 점수가 거의 나오지 않는다.
(a) 정답(두 채점자 평균), 보정 전 예측, 보정 후 예측의 분포, (b) val에서 맞춘 단조 구간 선형 변환.

    python analysis/calibration.py   → report/figures/calibration.pdf
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aes import decode  # noqa: E402
from analysis.plot import save, setup  # noqa: E402

TRAITS = {"expression_2": ("Grammar", "C0"), "content_2": ("Specificity", "C1")}


def main():
    va = pd.read_json(ROOT / "data" / "val.jsonl", lines=True).set_index("id")
    raw = pd.read_csv(ROOT / "results" / "ensembles" / "final" / "val_pred_raw.csv").set_index("id").loc[va.index]
    th = json.loads((ROOT / "results" / "ensembles" / "final" / "thresholds.json").read_text())
    plt = setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    bins = np.arange(0.75, 5.5, 0.25)
    for ax, (t, (name, c)) in zip(axes[:2], TRAITS.items()):
        ax.hist(va[t], bins=bins, color="0.8", label="raters' mean")
        ax.hist(raw[t], bins=bins, histtype="step", color=c, ls="--", lw=1.1, label="prediction")
        ax.hist(decode.apply(raw[t], th[t]), bins=bins, histtype="step", color=c, lw=1.4, label="calibrated")
        for b in (1.5, 2.5, 3.5, 4.5):
            ax.axvline(b, color="0.6", lw=0.4, ls=":")
        ax.set_title(f"{name} (val)")
        ax.set_xlabel("score"); ax.set_ylabel("essays")
        ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax = axes[2]
    x = np.linspace(1, 5, 200)
    for t, (name, c) in TRAITS.items():
        ax.plot(x, decode.apply(x, th[t]), color=c, lw=1.2, label=name)
        ax.scatter(th[t], [1.5, 2.5, 3.5, 4.5], color=c, s=8, zorder=3)
    ax.plot([1, 5], [1, 5], color="0.6", lw=0.6, ls=":", label="identity")
    ax.set_xlabel("model prediction"); ax.set_ylabel("calibrated prediction")
    ax.set_title("Fitted map (dots: boundaries)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    save(fig, "calibration")


if __name__ == "__main__":
    main()
