"""학습 곡선: 단계 대표 모델의 에폭별 train 손실, val MSE, val QWK (seed 평균 ± 범위 음영).

어절 모델(S3–S6)은 최고 에폭이 모두 2다. 과적합(val MSE가 2에폭 뒤 오른다)인지, 학습률 문제(손실이 아직 내려가는 중)인지 본다.

    python analysis/learning_curves.py   → report/figures/learning_curves.pdf, results/tables/learning_curves.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.plot import setup, save  # noqa: E402

GROUPS = [
    ("s2_unit__unit-char", "S2 char BiLSTM"),
    ("s3_pool__encoder-bilstm", "S3 eojeol, mean pool"),
    ("s3_pool__encoder-bilstm_attn", "S3 eojeol, attention"),
    ("s3_reg__encoder-bilstm", "S3 eojeol, stronger reg."),
    ("s7_char", "S7 char + features"),
    ("s7_eojeol", "S7 eojeol + features"),
]


def load(prefix):
    hs = []
    for d in sorted((ROOT / "results" / "runs").glob(prefix + "__s*")):
        h = pd.read_csv(d / "history.csv")
        h["seed"] = d.name.rsplit("__s", 1)[1]
        h["val_mse"] = (h.val_mse_expression_2 + h.val_mse_content_2) / 2
        hs.append(h)
    return pd.concat(hs)


def main():
    plt = setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    rows = []
    for i, (prefix, label) in enumerate(GROUPS):
        h = load(prefix)
        g = h.groupby("epoch")
        n = g.size()
        keep = n[n == n.max()].index          # 모든 seed가 남아 있는 에폭만 (조기 종료 뒤는 그리지 않는다)
        for ax, col in zip(axes, ["loss", "val_mse", "val_qwk_mean"]):
            m, lo, hi = g[col].mean()[keep], g[col].min()[keep], g[col].max()[keep]
            ax.plot(m.index, m.values, label=label, color=f"C{i}", lw=1.2, ls="-" if "S7" in label else "--" if "S2" in label else ":")
            ax.fill_between(m.index, lo.values, hi.values, color=f"C{i}", alpha=0.15, lw=0)
        best = h.loc[h.groupby("seed").val_mse.idxmin()]
        rows.append({"group": prefix, "seeds": h.seed.nunique(), "epochs_run": round(h.groupby("seed").epoch.max().mean(), 1),
                     "min_val_mse_epoch": round(best.epoch.mean(), 1),
                     "loss_at_min": round(best.loss.mean(), 3), "final_loss": round(h.groupby("seed").loss.last().mean(), 3),
                     "val_mse_min": round(best.val_mse.mean(), 3), "val_mse_last": round(h.groupby("seed").val_mse.last().mean(), 3)})
    for ax, t in zip(axes, ["train loss", "val MSE (mean of traits)", "val QWK (official rounding)"]):
        ax.set_xlabel("epoch"); ax.set_title(t)
    axes[1].set_ylim(top=0.85)
    axes[2].legend(loc="lower right", frameon=False, fontsize=6)
    save(fig, "learning_curves")
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "learning_curves.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
