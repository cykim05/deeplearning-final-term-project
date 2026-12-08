"""그림: 입력 단위 × 특성 (S2, BiLSTM, seed 3개 평균 ± 표준편차, 보정 후 val QWK). H1의 근거.

    python analysis/unit_interaction.py   (먼저 python report.py summarize --prefix s2_unit --by data.unit)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.plot import COLORS, save, setup  # noqa: E402

ORDER = ["jamo", "char", "eojeol", "morph_all", "morph_content"]
LABEL = {"jamo": "jamo", "char": "char", "eojeol": "eojeol", "morph_all": "morph\n(all)", "morph_content": "morph\n(content)"}


def main():
    df = pd.read_csv(ROOT / "results" / "tables" / "s2_unit.csv").set_index("data.unit").loc[ORDER]
    ref = pd.read_csv(ROOT / "results" / "tables" / "val_reference.csv").set_index("model").loc["tfidf"]
    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.1))
    x = np.arange(len(ORDER))
    for ax, t, c, title in zip(axes, ["expression_2", "content_2"], COLORS,
                               ["Grammar (expression_2)", "Specificity (content_2)"]):
        m, s = df[f"val_cal_qwk_{t}_mean"], df[f"val_cal_qwk_{t}_std"]
        ax.errorbar(x, m, yerr=s, color=c, marker="o", ms=4, capsize=2, lw=1.2)
        ax.axhline(ref[f"val_cal_qwk_{t}"], color="0.5", ls="--", lw=0.8)
        ax.text(len(ORDER) - 0.6, ref[f"val_cal_qwk_{t}"], "tf-idf", va="bottom", ha="right", fontsize=6.5, color="0.4")
        ax.set_xticks(x, [LABEL[u] for u in ORDER])
        ax.set_title(title)
        ax.set_xlabel("input unit (fine → coarse)")
    axes[0].set_ylabel("val QWK (calibrated)")
    save(fig, "unit_interaction")


if __name__ == "__main__":
    main()
