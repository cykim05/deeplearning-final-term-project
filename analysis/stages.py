"""단계별 계단 그림: 교재 순서대로 모델을 키울 때 보정 val QWK가 어떻게 바뀌나 (특성별 두 패널).

점 = seed 하나, 막대 = seed 평균. 점선 = 같은 보정을 한 tf-idf, 위쪽 회색 = 채점자 간 일치(val).
행 정의는 analysis/ablation_table.py의 ROWS와 같다.

    python report.py collect && python analysis/stages.py   → report/figures/stages.pdf
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis.plot import save, setup  # noqa: E402

STEPS = [  # (x축 이름, 실행 접두사); 장 번호는 캡션에
    ("S1 bag of morphemes", "s1_bow__emb_init-null"),
    ("S1 + word2vec init", "s1_bow__emb_init-w2v"),
    ("S2 BiLSTM, morph", "s2_unit__unit-morph_all"),
    ("S2 BiLSTM, eojeol", "s2_unit__unit-eojeol"),
    ("S2 BiLSTM, char", "s2_unit__unit-char"),
    ("S3 eojeol + attention", "s3_pool__encoder-bilstm_attn"),
    ("S4 eojeol + features", "s4_feat__all"),
    ("S5 eojeol, soft head", "s5_soft"),
    ("S7 char + features", "s7_char"),
    ("S7 eojeol + features", "s7_eojeol"),
]


def main():
    df = pd.read_csv(ROOT / "results" / "runs.csv")
    df["grp"] = df.run.str.replace(r"__s\d+$", "", regex=True)
    ref = pd.read_csv(ROOT / "results" / "tables" / "val_reference.csv").set_index("model")
    ens = pd.read_json(ROOT / "results" / "ensembles" / "final" / "metrics_val.json", typ="series")
    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=False)
    for ax, t, c, name in zip(axes, ["expression_2", "content_2"], ["C0", "C1"], ["Grammar", "Specificity"]):
        col = f"val_cal_qwk_{t}"
        for i, (_, prefix) in enumerate(STEPS):
            v = df.loc[df.grp == prefix, col].dropna()
            ax.bar(i, v.mean(), color=c, alpha=0.35, width=0.7)
            ax.scatter([i] * len(v), v, s=6, color=c, zorder=3)
        x = len(STEPS)
        final = ens.get(f"val_cal_qwk_{t}", None)
        if final is not None:
            ax.bar(x, final, color=c, width=0.7)
        ax.axhline(ref.loc["tfidf", col], color="k", ls="--", lw=0.8, label="char tf-idf + calibration")
        ax.set_xticks(range(len(STEPS) + 1), [s for s, _ in STEPS] + ["final ensemble"], fontsize=6, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_title(name)
        ax.set_ylabel("calibrated val QWK")
        lo = df.loc[df.grp.isin([p for _, p in STEPS]), col].min()
        ax.set_ylim(lo - 0.05, None)
        ax.legend(frameon=False, loc="upper left", fontsize=6)
    save(fig, "stages")


if __name__ == "__main__":
    main()
