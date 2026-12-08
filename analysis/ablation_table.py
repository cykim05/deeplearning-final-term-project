"""단계별 ablation 표 (보정 후 val QWK, split-half; seed 평균 ± 표준편차) → report/tables/ablation.tex, results/tables/ablation.csv

    python report.py collect && python analysis/ablation_table.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# (단계, 교재 장, 설명, 실행 이름 접두사)
ROWS = [
    ("S1", "4", "bag of morphemes, random init", "s1_bow__emb_init-null"),
    ("S1", "4", "\\quad + Part 1 word2vec init (fine-tuned)", "s1_bow__emb_init-w2v"),
    ("S1", "4", "\\quad + Part 1 word2vec init (frozen)", "s1_bow__emb_init-w2vfrozen"),
    ("S2", "6", "BiLSTM, jamo", "s2_unit__unit-jamo"),
    ("S2", "6", "BiLSTM, char", "s2_unit__unit-char"),
    ("S2", "6", "BiLSTM, eojeol", "s2_unit__unit-eojeol"),
    ("S2", "6", "BiLSTM, morph (all)", "s2_unit__unit-morph_all"),
    ("S2", "6", "BiLSTM, morph (content)", "s2_unit__unit-morph_content"),
    ("S3", "6", "eojeol BiLSTM, mean pooling (base for S3--S5)", "s3_pool__encoder-bilstm"),
    ("S3", "8", "\\quad attention pooling", "s3_pool__encoder-bilstm_attn"),
    ("S3", "6", "\\quad mean pooling, stronger regularisation$^\\ddagger$", "s3_reg__encoder-bilstm"),
    ("S3", "8", "\\quad attention pooling, stronger regularisation$^\\ddagger$", "s3_reg__encoder-bilstm_attn"),
    ("S3", "8", "char BiLSTM, attention pooling (cf.\\ S2 char)", "s3_attn__unit-char"),
    ("S4", "--", "\\quad + spelling features (Kiwi)", "s4_feat__spelling"),
    ("S4", "--", "\\quad + specificity features", "s4_feat__specific"),
    ("S4", "--", "\\quad + keyword coverage", "s4_feat__keyword"),
    ("S4", "--", "\\quad + all features", "s4_feat__all"),
    ("S5", "--", "\\quad soft-label head", "s5_soft"),
    ("S5", "--", "\\quad single-task, \\expr{} only", "s5_single__expression"),
    ("S5", "--", "\\quad single-task, \\cont{} only", "s5_single__content"),
    ("S5", "6", "char BiLSTM, single-task \\cont{} only (cf.\\ S2 char)", "s5_single_char__content"),
    ("S6", "8", "attention, 6 prompts held out", "s6_prompt__prompt_attn-false"),
    ("S6", "8", "\\quad prompt-conditioned attention", "s6_prompt__prompt_attn-true"),
    ("S7", "6", "char BiLSTM + all features (30 ep.)", "s7_char"),
    ("S7", "6", "eojeol BiLSTM + all features", "s7_eojeol"),
    ("S7", "4,6", "morph BiLSTM + word2vec + all features", "s7_morph"),
    ("S7", "4", "char n-gram bag + all features", "s7_cngram"),
    ("S8", "6", "char + eojeol two-stream BiLSTM + all features, shared head", "s8_dual__route-shared"),
    ("S8", "6", "\\quad routed: char $\\to$ \\expr{}, eojeol $\\to$ \\cont{} (1 seed)", "s8_dual__route-routed"),
]
TRAITS = ["expression_2", "content_2"]


def main():
    df = pd.read_csv(ROOT / "results" / "runs.csv")
    df["grp"] = df.run.str.replace(r"__s\d+$", "", regex=True)
    ref = pd.read_csv(ROOT / "results" / "tables" / "val_reference.csv").set_index("model").loc["tfidf"]
    out, tex = [], ["\\begin{tabular}{llccr}", "\\toprule",
                    "Step & Ch. & Configuration & \\expr{} & \\cont{} \\\\", "\\midrule",
                    f"S0 & -- & char tf-idf + Ridge, calibrated & {ref['val_cal_qwk_expression_2']:.3f} & {ref['val_cal_qwk_content_2']:.3f} \\\\",
                    "\\midrule"]
    prev = "S0"
    for step, ch, label, prefix in ROWS:
        g = df[df.grp == prefix]
        cells = []
        rec = {"step": step, "chapter": ch, "config": label, "prefix": prefix, "seeds": len(g)}
        for t in TRAITS:
            v = g[f"val_cal_qwk_{t}"].dropna()
            rec[f"{t}_mean"], rec[f"{t}_std"] = (round(v.mean(), 4), round(v.std(), 4)) if len(v) else (None, None)
            sd = f"{{\\scriptsize$\\pm${v.std():.3f}}}" if len(v) > 1 else ""
            cells.append(f"{v.mean():.3f}{sd}" if len(v) else "--")
        out.append(rec)
        if step != prev:
            tex.append("\\midrule")
        prev = step
        tex.append(f"{step} & {ch} & {label} & {cells[0]} & {cells[1]} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "report" / "tables" / "ablation.tex").write_text("\n".join(tex) + "\n")
    pd.DataFrame(out).to_csv(ROOT / "results" / "tables" / "ablation.csv", index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
