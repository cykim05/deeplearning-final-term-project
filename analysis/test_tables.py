"""test 분석 결과를 보고서 표로: paired bootstrap(최종 − 비교 모델), 채점자 불일치 글.

    python analysis/test_tables.py   (먼저 analysis/paired_bootstrap.py, analysis/noise.py)
    → report/tables/paired.tex, report/tables/noise.tex
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NAMES = {"tfidf": "tf-idf (official)", "tfidf_cal": "tf-idf + calibration", "s4_eojeol_feat": "eojeol BiLSTM + features"}


def paired():
    df = pd.read_csv(ROOT / "results" / "tables" / "paired_bootstrap.csv")
    df = df[df.a == "final"]
    tex = ["\\begin{tabular}{lccc}", "\\toprule", "Final $-$ \\dots & all & seen & unseen \\\\", "\\midrule"]
    for t, lab in (("expression_2", "\\expr{}"), ("content_2", "\\cont{}")):
        tex.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        for b in NAMES:
            g = df[(df.b == b) & (df.trait == t)].set_index("subset")
            cells = [f"{g.loc[s, 'diff']:+.3f} {{\\scriptsize[{g.loc[s, 'lo']:+.3f}, {g.loc[s, 'hi']:+.3f}]}}" for s in ("all", "seen", "unseen")]
            tex.append(f"\\quad {NAMES[b]} & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "report" / "tables" / "paired.tex").write_text("\n".join(tex) + "\n")


def noise():
    df = pd.read_csv(ROOT / "results" / "tables" / "noise.csv")
    names = {"final": "Final", "tfidf_cal": "tf-idf + calibration", "rater1_vs_rater2": "Rater 1 vs rater 2"}
    tex = ["\\begin{tabular}{llrcc}", "\\toprule", "Trait & Model & Essays & QWK & Within raters' range \\\\", "\\midrule"]
    for t, lab in (("expression_2", "\\expr{}"), ("content_2", "\\cont{}")):
        for grp in ("agree", "disagree"):
            for m in names:
                r = df[(df.trait == t) & (df.group == grp) & (df.model == m)].iloc[0]
                within = "--" if m == "rater1_vs_rater2" else f"{r.within_raters:.3f}"
                tex.append(f"{lab if (grp, m) == ('agree', 'final') else ''} & {names[m]} ({'raters agree' if grp == 'agree' else 'raters disagree'}) & {r.n:,} & {r.qwk:.3f} & {within} \\\\")
        tex.append("\\midrule" if t == "expression_2" else "")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "report" / "tables" / "noise.tex").write_text("\n".join(x for x in tex if x) + "\n")


if __name__ == "__main__":
    paired()
    noise()
