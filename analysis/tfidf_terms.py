"""tf-idf 기준선은 무엇으로 구체성을 맞히나 (RQ2): Ridge 계수가 가장 큰/작은 문자 n-gram.

baseline.py와 같은 설정(char_wb 1–3-gram, min_df 5, sublinear tf, Ridge α=3)을 train에 다시 맞춘다.
2글자 이상 n-gram만 보이고, 같은 n-gram의 부분 문자열은 겹치지 않게 앞쪽 것만 남긴다.

    python analysis/tfidf_terms.py   → results/tables/tfidf_terms.csv, report/tables/tfidf_terms.tex
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
TRAITS = ["expression_2", "content_2"]
K = 15


def top(terms, coef, sign, k):
    out = []
    for i in np.argsort(sign * coef)[::-1]:
        g = terms[i].strip()
        if len(g) < 2 or any(g in o or o in g for o, _ in out):
            continue
        out.append((g, coef[i]))
        if len(out) == k:
            break
    return out


def main():
    tr = pd.read_json(ROOT / "data" / "train.jsonl", lines=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5, sublinear_tf=True, max_features=200_000)
    X = vec.fit_transform(tr.text)
    terms = vec.get_feature_names_out()
    rows = []
    for t in TRAITS:
        coef = Ridge(alpha=3.0).fit(X, tr[t]).coef_
        for direction, sign in (("higher", 1), ("lower", -1)):
            for rank, (g, c) in enumerate(top(terms, coef, sign, K), 1):
                rows.append({"trait": t, "direction": direction, "rank": rank, "ngram": g, "coef": round(float(c), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "tfidf_terms.csv", index=False)
    cols = [out[(out.trait == t) & (out.direction == d)].ngram.tolist() for t in TRAITS for d in ("higher", "lower")]
    esc = lambda g: g.replace("%", "\\%")  # noqa: E731
    tex = ["\\begin{tabular}{rllll}", "\\toprule", " & \\multicolumn{2}{c}{\\expr{}} & \\multicolumn{2}{c}{\\cont{}} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", " & raises & lowers & raises & lowers \\\\", "\\midrule"]
    tex += [f"{i + 1} & " + " & ".join(esc(c[i]) for c in cols) + " \\\\" for i in range(K)]
    tex += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "report" / "tables" / "tfidf_terms.tex").write_text("\n".join(tex) + "\n")
    for t in TRAITS:
        for dr in ("higher", "lower"):
            print(t, dr, " ".join(out[(out.trait == t) & (out.direction == dr)].ngram))


if __name__ == "__main__":
    main()
