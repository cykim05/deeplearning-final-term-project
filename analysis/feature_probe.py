"""수작업 특징 하나(또는 묶음 하나)만으로 val QWK가 얼마나 나오나 (Ridge, train으로 학습). RQ1·RQ2, H4의 근거.

    python analysis/feature_probe.py   → results/tables/feature_probe.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aes import decode  # noqa: E402
from aes import features as F  # noqa: E402
from evaluate import TRAITS, score  # noqa: E402

GROUPS = ["surface", "repetition", "keyword", "spelling", "specific"]


def names(g):
    if g in F.KIWI_COLUMNS:
        return F.KIWI_COLUMNS[g]
    return {"surface": ["log_chars", "log_sents", "chars_per_sent", "eojeol_ttr", "dup_sent", "n_digits"],
            "repetition": ["dup_trigram", "max_sent_overlap"], "keyword": ["keyword_cov", "prompt_bigram"]}[g]


def probe(Xtr, Xva, tr, va):
    s = StandardScaler().fit(Xtr)
    pred = pd.DataFrame({"id": va.id, **{t: np.clip(Ridge(1.0).fit(s.transform(Xtr), tr[t]).predict(s.transform(Xva)), 1, 5)
                                         for t in TRAITS}})
    sc = score(va, pred)
    out = {f"qwk_{t}": round(sc[t]["qwk"], 4) for t in TRAITS}
    # 반올림 QWK는 예측이 평균에 몰려 0이 되기 쉬우므로, 경계를 다시 맞춘 split-half QWK도 낸다 (다른 모델과 같은 기준)
    for t in TRAITS:
        r = np.array(va[t + "_raters"].tolist(), float)
        out[f"cal_qwk_{t}"] = round(decode.cross_check(pred[t].to_numpy(float), r, n_splits=3)[1], 4)
    if Xtr.shape[1] == 1 and Xva[:, 0].std() > 0:   # 특징 하나: 순위 상관도 같이 본다
        out.update({f"spearman_{t}": round(spearmanr(Xva[:, 0], va[t])[0], 4) for t in TRAITS})
    return out


def main_table_only():
    table(pd.read_csv("results/tables/feature_probe.csv"))


def main():
    tr, va = pd.read_json("data/train.jsonl", lines=True), pd.read_json("data/val.jsonl", lines=True)
    rows = []
    for g in GROUPS:
        Xtr, Xva = F.compute(tr, [g]), F.compute(va, [g])
        rows.append({"group": g, "feature": "(all)", **probe(Xtr, Xva, tr, va)})
        for j, n in enumerate(names(g)):
            rows.append({"group": g, "feature": n, **probe(Xtr[:, [j]], Xva[:, [j]], tr, va)})
    rows.append({"group": "all", "feature": "(all)", **probe(F.compute(tr, GROUPS), F.compute(va, GROUPS), tr, va)})
    out = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/tables/feature_probe.csv", index=False)
    print(out.to_string(index=False))
    table(out)


def table(out):
    """보고서 부록 표: 묶음별 보정 QWK와, 특징별 Spearman·보정 QWK."""
    tex = ["\\begin{tabular}{llrrrr}", "\\toprule",
           " & & \\multicolumn{2}{c}{Spearman $\\rho$} & \\multicolumn{2}{c}{calibrated QWK} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", "Group & Feature & \\expr{} & \\cont{} & \\expr{} & \\cont{} \\\\", "\\midrule"]
    fmt = lambda v: "--" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    for g in GROUPS + ["all"]:
        rows = out[out.group == g]
        for _, r in rows.iterrows():
            name = "\\emph{all features of the group}" if r.feature == "(all)" else "\\texttt{" + r.feature.replace("_", "\\_") + "}"
            tex.append(f"{g if r.feature == '(all)' else ''} & {name} & {fmt(r.get('spearman_expression_2'))} & "
                       f"{fmt(r.get('spearman_content_2'))} & {fmt(r.cal_qwk_expression_2)} & {fmt(r.cal_qwk_content_2)} \\\\")
        tex.append("\\midrule" if g != "all" else "")
    tex += ["\\bottomrule", "\\end{tabular}"]
    Path("report/tables").mkdir(parents=True, exist_ok=True)
    Path("report/tables/feature_probe.tex").write_text("\n".join(x for x in tex if x) + "\n")


if __name__ == "__main__":
    main_table_only() if "--table-only" in sys.argv else main()
