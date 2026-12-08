"""결과를 모아 표와 그림을 만든다.

    python report.py collect        # results/runs/*/ → results/runs.csv (실행마다 한 줄: 설정 + 최고 val 지표)
    python report.py summarize --prefix s2_unit --by data.unit   # seed 묶음 평균 ± 표준편차
    python report.py final          # results/test/*.json → report/tables/main_results.tex, results/tables/main_results.md

collect는 실행마다 임계값 보정 후 val QWK(val_cal_qwk_*)도 낸다: val을 반으로 나눠 한쪽에서 맞춘 경계를
다른 쪽에 적용한 값의 평균이라 val 과적합이 섞이지 않는다 (aes/decode.py cross_check). 결과는 실행 폴더의
metrics_cal.json에 저장해 두고 다시 쓴다.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
import yaml

from aes import decode
from aes.config import ROOT

RUNS = ROOT / "results" / "runs"


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
    return out


TRAITS = ["expression_2", "content_2"]
_VAL = None


def val_gold():
    global _VAL
    if _VAL is None:
        _VAL = pd.read_json(ROOT / "data" / "val.jsonl", lines=True).set_index("id")
    return _VAL


def calibrated(pred: pd.DataFrame, cache=None) -> dict:
    """val 예측 → 반씩 나눈 교차 확인으로 잰 보정 후 QWK (특성별 + 평균)."""
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    gold = val_gold().loc[pred.id]
    out = {}
    for t in TRAITS:
        if t in pred:
            r = np.array(gold[t + "_raters"].tolist(), float)
            out[f"val_cal_qwk_{t}"] = round(decode.cross_check(pred[t].to_numpy(float), r, n_splits=3)[1], 4)
    vals = list(out.values())
    out["val_cal_qwk_mean"] = round(float(np.mean(vals)), 4) if len(vals) == len(TRAITS) else None
    if cache is not None:
        cache.write_text(json.dumps(out))
    return out


def collect():
    rows = []
    for d in sorted(RUNS.glob("*/")):
        m, c = d / "metrics_val.json", d / "config.yaml"
        if not (m.exists() and c.exists()):
            continue
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        cal = calibrated(pd.read_csv(d / "val_pred.csv"), d / "metrics_cal.json")
        rows.append({"run": d.name, **json.loads(m.read_text()), **cal,
                     **flatten(yaml.safe_load(c.read_text(encoding="utf-8"))),
                     "n_params": meta.get("n_params"), "commit": ((meta.get("git") or {}).get("commit") or "")[:7],
                     "dirty": (meta.get("git") or {}).get("dirty")})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "runs.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} runs -> {out}")
    if len(df):
        cols = [c for c in ("run", "val_qwk_expression_2", "val_qwk_content_2", "val_qwk_mean", "val_cal_qwk_expression_2",
                            "val_cal_qwk_content_2", "val_cal_qwk_mean", "epoch") if c in df]
        print(df.sort_values("val_cal_qwk_mean", ascending=False)[cols].head(30).round(3).to_string(index=False))


def reference():
    """공식 기준선의 val 예측(baseline.py 출력 runs/baseline/*_val.csv)에도 같은 지표를 낸다 → results/tables/val_reference.csv"""
    from evaluate import score
    rows = []
    for name in ("constant", "surface", "tfidf"):
        pred = pd.read_csv(ROOT / "runs" / "baseline" / f"{name}_val.csv")
        sc = score(val_gold().loc[pred.id].reset_index(), pred)
        raw = {f"val_qwk_{t}": round(sc[t]["qwk"], 4) for t in TRAITS}
        raw["val_qwk_mean"] = round(float(np.mean(list(raw.values()))), 4)
        rows.append({"model": name, **raw, **calibrated(pred)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "val_reference.csv", index=False)
    print(df.to_string(index=False))


def summarize(prefix: str, by: list[str]):
    """같은 구성(by 열이 같은)의 seed들을 묶어 평균 ± 표준편차 → results/tables/<prefix>.csv"""
    df = pd.read_csv(ROOT / "results" / "runs.csv")
    df = df[df.run.str.startswith(prefix + "__")]
    metrics = [c for c in df if c.startswith(("val_qwk_", "val_cal_qwk_", "val_mse_"))] + ["epoch"]
    g = df.groupby(by, dropna=False)[metrics]
    out = g.mean().round(4).add_suffix("_mean").join(g.std().round(4).add_suffix("_std")).join(g.size().rename("seeds"))
    out = out.sort_values("val_cal_qwk_mean_mean", ascending=False)
    path = ROOT / "results" / "tables" / f"{prefix}.csv"
    out.to_csv(path)
    show = [c for c in out if c.endswith("_mean") and "qwk" in c and "mse" not in c] + ["seeds"]
    print(out[show].to_string())


# 주 결과 표의 행 순서와 이름 (results/test/<key>.json). 없는 것은 건너뛴다.
FINAL_ROWS = [
    ("constant", "Constant (train mean)", "base"),
    ("surface", "Surface features + Ridge", "base"),
    ("tfidf", "Char tf-idf + Ridge (official)", "base"),
    ("tfidf_cal", "\\quad + calibrated boundaries$^\\dagger$", "base"),
    ("s1_bow_w2v", "Ch.4: bag of morphemes, word2vec init$^\\dagger$", "ours"),
    ("s2_char", "Ch.6: char BiLSTM$^\\dagger$", "ours"),
    ("s4_eojeol_feat", "Ch.6: eojeol BiLSTM + Kiwi features$^\\dagger$", "ours"),
    ("final_raw", "Final ensemble, official rounding", "final"),
    ("final", "\\quad + calibrated boundaries$^\\dagger$", "final"),
    ("human", "Human (rater 1 vs rater 2)", "human"),
]


def final():
    """results/test/*.json (evaluate.py --json 출력) → 과제 형식의 주 결과 표 (특성 × all/seen/unseen의 qwk[CI], mse)."""
    rows = []
    human = None
    for key, label, kind in FINAL_ROWS:
        path = ROOT / "results" / "test" / f"{key}.json"
        if key == "human" or not path.exists():
            continue
        res = json.loads(path.read_text())
        human = res
        rows.append((key, label, kind, res))
    if human is not None:
        rows.append(("human", FINAL_ROWS[-1][1], "human", {sub: {t: {"qwk": human[sub][t]["human"]} for t in TRAITS}
                                                           for sub in human}))
    subs = ["all", "seen", "unseen"]
    md_all = []
    for t in TRAITS:
        best = {sub: max(r[3][sub][t]["qwk"] for r in rows if r[2] != "human") for sub in subs}
        tex = ["\\begin{tabular}{l" + "rr" * 3 + "}", "\\toprule",
               " & \\multicolumn{2}{c}{all (4,000)} & \\multicolumn{2}{c}{seen (3,550)} & \\multicolumn{2}{c}{unseen (450)} \\\\",
               "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
               "Model" + " & QWK [95\\% CI] & MSE" * 3 + " \\\\", "\\midrule"]
        md = [f"**{t}**", "", "| Model | all QWK [95% CI] | MSE | seen QWK [95% CI] | MSE | unseen QWK [95% CI] | MSE |",
              "|---|---|---|---|---|---|---|"]
        prev = None
        for key, label, kind, res in rows:
            if prev is not None and kind != prev:
                tex.append("\\midrule")
            prev = kind
            cells, mcells = [], []
            for sub in subs:
                m = res[sub][t]
                q = f"{m['qwk']:.3f}"
                if kind != "human" and abs(m["qwk"] - best[sub]) < 5e-4:
                    q = f"\\textbf{{{q}}}"
                ci = f" {{\\scriptsize[{m['qwk_lo']:.3f}, {m['qwk_hi']:.3f}]}}" if "qwk_lo" in m else ""
                cells += [q + ci, f"{m['mse']:.3f}" if "mse" in m else "--"]
                mci = f" [{m['qwk_lo']:.3f}, {m['qwk_hi']:.3f}]" if "qwk_lo" in m else ""
                mq = f"**{m['qwk']:.3f}**" if kind == "final" and key == "final" else f"{m['qwk']:.3f}"
                mcells += [mq + mci, f"{m['mse']:.3f}" if "mse" in m else "–"]
            row = label + " & " + " & ".join(cells) + " \\\\"
            tex.append(("\\rowcolor{black!6}" if kind in ("base", "human") else "") + row)
            mlabel = label.replace("\\quad ", "↳ ").replace("$^\\dagger$", "†")
            md.append(f"| {mlabel} | " + " | ".join(mcells) + " |")
        tex += ["\\bottomrule", "\\end{tabular}"]
        (ROOT / "report" / "tables").mkdir(parents=True, exist_ok=True)
        (ROOT / "report" / "tables" / f"main_results_{t}.tex").write_text("\n".join(tex) + "\n")
        md_all += md + [""]
    md_all.append("† 점수 경계를 val에서만 맞춘 것 (test는 보지 않음). 나머지는 공식 반올림 `floor(x+0.5)`.")
    (ROOT / "results" / "tables" / "main_results.md").write_text("\n".join(md_all) + "\n")
    readme = ROOT / "README.md"                          # README의 표도 같은 파일에서 (손으로 옮기지 않는다)
    a, b = "<!-- main-results:start -->", "<!-- main-results:end -->"
    text = readme.read_text(encoding="utf-8")
    if a in text and b in text:
        head, rest = text.split(a, 1)
        readme.write_text(head + a + "\n" + "\n".join(md_all) + "\n" + b + rest.split(b, 1)[1], encoding="utf-8")
    print("\n".join(md_all))


# 저장된 결과(results/)만 읽어 그림·표를 다시 만드는 스크립트들 (모델을 다시 돌리는 것은 빠져 있다:
# 오류 주입·feature probe는 저장된 표에서 그림만, paired bootstrap·앙상블 선택은 README의 명령으로 따로)
FIGURES = [
    ["analysis/eda.py"], ["analysis/unit_interaction.py"], ["analysis/inject.py", "--plot-only"], ["analysis/gaming.py", "--plot-only"], ["analysis/error_cases.py"],
    ["analysis/noise.py", "--models", "final", "tfidf_cal"], ["analysis/ablation_table.py"], ["analysis/stages.py"],
    ["analysis/learning_curves.py"], ["analysis/test_tables.py"], ["analysis/test_figures.py"], ["analysis/calibration.py"],
    ["analysis/length_prompt.py"], ["analysis/tfidf_terms.py"], ["analysis/feature_probe.py", "--table-only"],
    ["analysis/compute_stats.py"], ["analysis/abstract_length.py"], ["analysis/check_numbers.py"], ["analysis/check_figures.py"],
]


def figures():
    import subprocess
    for cmd in FIGURES:
        print("$ python", " ".join(cmd), flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("collect")
    sub.add_parser("reference")
    sub.add_parser("final")
    sub.add_parser("figures")
    sp = sub.add_parser("summarize")
    sp.add_argument("--prefix", required=True)
    sp.add_argument("--by", nargs="+", required=True)
    args = ap.parse_args()
    if args.cmd == "summarize":
        summarize(args.prefix, args.by)
    else:
        {"collect": collect, "reference": reference, "final": final, "figures": figures}[args.cmd]()


if __name__ == "__main__":
    main()
