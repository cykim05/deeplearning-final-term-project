"""인위적 오류 주입 (RQ1: 모델이 정말 어법을 보는가?).

두 채점자 모두 어법 5점을 준 val 글에 오류를 k개 넣고, 모델의 어법 예측 평균이 k에 따라 어떻게 바뀌는지 본다.
- spacing  : 어절 사이 공백 k개를 지운다 ("해야 한다" → "해야한다"; 데이터에서 가장 흔한 감점 사유)
- spelling : 흔한 맞춤법 오류 꼴로 k군데를 바꾼다 (됐→됬, 않→안, 었다→엇다 등)
내용은 그대로이므로 예측이 내려가면 모델이 표기 자체를 본다는 뜻이다. 구체성 예측의 변화도 같이 남긴다 (변하지 않아야 정상).
공백을 지우면 char/eojeol 모델의 구체성 예측도 내려간다. 두 특성이 인코더를 공유해서인지(얽힘) 보려고
같은 설정의 단일 과제(구체성만) 모델과 비교한다 (세 번째 패널).

    python analysis/inject.py --runs results/runs/s2_unit__* results/runs/s3_pool__encoder-bilstm__s* \
        results/runs/s5_single__content__s* results/runs/s5_single_char__content__s*
    → results/tables/inject.csv, report/figures/inject.pdf
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from aes import pipeline as P  # noqa: E402
from analysis.plot import save, setup  # noqa: E402

KS = [0, 1, 2, 4, 8, 12]
SPELLING = [("됐", "됬"), ("않", "안"), ("었다", "엇다"), ("했다", "햇다"), ("었", "엇"), ("돼", "되"), ("있", "잇"),
            ("는데", "는대"), ("거예요", "거에요"), ("몇", "몃"), ("게", "개"), ("왜", "외")]


def spacing(text, k, rng):
    gaps = [m.start() for m in re.finditer("(?<=[가-힣]) (?=[가-힣])", text)]   # 한글 어절 사이 공백만 (문장부호 뒤는 제외)
    drop = set(rng.choice(gaps, size=min(k, len(gaps)), replace=False).tolist()) if k else set()
    return "".join(c for i, c in enumerate(text) if i not in drop)


def spelling(text, k, rng):
    spots = [(m.start(), a, b) for a, b in SPELLING for m in re.finditer(a, text)]
    if not k or not spots:
        return text
    pick = sorted((spots[i] for i in rng.choice(len(spots), size=min(k, len(spots)), replace=False)), reverse=True)
    used = set()
    for pos, a, b in pick:                              # 뒤에서부터 바꿔 앞쪽 위치가 밀리지 않게
        if any(pos <= u < pos + len(a) for u in used):
            continue
        text = text[:pos] + b + text[pos + len(a):]
        used.add(pos)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", default=[])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--plot-only", action="store_true", help="results/tables/inject.csv에서 그림만 다시 그린다")
    args = ap.parse_args()
    if args.plot_only:
        return plot(pd.read_csv(ROOT / "results" / "tables" / "inject.csv"))
    va = pd.read_json(ROOT / "data" / "val.jsonl", lines=True)
    clean = va[va.expression_2_raters.apply(lambda r: min(r) == 5)].sample(n=args.n, random_state=0).reset_index(drop=True)
    rows = []
    for run_dir in args.runs:
        run = P.load_run(run_dir)
        traits = P.traits_of(run[0])
        for kind, fn in (("spacing", spacing), ("spelling", spelling)):
            for k in KS:
                rng = np.random.default_rng(k)
                df = clean.assign(text=[fn(t, k, rng) for t in clean.text], id=[f"{i}#{kind}{k}" for i in clean.id])
                pred = P.predict_df(run, df)
                rows.append({"run": Path(run_dir).name, "group": re.sub(r"__s\d+$", "", Path(run_dir).name), "unit": run[0]["data"]["unit"], "encoder": run[0]["model"]["encoder"],
                             "kind": kind, "k": k, **{f"pred_{t}": float(np.mean(pred[:, j])) for j, t in enumerate(traits)}})
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows).assign(n=len(clean))
    out.to_csv(ROOT / "results" / "tables" / "inject.csv", index=False)
    plot(out)


# S2의 BiLSTM 다섯 단위(seed 3개) + 글자 n-gram 가방(정규화 탐색 실행, seed 1개)
UNITS = {u: f"s2_unit__unit-{u}" for u in ["char", "jamo", "eojeol", "morph_all", "morph_content"]}
UNITS["cngram bag"] = "reg_cngram__token_dropout-0.5"
ENTANGLE = [("s2_unit__unit-char", "char, both traits", "C0", "-"), ("s5_single_char__content", "char, content only", "C0", "--"),
            ("s3_pool__encoder-bilstm", "eojeol, both traits", "C2", "-"), ("s5_single__content", "eojeol, content only", "C2", "--")]


def band(ax, g, col, **kw):
    """seed별 변화량(k=0 대비)의 평균 선과 최소–최대 음영."""
    d = g.assign(d=g[col] - g.groupby("run")[col].transform(lambda x: x[g.loc[x.index, "k"] == 0].iloc[0]))
    s = d.groupby("k").d
    ax.plot(s.mean().index, s.mean().values, marker="o", ms=2.5, **kw)
    ax.fill_between(s.mean().index, s.min().values, s.max().values, alpha=0.15, lw=0, color=kw.get("color"))


def plot(out):
    plt = setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    for ax, kind in zip(axes[:2], ("spacing", "spelling")):
        for i, (unit, grp) in enumerate(UNITS.items()):
            g = out[(out.kind == kind) & (out.group == grp)]
            if len(g):
                band(ax, g, "pred_expression_2", label=unit, color=f"C{i}")
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_title({"spacing": "Grammar: spaces removed", "spelling": "Grammar: misspellings (e.g. 됐→됬)"}[kind])
        ax.set_xlabel("injected errors per essay")
    axes[0].set_ylabel("Δ mean prediction")
    axes[1].sharey(axes[0])
    axes[1].legend(frameon=False, loc="lower left", fontsize=6)
    ax = axes[2]
    for grp, label, c, ls in ENTANGLE:
        g = out[(out.kind == "spacing") & (out.group == grp)]
        if len(g):
            band(ax, g, "pred_content_2", label=label, color=c, ls=ls)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_title("Specificity: spaces removed")
    ax.set_xlabel("injected errors per essay")
    ax.legend(frameon=False, loc="lower left", fontsize=6)
    save(fig, "inject")
    summary = (out[out.k.isin([0, 12])].groupby(["group", "kind", "k"])[["pred_expression_2", "pred_content_2"]].mean()
               .unstack("k"))
    for t in ("pred_expression_2", "pred_content_2"):
        summary[(t, "delta")] = summary[(t, 12)] - summary[(t, 0)]
    summary = summary.loc[:, [(t, "delta") for t in ("pred_expression_2", "pred_content_2")]].round(3)
    summary.columns = ["d_expression_k12", "d_content_k12"]
    summary.to_csv(ROOT / "results" / "tables" / "inject_summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
