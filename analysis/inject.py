"""인위적 오류 주입 (RQ1: 모델이 정말 어법을 보는가?).

두 채점자 모두 어법 5점을 준 val 글에 오류를 k개 넣고, 모델의 어법 예측 평균이 k에 따라 어떻게 바뀌는지 본다.
- spacing  : 어절 사이 공백 k개를 지운다 ("해야 한다" → "해야한다"; 데이터에서 가장 흔한 감점 사유)
- spelling : 흔한 맞춤법 오류 꼴로 k군데를 바꾼다 (됐→됬, 않→안, 었다→엇다 등)
내용은 그대로이므로 예측이 내려가면 모델이 표기 자체를 본다는 뜻이다. 구체성 예측의 변화도 같이 남긴다 (변하지 않아야 정상).

    python analysis/inject.py --runs results/runs/A results/runs/B ...   → results/tables/inject.csv, report/figures/inject.pdf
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
                rows.append({"run": Path(run_dir).name, "unit": run[0]["data"]["unit"], "encoder": run[0]["model"]["encoder"],
                             "kind": kind, "k": k, **{f"pred_{t}": float(np.mean(pred[:, j])) for j, t in enumerate(traits)}})
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "inject.csv", index=False)
    plot(out)


def plot(out):
    plt = setup()
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.0), sharey=True)
    for ax, kind in zip(axes, ("spacing", "spelling")):
        for (run, unit), g in out[out.kind == kind].groupby(["run", "unit"], sort=False):
            d = g.pred_expression_2 - g.pred_expression_2.iloc[0]
            ax.plot(g.k, d, marker="o", ms=3, label=unit)
        ax.axhline(0, color="0.7", lw=0.6)
        ax.set_title({"spacing": "Spacing errors (spaces removed)", "spelling": "Spelling errors (e.g. 됐→됬)"}[kind])
        ax.set_xlabel("injected errors per essay")
    axes[0].set_ylabel("Δ predicted grammar score")
    axes[1].legend(frameon=False, loc="lower left")
    save(fig, "inject")


if __name__ == "__main__":
    main()
