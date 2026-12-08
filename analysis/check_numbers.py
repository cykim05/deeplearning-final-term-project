"""보고서 본문에 적은 수치가 결과 파일과 맞는지 대조한다.

본문(report/sections/*.tex)에서 소수 둘째·셋째 자리 수를 문장(줄) 단위로 뽑는다. 한 문장의 수는 보통 한 결과 파일에서 온다.
그래서 문장마다 그 문장의 수와 가장 많이 맞는 결과 파일을 근거로 정하고, 그 파일과 마지막 자리 하나만 다른 수
(손으로 옮기다 생긴 반올림·오타일 가능성이 큼)를 찾으면 실패한다. 값만으로 전체 파일과 비교하면 수가 많아서
틀린 수도 우연히 어딘가와 맞는다.

근거 파일: 스크립트가 만든 report/tables/*.tex 각각, results/test/*.json, 본문에만 나오는 수의 csv(SOURCES).

    python analysis/check_numbers.py [--all]      # --all: 근거를 못 찾은 수도 출력
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NUM = re.compile(r"(?<![\d.])-?\d+\.\d{2,3}(?![\d])")
# 본문에만 나오는 수의 csv. 보고서 표가 따로 있는 결과(ablation, noise, paired, feature_probe)는 표(.tex)와 비교한다:
# 독자가 대조하는 것은 표에 찍힌 값이고, csv는 소수 넷째 자리로 저장해 다시 반올림하면 표와 한 자리 다를 수 있다.
SOURCES = ["val_reference", "interaction", "length", "prompt_variance", "selection_bias", "residual_by_length",
           "inject_summary", "compute"]


# 손으로 확인한 예외 ((파일, 수): 근거). 두 값의 차이처럼 파일에 없는 수, 또는 근거 표 둘이 비겨 다른 표와 엇갈려 보이는 수.
CHECKED = {
    ("discussion.tex", "0.114"): "calibration gain of official tf-idf on test, content 0.368 - 0.254",
    ("discussion.tex", "0.141"): "tf-idf + calibration, unseen content QWK (main results table b)",
    ("discussion.tex", "0.200"): "upper end of the unseen paired interval (paired table)",
}


def _walk(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _walk(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield float(x)


def _fmt(values):
    out = set()
    for v in values:
        for d in (2, 3):
            out |= {f"{abs(v):.{d}f}", f"{abs(round(v + 1e-9, d)):.{d}f}"}   # 반올림 방식 차이는 같은 값으로 본다
    return out


def sources():
    """{이름: 그 파일의 수를 소수 둘째·셋째 자리로 쓴 문자열 집합}."""
    src = {}
    for p in (ROOT / "report" / "tables").glob("*.tex"):
        src[f"report/tables/{p.name}"] = {m.lstrip("+-") for m in NUM.findall(p.read_text())}
    for name in SOURCES:
        txt = (ROOT / "results" / "tables" / f"{name}.csv").read_text()
        src[f"results/tables/{name}.csv"] = _fmt(float(m) for m in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", txt))
    g = pd.read_csv(ROOT / "results" / "tables" / "gaming.csv")
    g = g[g.model.isin(["final", "final_clip", "final_textonly", "tfidf_cal"])]
    src["results/tables/gaming.csv"] = _fmt(g[["delta", "lo", "hi"]].to_numpy().ravel())
    sb = pd.read_csv(ROOT / "results" / "tables" / "selection_bias.csv")   # 본문은 반복 평균을 쓴다
    src["results/tables/selection_bias.csv (mean)"] = _fmt(sb.groupby("trait")[["selection_score", "independent_score"]].mean().to_numpy().ravel())
    src["results/test/*.json"] = _fmt(v for p in (ROOT / "results" / "test").glob("*.json") for v in _walk(json.loads(p.read_text())))
    return src


def check(lines, src):
    """[(위치, 수, 상태, 근거)]. 상태: ok / NEAR / none.

    후보 = 그 문장의 수를 둘 이상 담은 파일(없으면 가장 많이 담은 파일). 후보 어디에도 없고 후보에 마지막 자리만 다른 수가 있으면 NEAR.
    후보에 있더라도, 가장 많이 맞는 보고서 표(.tex)에 그 수는 없고 마지막 자리만 다른 수가 있으면 NEAR:
    독자가 대조하는 표와 어긋난 것이다 (다른 파일에 같은 수가 우연히 있어도).
    """
    out = []
    for where, line in lines:
        nums = [m.lstrip("+-") for m in NUM.findall(line)]
        if not nums:
            continue
        score = {k: sum(n in v for n in nums) for k, v in src.items()}
        top = max(score.values())
        cands = [k for k, s in score.items() if s >= 2] or [k for k, s in score.items() if s == top and s > 0]
        top_tex = [k for k in cands if score[k] == top and k.startswith("report/tables/")]
        for n in nums:
            d = len(n.split(".")[1])
            close = {f"{float(n) + k * 10 ** -d:.{d}f}" for k in (-1, 1)}
            off_tex = [b for b in top_tex if n not in src[b] and close & src[b]]
            if off_tex:
                out.append((where, n, "NEAR", ",".join(off_tex)))
            elif any(n in src[c] for c in cands):
                out.append((where, n, "ok", ",".join(c for c in cands if n in src[c])))
            else:
                hit = [c for c in cands if close & src[c]]
                out.append((where, n, "NEAR" if hit else "none", ",".join(hit or cands)))
    return out


def report_lines():
    for p in sorted((ROOT / "report" / "sections").glob("*.tex")):
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if not line.lstrip().startswith("%") and "\\includegraphics" not in line:
                yield f"{p.name}:{i}", line


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    res = [(w, n, "ok" if st == "NEAR" and (w.split(":")[0], n) in CHECKED else st, src)
           for w, n, st, src in check(report_lines(), sources())]
    n = {s: sum(r[2] == s for r in res) for s in ("ok", "NEAR", "none")}
    print(f"{n['ok']} numbers match their sentence's source, {n['NEAR']} differ in the last digit, {n['none']} not found there")
    for where, num, st, b in res:
        if st == "NEAR" or (args.all and st == "none"):
            print(f"  {st:4s}  {where:22s} {num:>7s}   source: {b}")
    sys.exit(1 if n["NEAR"] else 0)


if __name__ == "__main__":
    main()
