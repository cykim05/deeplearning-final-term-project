"""구체성 오류 사례 (val): 최종 앙상블의 잔차(보정 예측 − 채점자 평균)가 가장 큰 글 50편 (과대 25, 과소 25).

글을 직접 읽고 유형 하나씩 붙인 결과가 results/tables/error_cases_annotation.csv다 (한 사람의 판단).
이 스크립트는 그 분류로 유형별 개수, 평균 길이, 대표 사례(발췌 30자 이내)를 표로 만들고,
val 전체에서 길이 5분위별 평균 잔차를 같이 낸다 (짧은 글을 낮게 주는 경향의 확인).

    python analysis/error_cases.py   → report/tables/error_cases.tex, results/tables/error_cases.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

TYPES = {  # 유형 → (영어 이름, 설명)
    "off_prompt": "Fluent but answers a different question",
    "wrong_facts": "On topic, but the explanation is wrong",
    "generic": "Generic statements, no concrete detail",
    "incomplete": "Gives fewer parts than the prompt asks for",
    "raters_split": "Raters two points apart (1 vs 3)",
    "short_concrete": "Short (under 250 characters) but concrete",
    "task_format": "Example sentences or a calculation",
    "poor_grammar": "Grammar rated 1, specificity 4--5",
    "unclear": "No evident reason",
}
# 대표 사례: (id, 발췌) — 발췌는 30자 이내
EXAMPLES = {
    "off_prompt": {"over": ("14-1-M2-N-0B-0321", "콩 안에는 하늘, 땅이 들어있다고"), "under": ("14-1-E5-C-0A-0725", "인간은 이성을 가지고 생각하고,")},
    "wrong_facts": {"over": ("14-1-M2-M-0B-0192", "기울기는 이차항의 계수에 따라")},
    "generic": {"over": ("14-1-E5-N-0A-0119", "그래서 우리말을 바르게 사용해야 한다.")},
    "incomplete": {"over": ("14-1-E5-N-0C-0205", "첫째, ... 둘째, ... (세 가지 중 둘)")},
    "short_concrete": {"under": ("14-1-E5-C-0C-1030", "정혜공주의 무덤 양식은 고구려")},
    "task_format": {"under": ("14-1-E6-M-0B-0101", "3.25/2.5라는 분수가 나온다")},
    "poor_grammar": {"under": ("14-1-M2-S-0B-0291", "삭에서 초승달을 거쳐 보름달까지")},
}


def main():
    va = pd.read_json(ROOT / "data" / "val.jsonl", lines=True).set_index("id")
    pred = pd.read_csv(ROOT / "results" / "ensembles" / "final" / "val_pred.csv").set_index("id").content_2
    ann = pd.read_csv(ROOT / "results" / "tables" / "error_cases_annotation.csv")
    ann["pred"] = pred.loc[ann.id].to_numpy()
    ann["raters"] = [va.loc[i, "content_2_raters"] for i in ann.id]
    ann["length"] = [len(va.loc[i, "text"]) for i in ann.id]
    for ex in EXAMPLES.values():
        for _, (i, s) in ex.items():
            assert len(s) <= 30 and i in set(ann.id), (i, s)
    rows, tex = [], ["\\begin{tabular}{llrrL{4.6cm}c}", "\\toprule",
                     "Error & Type & $n$ & Length & Example (excerpt) & Pred.\\ / raters \\\\", "\\midrule"]
    for direction, label in (("over", "Too high"), ("under", "Too low")):
        g = ann[ann.direction == direction]
        first = True
        for t, cnt in g.type.value_counts().items():
            sub = g[g.type == t]
            ex = EXAMPLES.get(t, {}).get(direction)
            if ex:
                r = ann[ann.id == ex[0]].iloc[0]
                exs = f"{ex[1]}"
                pr = f"{r.pred:.1f} / {int(r.raters[0])}, {int(r.raters[1])}"
            else:
                exs, pr = "--", "--"
            rows.append({"direction": direction, "type": t, "n": cnt, "mean_length": round(sub.length.mean())})
            tex.append(f"{label if first else ''} & {TYPES[t]} & {cnt} & {sub.length.mean():.0f} & {exs} & {pr} \\\\")
            first = False
        tex.append("\\midrule" if direction == "over" else "")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "report" / "tables" / "error_cases.tex").write_text("\n".join(x for x in tex if x) + "\n")
    va["res"] = pred.loc[va.index] - va.content_2
    va["length"] = va.text.str.len()
    va["quintile"] = pd.qcut(va.length, 5, labels=[1, 2, 3, 4, 5])
    by = va.groupby("quintile", observed=True).agg(length_max=("length", "max"), mean_residual=("res", "mean")).round(3)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "error_cases.csv", index=False)
    by.to_csv(ROOT / "results" / "tables" / "residual_by_length.csv")
    print(out.to_string(index=False))
    print(by.to_string())


if __name__ == "__main__":
    main()
