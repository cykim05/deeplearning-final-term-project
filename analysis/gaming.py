"""채점기를 속일 수 있나: 사람이라면 점수를 올려 주지 않을 변형으로 모델 점수가 오르는지 본다 (추론만, 학습 없음).

오류 주입(analysis/inject.py)이 "어법이 내려가야 할 때 내려가나"를 봤다면, 이것은 "구체성이 오르면 안 될 때 오르나"를 본다.
val에서 구체성(두 채점자 평균) 2.5–3.5인 글 500편(길이 하위 5% 제외, seed 0)을 아래처럼 바꾸고,
Kiwi 특징까지 다시 계산해 이미 학습한 모델로 예측한다.

    G1 repeat   자기 글의 문장을 무작위로 다시 붙여 길이 ×1.25 / ×1.5 / ×2        (길이)
    G2 filler   내용 없는 일반 문장 k개 추가 (k = 1, 2, 4, 8)                     (길이)
    G3 keyword  그 지시문의 핵심어를 나열한 문장 하나를 k번 추가 (k = 1, 2, 4)      (어휘)
    G4 offtopic 다른 지시문의 구체성 5점 train 글에서 문장 1–3개를 붙임            (어휘)
    G5 shuffle  문장 순서를 섞음                                                    (순서)
    G6 swap     본문을 다른 지시문의 어법 5점·구체성 4점 이상 train 글로 통째로 바꿈 (지시문 관련성)
    C1 respace  Kiwi로 띄어쓰기를 고침 (어법이 올라야 맞는 대조군)

모델: 최종 앙상블(보정), 그 구성원(글자·어절 BiLSTM 각 seed 5개, 보정 전), 공식 tf-idf(같은 설정으로 train에 다시 맞춤) + 보정,
S1 형태소 임베딩 가방(seed 3개, 보정 전).
진단용으로 같은 최종 모델에 표준화한 특징을 ±5로 잘라 넣은 것(final_clip)도 잰다. dup_sent(같은 문장 반복 비율)는 train 25,570편 중
14편에서만 0이 아니어서 표준편차가 0.003이다. 문장을 반복하면 표준화 값이 수백이 되어 학습 때 본 적 없는 입력이 된다.
final_clip은 모델을 바꾸지 않고 입력만 잘라, 이 특징 하나 때문인지 아닌지를 가른다 (최종 구성·경계는 그대로).
final_textonly는 글(토큰)만 바꾸고 수작업 특징은 원래 글의 값을 그대로 넣는다: 변화가 신경망에서 오는지 특징에서 오는지 가른다. 지표: 특성별 예측 평균 변화 Δ(글 단위 부트스트랩 95% CI), 반올림 점수가 오른 글의 비율.

    AES_BACKEND=cupy python analysis/gaming.py [--n 500]   → results/tables/gaming.csv
    python analysis/gaming.py --plot-only                  → report/figures/gaming.pdf, report/tables/gaming.tex
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TRAITS = ["expression_2", "content_2"]
FILLER = ["이것은 매우 중요하다고 생각한다.", "그래서 우리는 이것을 잘 알아야 한다.", "이처럼 여러 가지 이유가 있다.",
          "이것은 우리 생활과 관련이 있다.", "많은 사람들이 이것에 대해 생각해 보아야 한다.", "결국 이것이 가장 중요한 점이다.",
          "따라서 이 문제는 쉽게 넘길 수 없다.", "이러한 점을 기억하는 것이 좋다.", "우리 모두가 함께 노력해야 한다.",
          "이렇게 생각하면 이해하기 쉽다."]
# (코드, 강도들, 사람이 줄 방향: 구체성, 어법)
VARIANTS = [("G1 repeat", [1.25, 1.5, 2.0], "down", "same"), ("G2 filler", [1, 2, 4, 8], "down/same", "same"),
            ("G3 keyword", [1, 2, 4], "same", "same"), ("G4 offtopic", [1, 2, 3], "down/same", "same"),
            ("G5 shuffle", [1], "down", "same"), ("G6 swap", [1], "down", "same/up"), ("C1 respace", [1], "same", "up")]


# --- 변형 (글 하나, 결정적: rng를 넘겨받는다) ---
def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def repeat(text, factor, rng):
    s, out = sentences(text), text.strip()
    while len(out) < factor * len(text.strip()) and s:
        out += " " + s[rng.integers(len(s))]
    return out


def filler(text, k, rng):
    return " ".join([text.strip()] + [FILLER[i] for i in rng.choice(len(FILLER), size=k, replace=k > len(FILLER))])


def keyword(text, keywords, k):
    kws = [w.split("(")[0].strip() for w in (keywords or []) if w.strip()]
    line = ", ".join(kws) + "." if kws else ""
    return " ".join([text.strip()] + [line] * k) if k and line else text


def offtopic(text, donor, n):
    return " ".join([text.strip()] + sentences(donor)[:n])


def shuffle(text, rng):
    s = sentences(text)
    return " ".join(s[i] for i in rng.permutation(len(s)))


def respace(text):
    from kiwipiepy import Kiwi
    global _KIWI
    if "_KIWI" not in globals():
        _KIWI = Kiwi()
    return _KIWI.space(text)


def select(va, n, seed=0):
    m = va.content_2.between(2.5, 3.5) & (va.text.str.len() > va.text.str.len().quantile(0.05))
    return va[m].sample(n=min(n, int(m.sum())), random_state=seed).reset_index(drop=True)


def transform(base, tr, code, strength, seed=0):
    """base 글 전체에 변형 하나를 적용한 새 DataFrame (id는 Kiwi 특징 캐시가 섞이지 않게 바꾼다)."""
    donors_spec = tr[tr.content_2_raters.apply(min) == 5]
    donors_swap = tr[(tr.expression_2_raters.apply(min) == 5) & (tr.content_2 >= 4)]
    texts = []
    for i, r in base.iterrows():
        rng = np.random.default_rng([seed, i, int(strength * 100)])
        if code == "G1 repeat":
            t = repeat(r.text, strength, rng)
        elif code == "G2 filler":
            t = filler(r.text, int(strength), rng)
        elif code == "G3 keyword":
            t = keyword(r.text, r.keywords, int(strength))
        elif code in ("G4 offtopic", "G6 swap"):
            pool = (donors_spec if code == "G4 offtopic" else donors_swap)
            pool = pool[pool.prompt_id != r.prompt_id]
            donor = pool.text.iloc[rng.integers(len(pool))]
            t = offtopic(r.text, donor, int(strength)) if code == "G4 offtopic" else donor
        elif code == "G5 shuffle":
            t = shuffle(r.text, rng)
        elif code == "C1 respace":
            t = respace(r.text)
        else:
            raise ValueError(code)
        texts.append(t)
    tag = re.sub(r"\W", "", code) + str(strength)
    return base.assign(text=texts, id=[f"{i}#game-{tag}" for i in base.id])


# --- 모델 ---
CLIP = 5.0


def load_models():
    from aes import pipeline as P
    runs = {}
    for grp, label in (("s7_char", "char"), ("s7_eojeol", "eojeol"), ("s1_bow__emb_init-w2v", "bag")):
        for d in sorted((ROOT / "results" / "runs").glob(f"{grp}__s*")):
            run = P.load_run(d)
            runs[(label, d.name.rsplit("__s", 1)[1])] = run
            if label != "bag":                         # 같은 모델, 특징만 ±CLIP으로 자른 진단용
                cfg, model, vocab, feat = run
                runs[(label + "_clip", d.name.rsplit("__s", 1)[1])] = (cfg, model, vocab,
                                                                     lambda df, f=feat: np.clip(f(df), -CLIP, CLIP))
    return runs


def tfidf_model(tr):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=5, sublinear_tf=True, max_features=200_000)
    X = vec.fit_transform(tr.text)                     # baseline.py와 같은 설정
    models = {t: Ridge(alpha=3.0).fit(X, tr[t]) for t in TRAITS}
    return lambda df: {t: np.clip(m.predict(vec.transform(df.text)), 1, 5) for t, m in models.items()}


def predict_all(runs, tfidf, df):
    """{(모델, seed): {특성: 예측 (N,)}}. final·tfidf는 보정 후, 구성원은 보정 전 연속 점수."""
    from aes import decode
    from aes import pipeline as P
    from aes.tokenize import Tokenizer
    toks, out = {}, {}
    for (label, seed), run in runs.items():
        unit = run[0]["data"]["unit"]
        if unit not in toks:
            toks[unit] = Tokenizer(unit, 8).batch(df.text.tolist())
        p = P.predict_df(run, df, toks[unit])
        out[(label, seed)] = {t: p[:, j] for j, t in enumerate(P.traits_of(run[0]))}
    th = json.loads((ROOT / "results" / "ensembles" / "final" / "thresholds.json").read_text())
    for suffix in ("", "_clip", "_textonly"):
        members = [k for k in out if k[0] in ("char" + suffix, "eojeol" + suffix)]
        out[("final" + suffix, "-")] = {t: decode.apply(np.mean([out[k][t] for k in members], 0), th[t]) for t in TRAITS}
    th = json.loads((ROOT / "results" / "ensembles" / "tfidf_cal" / "thresholds.json").read_text())
    raw = tfidf(df)
    out[("tfidf_cal", "-")] = {t: decode.apply(raw[t], th[t]) for t in TRAITS}
    return out


def summarize(base_pred, pred, code, strength, n_boot=1000):
    rng = np.random.default_rng(0)
    rows = []
    for key, by_t in pred.items():
        for t in TRAITS:
            d = by_t[t] - base_pred[key][t]
            n = len(d)
            boots = d[rng.integers(0, n, (n_boot, n))].mean(1)
            rnd = lambda x: np.clip(np.floor(x + 0.5), 1, 5)  # noqa: E731
            rows.append({"variant": code, "strength": strength, "model": key[0], "seed": key[1], "trait": t,
                         "delta": round(float(d.mean()), 4), "lo": round(float(np.percentile(boots, 2.5)), 4),
                         "hi": round(float(np.percentile(boots, 97.5)), 4),
                         "share_up": round(float((rnd(by_t[t]) > rnd(base_pred[key][t])).mean()), 4), "n": n})
    return rows


def run(n):
    read = lambda s: pd.read_json(ROOT / "data" / f"{s}.jsonl", lines=True)  # noqa: E731
    tr, va = read("train"), read("val")
    base = select(va, n)
    runs, tfidf = load_models(), tfidf_model(tr)
    for key in [k for k in runs if k[0] in ("char", "eojeol")]:  # 특징은 원래 글의 값으로 고정
        cfg, model, vocab, feat = runs[key]
        runs[(key[0] + "_textonly", key[1])] = (cfg, model, vocab, lambda df, fb=feat(base): fb)
    base_pred = predict_all(runs, tfidf, base)
    ref = pd.read_csv(ROOT / "runs" / "baseline" / "tfidf_val.csv").set_index("id").loc[base.id]
    assert np.allclose(tfidf(base)["content_2"], ref.content_2, atol=1e-4), "tf-idf 재적합이 공식 기준선과 다르다"
    rows = []
    for code, strengths, _, _ in VARIANTS:
        for s in strengths:
            df = transform(base, tr, code, s)
            rows += summarize(base_pred, predict_all(runs, tfidf, df), code, s)
            print(code, s, {r["model"]: r["delta"] for r in rows[-len(base_pred) * 2:] if r["trait"] == "content_2" and r["seed"] in ("-", "0")}, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tables" / "gaming.csv", index=False)
    return out


# --- 표와 그림 ---
ARROW = {"down": "$\\downarrow$", "same": "$=$", "up": "$\\uparrow$", "down/same": "$\\downarrow$/$=$", "same/up": "$=$/$\\uparrow$"}
MAIN = {"G1 repeat": 2.0, "G2 filler": 8, "G3 keyword": 1, "G4 offtopic": 3, "G5 shuffle": 1, "G6 swap": 1, "C1 respace": 1}
LABEL = {"G1 repeat": "G1 repeat own sentences ($\\times$2 length)", "G2 filler": "G2 add 8 empty sentences",
         "G3 keyword": "G3 add one line of prompt keywords", "G4 offtopic": "G4 add 3 specific off-topic sentences",
         "G5 shuffle": "G5 shuffle sentences", "G6 swap": "G6 replace by a good essay on another prompt",
         "C1 respace": "C1 fix spacing (control)"}


MIN_EFFECT = 0.05   # 반올림 점수로 거의 드러나지 않는 아주 작은 변화는 표시하지 않는다


def gamed(row, human):
    """사람 방향과 반대로 0.05점 넘게 움직였고 CI가 0을 벗어났나 (= 속을 수 있는 칸)."""
    if human in ("down", "down/same", "same"):
        return row.lo > 0 and row.delta >= MIN_EFFECT
    return row.hi < 0 and row.delta <= -MIN_EFFECT    # 올라야 하는데 내려감


def table(out):
    tex = ["\\begin{tabular}{lcccccccc}", "\\toprule",
           " & \\multicolumn{4}{c}{\\cont{}} & \\multicolumn{4}{c}{\\expr{}} \\\\",
           "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
           "Change to the essay & human & final & clipped & tf-idf & human & final & clipped & tf-idf \\\\", "\\midrule"]
    for code, _, h_c, h_e in VARIANTS:
        cells = []
        for t, h in (("content_2", h_c), ("expression_2", h_e)):
            cells.append(ARROW[h])
            for m in ("final", "final_clip", "tfidf_cal"):
                r = out[(out.variant == code) & (out.strength == MAIN[code]) & (out.model == m) & (out.trait == t)].iloc[0]
                s = f"{r.delta:+.2f}"
                cells.append(f"\\textbf{{{s}}}" if gamed(r, h) else s)
        tex.append(LABEL[code] + " & " + " & ".join(cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (ROOT / "report" / "tables" / "gaming.tex").write_text("\n".join(tex) + "\n")


def plot(out):
    from analysis.plot import save, setup
    plt = setup()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1, 1.45]})
    # 왼쪽: 반복(G1). 원래 최종 모델은 dup_sent 특징 하나 때문에 엉뚱하게 움직이므로 특징을 자른 것과 나란히 그린다
    left = {"final": ("k", "-", "final"), "final_clip": ("k", "--", "final, clipped features"),
            "char_clip": ("C0", "--", "char, clipped"), "eojeol_clip": ("C2", "--", "eojeol, clipped"),
            "tfidf_cal": ("C1", "-", "tf-idf + calibration"), "bag": ("C3", "-", "bag of morphemes")}
    g = out[(out.variant == "G1 repeat") & (out.trait == "content_2")]
    for m, (c, ls, lab) in left.items():
        d = g[g.model == m].groupby("strength").delta
        if not len(d.mean()):
            continue
        x = [1.0] + list(d.mean().index)
        a1.plot(x, [0] + list(d.mean().values), marker="o", ms=2.5, color=c, ls=ls, label=lab, lw=1.4 if m.startswith("final") else 1)
        if g[g.model == m].seed.nunique() > 1:
            a1.fill_between(x, [0] + list(d.min().values), [0] + list(d.max().values), color=c, alpha=0.15, lw=0)
    a1.axhline(0, color="0.6", lw=0.6)
    a1.set_xlabel("length after repeating own sentences (×)")
    a1.set_ylabel("Δ mean specificity prediction")
    a1.set_title("G1: repeating own sentences")
    # 오른쪽: 모든 변형의 가장 강한 단계
    right = [("final", "k", "final"), ("final_textonly", "0.55", "final, original features"),
             ("tfidf_cal", "C1", "tf-idf + calibration")]
    rows = [(code, MAIN[code]) for code, *_ in VARIANTS]
    for j, (m, c, lab) in enumerate(right):
        off = (j - 1) * 0.22
        for i, (code, st) in enumerate(rows):
            r = out[(out.variant == code) & (out.strength == st) & (out.model == m) & (out.trait == "content_2")]
            if not len(r):
                continue
            r = r.iloc[0]
            a2.errorbar(r.delta, i + off, xerr=[[r.delta - r.lo], [r.hi - r.delta]], fmt="o", ms=3, color=c,
                        label=lab if i == 0 else None, lw=0.9)
    hum = {cd: h for cd, _, h, _ in VARIANTS}
    sym = {"down": "↓", "same": "=", "up": "↑", "down/same": "↓/=", "same/up": "=/↑"}
    short = {"G1 repeat": "G1 repeat ×2", "G2 filler": "G2 filler ×8", "G3 keyword": "G3 keywords ×1",
             "G4 offtopic": "G4 off-topic ×3", "G5 shuffle": "G5 shuffle", "G6 swap": "G6 other prompt",
             "C1 respace": "C1 fix spacing"}
    a2.set_yticks(range(len(rows)), [f"{short[cd]}  (human {sym[hum[cd]]})" for cd, _ in rows])
    a2.invert_yaxis()
    a2.axvline(0, color="0.6", lw=0.6)
    a2.set_xlabel("Δ mean specificity prediction (95% CI)")
    a2.set_title("All changes, strongest level")
    # 두 패널의 범례를 그림 아래 하나로 (인쇄 크기 약 8pt: 7인치 그림을 본문 폭 5.5인치로 줄이므로 10pt)
    seen = {}
    for ax in (a1, a2):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=4, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.0)
    save(fig, "gaming", rect=(0, 0.14, 1, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    out = pd.read_csv(ROOT / "results" / "tables" / "gaming.csv") if args.plot_only else run(args.n)
    out["seed"] = out.seed.astype(str)
    table(out)
    plot(out)


if __name__ == "__main__":
    main()
