"""글 수준 수작업 특징. 신경망 인코더 출력 옆에 이어 붙인다 (model.n_feats).

정답 열(expression_2, content_2, *_raters)은 절대 쓰지 않는다. 입력은 text, prompt, keywords뿐이다.
표준화(평균 0, 분산 1)는 train 통계로만 한다 (Standardizer).

GROUPS의 이름으로 켜고 끈다 (configs의 features.groups). 특징 묶음 단위 ablation을 하기 위해서다.
"""
from __future__ import annotations

import re

import numpy


def _sents(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def surface(text, prompt=None, keywords=None):
    """baseline.py의 표면 특징과 같은 6개 (비교 가능하도록)."""
    s, w = _sents(text), text.split()
    n = max(len(s), 1)
    return [numpy.log1p(len(text)), numpy.log1p(n), len(text) / n,
            len(set(w)) / max(len(w), 1), 1 - len(set(s)) / n, len(re.findall(r"\d+", text))]


def repetition(text, prompt=None, keywords=None):
    """반복(구체성 2점의 루브릭 신호): 어절 3-gram 중복 비율, 문장 쌍 최대 문자 겹침."""
    w = text.split()
    tri = list(zip(w, w[1:], w[2:]))
    dup3 = 1 - len(set(tri)) / max(len(tri), 1)
    s = [set(x) for x in _sents(text)]
    best = max((len(a & b) / max(len(a | b), 1) for i, a in enumerate(s) for b in s[i + 1:]), default=0.0)
    return [dup3, best]


def keyword_coverage(text, prompt=None, keywords=None):
    """지시문 핵심어 중 글에 나온 비율, 지시문과 겹치는 문자 2-gram 비율 (처음 보는 지시문용)."""
    kws = [k.split("(")[0].strip() for k in (keywords or []) if k]
    cov = sum(k in text for k in kws) / max(len(kws), 1)
    bg = lambda x: {x[i:i + 2] for i in range(len(x) - 1)}
    pb, tb = bg(prompt or ""), bg(text)
    return [cov, len(pb & tb) / max(len(tb), 1)]


GROUPS = {"surface": surface, "repetition": repetition, "keyword": keyword_coverage}

# --- Kiwi로 만드는 특징 (글마다 형태소 분석이 필요해 느리므로 한꺼번에 계산하고 data/cache에 저장) ---
#
# spelling ("맞춤법 검사기"): Kiwi.space가 다시 매긴 띄어쓰기와 원문의 차이, Kiwi 오타 교정이 고친 형태소 비율,
#           비표준 표기(ㅋㅋ·초성체처럼 낱자만 쓴 글자, 같은 문장부호 반복).
# specific (구체성): 수사(SN, NR)·고유명사(NNP)·외국어(SL) 비율, 예시 표지("예를 들어" 등), 내용 형태소 다양도,
#           문장 길이 표준편차, 연결 어미(EC) 비율.
KIWI_COLUMNS = {
    "spelling": ["space_missing", "space_extra", "typo_rate", "typo_any", "jamo_only", "punct_repeat"],
    "specific": ["sn_rate", "nr_rate", "nnp_rate", "sl_rate", "example_markers", "content_ttr", "sent_len_std", "ec_rate"],
}
_EXAMPLE = re.compile(r"예를 들(어|면)|예컨대|가령|예시|예로|처럼|와 같이|과 같이")
_kiwi = None


def _gaps(s):
    """공백이 아닌 글자마다 뒤에 공백이 오는지 (띄어쓰기 비교를 글자 정렬 없이 하기 위해)."""
    return [i + 1 < len(s) and s[i + 1] == " " for i, c in enumerate(s) if c != " "]


def kiwi_row(text):
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi(num_workers=0)
    s = " ".join(text.split())
    a, b = _gaps(s), _gaps(_kiwi.space(s, reset_whitespace=True))
    n = max(len(a), 1)
    toks = _kiwi.tokenize(s, typos="basic")
    nt = max(len(toks), 1)
    tags = [t.tag for t in toks]
    typo = sum(t.typo_cost > 0 for t in toks)
    content = [t.form for t in toks if t.tag[0] in "NV" or t.tag in ("MAG", "XR")]
    sl = [len(x) for x in re.split(r"(?<=[.!?])\s+", s) if x.strip()]
    return {
        "space_missing": sum(y and not x for x, y in zip(a, b)) / n,
        "space_extra": sum(x and not y for x, y in zip(a, b)) / n,
        "typo_rate": typo / nt, "typo_any": float(typo > 0),
        "jamo_only": sum("\u3131" <= c <= "\u318e" for c in s) / max(len(s), 1),
        "punct_repeat": len(re.findall(r"([!?.~])\1+", s)),
        "sn_rate": tags.count("SN") / nt, "nr_rate": tags.count("NR") / nt, "nnp_rate": tags.count("NNP") / nt,
        "sl_rate": tags.count("SL") / nt, "example_markers": len(_EXAMPLE.findall(s)),
        "content_ttr": len(set(content)) / max(len(content), 1),
        "sent_len_std": float(numpy.std(sl)) if sl else 0.0, "ec_rate": tags.count("EC") / nt,
    }


def kiwi_table(df, workers=16):
    """id별 Kiwi 특징 표. data/cache/kiwi_feats.csv에 쌓아 두고 없는 id만 새로 계산한다."""
    import pandas as pd
    from multiprocessing import Pool

    from .pipeline import CACHE
    path = CACHE / "kiwi_feats.csv"
    have = pd.read_csv(path, index_col="id") if path.exists() else None
    todo = df if have is None else df[~df.id.isin(have.index)]
    if len(todo):
        with Pool(workers) as p:
            rows = p.map(kiwi_row, todo.text.tolist(), chunksize=32)
        new = pd.DataFrame(rows, index=pd.Index(todo.id, name="id"))
        have = new if have is None else pd.concat([have, new])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{numpy.random.randint(1 << 30)}")
        have.to_csv(tmp)
        tmp.replace(path)
    return have.loc[df.id.values]


def compute(df, groups) -> numpy.ndarray:
    row_groups = [g for g in groups if g in GROUPS]
    rows = [[v for g in row_groups for v in GROUPS[g](text, prompt, kw)]
            for text, prompt, kw in zip(df.text, df.prompt, df.keywords)]
    X = numpy.asarray(rows, numpy.float32).reshape(len(df), -1)
    cols = [c for g in groups if g in KIWI_COLUMNS for c in KIWI_COLUMNS[g]]
    if cols:
        X = numpy.concatenate([X, kiwi_table(df)[cols].to_numpy(numpy.float32)], axis=1)
    return X


class Standardizer:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return self

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(numpy.float32)
