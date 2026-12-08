"""글을 토큰 목록으로 바꾼다. 단위(unit)마다 모델이 볼 수 있는 정보가 다르다.

| unit          | 예 ("맞춤법을 틀렸다")             | 어법(맞춤법·띄어쓰기) 정보          |
|---------------|-----------------------------------|-------------------------------------|
| char          | 맞 춤 법 을 ▁ 틀 렸 다             | 띄어쓰기(▁)와 철자가 그대로 남는다   |
| jamo          | ㅁ ㅏ ㅈ ...                      | 받침 오류(됬/됐)까지 보인다          |
| eojeol        | 맞춤법을 틀렸다                    | 띄어쓰기는 남지만 어휘가 커진다      |
| morph_all     | 맞춤법 -을 틀리다 -었 -다           | Kiwi가 오류를 고쳐서 읽을 수 있다   |
| morph_content | 맞춤법 틀리다                      | 어법 정보는 거의 사라진다            |
| cngram        | ▁맞 맞춤 춤법 ... 법을▁ (1–3글자)   | 어절 경계를 포함한 글자 조각. 순서 없음 |

cngram은 tfidf 기준선(char_wb 1–3-gram)과 같은 조각을 bow 인코더(교재 4장 임베딩 평균)에 넣기 위한 단위다
(fastText식 n-gram 임베딩 가방). 순서를 버리므로 bilstm에는 쓰지 않는다.

morph_*는 Part 1(korean_word2vec)의 Kiwi 토크나이저(w2v/tokenize.py)를 그대로 쓴다.
"""
from __future__ import annotations

SPACE = "▁"
UNITS = ("char", "jamo", "eojeol", "morph_all", "morph_content", "cngram")

_CHO = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_JUNG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_JONG = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")


def _normalize(text: str) -> str:
    return " ".join(text.split())


def chars(text: str) -> list[str]:
    return [SPACE if c == " " else c for c in _normalize(text)]


def jamo(text: str) -> list[str]:
    """완성형 한글 음절을 초성·중성·종성으로 나눈다 (유니코드 산술, 외부 라이브러리 없음)."""
    out = []
    for c in _normalize(text):
        code = ord(c) - 0xAC00
        if 0 <= code < 11172:
            out += [_CHO[code // 588], _JUNG[(code % 588) // 28]]
            if code % 28:
                out.append(_JONG[code % 28] + "_")   # 종성은 초성과 구별한다
        else:
            out.append(SPACE if c == " " else c)
    return out


def eojeols(text: str) -> list[str]:
    return _normalize(text).split()


def char_ngrams(text: str, n_max: int = 3) -> list[str]:
    """어절마다 앞뒤에 공백 표시를 붙이고 1..n_max 글자 조각 (sklearn char_wb와 같은 방식)."""
    out = []
    for w in eojeols(text):
        w = SPACE + w + SPACE
        for n in range(1, n_max + 1):
            out += [w[i:i + n] for i in range(len(w) - n + 1) if w[i:i + n] != SPACE]
    return out


class Tokenizer:
    def __init__(self, unit: str, num_workers: int = 4):
        if unit not in UNITS:
            raise ValueError(f"unit은 {UNITS} 중 하나: {unit}")
        self.unit = unit
        self._kiwi = None
        if unit.startswith("morph"):
            from w2v.tokenize import Tokenizer as KiwiTokenizer
            self._kiwi = KiwiTokenizer(mode=unit.split("_")[1], num_workers=num_workers)

    def __call__(self, text: str) -> list[str]:
        return self.batch([text])[0]

    def batch(self, texts) -> list[list[str]]:
        texts = list(texts)
        if self.unit == "char":
            return [chars(t) for t in texts]
        if self.unit == "jamo":
            return [jamo(t) for t in texts]
        if self.unit == "eojeol":
            return [eojeols(t) for t in texts]
        if self.unit == "cngram":
            return [char_ngrams(t) for t in texts]
        return list(self._kiwi.pipe(texts))
