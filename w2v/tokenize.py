"""Kiwi 형태소 분석기로 한국어 문장을 단어 목록으로 바꾼다.

교재 한글 예제(common/korean.py)는 규칙으로 조사만 떼어 냈다. 여기서는 Kiwi를 쓴다.
pip로 바로 설치되고 Java가 필요 없으며 CPU에서 빠르다.

mode
- "content": 실질 형태소(명사·동사·형용사·부사 등)만 남긴다. 조사·어미·문장부호는 버린다.
  동사·형용사 어간에는 '다'를 붙여 기본형으로 만든다 (쓰 → 쓰다, 재밌 → 재밌다).
- "all": 모든 형태소를 남긴다. 교재 한글 예제처럼 기능 형태소 앞에는 '-'를 붙인다 (-는, -었).
"""
from __future__ import annotations

from typing import Iterable, Iterator

CONTENT_TAGS = {
    "NNG", "NNP", "NR", "NP",   # 일반/고유 명사, 수사, 대명사
    "VV", "VA",                 # 동사, 형용사 (기본형으로 바꿈)
    "MAG", "MM",                # 일반 부사, 관형사
    "XR",                       # 어근
    "SL", "SH",                 # 외국어, 한자
}
PREDICATE_TAGS = {"VV", "VA"}
FUNCTION_MARK = "-"


def _convert(tokens, mode: str) -> list[str]:
    out = []
    for t in tokens:
        tag = t.tag.split("-")[0]  # 'VV-R', 'VA-I' 같은 불규칙 표시 제거
        if mode == "content":
            if tag not in CONTENT_TAGS:
                continue
            form = t.form.lower() if tag == "SL" else t.form
            out.append(form + "다" if tag in PREDICATE_TAGS else form)
        else:
            if tag.startswith(("S",)) and tag not in ("SL", "SH", "SN"):
                continue  # 문장부호, 기호
            if tag in CONTENT_TAGS or tag in ("SN", "NNB"):
                out.append(t.form + "다" if tag in PREDICATE_TAGS else t.form)
            else:
                out.append(FUNCTION_MARK + t.form)
    return out


class Tokenizer:
    def __init__(self, mode: str = "content", num_workers: int = 4):
        from kiwipiepy import Kiwi
        if mode not in ("content", "all"):
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode
        self.kiwi = Kiwi(num_workers=num_workers)

    def __call__(self, text: str) -> list[str]:
        return _convert(self.kiwi.tokenize(text), self.mode)

    def pipe(self, texts: Iterable[str]) -> Iterator[list[str]]:
        """여러 문장을 Kiwi의 멀티스레드로 한꺼번에 처리한다 (입력 순서 유지)."""
        for tokens in self.kiwi.tokenize(texts):
            yield _convert(tokens, self.mode)
