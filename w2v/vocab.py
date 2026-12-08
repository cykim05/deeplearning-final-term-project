"""어휘 사전과 말뭉치 ID 배열.

교재 preprocess()는 모든 단어에 ID를 준다. 큰 말뭉치에서는 어휘가 너무 커지므로
교재 한글 예제처럼 min_count 미만인 단어를 버리고, max_vocab으로 상한을 둔다.
(교재 예제와 달리 <unk>로 바꾸지 않고 아예 뺀다. <unk>가 너무 자주 나오면 문맥이 오염되기 때문이다.)
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np


class Vocab:
    def __init__(self, words: list[str], counts: list[int]):
        self.id_to_word = list(words)
        self.word_to_id = {w: i for i, w in enumerate(words)}
        self.counts = np.asarray(counts, dtype=np.int64)

    def __len__(self):
        return len(self.id_to_word)

    def __contains__(self, w):
        return w in self.word_to_id

    @classmethod
    def build(cls, sentences, min_count: int = 5, max_vocab: int | None = None) -> "Vocab":
        counter = collections.Counter()
        for s in sentences:
            counter.update(s)
        items = [(w, c) for w, c in counter.most_common(max_vocab) if c >= min_count]
        return cls([w for w, _ in items], [c for _, c in items])

    def encode(self, sentences) -> tuple[np.ndarray, np.ndarray]:
        """문장 목록 → (이어 붙인 ID 배열, 문장 경계 offsets). 사전에 없는 단어는 빠진다."""
        ids, offsets = [], [0]
        get = self.word_to_id.get
        for s in sentences:
            row = [i for i in (get(w) for w in s) if i is not None]
            ids.extend(row)
            offsets.append(len(ids))
        return np.asarray(ids, dtype=np.int32), np.asarray(offsets, dtype=np.int64)

    def save(self, path: Path):
        path.write_text(json.dumps({"words": self.id_to_word, "counts": self.counts.tolist()},
                                   ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["words"], d["counts"])
