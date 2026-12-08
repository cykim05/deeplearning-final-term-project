"""토큰 어휘와 패딩된 배치. 0번은 <pad>, 1번은 <unk>."""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy

PAD, UNK = "<pad>", "<unk>"


class Vocab:
    def __init__(self, tokens: list[str]):
        self.itos = list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    @classmethod
    def build(cls, docs, min_count: int = 2, max_size: int | None = None) -> "Vocab":
        cnt = collections.Counter(t for d in docs for t in d)
        items = [t for t, c in cnt.most_common(max_size) if c >= min_count]
        return cls([PAD, UNK] + items)

    def encode(self, doc) -> list[int]:
        return [self.stoi.get(t, 1) for t in doc]

    def save(self, path: Path):
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


def pad_batch(seqs, max_len: int | None = None, head_tail: bool = True):
    """(ids (B, T) int32, mask (B, T) float32). max_len보다 긴 글은 앞 2/3 + 뒤 1/3을 남긴다
    (head_tail). 글의 결론부가 구체성 판단에 중요할 수 있어서 앞만 자르지 않는다."""
    cut = []
    for s in seqs:
        if max_len and len(s) > max_len:
            h = (2 * max_len) // 3 if head_tail else max_len
            s = s[:h] + (s[-(max_len - h):] if max_len - h else [])
        cut.append(s if s else [1])
    T = max(len(s) for s in cut)
    ids = numpy.zeros((len(cut), T), numpy.int32)
    mask = numpy.zeros((len(cut), T), numpy.float32)
    for i, s in enumerate(cut):
        ids[i, :len(s)] = s
        mask[i, :len(s)] = 1.0
    return ids, mask


def length_buckets(lengths, batch_size: int, rng) -> list[numpy.ndarray]:
    """길이가 비슷한 글끼리 묶어 패딩 낭비를 줄인다. 배치 순서는 섞는다."""
    order = numpy.argsort(numpy.asarray(lengths) + rng.random(len(lengths)))
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return batches
