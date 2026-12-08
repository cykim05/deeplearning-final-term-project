"""채점기 속이기 실험의 글 변형이 의도대로 동작하는지 (모델 없이)."""
import numpy as np

from analysis.gaming import filler, keyword, offtopic, repeat, sentences, shuffle

TEXT = "첫 문장이다. 둘째 문장이다! 셋째 문장인가? 마지막 문장이다."


def test_sentences():
    assert sentences(TEXT) == ["첫 문장이다.", "둘째 문장이다!", "셋째 문장인가?", "마지막 문장이다."]


def test_strength_zero_is_identity():
    rng = np.random.default_rng(0)
    assert filler(TEXT, 0, rng) == TEXT
    assert keyword(TEXT, ["실험", "온도(기온)"], 0) == TEXT
    assert repeat(TEXT, 1.0, rng) == TEXT


def test_deterministic():
    a = repeat(TEXT, 2.0, np.random.default_rng(3)), shuffle(TEXT, np.random.default_rng(3))
    b = repeat(TEXT, 2.0, np.random.default_rng(3)), shuffle(TEXT, np.random.default_rng(3))
    assert a == b


def test_shuffle_keeps_sentences():
    out = shuffle(TEXT, np.random.default_rng(1))
    assert sorted(sentences(out)) == sorted(sentences(TEXT))


def test_repeat_length_and_content():
    out = repeat(TEXT, 2.0, np.random.default_rng(0))
    assert len(out) >= 2 * len(TEXT)
    assert set(sentences(out)) == set(sentences(TEXT))


def test_keyword_and_offtopic():
    assert keyword(TEXT, ["실험", "온도(기온)"], 2).endswith("실험, 온도. 실험, 온도.")
    assert offtopic(TEXT, "가. 나. 다.", 2) == TEXT + " 가. 나."
