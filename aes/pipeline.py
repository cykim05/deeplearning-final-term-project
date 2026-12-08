"""설정 하나로 데이터 → 토큰 → 텐서를 만드는 공통 코드 (train.py, predict.py가 같이 쓴다)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy

from . import features as F
from .config import ROOT, data_dir
from .data import TRAITS, load_split
from .tokenize import Tokenizer
from .vocab import Vocab

CACHE = ROOT / "data" / "cache"   # data_dir이 tests/fixtures여도 캐시는 data/ 아래 (gitignore)


def tokens_for(cfg, split: str, df, unit: str | None = None) -> list[list[str]]:
    """토큰화 결과를 data/cache/<unit>_<split>.json에 저장해 두고 다시 쓴다 (Kiwi가 느리므로).
    unit을 주면 설정의 data.unit 대신 그 단위로 (이중 단위 모델의 둘째 갈래)."""
    unit = unit or cfg["data"]["unit"]
    src = cfg["data"].get("dir", "data")
    tag = "" if src == "data" else "_" + "".join(c if c.isalnum() else "-" for c in src)
    path = CACHE / f"{unit}{tag}_{split}.json"             # 다른 데이터(tests/fixtures)가 실제 캐시를 덮어쓰지 않게
    if path.exists():
        toks = json.loads(path.read_text(encoding="utf-8"))
        if len(toks) == len(df):
            return toks
    toks = Tokenizer(unit, cfg["data"].get("num_workers", 4)).batch(df.text.tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{numpy.random.randint(1 << 30)}")
    tmp.write_text(json.dumps(toks, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)                                       # 병렬 작업끼리 덮어써도 깨지지 않게
    return toks


def traits_of(cfg):
    return cfg["model"].get("traits", TRAITS)


def load(cfg, split):
    return load_split(data_dir(cfg), split)


def embedding_init(cfg, vocab: Vocab):
    """model.emb_init: null | results/w2v/<이름> (pretrain_w2v.py 출력). 없는 단어는 작은 난수."""
    src = cfg["model"].get("emb_init")
    if not src:
        return None, 0.0
    src = ROOT / src
    vecs = numpy.load(src / "vectors.npy")
    words = json.loads((src / "vocab.json").read_text(encoding="utf-8"))
    words = words["words"] if isinstance(words, dict) else words
    w2i = {w: i for i, w in enumerate(words)}
    rng = numpy.random.default_rng(cfg["train"]["seed"])
    E = (rng.standard_normal((len(vocab), vecs.shape[1])) * vecs.std()).astype(numpy.float32)
    hit = 0
    for i, t in enumerate(vocab.itos):
        if t in w2i:
            E[i] = vecs[w2i[t]]
            hit += 1
    return E, hit / max(len(vocab) - 2, 1)


def prompt_seqs(cfg, df, vocab: Vocab):
    """model.prompt_attn용: 글마다 (지시문 + 핵심어) 토큰 id 목록. 지시문은 60개뿐이라 캐시 없이 바로 토큰화한다."""
    if not cfg["model"].get("prompt_attn"):
        return None
    texts = [p + " " + " ".join(k.split("(")[0] for k in (kw or [])) for p, kw in zip(df.prompt, df.keywords)]
    uniq = sorted(set(texts))
    tok = dict(zip(uniq, Tokenizer(cfg["data"]["unit"], 1).batch(uniq)))
    return [vocab.encode(tok[t]) or [1] for t in texts]


def feature_fn(cfg, train_df):
    groups = cfg.get("features", {}).get("groups") or []
    if not groups:
        return None, 0
    std = F.Standardizer().fit(F.compute(train_df, groups))
    return (lambda df: std(F.compute(df, groups))), len(F.compute(train_df.head(1), groups)[0])


def build_model(cfg, vocab, n_feats, vocab_b=None, train=True, emb_init=None):
    """설정에서 모델을 만든다. data.unit_b가 있으면 이중 단위 모델 (vocab_b = 둘째 갈래 어휘)."""
    from .models import AESModel, DualAESModel
    m = cfg["model"]
    common = dict(emb_dim=m.get("emb_dim", 128), hidden=m.get("hidden", 128), mlp=m.get("mlp", 128),
                  dropout=m.get("dropout", 0.2) if train else 0.0, n_feats=n_feats,
                  trait_weights=m.get("trait_weights"), seed=cfg["train"]["seed"])
    if cfg["data"].get("unit_b"):
        return DualAESModel([len(vocab), len(vocab_b)], len(traits_of(cfg)), route=m.get("route", "shared"), **common)
    return AESModel(len(vocab), len(traits_of(cfg)), encoder=m["encoder"], head=m["head"], emb_init=emb_init,
                    emb_freeze=m.get("emb_freeze", False), prompt_attn=m.get("prompt_attn", False), **common)


def load_run(run_dir):
    """학습한 실행 하나를 불러온다 → (cfg, model, vocab, feat). predict.py와 분석 스크립트가 같이 쓴다.
    이중 단위 모델이면 vocab은 (vocab, vocab_b) 튜플이다."""
    from .config import read_yaml
    run_dir = Path(run_dir)
    cfg = read_yaml(run_dir / "config.yaml")
    vocab = Vocab.load(run_dir / "vocab.json")
    vocab_b = Vocab.load(run_dir / "vocab_b.json") if cfg["data"].get("unit_b") else None
    feat, n_feats = feature_fn(cfg, load(cfg, "train"))
    model = build_model(cfg, vocab, n_feats, vocab_b, train=False)
    model.load_state(numpy.load(run_dir / "model.npz"))
    return cfg, model, (vocab, vocab_b) if vocab_b else vocab, feat


def predict_df(run, df, tokens=None):
    """불러온 실행(load_run 결과)으로 임의의 글 DataFrame을 채점한다 (캐시 없이 토큰화). (N, n_traits)."""
    from .trainer import predict
    cfg, model, vocab, feat = run
    nw = cfg["data"].get("num_workers", 4)
    if tokens is None:
        tokens = Tokenizer(cfg["data"]["unit"], nw).batch(df.text.tolist())
    t = cfg["train"]
    if isinstance(vocab, tuple):                     # 이중 단위: 둘째 갈래도 토큰화
        tok_b = Tokenizer(cfg["data"]["unit_b"], nw).batch(df.text.tolist())
        seqs = ([vocab[0].encode(x) for x in tokens], [vocab[1].encode(x) for x in tok_b])
        return predict(model, seqs, feat(df) if feat else None, max_len=t.get("max_len"),
                       max_len_b=t.get("max_len_b", t.get("max_len")))
    return predict(model, [vocab.encode(x) for x in tokens], feat(df) if feat else None,
                   max_len=t.get("max_len"), pseqs=prompt_seqs(cfg, df, vocab))
