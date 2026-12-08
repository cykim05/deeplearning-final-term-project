"""Part 1(korean_word2vec)의 numpy CBOW로 AES 학습 글의 토큰 임베딩을 미리 학습한다 → results/w2v/<name>/

    python pretrain_w2v.py --config configs/w2v_morph.yaml

train 글만 쓴다 (val/test 본문은 쓰지 않는다). 결과(vectors.npy, vocab.json)는 model.emb_init으로 쓴다.
"""
import json
import time

from aes.config import ROOT, limit_threads, load_config

cfg, _ = load_config(description=__doc__)
limit_threads(cfg["train"].get("threads", 8))

import numpy as np  # noqa: E402

from aes import pipeline as P  # noqa: E402
from w2v.model import MODELS  # noqa: E402
from w2v.trainer import OPTIMIZERS, Trainer, anisotropy  # noqa: E402
from w2v.vocab import Vocab  # noqa: E402


def main():
    out = ROOT / "results" / "w2v" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    df = P.load(cfg, "train")
    docs = P.tokens_for(cfg, "train", df)
    m, t, v = cfg["model"], cfg["train"], cfg["vocab"]
    vocab = Vocab.build(docs, v["min_count"], v.get("max_vocab"))
    ids, _ = vocab.encode(docs)
    print(f"어휘 {len(vocab):,}개, 학습 토큰 {len(ids):,}개")
    model = MODELS[m["type"]](len(vocab), m["hidden_size"], vocab.counts, sample_size=m["negative"], seed=t["seed"])
    trainer = Trainer(model, OPTIMIZERS[t.get("optimizer", "adam")](lr=t["lr"]))
    t0 = time.time()
    trainer.fit(ids, vocab.counts, window=m["window"], epochs=t["epochs"], batch_size=t["batch_size"],
                sample=t["sample"], seed=t["seed"], log_every=t.get("log_every", 500), log=print)
    np.save(out / "vectors.npy", model.word_vecs.astype(np.float32))
    vocab.save(out / "vocab.json")
    meta = {"config": cfg, "vocab": len(vocab), "tokens": int(len(ids)), "seconds": round(time.time() - t0, 1),
            "anisotropy": anisotropy(model.word_vecs)}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
