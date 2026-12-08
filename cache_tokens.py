"""모든 분할을 미리 토큰화해 data/cache/에 저장한다. 스윕을 제출하기 전에 한 번 돌린다
(배열 작업 수십 개가 동시에 Kiwi를 돌리지 않게).

    python cache_tokens.py --units char jamo eojeol morph_all morph_content
"""
import argparse

from aes import pipeline as P


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--units", nargs="+", default=["char", "jamo", "eojeol", "morph_all", "morph_content"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for unit in args.units:
        cfg = {"data": {"dir": args.data, "unit": unit, "num_workers": args.workers}}
        for split in ("train", "val", "test"):
            toks = P.tokens_for(cfg, split, P.load(cfg, split))
            n = [len(t) for t in toks]
            print(f"{unit:14} {split:5} {len(toks):6,}편  토큰 평균 {sum(n) / len(n):7.1f}  최대 {max(n):6,}")


if __name__ == "__main__":
    main()
