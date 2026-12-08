"""격자(grid) × seed를 매니페스트(한 줄 = train.py 인자)로 펼친다.

    python slurm/make_sweep.py --name s2_unit --config configs/bilstm_attn.yaml \
        --grid data.unit=char,jamo,morph_all,morph_content --seeds 0 1 2
    → slurm/manifests/s2_unit.txt  (4 × 3 = 12줄), 실행 이름은 s2_unit__unit-char__s0 처럼 붙는다.

--fixed는 모든 줄에 같이 붙는 덮어쓰기다.
"""
import argparse
import itertools
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--grid", nargs="*", default=[], metavar="KEY=V1,V2")
    ap.add_argument("--fixed", nargs="*", default=[], metavar="KEY=V")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--script", default="train.py")
    args = ap.parse_args()
    keys = [g.split("=", 1)[0] for g in args.grid]
    vals = [g.split("=", 1)[1].split(",") for g in args.grid]
    lines = []
    for combo in itertools.product(*vals):
        for s in args.seeds:
            tag = "__".join(f"{k.split('.')[-1]}-{v}" for k, v in zip(keys, combo))
            name = "__".join(x for x in (args.name, tag, f"s{s}") if x)
            sets = [f"{k}={v}" for k, v in zip(keys, combo)] + args.fixed + [f"train.seed={s}"]
            lines.append(f"{args.script} --config {args.config} --name {name} --set {' '.join(sets)}")
    out = Path(__file__).parent / "manifests" / f"{args.name}.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} runs -> {out}")


if __name__ == "__main__":
    main()
