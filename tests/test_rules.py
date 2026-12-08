"""과제 규칙을 코드로 확인한다.

1. 딥러닝 라이브러리(PyTorch, TensorFlow, JAX 등)를 import하지 않는다 (쓰면 0점).
2. 공식 prepare.py / evaluate.py / baseline.py를 고치지 않았다 (ssuai/toy_aes와 sha256 비교).
"""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = {"torch", "tensorflow", "jax", "flax", "keras", "paddle", "mxnet", "transformers",
             "lightning", "pytorch_lightning", "chainer", "theano", "onnxruntime"}
OFFICIAL = {  # github.com/ssuai/toy_aes @ 151d2e7
    "prepare.py": "b8cc7efceb240167c2de1567e6b2459d7cf9fadb04d8ca0fb04cbeeb939ae180",
    "evaluate.py": "5c67ca1d7aa79710c124ead664028717653dc6f2fe070e90dac30ad962cf501a",
    "baseline.py": "8507454d80b44be26f30f2e93da0903b8ea1d8c2422ea5a3a91ee1cfcab56f58",
}


def _py_files():
    skip = {".venv", "venv", ".git", "data", "results"}
    return [p for p in ROOT.rglob("*.py") if not skip & set(p.relative_to(ROOT).parts)]


def test_no_deep_learning_frameworks():
    bad = []
    for p in _py_files():
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            bad += [f"{p.relative_to(ROOT)}: {n}" for n in names if n.split(".")[0] in FORBIDDEN]
    assert not bad, bad


def test_official_files_unchanged():
    for name, digest in OFFICIAL.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"{name}가 바뀌었습니다"
