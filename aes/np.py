"""배열 백엔드. 교재 common/np.py와 같은 방식으로 numpy 또는 cupy를 `np`로 내보낸다.

    AES_BACKEND=cupy python train.py ...   # GPU (교재 config.GPU = True와 같다)
    python train.py ...                    # CPU numpy (기본)

모든 계층의 forward/backward는 이 저장소에서 직접 썼다. cupy는 numpy와 같은 API를 GPU에서
실행하는 배열 라이브러리일 뿐이고, 자동 미분이나 신경망 계층은 쓰지 않는다.
백엔드는 프로세스 시작 시 한 번 정해지므로 다른 aes 모듈보다 먼저 환경 변수를 정해야 한다.
"""
import os

BACKEND = os.environ.get("AES_BACKEND", "numpy").lower()
GPU = BACKEND == "cupy"

if GPU:
    import cupy as np  # noqa: F401
    np.cuda.set_allocator(np.cuda.MemoryPool().malloc)
    if not hasattr(np, "add") or not hasattr(np.add, "at"):
        np.add.at = np.scatter_add  # 교재와 같은 대체 (오래된 cupy)
else:
    import numpy as np  # noqa: F401


def to_cpu(x):
    """백엔드 배열 → numpy 배열."""
    import numpy
    if GPU and not isinstance(x, numpy.ndarray):
        return np.asnumpy(x)
    return numpy.asarray(x)


def to_gpu(x):
    """numpy 배열 → 백엔드 배열 (CPU 모드면 그대로)."""
    return np.asarray(x) if GPU else x
