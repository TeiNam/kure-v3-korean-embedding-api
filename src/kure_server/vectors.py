import base64

import numpy as np


def truncate_normalize(vectors: np.ndarray, dim: int) -> np.ndarray:
    """(n, 2048) 앞쪽 dim 개만 잘라 행마다 L2 정규화한다(MRL). 입력은 변경하지 않는다."""
    head = vectors[:, :dim].astype(np.float32)  # astype 은 항상 복사본을 만든다
    norms = np.linalg.norm(head, axis=1, keepdims=True)
    return head / np.maximum(norms, np.finfo(np.float32).tiny)


def to_base64(vector: np.ndarray) -> str:
    return base64.b64encode(np.asarray(vector, dtype="<f4").tobytes()).decode("ascii")
