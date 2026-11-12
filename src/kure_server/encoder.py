from typing import Literal, Protocol

import numpy as np

InputType = Literal["query", "document"] | None


class Encoder(Protocol):
    device: str

    def count_tokens(self, texts: list[str], input_type: InputType) -> list[int]: ...

    # (n, 2048) float32, L2 정규화됨
    def encode(self, texts: list[str], input_type: InputType) -> np.ndarray: ...


# 특수 토큰 포함 여부는 공식 API 의 prompt_tokens 와 맞는 쪽으로 정했다(test_parity 가 판정)
COUNT_SPECIAL_TOKENS = True  # 실측: True 일 때 fixture 30건과 배치 합계 전부 일치


# 실측(MPS, 8건 배치): 토큰 ~1800 → 피크 +2GB, ~3600 → +3GB, ~7200 → +7.2GB. 2048 초과면 batch_size=1 로 메모리 급증을 막는다
LONG_TEXT_TOKENS = 2048
DEFAULT_BATCH_SIZE = 32  # sentence-transformers 기본값


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    import torch  # 지연 import: fake encoder 테스트를 느리게 만들지 않는다

    return "mps" if torch.backends.mps.is_available() else "cpu"


class KureEncoder:
    def __init__(self, model, device: str) -> None:
        self._model = model
        self.device = device

    @classmethod
    def load(cls, settings) -> "KureEncoder":
        import torch
        from sentence_transformers import SentenceTransformer

        device = pick_device(settings.device)
        dtype = torch.bfloat16 if device == "mps" else torch.float32  # bf16 실측 최소 cos: 공식 0.99948, fp32 CPU 0.99989
        model = SentenceTransformer(
            settings.model_id, revision=settings.revision, device=device, model_kwargs={"dtype": dtype}
        )
        return cls(model, device)

    def _prefix(self, input_type: InputType) -> str:
        return "" if input_type is None else self._model.prompts[input_type]

    def count_tokens(self, texts: list[str], input_type: InputType) -> list[int]:
        prefix = self._prefix(input_type)
        tokenizer = self._model.tokenizer
        return [
            len(tokenizer([prefix + t], add_special_tokens=COUNT_SPECIAL_TOKENS)["input_ids"][0]) for t in texts
        ]

    def encode(self, texts: list[str], input_type: InputType) -> np.ndarray:
        is_long = max(self.count_tokens(texts, input_type)) > LONG_TEXT_TOKENS
        out = self._model.encode(
            texts, prompt_name=input_type, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False, batch_size=1 if is_long else DEFAULT_BATCH_SIZE,
        )
        return np.asarray(out, dtype=np.float32)
