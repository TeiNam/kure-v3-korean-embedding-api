from typing import Protocol

from kure_server.config import MAX_TOKENS, RERANKER_MODEL_ID, RERANKER_REVISION, Settings
from kure_server.encoder import DEFAULT_BATCH_SIZE, pick_device

# 실측(MPS, fp32, 32쌍 배치, phys_footprint_peak): ~980토큰×32 → 유휴 대비 +2.0GB, 512 초과면 batch_size=1 (20쌍×4000토큰 한 건씩 +1.0GB). sparse 와 같은 값으로 맞춤
RERANK_LONG_PAIR_TOKENS = 512


def truncate_to_max_tokens(tokenizer, texts: list[str]) -> list[str]:
    """각 텍스트를 MAX_TOKENS 토큰 끝 위치에서 문자열로 자른다(한도 이내면 그대로).

    fast 토크나이저는 잘라내기 전에 전체 텍스트를 토크나이즈하므로, 긴 질의를 문서 수만큼
    쌍으로 넘기면 메모리가 문서 수에 비례해 늘어난다. 먼저 한 번씩만 잘라 쌍 토크나이즈를 막는다.
    longest_first 쌍 잘림은 MAX_TOKENS 초과분을 어차피 버리므로 모델 입력은 달라지지 않는다.
    """
    if not texts:
        return []
    enc = tokenizer(
        texts, truncation=True, max_length=MAX_TOKENS,
        return_offsets_mapping=True, add_special_tokens=False,
    )
    return [
        text if len(offsets) < MAX_TOKENS else text[: offsets[-1][1]]
        for text, offsets in zip(texts, enc["offset_mapping"])
    ]


class Reranker(Protocol):
    device: str

    # 질의-문서 쌍별 토큰 수(잘림 반영)
    def count_tokens(self, query: str, documents: list[str]) -> list[int]: ...

    # sigmoid 점수, 입력 순서
    def score(self, query: str, documents: list[str]) -> list[float]: ...


class KureReranker:
    def __init__(self, model, device: str) -> None:
        self._model = model
        self.device = device

    @classmethod
    def load(cls, settings: Settings) -> "KureReranker":
        # 지연 import: 기본 테스트 스위트가 torch 를 읽지 않게 한다
        import torch
        from sentence_transformers import CrossEncoder

        device = pick_device(settings.device)
        # 체크포인트 dtype(fp32) 유지. 점수 = sigmoid(logit) 을 기본값에 맡기지 않고 명시한다
        model = CrossEncoder(
            RERANKER_MODEL_ID, revision=RERANKER_REVISION, device=device,
            max_length=MAX_TOKENS, activation_fn=torch.nn.Sigmoid(),
        )
        return cls(model, device)

    def _truncate(self, query: str, documents: list[str]) -> tuple[str, list[str]]:
        tokenizer = self._model.tokenizer
        return truncate_to_max_tokens(tokenizer, [query])[0], truncate_to_max_tokens(tokenizer, documents)

    def _count(self, query: str, documents: list[str]) -> list[int]:
        # 모델과 같은 쌍 토크나이즈(특수 토큰 포함, MAX_TOKENS 에서 잘림). 입력은 이미 사전 절단됨
        enc = self._model.tokenizer(
            [query] * len(documents), documents, truncation=True, max_length=MAX_TOKENS,
        )
        return [len(ids) for ids in enc["input_ids"]]

    def count_tokens(self, query: str, documents: list[str]) -> list[int]:
        return self._count(*self._truncate(query, documents))

    def score(self, query: str, documents: list[str]) -> list[float]:
        query, documents = self._truncate(query, documents)
        is_long = max(self._count(query, documents)) > RERANK_LONG_PAIR_TOKENS
        out = self._model.predict(
            [(query, d) for d in documents], show_progress_bar=False,
            batch_size=1 if is_long else DEFAULT_BATCH_SIZE, convert_to_numpy=True,
        )
        return [float(x) for x in out]
