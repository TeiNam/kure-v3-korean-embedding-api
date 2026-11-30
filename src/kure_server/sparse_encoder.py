from typing import Literal, Protocol

from kure_server.config import (
    EN_VOCAB_REPO, EN_VOCAB_REVISION, MAX_TOKENS, SPARSE_MODEL_ID, SPARSE_REVISION, Settings,
)
from kure_server.encoder import DEFAULT_BATCH_SIZE, pick_device

SparseInputType = Literal["query", "document"]


class SparseEncoder(Protocol):
    device: str
    dimension: int
    supports_token_names: bool

    # 토큰 수(잘림 반영)
    def count_tokens(self, texts: list[str], input_type: SparseInputType) -> list[int]: ...

    # 텍스트마다 {인덱스: 가중치}, 0 초과 값만
    def encode(self, texts: list[str], input_type: SparseInputType) -> list[dict[int, float]]: ...

    def token_names(self, indices: list[int]) -> list[str]: ...


# 실측(MPS, fp32, 8건 배치, phys_footprint_peak): ~980토큰에서 유휴 대비 +3.0GB 로 예산 한계, 512 초과면 batch_size=1 (8×8000토큰 한 건씩 +1.0GB)
SPARSE_LONG_TEXT_TOKENS = 512
EN_VOCAB_SIZE = 30_522  # 인덱스 [0, 30522) 는 영어 BERT 어휘, 이후는 다국어 어휘(id - 30522)


class KureSparseEncoder:
    # 공식 fixture single 20건의 토큰 이름 10,416개가 모두 일치함을 확인했다
    supports_token_names = True

    def __init__(self, model, device: str, en_vocab: list[str]) -> None:
        self._model = model
        self.device = device
        self._en_vocab = en_vocab
        self.dimension = model.get_embedding_dimension()

    @classmethod
    def load(cls, settings: Settings) -> "KureSparseEncoder":
        # 지연 import: 기본 테스트 스위트가 torch 를 읽지 않게 한다
        from huggingface_hub import hf_hub_download, snapshot_download
        from sentence_transformers import SparseEncoder

        device = pick_device(settings.device)
        # 원격 코드(milco)를 실행하므로 trust_remote_code 는 반드시 고정 revision 과 함께만 쓴다.
        # 원격 코드가 fp32 로 올리므로 dtype 은 건드리지 않는다
        # 로컬 경로로 넘긴다: 원격 코드는 로컬 tokenizer_config.json 이 없으면 고정되지 않은 BAAI/bge-m3-unsupervised 를 받아 실행한다
        local_dir = snapshot_download(SPARSE_MODEL_ID, revision=SPARSE_REVISION)
        model = SparseEncoder(local_dir, trust_remote_code=True, device=device)
        # 원격 get_vocab() 은 게이트된 naver/splade-v3 를 쓰므로, 고정된 공개 vocab.txt 로 대체한다
        vocab_path = hf_hub_download(EN_VOCAB_REPO, "vocab.txt", revision=EN_VOCAB_REVISION)
        with open(vocab_path, encoding="utf-8") as f:
            en_vocab = f.read().split("\n")
        if en_vocab and en_vocab[-1] == "":
            en_vocab.pop()  # 끝 개행이 만드는 빈 항목
        if len(en_vocab) != EN_VOCAB_SIZE:
            raise RuntimeError(f"영어 vocab 크기가 {EN_VOCAB_SIZE} 이 아닙니다: {len(en_vocab)}")
        return cls(model, device, en_vocab)

    def count_tokens(self, texts: list[str], input_type: SparseInputType) -> list[int]:
        # 모델 자체 토크나이저, MAX_TOKENS 에서 잘림(query/document 프롬프트는 비어 있어 동일)
        enc = self._model.tokenizer(texts, truncation=True, max_length=MAX_TOKENS)
        return [len(ids) for ids in enc["input_ids"]]

    def encode(self, texts: list[str], input_type: SparseInputType) -> list[dict[int, float]]:
        is_long = max(self.count_tokens(texts, input_type)) > SPARSE_LONG_TEXT_TOKENS
        encode = self._model.encode_query if input_type == "query" else self._model.encode_document
        out = encode(texts, convert_to_tensor=True, show_progress_bar=False,
                     batch_size=1 if is_long else DEFAULT_BATCH_SIZE)
        rows = []
        for i in range(len(texts)):
            row = out[i].to_dense() if out[i].is_sparse else out[i]
            idx = row.nonzero().flatten()
            vals = row[idx]
            rows.append({int(k): float(v) for k, v in zip(idx.tolist(), vals.tolist()) if v > 0})
        return rows

    def token_names(self, indices: list[int]) -> list[str]:
        tokenizer = self._model.tokenizer
        return [
            "e_" + self._en_vocab[i] if i < EN_VOCAB_SIZE else "m_" + tokenizer.convert_ids_to_tokens(i - EN_VOCAB_SIZE)
            for i in indices
        ]
