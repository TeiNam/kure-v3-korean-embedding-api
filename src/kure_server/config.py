import os
from collections.abc import Mapping
from dataclasses import dataclass

MODEL_ID = "nlpai-lab/KURE-v3"
MODEL_REVISION = "73d5e710bc0b1f324a60746922cbad6d38f480d4"
PUBLIC_MODEL_NAME = "kure-v3"
ALLOWED_DIMENSIONS = (256, 512, 768, 1024, 2048)
MAX_INPUTS = 8
MAX_TOKENS = 8192
MAX_BODY_BYTES = 10_000_000
MAX_DOCUMENTS = 100

SPARSE_MODEL_ID = "nlpai-lab/KURE-Sparse-base"
SPARSE_REVISION = "aea9e3ffc54cdb126753bfea2e1faae812a81b60"
SPARSE_PUBLIC_NAME = "kure-sparse-base"
RERANKER_MODEL_ID = "nlpai-lab/KURE-Reranker-nano"
RERANKER_REVISION = "ad02a90a6bb00811bc9bfe9fdf2f0fdb7f89ad64"
RERANKER_PUBLIC_NAME = "kure-reranker-nano"
EN_VOCAB_REPO = "google-bert/bert-base-uncased"
EN_VOCAB_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"

# 로드 순서이자 /v1/models 노출 순서
MODEL_TASKS = {PUBLIC_MODEL_NAME: "embedding", RERANKER_PUBLIC_NAME: "rerank", SPARSE_PUBLIC_NAME: "sparse-embedding"}
# KURE_PROFILE 별로 로드할 공개 모델 ID(로드 순서)
PROFILES = {
    "dense": (PUBLIC_MODEL_NAME,),
    "dense-rerank": (PUBLIC_MODEL_NAME, RERANKER_PUBLIC_NAME),
    "dense-hybrid": (PUBLIC_MODEL_NAME, RERANKER_PUBLIC_NAME, SPARSE_PUBLIC_NAME),
}
DEFAULT_PROFILE = "dense-hybrid"
TASK_ENDPOINTS = {"embedding": "/v1/embeddings", "sparse-embedding": "/v1/sparse-embeddings", "rerank": "/v1/rerank"}


@dataclass(frozen=True)
class Settings:
    api_keys: tuple[str, ...]
    host: str
    port: int
    device: str | None
    model_id: str
    revision: str
    profile: str


def load_settings(env: Mapping[str, str] = os.environ) -> Settings:
    # 쉼표로 구분된 키에서 공백과 빈 항목을 제거한다
    keys = tuple(k.strip() for k in env.get("KURE_SERVER_API_KEYS", "").split(",") if k.strip())
    if not keys:
        raise ValueError("KURE_SERVER_API_KEYS 에 API 키가 하나 이상 필요합니다")
    raw_port = env.get("KURE_PORT", "8000")
    try:
        port = int(raw_port)
    except ValueError:
        raise ValueError(f"KURE_PORT 는 정수여야 합니다: {raw_port!r}") from None
    profile = env.get("KURE_PROFILE", "").strip().lower() or DEFAULT_PROFILE
    if profile not in PROFILES:
        raise ValueError(f"KURE_PROFILE 는 {' | '.join(PROFILES)} 중 하나여야 합니다: {profile!r}")
    return Settings(
        api_keys=keys,
        host=env.get("KURE_HOST", "127.0.0.1"),
        port=port,
        device=env.get("KURE_DEVICE") or None,
        model_id=MODEL_ID,
        revision=env.get("KURE_MODEL_REVISION") or MODEL_REVISION,
        profile=profile,
    )
