import os
from collections.abc import Mapping
from dataclasses import dataclass

MODEL_ID = "nlpai-lab/KURE-v3"
MODEL_REVISION = "73d5e710bc0b1f324a60746922cbad6d38f480d4"
PUBLIC_MODEL_NAME = "kure-v3"
ALLOWED_DIMENSIONS = (256, 512, 768, 1024, 2048)
MAX_INPUTS = 8
MAX_TOKENS = 8192
MAX_BODY_BYTES = 2_000_000


@dataclass(frozen=True)
class Settings:
    api_keys: tuple[str, ...]
    host: str
    port: int
    device: str | None
    model_id: str
    revision: str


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
    return Settings(
        api_keys=keys,
        host=env.get("KURE_HOST", "127.0.0.1"),
        port=port,
        device=env.get("KURE_DEVICE") or None,
        model_id=MODEL_ID,
        revision=env.get("KURE_MODEL_REVISION") or MODEL_REVISION,
    )
