import copy
import sys

import uvicorn

from kure_server.app import create_app
from kure_server.config import PROFILES, RERANKER_PUBLIC_NAME, SPARSE_PUBLIC_NAME, Settings, load_settings
from kure_server.encoder import KureEncoder
from kure_server.reranker import KureReranker
from kure_server.sparse_encoder import KureSparseEncoder


def build_log_config() -> dict:
    """uvicorn 기본 로깅에 시각과 kure_server 로거를 더한다(루트 핸들러가 없어 요청 로그가 사라지는 문제 방지)."""
    config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    for name in ("default", "access"):
        fmt = config["formatters"][name]["fmt"]
        config["formatters"][name]["fmt"] = "%(asctime)s " + fmt
    config["loggers"]["kure_server"] = {"handlers": ["default"], "level": "INFO", "propagate": False}
    return config


def profile_factories(settings: Settings) -> dict:
    """프로파일이 켜는 모델의 팩토리만 담은 create_app kwargs(꺼진 모델은 None)."""
    enabled = PROFILES[settings.profile]
    return {
        "reranker_factory": (lambda: KureReranker.load(settings)) if RERANKER_PUBLIC_NAME in enabled else None,
        "sparse_factory": (lambda: KureSparseEncoder.load(settings)) if SPARSE_PUBLIC_NAME in enabled else None,
    }


def main() -> None:
    try:
        settings = load_settings()
    except ValueError as e:
        # 설정 오류는 traceback 없이 메시지만 출력한다
        print(f"설정 오류: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    app = create_app(settings, lambda: KureEncoder.load(settings), **profile_factories(settings))
    uvicorn.run(app, host=settings.host, port=settings.port, workers=1, log_level="info", log_config=build_log_config())


if __name__ == "__main__":
    main()
