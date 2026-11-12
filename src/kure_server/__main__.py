import copy
import sys

import uvicorn

from kure_server.app import create_app
from kure_server.config import load_settings
from kure_server.encoder import KureEncoder


def build_log_config() -> dict:
    """uvicorn 기본 로깅에 시각과 kure_server 로거를 더한다(루트 핸들러가 없어 요청 로그가 사라지는 문제 방지)."""
    config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    for name in ("default", "access"):
        fmt = config["formatters"][name]["fmt"]
        config["formatters"][name]["fmt"] = "%(asctime)s " + fmt
    config["loggers"]["kure_server"] = {"handlers": ["default"], "level": "INFO", "propagate": False}
    return config


def main() -> None:
    try:
        settings = load_settings()
    except ValueError as e:
        # 설정 오류는 traceback 없이 메시지만 출력한다
        print(f"설정 오류: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    app = create_app(settings, lambda: KureEncoder.load(settings))
    uvicorn.run(app, host=settings.host, port=settings.port, workers=1, log_level="info", log_config=build_log_config())


if __name__ == "__main__":
    main()
