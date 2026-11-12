import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger("kure_server")


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type
        self.param = param
        self.code = code


def error_response(status: int, message: str, type: str, param: str | None, code: str | None) -> JSONResponse:
    body = {"error": {"message": message, "type": type, "param": param, "code": code}}
    return JSONResponse(status_code=status, content=body)


def validation_envelope(errors: list[dict]) -> JSONResponse:
    """pydantic/FastAPI 검증 에러 목록을 OpenAI 형식 400 응답으로 바꾼다."""
    first = errors[0] if errors else {}
    loc = [p for p in first.get("loc", ()) if p != "body"]
    # JSON 디코드 에러의 loc 은 정수 오프셋이므로 문자열 필드명일 때만 param 으로 쓴다
    param = loc[0] if loc and isinstance(loc[0], str) else None
    return error_response(400, first.get("msg", "invalid request"), "invalid_request_error", param, None)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.status, exc.message, exc.type, exc.param, exc.code)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return validation_envelope(exc.errors())

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        # 상세는 서버 로그에만 남기고 클라이언트에는 일반 문구만 보낸다
        logger.error("처리되지 않은 예외", exc_info=exc)
        return error_response(500, "Internal server error", "api_error", None, "worker_error")
