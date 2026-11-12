import asyncio
import hmac
import json
import logging
import time
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from kure_server.config import MAX_BODY_BYTES, MAX_TOKENS, PUBLIC_MODEL_NAME, Settings
from kure_server.encoder import Encoder
from kure_server.errors import ApiError, error_response, install_error_handlers, validation_envelope
from kure_server.schemas import EmbeddingRequest
from kure_server.vectors import to_base64, truncate_normalize

logger = logging.getLogger("kure_server")

BEARER_SCHEME = "bearer"
MAX_ECHOED_MODEL_CHARS = 64


async def require_api_key(request: Request) -> None:
    header = request.headers.get("authorization")
    if header is None:
        raise ApiError(401, "Missing API key", code="missing_api_key")
    # 스킴 이름은 대소문자 무관(RFC 9110), 토큰은 첫 공백 뒤를 그대로(strip 없이) 비교한다
    scheme, _, token = header.partition(" ")
    if scheme.lower() != BEARER_SCHEME:
        token = ""
    # 상수 시간 비교: 모든 키를 끝까지 평가한 뒤 any 로 합친다(조기 종료 없음)
    matches = [hmac.compare_digest(token.encode(), k.encode()) for k in request.app.state.settings.api_keys]
    is_valid = bool(token) and any(matches)
    if not is_valid:
        raise ApiError(401, "Invalid API key", code="invalid_api_key")


async def require_ready(request: Request) -> Encoder:
    state = request.app.state
    if state.load_status != "ready":
        raise ApiError(503, "Model is not available", type="api_error", code="api_unavailable")
    return state.encoder


class BodySizeLimitMiddleware:
    """본문이 MAX_BODY_BYTES 를 넘으면 413. Content-Length 는 믿지 않고 실제 수신 바이트를 항상 센다."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            await self._reject(scope, receive, send)
            return
        # shortcut: 모든 요청을 상한(2MB)까지 메모리에 버퍼링한다(CL+chunked 우회 방지), 스트리밍이 필요해지면 교체
        messages, total = [], 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                break
            messages.append(message)
            total += len(message.get("body", b""))
            if total > MAX_BODY_BYTES:
                await self._reject(scope, receive, send)
                return
            if not message.get("more_body", False):
                break
        replay = iter(messages)

        async def replay_receive():
            return next(replay, None) or await receive()

        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _reject(scope, receive, send) -> None:
        response = error_response(413, "Request body too large", "invalid_request_error", None, None)
        await response(scope, receive, send)


async def _read_json(request: Request):
    try:
        return json.loads(await request.body())
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:  # 깊게 중첩된 JSON 은 RecursionError
        raise ApiError(400, f"Invalid JSON body: {exc}") from None


def _shorten(value: str) -> str:
    # 에코하는 클라이언트 입력 길이를 제한한다
    if len(value) <= MAX_ECHOED_MODEL_CHARS:
        return value
    return value[:MAX_ECHOED_MODEL_CHARS] + "…"


def _log_request(n_inputs: int, prompt_tokens: int, dimensions: int, status: int, started: float) -> None:
    logger.info("n_inputs=%d prompt_tokens=%d dimensions=%d status=%d ms=%d",
                n_inputs, prompt_tokens, dimensions, status, (time.perf_counter() - started) * 1000)


def _load_encoder(app: FastAPI, factory: Callable[[], Encoder]) -> None:
    try:
        encoder = factory()
    except Exception:
        logger.exception("모델 로드 실패")
        app.state.load_status = "failed"
        return
    app.state.encoder = encoder
    app.state.load_status = "ready"  # encoder 설정 후에 상태를 바꾼다


def create_app(settings: Settings, encoder_factory: Callable[[], Encoder]) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        threading.Thread(target=_load_encoder, args=(app, encoder_factory), daemon=True).start()
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.encoder = None
    app.state.load_status = "loading"  # loading | ready | failed
    install_error_handlers(app)
    app.add_middleware(BodySizeLimitMiddleware)

    @app.get("/health")
    async def health(request: Request):
        state = request.app.state
        if state.load_status != "ready":
            return JSONResponse(status_code=503, content={"status": state.load_status})
        return {
            "status": "ok",
            "model": PUBLIC_MODEL_NAME,
            "device": state.encoder.device,
            "revision": settings.revision,
        }

    @app.get("/v1/models", dependencies=[Depends(require_api_key)])
    async def list_models():
        model = {
            "id": PUBLIC_MODEL_NAME, "object": "model", "created": 0, "owned_by": "nlpai-lab",
            "task": "embedding", "alias_for": None, "status": "active",
            "sunset": None, "replacement": None,
        }
        return {"object": "list", "data": [model]}

    # 본문 파라미터를 선언하지 않는다: FastAPI 는 의존성보다 먼저 본문 JSON 을 파싱하므로,
    # 선언하면 인증/준비 상태보다 400 이 앞선다. 본문은 핸들러 안에서 직접 읽어 검증한다.
    # 추론은 한 번에 하나만 실행한다. asyncio.Lock 이라 대기자는 코루틴이며 스레드풀 토큰을 잡지 않는다.
    app.state.inference_lock = asyncio.Lock()

    @app.post("/v1/embeddings", dependencies=[Depends(require_api_key)])
    async def embeddings(request: Request, encoder: Encoder = Depends(require_ready)):
        started = time.perf_counter()
        payload = await _read_json(request)
        try:
            body = EmbeddingRequest.model_validate(payload)
        except ValidationError as exc:
            # RequestValidationError 핸들러와 같은 봉투/param 규칙
            return validation_envelope(exc.errors())
        if body.model != PUBLIC_MODEL_NAME:
            raise ApiError(404, f"The model '{_shorten(body.model)}' does not exist", code="model_not_found", param="model")
        texts = body.texts
        input_type = body.input_type

        def run() -> tuple[list[int], object]:
            counts = encoder.count_tokens(texts, input_type)
            if max(counts) > MAX_TOKENS:
                return counts, None
            return counts, encoder.encode(texts, input_type)

        async with app.state.inference_lock:
            # 락을 기다리는 동안 클라이언트가 끊겼다면 추론을 건너뛴다(재시도로 인한 부하 증폭 방지)
            if await request.is_disconnected():
                return JSONResponse(status_code=408, content={"error": {
                    "message": "Client disconnected", "type": "invalid_request_error", "param": None, "code": None}})
            counts, raw = await run_in_threadpool(run)
        prompt_tokens = sum(counts)
        if raw is None:
            _log_request(len(texts), prompt_tokens, body.dimensions, 400, started)
            raise ApiError(400, f"Input exceeds the maximum context length of {MAX_TOKENS} tokens",
                           param="input", code="context_length_exceeded")
        vectors = truncate_normalize(raw, body.dimensions)
        encode = to_base64 if body.encoding_format == "base64" else (lambda v: v.tolist())
        data = [{"object": "embedding", "index": i, "embedding": encode(v)} for i, v in enumerate(vectors)]
        _log_request(len(texts), prompt_tokens, body.dimensions, 200, started)
        return {"object": "list", "data": data, "model": PUBLIC_MODEL_NAME,
                "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens}}

    return app
