import asyncio
import hmac
import json
import logging
import time
import threading
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import TypeVar

from fastapi.exceptions import RequestValidationError
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool

from kure_server.config import (
    MAX_BODY_BYTES, MAX_TOKENS, MODEL_TASKS, PUBLIC_MODEL_NAME, RERANKER_PUBLIC_NAME, RERANKER_REVISION,
    SPARSE_PUBLIC_NAME, SPARSE_REVISION, TASK_ENDPOINTS, Settings,
)
from kure_server.encoder import Encoder
from kure_server.reranker import Reranker
from kure_server.sparse_encoder import SparseEncoder
from kure_server.errors import ApiError, error_response, install_error_handlers
from kure_server.schemas import EmbeddingRequest, RerankRequest, SparseEmbeddingRequest
from kure_server.vectors import to_base64, truncate_normalize

logger = logging.getLogger("kure_server")

BEARER_SCHEME = "bearer"
MAX_ECHOED_MODEL_CHARS = 64
T = TypeVar("T")
B = TypeVar("B", bound=BaseModel)


@dataclass(frozen=True)
class ModelSlot:
    status: str  # loading | ready | failed
    model: object | None
    revision: str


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


def require_ready_for(name: str) -> Callable:
    """name 모델이 ready 면 모델 객체를, 아니면 503 을 내는 의존성."""

    async def dependency(request: Request):
        slot = request.app.state.models.get(name)
        if slot is None:  # 프로파일에서 꺼진 모델: 라우트는 두고 인증 뒤에 404
            raise ApiError(404, f"The model '{name}' is not enabled on this server "
                                f"(KURE_PROFILE={request.app.state.settings.profile})",
                           code="model_not_found", param="model")
        if slot.status != "ready":
            raise ApiError(503, "Model is not available", type="api_error", code="api_unavailable")
        return slot.model

    return dependency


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
        # shortcut: 모든 요청을 상한(MAX_BODY_BYTES)까지 메모리에 버퍼링한다(CL+chunked 우회 방지), 스트리밍이 필요해지면 교체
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


async def _parse_body(request: Request, schema: type[B], task: str) -> B:
    """본문 읽기 → 스키마 검증 → 모델/작업 일치 확인. 검증 실패는 전역 핸들러가 같은 400 봉투로 만든다."""
    payload = await _read_json(request)
    try:
        body = schema.model_validate(payload)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from None
    resolve_model(request, body.model, task)
    return body


def _shorten(value: str) -> str:
    # 에코하는 클라이언트 입력 길이를 제한한다
    if len(value) <= MAX_ECHOED_MODEL_CHARS:
        return value
    return value[:MAX_ECHOED_MODEL_CHARS] + "…"


def _log_request(endpoint: str, n_inputs: int, tokens: int, status: int, started: float) -> None:
    # 입력 텍스트는 절대 로깅하지 않는다
    logger.info("endpoint=%s n_inputs=%d tokens=%d status=%d ms=%d",
                endpoint, n_inputs, tokens, status, (time.perf_counter() - started) * 1000)


def resolve_model(request: Request, requested: str, task: str) -> None:
    """요청한 모델이 이 작업용이 아니면 404. 다른 작업용 서빙 모델이면 올바른 엔드포인트를 알려 준다."""
    served = request.app.state.models
    if MODEL_TASKS.get(requested) == task and requested in served:
        return
    if requested in served:
        endpoint = TASK_ENDPOINTS[MODEL_TASKS[requested]]
        raise ApiError(404, f"The model '{requested}' does not support this endpoint; use {endpoint}",
                       code="model_not_found", param="model")
    raise ApiError(404, f"The model '{_shorten(requested)}' does not exist", code="model_not_found", param="model")


async def run_inference(request: Request, fn: Callable[[], T]) -> T | None:
    """추론은 한 번에 하나만(asyncio.Lock 이라 대기자는 스레드풀 토큰을 잡지 않는다).
    락을 기다리는 동안 클라이언트가 끊겼다면 None 을 돌려 추론을 건너뛴다(재시도로 인한 부하 증폭 방지)."""
    async with request.app.state.inference_lock:
        if await request.is_disconnected():
            return None
        return await run_in_threadpool(fn)


def _client_disconnected() -> JSONResponse:
    return JSONResponse(status_code=408, content={"error": {
        "message": "Client disconnected", "type": "invalid_request_error", "param": None, "code": None}})


def _set_slot(app: FastAPI, name: str, slot: ModelSlot) -> None:
    app.state.models = {**app.state.models, name: slot}  # dict 를 통째로 교체한다(제자리 수정 없음)


def _load_models(app: FastAPI, factories: dict[str, Callable[[], object]]) -> None:
    for name, factory in factories.items():
        old = app.state.models[name]
        try:
            model = factory()
        except Exception:
            logger.exception("모델 로드 실패: %s", name)
            _set_slot(app, name, replace(old, status="failed"))
            continue
        _set_slot(app, name, replace(old, status="ready", model=model))


def _aggregate_status(models: dict[str, ModelSlot]) -> str:
    statuses = {slot.status for slot in models.values()}
    if "failed" in statuses:
        return "failed"
    return "loading" if "loading" in statuses else "ok"


def _top_nnz(row: dict[int, float], max_nnz: int | None) -> tuple[list[int], list[float]]:
    """값 큰 순 max_nnz 개만 남기고 인덱스 오름차순으로 돌려준다."""
    # 동점은 인덱스가 작은 쪽을 남긴다(결정적)
    items = row.items() if max_nnz is None else sorted(row.items(), key=lambda kv: (-kv[1], kv[0]))[:max_nnz]
    ordered = sorted(items)
    return [i for i, _ in ordered], [v for _, v in ordered]


def _model_entry(name: str) -> dict:
    return {"id": name, "object": "model", "created": 0, "owned_by": "nlpai-lab",
            "task": MODEL_TASKS[name], "alias_for": None, "status": "active",
            "sunset": None, "replacement": None}


def create_app(settings: Settings, encoder_factory: Callable[[], Encoder], *,
               reranker_factory: Callable[[], Reranker] | None = None,
               sparse_factory: Callable[[], SparseEncoder] | None = None) -> FastAPI:
    by_name = {PUBLIC_MODEL_NAME: encoder_factory, RERANKER_PUBLIC_NAME: reranker_factory,
               SPARSE_PUBLIC_NAME: sparse_factory}
    revisions = {PUBLIC_MODEL_NAME: settings.revision, RERANKER_PUBLIC_NAME: RERANKER_REVISION,
                 SPARSE_PUBLIC_NAME: SPARSE_REVISION}
    # MODEL_TASKS 순서 = 로드 순서. None 인 모델은 서빙하지 않는다
    factories = {name: by_name[name] for name in MODEL_TASKS if by_name[name] is not None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        threading.Thread(target=_load_models, args=(app, factories), daemon=True).start()
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.models = {name: ModelSlot("loading", None, revisions[name]) for name in factories}
    install_error_handlers(app)
    app.add_middleware(BodySizeLimitMiddleware)

    @app.get("/health")
    async def health(request: Request):
        models = request.app.state.models
        status = _aggregate_status(models)
        device = next((slot.model.device for slot in models.values() if slot.status == "ready"), None)
        body = {"status": status, "device": device,
                "models": {n: {"status": s.status, "revision": s.revision} for n, s in models.items()}}
        return JSONResponse(status_code=200 if status == "ok" else 503, content=body)

    @app.get("/v1/models", dependencies=[Depends(require_api_key)])
    async def list_models(request: Request):
        return {"object": "list", "data": [_model_entry(name) for name in request.app.state.models]}

    # 본문 파라미터를 선언하지 않는다: FastAPI 는 의존성보다 먼저 본문 JSON 을 파싱하므로,
    # 선언하면 인증/준비 상태보다 400 이 앞선다. 본문은 핸들러 안에서 직접 읽어 검증한다.
    app.state.inference_lock = asyncio.Lock()

    @app.post("/v1/embeddings", dependencies=[Depends(require_api_key)])
    async def embeddings(request: Request, encoder: Encoder = Depends(require_ready_for(PUBLIC_MODEL_NAME))):
        started = time.perf_counter()
        body = await _parse_body(request, EmbeddingRequest, "embedding")
        texts = body.texts
        input_type = body.input_type

        def run() -> tuple[list[int], object]:
            counts = encoder.count_tokens(texts, input_type)
            if max(counts) > MAX_TOKENS:
                return counts, None
            return counts, encoder.encode(texts, input_type)

        result = await run_inference(request, run)
        if result is None:
            return _client_disconnected()
        counts, raw = result
        prompt_tokens = sum(counts)
        if raw is None:
            _log_request("embeddings", len(texts), prompt_tokens, 400, started)
            raise ApiError(400, f"Input exceeds the maximum context length of {MAX_TOKENS} tokens",
                           param="input", code="context_length_exceeded")
        vectors = truncate_normalize(raw, body.dimensions)
        encode = to_base64 if body.encoding_format == "base64" else (lambda v: v.tolist())
        data = [{"object": "embedding", "index": i, "embedding": encode(v)} for i, v in enumerate(vectors)]
        _log_request("embeddings", len(texts), prompt_tokens, 200, started)
        return {"object": "list", "data": data, "model": PUBLIC_MODEL_NAME,
                "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens}}

    @app.post("/v1/sparse-embeddings", dependencies=[Depends(require_api_key)])
    async def sparse_embeddings(request: Request,
                                encoder: SparseEncoder = Depends(require_ready_for(SPARSE_PUBLIC_NAME))):
        started = time.perf_counter()
        body = await _parse_body(request, SparseEmbeddingRequest, "sparse-embedding")
        if body.return_tokens and not encoder.supports_token_names:
            raise ApiError(400, "return_tokens is not supported by this model", param="return_tokens")
        texts, input_type = body.texts, body.input_type

        def run() -> tuple[list[int], list]:
            counts = encoder.count_tokens(texts, input_type)
            data = []
            for i, row in enumerate(encoder.encode(texts, input_type)):
                indices, values = _top_nnz(row, body.max_nnz)
                item = {"object": "sparse_embedding", "index": i, "indices": indices, "values": values}
                if body.return_tokens:
                    item["tokens"] = encoder.token_names(indices)
                data.append(item)
            return counts, data

        result = await run_inference(request, run)
        if result is None:
            return _client_disconnected()
        counts, data = result
        prompt_tokens = sum(counts)
        _log_request("sparse-embeddings", len(texts), prompt_tokens, 200, started)
        return {"object": "list", "data": data, "model": SPARSE_PUBLIC_NAME, "dimension": encoder.dimension,
                "usage": {"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens}}

    @app.post("/v1/rerank", dependencies=[Depends(require_api_key)])
    async def rerank(request: Request, reranker: Reranker = Depends(require_ready_for(RERANKER_PUBLIC_NAME))):
        started = time.perf_counter()
        body = await _parse_body(request, RerankRequest, "rerank")
        query, documents = body.query, body.documents

        def run() -> tuple[list[int], list[float]]:
            return reranker.count_tokens(query, documents), reranker.score(query, documents)

        result = await run_inference(request, run)
        if result is None:
            return _client_disconnected()
        counts, scores = result
        # 안정 정렬: 동점은 입력 순서
        order = sorted(range(len(documents)), key=lambda i: -scores[i])[:body.top_n]
        results = []
        for i in order:
            item = {"index": i, "relevance_score": scores[i]}
            if body.return_documents:
                item["document"] = {"text": documents[i]}
            results.append(item)
        total_tokens = sum(counts)
        _log_request("rerank", len(documents), total_tokens, 200, started)
        return {"id": "rerank-" + uuid.uuid4().hex, "model": RERANKER_PUBLIC_NAME, "results": results,
                "usage": {"total_tokens": total_tokens}}

    return app
