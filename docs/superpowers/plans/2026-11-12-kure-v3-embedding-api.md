# KURE-v3 로컬 임베딩 API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mac mini M4 에서 네이티브(MPS)로 상시 실행하는, kure.kullm.ai 와 같은 형식의 `POST /v1/embeddings` 서버를 만든다.

**Architecture:** FastAPI 앱 하나. 모델은 `Encoder` 프로토콜 뒤에 숨긴다. 실제 구현은 `KureEncoder`(sentence-transformers)이고, 테스트는 `FakeEncoder` 를 넣어 모델 없이 API 계약 전체를 검사한다. 모델은 기동할 때 백그라운드 스레드에서 로드한다. 추론은 락으로 한 번에 하나씩 처리한다. 공식 API 응답 fixture 를 가장 먼저 수집하고, 토큰 수 계산과 벡터가 그 fixture 와 맞는지 검증한다.

**Tech Stack:** Python(uv), FastAPI 0.162.x, uvicorn 0.54.x, sentence-transformers 6.3.x, transformers 5.22.x, torch 2.15.x, numpy 2.5.x, pytest 9.2.x, httpx 0.28.x. 2026-11-12 PyPI 기준이고, 설치할 때 `uv add` 가 최신 안정판을 고른다.

**Spec:** `docs/superpowers/specs/2026-11-12-kure-v3-embedding-api-design.md`

## Global Constraints

- Python 관련 작업은 전부 uv 로 한다: `uv add`, `uv run`, `uv python install`. `pip` 와 `venv` 는 쓰지 않는다. 파이썬 버전은 torch·sentence-transformers 의 macOS arm64 wheel 이 있는 가장 최신 버전으로 한다(`requires-python` 에 명시).
- `.env` 는 uv 의 `--env-file .env` 로만 읽는다. python-dotenv 는 추가하지 않는다.
- 모델: `nlpai-lab/KURE-v3`, 리비전 고정 `73d5e710bc0b1f324a60746922cbad6d38f480d4` (2026-11-01 커밋).
- 모델 ID: `kure-v3` 하나만 받는다.
- `input` 배열은 최대 8개다. 빈 문자열과 빈 배열은 받지 않는다. 텍스트 하나는 **접두어 포함 8,192 토큰** 까지이고, 넘으면 자르지 않고 `400 context_length_exceeded` 를 돌려준다.
- `dimensions` 는 {256, 512, 768, 1024, 2048} 중 하나이고 기본값은 2048 이다. 앞에서 자른 다음 L2 로 다시 정규화한다.
- `encoding_format` 은 `float`(기본) 또는 `base64`(little-endian float32) 이다.
- 접두어는 하드코딩하지 않는다. 모델 prompts 를 그대로 쓴다(`query` → `"query: "`, `document` → `"passage: "`). `input_type` 이 없으면 접두어도 붙이지 않는다.
- 에러는 OpenAI 형식 `{"error": {"message","type","param","code"}}` 으로 낸다.
- 인증은 `Authorization: Bearer`, 키 목록은 `KURE_SERVER_API_KEYS`(쉼표 구분), 비교는 `hmac.compare_digest` 로 한다. 키가 비어 있으면 서버를 시작하지 않는다.
- 기본 바인딩은 `127.0.0.1:8000` 이다. launchd 운영 설정에서만 `KURE_HOST=0.0.0.0` 으로 바꾼다.
- 공식 API 키 `KURE_API_KEY` 는 fixture 수집 스크립트와 parity 테스트에서만 읽는다. 서버 코드는 읽지 않는다.
- 로그에 입력 원문을 남기지 않는다. 남기는 것은 입력 개수, 토큰 수, 차원, 상태, 처리 시간뿐이다.
- 추론은 직렬화한다. uvicorn 워커는 1개다.
- 장치: `mps` 를 쓸 수 있으면 mps, 아니면 cpu. dtype 은 mps 에서 bf16, cpu 에서 fp32 이다. Task 5 의 parity 를 통과하지 못하면 mps 도 fp32 로 바꾼다.

## Review Focus

1. **8,192 토큰 경계**: 접두어 포함 정확히 8,192 토큰이면 통과하고 8,193 이면 400 이어야 한다. 이 검사가 빠지면 sentence-transformers 가 조용히 잘라 버린다. → Task 4 `test_token_limit_boundary`
2. **동시 요청**: NAS 의 여러 컨테이너가 동시에 호출해도 추론이 겹치지 않아야 하고, 각 응답이 자기 입력 순서를 지켜야 한다. → Task 4 `test_concurrent_requests_are_serialized`
3. **모델 로드 중 요청**: 재부팅 직후 처음 수십 초 동안 들어온 요청은 서버가 멈추지 않고 503 `api_unavailable` 을 받아야 한다. 로드에 실패하면 `/health` 가 계속 503 이어야 한다. → Task 3 `test_requests_before_model_ready_get_503`, `test_load_failure_keeps_503`
4. **잘못된 Authorization 형식**: `Basic xxx`, `Bearer`(값 없음), 앞뒤 공백 같은 경우에 500 이 나면 안 되고 401 이어야 한다. → Task 3 `test_malformed_auth_headers`
5. **너무 큰 본문**: 2MB 를 넘는 본문은 모델에 닿기 전에 413 을 OpenAI 에러 형식으로 받아야 한다. → Task 4 `test_oversized_body_413`

---

## File Structure

```
pyproject.toml                    uv 프로젝트, pytest 설정(markers: model, official)
.env.example                      키 이름만
README.md                         실행, LAN 접근, launchd, 벤치마크 안내
src/kure_server/
  __init__.py
  __main__.py                     uvicorn 실행 (Task 6)
  config.py                       Settings, load_settings (Task 2)
  vectors.py                      truncate_normalize, to_base64 (Task 2)
  encoder.py                      Encoder 프로토콜, KureEncoder (Task 5)
  errors.py                       ApiError, 예외 핸들러 (Task 3)
  schemas.py                      요청/응답 pydantic 모델 (Task 4)
  app.py                          create_app, 라우트, 인증, 로딩 상태 (Task 3·4)
scripts/
  collect_official_fixtures.py    공식 API fixture 수집 (Task 1)
  bench.py                        지연시간·메모리 측정 (Task 6)
deploy/
  com.kure.embedding-server.plist launchd 템플릿 (Task 6)
tests/
  conftest.py                     FakeEncoder, 클라이언트 fixture
  fixtures/official_v3.json       Task 1 산출물 (커밋)
  test_config.py  test_vectors.py  test_app_basics.py  test_embeddings_api.py
  test_parity.py                  @pytest.mark.model (실제 모델, 기본 실행에서 제외)
```

---

### Task 1: 프로젝트 골격 + 공식 API fixture 수집

이 task 의 결과물(fixture)이 이후 구현의 기준이 된다. 토큰 수를 어떻게 세는지, `input_type` 이 없을 때 어떻게 동작하는지는 여기서 사실로 확인한다.

**Files:**
- Create: `pyproject.toml`, `.env.example`, `src/kure_server/__init__.py`, `scripts/collect_official_fixtures.py`, `tests/fixtures/official_v3.json`

**Interfaces:**
- Produces: `tests/fixtures/official_v3.json`. 형식은 아래와 같다.
  ```json
  {"collected_at": "...", "model": "kure-v3", "samples": ["...10개..."],
   "single": [{"text_index": 0, "input_type": "query"|"document"|null,
               "prompt_tokens": 12, "embedding": [2048 floats]}],
   "batch_dim256": {"input_type": "document", "text_indices": [0..7],
                    "prompt_tokens": 95, "embeddings": [[256 floats] x8]},
   "base64_sample": {"text_index": 0, "input_type": "query", "embedding_b64": "..."}}
  ```

- [ ] **Step 1: `uv init --package --name kure-server` 로 골격을 만든다.** 런타임 의존성은 `uv add fastapi uvicorn sentence-transformers torch numpy httpx`, dev 의존성은 `uv add --dev pytest` 로 넣는다. `pyproject.toml` 의 pytest 설정에 `markers = ["model: 실제 KURE-v3 로드 필요", "official: 공식 API 키 필요"]` 와 `addopts = "-m 'not model and not official'"` 를 넣는다.
- [ ] **Step 2: `.env.example` 을 만든다.** 내용은 `KURE_SERVER_API_KEYS=`, `KURE_API_KEY=`, `KURE_HOST=127.0.0.1`, `KURE_PORT=8000`, `KURE_DEVICE=` 이고 값은 비워 둔다.
- [ ] **Step 3: `scripts/collect_official_fixtures.py` 를 작성한다.** httpx 로 `https://kure.kullm.ai/api/v1/embeddings` 를 호출한다. 샘플은 한국어 10개로, 짧은 질의 3개, 문장 4개, 500자 이상 문단 2개, 영문이 섞인 문장 1개를 상수로 둔다. `single` 은 텍스트마다 × `input_type` 3종을 **1건씩** 요청해 30회를 보낸다(텍스트별 prompt_tokens 를 얻기 위해서다). `batch_dim256` 은 1회, `base64_sample` 은 1회 요청한다. 429 를 받으면 `retry-after` 만큼 기다렸다가 다시 보낸다. 키는 `os.environ["KURE_API_KEY"]` 에서 읽고 출력하지 않는다.
- [ ] **Step 4: 수집을 실행한다.**
  Run: `uv run --env-file .env python scripts/collect_official_fixtures.py`
  Expected: `tests/fixtures/official_v3.json` 이 생기고 `single` 이 30개, 모든 embedding 의 L2 norm 이 1±1e-3 이어야 한다(스크립트 끝에서 assert).
- [ ] **Step 5: Commit**
  ```bash
  git add pyproject.toml uv.lock .env.example src scripts/collect_official_fixtures.py tests/fixtures/official_v3.json
  git commit -m "chore: uv 프로젝트 골격과 공식 KURE-v3 API fixture"
  ```

### Task 2: 설정과 벡터 유틸

**Files:**
- Create: `src/kure_server/config.py`, `src/kure_server/vectors.py`
- Test: `tests/test_config.py`, `tests/test_vectors.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Settings: api_keys: tuple[str, ...]; host: str; port: int; device: str | None; model_id: str; revision: str`
  - `load_settings(env: Mapping[str, str] = os.environ) -> Settings`. 키가 없거나 빈 값뿐이면 `ValueError` 를 낸다.
  - 상수 `MODEL_ID = "nlpai-lab/KURE-v3"`, `MODEL_REVISION = "73d5e710bc0b1f324a60746922cbad6d38f480d4"`, `PUBLIC_MODEL_NAME = "kure-v3"`, `ALLOWED_DIMENSIONS = (256, 512, 768, 1024, 2048)`, `MAX_INPUTS = 8`, `MAX_TOKENS = 8192`, `MAX_BODY_BYTES = 2_000_000` (모두 config.py)
  - `truncate_normalize(vectors: np.ndarray, dim: int) -> np.ndarray` — (n, 2048) 을 받아 (n, dim) float32 를 돌려준다. 행마다 L2 norm 이 1 이다. 입력 배열은 변경하지 않는다.
  - `to_base64(vector: np.ndarray) -> str` — `'<f4'` 바이트를 base64 로 인코딩한다.

- [ ] **Step 1: 실패하는 테스트를 쓴다.**
  ```python
  def test_load_settings_parses_keys_and_defaults():
      s = load_settings({"KURE_SERVER_API_KEYS": " a , b ,"})
      assert s.api_keys == ("a", "b") and s.host == "127.0.0.1" and s.port == 8000
      assert s.device is None and s.revision == MODEL_REVISION

  @pytest.mark.parametrize("raw", [None, "", " , "])
  def test_load_settings_requires_keys(raw): ...  # pytest.raises(ValueError)

  def test_load_settings_overrides():  # KURE_HOST=0.0.0.0, KURE_PORT=9000, KURE_DEVICE=cpu 반영

  def test_truncate_normalize_unit_norm_and_prefix_direction():
      v = rng.normal(size=(3, 2048)).astype(np.float32); v /= norm(v, axis=1, keepdims=True)
      out = truncate_normalize(v, 256)
      assert out.shape == (3, 256) and np.allclose(norm(out, axis=1), 1, atol=1e-6)
      assert np.allclose(out, v[:, :256] / norm(v[:, :256], axis=1, keepdims=True))

  def test_truncate_normalize_does_not_mutate_input()
  def test_truncate_normalize_2048_is_identity()

  def test_to_base64_roundtrip():
      v = np.array([0.5, -1.25, 3.0], dtype=np.float32)
      assert np.array_equal(np.frombuffer(base64.b64decode(to_base64(v)), dtype="<f4"), v)

  def test_to_base64_matches_official_fixture():
      # fixture 의 single(text 0, query) embedding → to_base64 → frombuffer 결과가
      # base64_sample.embedding_b64 를 디코딩한 값과 1e-6 안에서 같아야 한다(형식이 같다는 증명)
  ```
- [ ] **Step 2: 실행해서 실패를 확인한다.** `uv run pytest tests/test_config.py tests/test_vectors.py -v` → ImportError
- [ ] **Step 3: `config.py` 와 `vectors.py` 를 구현한다.**
- [ ] **Step 4: 다시 실행해서 통과를 확인한다.** 같은 명령으로 PASS
- [ ] **Step 5: Commit** `git commit -m "feat: 설정 로딩과 MRL 차원 축소·base64 유틸"`

### Task 3: 앱 골격 — 에러 형식, 인증, 로딩 상태, `/health`, `/v1/models`

**Files:**
- Create: `src/kure_server/errors.py`, `src/kure_server/app.py`, `src/kure_server/encoder.py`(이번 task 에서는 프로토콜만), `tests/conftest.py`
- Test: `tests/test_app_basics.py`

**Interfaces:**
- Consumes: Task 2 의 `Settings` 와 상수들
- Produces:
  - `encoder.py`:
    ```python
    InputType = Literal["query", "document"] | None
    class Encoder(Protocol):
        device: str
        def count_tokens(self, texts: list[str], input_type: InputType) -> list[int]: ...
        def encode(self, texts: list[str], input_type: InputType) -> np.ndarray: ...  # (n, 2048) float32, L2 정규화됨
    ```
  - `errors.py`: `class ApiError(Exception): __init__(self, status: int, message: str, *, type: str = "invalid_request_error", param: str | None = None, code: str | None = None)`, `install_error_handlers(app: FastAPI) -> None`. 핸들러는 ApiError, RequestValidationError(→400, `param` 은 loc 에서 `body` 다음 첫 요소), 처리되지 않은 Exception(→500 `worker_error`, type `api_error`, 메시지는 일반 문구로 하고 상세는 로그로만)을 다룬다.
  - `app.py`: `create_app(settings: Settings, encoder_factory: Callable[[], Encoder]) -> FastAPI`. lifespan 에서 daemon 스레드로 `encoder_factory()` 를 호출하고, 결과는 `app.state` 에 둔다(로드 중, 준비됨, 실패 셋 중 하나). 모듈 전역 상태는 쓰지 않는다.
  - `require_api_key` 의존성: 헤더가 없으면 401 `missing_api_key` (type `invalid_request_error`), 그 밖에 형식이 틀렸거나 키가 틀리면 401 `invalid_api_key`.
  - `conftest.py`: `FakeEncoder(device="fake", delay: float = 0.0)`. `count_tokens` 는 `len(prefix + text)`(문자 수를 토큰으로 친다)를 돌려주고, prefix 는 query `"query: "`, document `"passage: "`, None `""` 이다. `encode` 는 텍스트 해시를 시드로 한 결정론적 단위벡터 (n, 2048) 를 돌려준다. `active`/`max_active` 카운터를 둔다. fixture 는 `client`(키 `"test-key"`, FakeEncoder. `TestClient` 컨텍스트 안에서 `/health` 가 200 이 될 때까지 최대 2초 기다린 뒤 넘겨준다), `auth = {"Authorization": "Bearer test-key"}` 두 개다.

- [ ] **Step 1: 실패하는 테스트를 쓴다.**
  ```python
  def test_health_ready(client):
      r = client.get("/health")
      assert r.status_code == 200
      assert r.json() == {"status": "ok", "model": "kure-v3", "device": "fake", "revision": MODEL_REVISION}

  def test_models_list(client, auth):
      d = client.get("/v1/models", headers=auth).json()["data"]
      assert d == [{"id": "kure-v3", "object": "model", "created": 0, "owned_by": "nlpai-lab",
                    "task": "embedding", "alias_for": None, "status": "active",
                    "sunset": None, "replacement": None}]

  def test_missing_key(client):   # /v1/models 헤더 없음 → 401, error.code == "missing_api_key"
  def test_invalid_key(client):   # Bearer wrong → 401, code "invalid_api_key"

  @pytest.mark.parametrize("header", ["Basic dGVzdA==", "Bearer", "Bearer ", "bearer test-key ", "test-key"])
  def test_malformed_auth_headers(client, header):
      r = client.get("/v1/models", headers={"Authorization": header})
      assert r.status_code == 401 and r.json()["error"]["code"] in {"missing_api_key", "invalid_api_key"}

  def test_requests_before_model_ready_get_503():
      gate = threading.Event()
      app = create_app(settings, lambda: (gate.wait(), FakeEncoder())[1])
      with TestClient(app) as c:
          assert c.get("/health").status_code == 503
          r = c.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", "input": "a"})
          assert r.status_code == 503 and r.json()["error"]["code"] == "api_unavailable"
          gate.set()  # 이후 /health 가 200 이 될 때까지 짧게 폴링(최대 2초)

  def test_load_failure_keeps_503():  # factory 가 RuntimeError → /health 는 계속 503, 프로세스는 계속 응답
  ```
- [ ] **Step 2: 실행해서 실패를 확인한다.** `uv run pytest tests/test_app_basics.py -v` → ImportError
- [ ] **Step 3: `errors.py`, `encoder.py`(프로토콜), `app.py`(`/health`, `/v1/models`, 인증, 로딩 상태)를 구현한다.** `/v1/embeddings` 는 이번 task 에서 "준비 전이면 503" 만 처리하고 나머지는 Task 4 에서 채운다.
- [ ] **Step 4: 다시 실행해서 통과를 확인한다.**
- [ ] **Step 5: Commit** `git commit -m "feat: 앱 골격 — OpenAI 에러 형식, Bearer 인증, 모델 로딩 상태"`

### Task 4: `POST /v1/embeddings`

**Files:**
- Create: `src/kure_server/schemas.py`
- Modify: `src/kure_server/app.py`
- Test: `tests/test_embeddings_api.py`

**Interfaces:**
- Consumes: Task 2 의 `truncate_normalize` 와 `to_base64`, Task 3 의 `Encoder`, `ApiError`, `create_app`
- Produces: `EmbeddingRequest` (pydantic, `extra="ignore"`): `model: str`, `input: str | list[str]`, `input_type: Literal["query","document"] | None = None`, `dimensions: StrictInt = 2048`, `encoding_format: Literal["float","base64"] = "float"`.

**순서 규칙(이 순서대로 검사한다):** 인증(401) → 준비 상태(503) → pydantic 형식 검사(400) → model 검사(404) → 토큰 수 검사(400 `context_length_exceeded`, `param="input"`) → 추론. 추론은 `threading.Lock` 안에서 `run_in_threadpool` 으로 실행한다. 요청이 끝나면 로그 한 줄을 남긴다(`n_inputs`, `prompt_tokens`, `dimensions`, `status`, `ms`).

- [ ] **Step 1: 실패하는 테스트를 쓴다.** (`post = lambda **b: client.post("/v1/embeddings", headers=auth, json={"model": "kure-v3", **b})`)
  ```python
  def test_single_string_default_2048(client, auth):
      j = post(input="안녕").json()
      assert j["object"] == "list" and j["model"] == "kure-v3"
      assert j["data"][0]["object"] == "embedding" and j["data"][0]["index"] == 0
      assert len(j["data"][0]["embedding"]) == 2048
      assert j["usage"] == {"prompt_tokens": 2, "total_tokens": 2}   # FakeEncoder: prefix 없음 → 2자

  def test_batch_order_and_usage_sum(client, auth):    # 3개 입력, input_type="query" → index 0,1,2 순서, prompt_tokens = Σ(len("query: ")+len(t))
  @pytest.mark.parametrize("dim", [256, 512, 768, 1024, 2048])
  def test_dimensions_unit_norm(dim)                    # 길이 == dim, norm ≈ 1
  def test_base64_decodes_to_float_vector()             # encoding_format="base64" → 문자열이고, 디코딩하면 float 과 같은 벡터
  def test_extra_fields_ignored()                       # user="x" → 200
  def test_whitespace_only_text_is_allowed()            # input=" " → 200

  @pytest.mark.parametrize("body,param", [
      ({"input": ""}, "input"), ({"input": []}, "input"), ({"input": ["a", ""]}, "input"),
      ({"input": ["a"] * 9}, "input"), ({"input": [[1, 2, 3]]}, "input"), ({"input": [1]}, "input"),
      ({"input": "a", "dimensions": 300}, "dimensions"), ({"input": "a", "dimensions": "1024"}, "dimensions"),
      ({"input": "a", "input_type": "passage"}, "input_type"),
      ({"input": "a", "encoding_format": "int8"}, "encoding_format")])
  def test_validation_400(body, param):
      r = post(**body); e = r.json()["error"]
      assert r.status_code == 400 and e["param"] == param and e["code"] is None and e["type"] == "invalid_request_error"

  def test_missing_input_400()                          # input 키가 없음 → 400, param "input"
  def test_unknown_model_404()                          # model="kure-v2" → 404, code "model_not_found"

  def test_token_limit_boundary(client, auth):
      ok = "가" * (8192 - len("query: "))
      assert post(input=ok, input_type="query").status_code == 200
      r = post(input=[ "a", ok + "가"], input_type="query")
      assert r.status_code == 400 and r.json()["error"]["code"] == "context_length_exceeded"

  def test_oversized_body_413(client, auth):
      r = client.post("/v1/embeddings", headers={**auth, "Content-Type": "application/json"},
                      content=b'{"model":"kure-v3","input":"' + b"a" * 2_000_001 + b'"}')
      assert r.status_code == 413 and "error" in r.json()

  def test_concurrent_requests_are_serialized():
      # FakeEncoder(delay=0.2) 로 앱을 만들고, ThreadPoolExecutor(4) 로 서로 다른 input 4건을 동시에 보낸다
      # → 모두 200, 각 응답 벡터 == 해당 input 단독 요청의 벡터, encoder.max_active == 1

  def test_logs_do_not_contain_input_text(client, auth, caplog):
      post(input="비밀원고문장")
      assert "비밀원고문장" not in caplog.text

  def test_encoder_exception_500(client_with_failing_encoder)   # encode 가 예외 → 500, code "worker_error", 메시지에 예외 문자열이 없음
  ```
- [ ] **Step 2: 실행해서 실패를 확인한다.** `uv run pytest tests/test_embeddings_api.py -v`
- [ ] **Step 3: `schemas.py` 와 `/v1/embeddings` 를 구현한다.** 본문 크기 제한은 ASGI 미들웨어에서 한다. `Content-Length` 가 `MAX_BODY_BYTES` 를 넘으면 413 으로 거절하고, 헤더가 없으면 본문을 읽으면서 누적 크기로 검사한다. 이때 413 의 에러 형식은 type `invalid_request_error`, code `null` 이다.
- [ ] **Step 4: 전체 테스트를 실행해서 통과를 확인한다.** `uv run pytest -v`
- [ ] **Step 5: Commit** `git commit -m "feat: /v1/embeddings — 공식 KURE API 와 같은 계약"`

### Task 5: `KureEncoder` + parity 검증

**Files:**
- Modify: `src/kure_server/encoder.py`
- Test: `tests/test_parity.py`

**Interfaces:**
- Consumes: Task 2 의 `Settings`, `MODEL_ID`, `MODEL_REVISION`, Task 3 의 `Encoder`
- Produces: `class KureEncoder` (`Encoder` 구현), `KureEncoder.load(settings: Settings) -> KureEncoder`, `pick_device(requested: str | None) -> str`

**구현 메모:**
- 모델은 `SentenceTransformer(MODEL_ID, revision=settings.revision, device=..., model_kwargs={dtype 지정})` 로 로드한다. 설치된 sentence-transformers 6.3 / transformers 5.22 에서 dtype 인자 이름이 무엇인지 확인한다.
- `encode` 는 `model.encode(texts, prompt_name=input_type, normalize_embeddings=True, convert_to_numpy=True)` 를 호출한 뒤 float32 로 바꾼다. `input_type is None` 이면 prompt 를 넘기지 않는다.
- `count_tokens` 는 `model.prompts[input_type]` 접두어를 붙인 문자열을 토크나이저로 센다. 특수 토큰을 포함할지는 **fixture 의 `prompt_tokens` 와 맞는 쪽**으로 정한다(아래 테스트가 판정한다).

- [ ] **Step 1: parity 테스트를 쓴다.** 전부 `@pytest.mark.model` 이다.
  ```python
  # module fixture: enc = KureEncoder.load(load_settings({"KURE_SERVER_API_KEYS": "x"})), fx = official_v3.json
  def test_prompt_tokens_match_official(enc, fx):
      for s in fx["single"]:
          assert enc.count_tokens([fx["samples"][s["text_index"]]], s["input_type"]) == [s["prompt_tokens"]]

  def test_vectors_match_official(enc, fx):          # single 30건 각각 cos(enc.encode, fixture) >= 0.999
  def test_dim256_batch_matches_official(enc, fx):   # batch_dim256: truncate_normalize(enc.encode(8개, "document"), 256) 와 fixture 의 cos >= 0.999
  def test_device_dtype_vs_fp32_cpu_reference(enc):  # 같은 샘플에서 enc(mps/bf16) 와 fp32 CPU SentenceTransformer encode_query/encode_document 의 cos >= 0.999
  def test_end_to_end_server_with_real_model(enc, fx):  # create_app(settings, lambda: enc) → TestClient POST 결과가 fixture 와 cos >= 0.999 이고 usage 가 일치
  ```
- [ ] **Step 2: 실행해서 실패를 확인한다.** `uv run pytest -m model tests/test_parity.py -v` → AttributeError/ImportError
- [ ] **Step 3: `KureEncoder` 와 `pick_device` 를 구현한다.** `pick_device(None)` 은 `torch.backends.mps.is_available()` 이면 `"mps"`, 아니면 `"cpu"` 를 돌려준다. 명시적으로 값을 주면 그 값을 쓴다.
- [ ] **Step 4: 실행해서 통과를 확인한다.** 같은 명령으로 PASS. bf16 이 `test_device_dtype_vs_fp32_cpu_reference` 나 official 비교를 통과하지 못하면 mps dtype 을 fp32 로 바꾸고, 그 사실을 `encoder.py` 의 상수 옆 주석 한 줄에 실측 cos 값과 함께 적는다.
- [ ] **Step 5: Commit** `git commit -m "feat: KureEncoder — 공식 API 와 벡터·토큰 수 일치 검증"`

### Task 6: 실행 진입점, 벤치마크, launchd, README

**Files:**
- Create: `src/kure_server/__main__.py`, `scripts/bench.py`, `deploy/com.kure.embedding-server.plist`, `README.md`
- Test: `tests/test_main.py`

**Interfaces:**
- Consumes: `load_settings`, `create_app`, `KureEncoder.load`
- Produces: `python -m kure_server` (= `uv run --env-file .env python -m kure_server`). 이 명령은 `uvicorn.run(app, host=settings.host, port=settings.port, workers=1, log_level="info")` 을 실행한다. 설정 오류가 있으면 메시지만 출력하고 종료 코드 2 로 끝낸다(traceback 은 출력하지 않는다).

- [ ] **Step 1: 실패하는 테스트를 쓴다.**
  ```python
  def test_main_exits_2_without_keys(monkeypatch, capsys):
      monkeypatch.delenv("KURE_SERVER_API_KEYS", raising=False)
      with pytest.raises(SystemExit) as e: main()
      assert e.value.code == 2 and "KURE_SERVER_API_KEYS" in capsys.readouterr().err
  ```
- [ ] **Step 2: 실패를 확인하고, `__main__.py` 에 `main() -> None` 을 구현한 뒤 통과를 확인한다.**
- [ ] **Step 3: `scripts/bench.py` 를 작성한다.** 인자는 `--url`(기본 `http://127.0.0.1:8000/v1`)이고 키는 `KURE_SERVER_API_KEYS` 의 첫 번째 값을 쓴다. 측정 항목은 질의 1건(약 30토큰), 문서 1건(약 500토큰), 문서 8건 배치이고, 각각 5회 반복해 p50/p95 ms 를 출력한다. 서버 프로세스의 RSS 는 `--pid` 인자를 받았을 때만 `ps -o rss=` 로 읽어 출력한다.
- [ ] **Step 4: `deploy/com.kure.embedding-server.plist` 를 작성한다.** `ProgramArguments` 는 `[<uv 절대경로>, "run", "--env-file", "<repo>/.env", "python", "-m", "kure_server"]` 이고, 그 밖에 `WorkingDirectory=<repo>`, `EnvironmentVariables: KURE_HOST=0.0.0.0`, `RunAtLoad=true`, `KeepAlive=true`, `StandardOutPath/StandardErrorPath=~/Library/Logs/kure-server.log` 를 넣는다. `<uv 절대경로>` 와 `<repo>` 는 플레이스홀더로 두고 README 에서 `sed` 로 채우는 명령을 안내한다.
- [ ] **Step 5: README.md 를 작성한다(한국어).** 넣을 내용은 다음과 같다. ① 개요와 공식 API 와의 관계(`base_url` 만 바꾸면 된다는 것, 차이점은 모델 ID 하나). ② 설치: `uv sync`, `.env` 작성, 첫 실행 때 모델 약 2.3GB 를 받는다는 점. ③ 실행과 curl/OpenAI SDK 예시. ④ LAN 접근: DHCP 예약, macOS 방화벽 허용, 포트포워딩 금지, NAS 에서 `curl http://<ip>:8000/health` 로 확인. ⑤ launchd 설치(`launchctl bootstrap gui/$(id -u) ...`), 제거, 로그 위치. 잠자기 방지 설정 안내 포함. ⑥ 테스트: 기본, `-m model`, fixture 재수집. ⑦ 벤치마크 실행법.
- [ ] **Step 6: 로컬에서 실제 서버를 띄워 확인한다.**
  Run: `uv run --env-file .env python -m kure_server` 를 띄운 상태에서 `curl -s localhost:8000/health` 를 실행한 뒤 `uv run --env-file .env python scripts/bench.py`
  Expected: health 가 `"device": "mps"` 로 200 을 돌려주고, bench 가 세 항목의 p50/p95 를 출력한다.
- [ ] **Step 7: 전체 테스트를 실행한다.** `uv run pytest -v && uv run pytest -m model -v` → 모두 PASS
- [ ] **Step 8: Commit** `git commit -m "feat: 실행 진입점, 벤치마크, launchd 템플릿, README"`
