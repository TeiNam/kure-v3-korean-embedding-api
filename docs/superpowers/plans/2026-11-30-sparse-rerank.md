# Sparse 임베딩·Rerank 엔드포인트 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 기존 KURE-v3 서버에 공식 kure.kullm.ai 와 같은 형식의 `POST /v1/sparse-embeddings`(KURE-Sparse-base)와 `POST /v1/rerank`(KURE-Reranker-nano)를 추가한다.

**Architecture:** `create_app` 이 모델별 팩토리(v3 필수, reranker·sparse 키워드 인자)를 받아 백그라운드 스레드에서 v3 → reranker → sparse 순서로 로드하고, 모델별 상태를 `app.state.models` 에 둔다. 각 라우트는 자기 모델의 준비 상태를 의존성으로 검사하고, 추론은 기존 `asyncio.Lock` 하나를 공유한다. 새 인코더는 `Encoder` 처럼 프로토콜(`SparseEncoder`, `Reranker`) 뒤에 두어 계약 테스트는 가짜로, parity 는 실제 모델과 공식 fixture 로 검증한다.

**Tech Stack:** 기존과 동일 (Python 3.14, uv, FastAPI, sentence-transformers 6.3 `SparseEncoder`/`CrossEncoder`, huggingface_hub, pytest).

**Spec:** `docs/superpowers/specs/2026-11-30-sparse-rerank-design.md` (기반: `docs/superpowers/specs/2026-11-12-kure-v3-embedding-api-design.md`)

## Global Constraints

- Python 작업은 전부 uv (`uv add`, `uv run`). 새 의존성 추가 금지(`huggingface_hub` 는 sentence-transformers 의존성으로 이미 설치됨).
- 공개 모델 ID: `kure-v3`, `kure-sparse-base`, `kure-reranker-nano`. 스냅샷 별칭 없음.
- 고정 리비전: Sparse-base `aea9e3ffc54cdb126753bfea2e1faae812a81b60`, Reranker-nano `ad02a90a6bb00811bc9bfe9fdf2f0fdb7f89ad64`, 영어 어휘 `google-bert/bert-base-uncased` `86b5e0934494bd15c9632b12f734a8a67f723594`. v3 는 기존대로(`KURE_MODEL_REVISION` 변경 가능), 나머지는 환경변수 변경 없음.
- Sparse-base 는 `trust_remote_code=True` 로만 로드되며 반드시 위 리비전과 함께 쓴다.
- sparse: `input` 최대 8개·빈 문자열/빈 배열 금지, `input_type` 필수(`query`|`document`), `max_nnz` 정수 ≥ 1, `return_tokens` 불리언 기본 false, 8,192 토큰 초과는 **에러 없이 잘라서** 인코딩, `indices` 오름차순·`values` 모두 > 0.
- rerank: `documents` 최대 100개·빈 문자열 금지, `top_n` 정수 ≥ 1, `return_documents` 불리언 기본 false, `relevance_score` = 로짓의 sigmoid(0~1) 내림차순·동점은 입력 순서, 쌍이 8,192 토큰을 넘으면 잘라서 처리, `usage.total_tokens` = 모든 쌍의 토큰 합.
- 엔드포인트와 다른 작업용 모델 → `404 model_not_found`, 메시지에 맞는 엔드포인트 경로 포함. 에러 순서 401 → 503 → 400 → 404 → 처리.
- `MAX_BODY_BYTES = 10_000_000`.
- 모델 로드 순서 `kure-v3` → `kure-reranker-nano` → `kure-sparse-base`, 모델별 상태 `loading`/`ready`/`failed`, 한 모델 실패가 다른 모델을 막지 않음.
- `/health`(인증 없음): 모든 모델 ready 면 200, 아니면 503. 본문 `{"status": "ok"|"loading"|"failed", "device": <str|null>, "models": {<id>: {"status": ..., "revision": ...}}}`.
- 추론은 기존 `app.state.inference_lock` 하나를 세 모델이 공유, 락 획득 후 연결이 끊겼으면 추론 생략(기존 408 동작).
- 로그는 요청당 한 줄(엔드포인트, 입력 수, 토큰 수, 상태, ms), 원문 금지. 비밀값 출력·커밋 금지, `.env` 불변.
- 공식 API 와 다르게 정할 동작(키 생략 vs null, 경계 상태 코드, 토큰 계산)은 Task 1 fixture 를 따른다.

## Review Focus

1. **Sparse 모델 로드 실패(원격 코드 오류 등)**: v3·rerank 는 계속 200, `/health` 는 503 이고 `models["kure-sparse-base"].status == "failed"`. → Task 2 `test_one_model_failure_does_not_block_others`
2. **같은 문서가 여러 번 들어온 rerank**: 결과마다 자기 `index` 를 갖고, 동점은 입력 순서. → Task 4 `test_rerank_duplicate_documents_keep_own_index`
3. **`max_nnz` 가 실제 0 아닌 개수보다 큼**: 전부 반환하고 0 값이 섞이지 않음. → Task 3 `test_sparse_max_nnz_larger_than_nnz`
4. **`top_n` 이 문서 수보다 큼**: 공식과 같은 동작(fixture). → Task 4 `test_rerank_edge_cases_match_official`
5. **큰 rerank 본문**(100문서 × 15,000자, `ensure_ascii` JSON 약 9MB): 413 없이 처리. → Task 4 `test_rerank_large_body_under_limit`

---

### Task 1: 공식 API fixture 수집 (sparse-base, reranker-nano)

**Files:**
- Modify: `scripts/collect_official_fixtures.py` (v3 수집 동작은 그대로 유지)
- Create: `tests/fixtures/official_sparse_base.json`, `tests/fixtures/official_reranker_nano.json`

**Interfaces:**
- Produces: CLI `uv run --env-file .env python scripts/collect_official_fixtures.py --target v3|sparse|rerank` (기본 `v3`, 기존 동작). `post()` 는 엔드포인트 URL 을 인자로 받게 일반화한다.
- `official_sparse_base.json`:
  ```json
  {"collected_at": "...", "model": "kure-sparse-base", "samples": ["...v3 와 같은 10개..."],
   "models_entry": {"...GET /v1/models 의 kure-sparse-base 항목 그대로..."},
   "single": [{"text_index": 0, "input_type": "query"|"document", "response": {"...return_tokens=true 응답 전체..."}}],
   "batch": {"text_indices": [0..7], "input_type": "document", "response": {"...return_tokens=false 응답 전체..."}},
   "max_nnz": {"text_index": 7, "input_type": "document", "max_nnz": 20, "response": {...}},
   "long": {"text": "<약 25,000자, 8,192 토큰 초과>", "input_type": "document", "response": {...}},
   "edge_cases": [{"name": "...", "request": {...}, "status": 400, "error_code": null, "error_param": "input_type"}]}
  ```
  edge_cases: `input_type` 누락, `input_type: "passage"`, `max_nnz: 0`, `input: ""`, `input: []`, 입력 9개.
- `official_reranker_nano.json`:
  ```json
  {"collected_at": "...", "model": "kure-reranker-nano", "query": "...", "documents": ["...samples 8개..."],
   "models_entry": {...},
   "full": {"request": {"return_documents": true}, "response": {...}},
   "top_n": {"request": {"top_n": 3}, "response": {...}},
   "long": {"query": "...", "documents": ["<8,192 토큰 초과 문서>", "<짧은 문서>"], "response": {...}},
   "edge_cases": [{"name": "...", "request": {...}, "status": ..., "error_code": ..., "error_param": ..., "response": <200 이면 응답 전체>}]}
  ```
  edge_cases: 빈 `query`, `documents: []`, 빈 문자열 문서, 문서 101개, `top_n: 0`, `top_n: 50`(문서 8개).

- [ ] **Step 1:** `post(client, headers, url, payload)` 로 일반화하고 `--target` 을 추가한다. 429 는 기존처럼 `retry-after` 재시도, 4xx 는 edge_cases 수집에서만 예외 없이 상태·`error.code`·`error.param` 을 기록한다(그 외 4xx/5xx 는 예외). 키는 출력하지 않는다.
- [ ] **Step 2:** 수집 실행.
  Run: `uv run --env-file .env python scripts/collect_official_fixtures.py --target sparse && uv run --env-file .env python scripts/collect_official_fixtures.py --target rerank`
  Expected: 두 파일 생성. 스크립트 끝 assert — sparse `single` 20개, 모든 `values > 0`, `indices` 오름차순; rerank `full.response.results` 8개 점수 내림차순, `top_n` 결과 3개.
- [ ] **Step 3:** 기존 v3 fixture 가 바뀌지 않았는지 확인: `git diff --stat tests/fixtures/official_v3.json` → 변경 없음.
- [ ] **Step 4: Commit** `git commit -m "chore: 공식 API sparse-base·reranker-nano fixture 수집"`
- 보고서에 다음 사실을 적는다(Task 3·4 가 쓴다): sparse `tokens` 가 false 일 때 키 생략/null, `long` 의 `prompt_tokens`(잘림 반영 여부), sparse `usage` 모양, rerank `document` 가 false 일 때 키 생략/null, rerank `id` 값의 형태, `long` 의 `total_tokens`, 각 edge case 의 상태·코드.

### Task 2: 다중 모델 코어 (레지스트리·로딩 상태·`/health`·`/v1/models`·교차 404)

**Files:**
- Modify: `src/kure_server/config.py`, `src/kure_server/app.py`, `tests/conftest.py`, `tests/test_app_basics.py`(health 단언 갱신)
- Create: `src/kure_server/sparse_encoder.py`, `src/kure_server/reranker.py` (이번 task 는 프로토콜만)
- Test: `tests/test_multi_model.py`

**Interfaces:**
- `config.py` 추가: `SPARSE_MODEL_ID = "nlpai-lab/KURE-Sparse-base"`, `SPARSE_REVISION`, `SPARSE_PUBLIC_NAME = "kure-sparse-base"`, `RERANKER_MODEL_ID = "nlpai-lab/KURE-Reranker-nano"`, `RERANKER_REVISION`, `RERANKER_PUBLIC_NAME = "kure-reranker-nano"`, `EN_VOCAB_REPO = "google-bert/bert-base-uncased"`, `EN_VOCAB_REVISION`, `MAX_DOCUMENTS = 100`, `MAX_BODY_BYTES = 10_000_000`, `MODEL_TASKS = {"kure-v3": "embedding", "kure-reranker-nano": "rerank", "kure-sparse-base": "sparse-embedding"}`(로드 순서), `TASK_ENDPOINTS = {"embedding": "/v1/embeddings", "sparse-embedding": "/v1/sparse-embeddings", "rerank": "/v1/rerank"}`.
- `sparse_encoder.py`: `SparseInputType = Literal["query", "document"]`; `class SparseEncoder(Protocol)`: `device: str`, `dimension: int`, `supports_token_names: bool`, `count_tokens(texts: list[str], input_type: SparseInputType) -> list[int]`(잘림 반영), `encode(texts, input_type) -> list[dict[int, float]]`(0 초과 값만), `token_names(indices: list[int]) -> list[str]`.
- `reranker.py`: `class Reranker(Protocol)`: `device: str`, `count_tokens(query: str, documents: list[str]) -> list[int]`(쌍별, 잘림 반영), `score(query: str, documents: list[str]) -> list[float]`(sigmoid, 입력 순서).
- `app.py`:
  - `create_app(settings, encoder_factory, *, reranker_factory=None, sparse_factory=None) -> FastAPI` — 기존 호출부(위치 인자 하나)는 그대로 동작. `None` 인 모델은 서빙하지 않는다(라우트 미등록, `/v1/models`·`/health` 에서 제외).
  - `app.state.models: dict[str, ModelSlot]`, `@dataclass(frozen=True) class ModelSlot: status: str; model: object | None; revision: str` — 상태가 바뀔 때 새 객체로 교체.
  - `require_ready_for(name: str) -> Callable` — 그 모델이 ready 가 아니면 `503 api_unavailable`, ready 면 모델 객체 반환. 기존 `require_ready` 는 `require_ready_for("kure-v3")` 로 대체.
  - `resolve_model(requested: str, task: str) -> None` — 서빙 중인 다른 작업용 모델이면 404 `model_not_found` + 메시지에 `TASK_ENDPOINTS[그 모델의 task]`, 모르는 모델이면 기존 404(64자 잘림 유지).
  - `run_inference(request: Request, fn: Callable[[], T]) -> T | None` — 락 획득 → 끊김이면 None(호출부가 408) → `run_in_threadpool(fn)`. `/v1/embeddings` 가 이걸 쓰도록 바꾼다.
  - `_log_request(endpoint: str, n_inputs: int, tokens: int, status: int, started: float)`.
- `conftest.py`: `FakeSparseEncoder(dimension=1000, supports_token_names=True, delay=0.0, probe=None)` — 문자 코드포인트 % dimension 에 등장 횟수를 가중치로(결정론), `count_tokens` = `min(len(t), 8192)`, `token_names` = `f"t{i}"`. `FakeReranker(delay=0.0, probe=None)` — 점수 = 질의 문자 중 문서에 있는 비율을 sigmoid 없이 0~1 로, `count_tokens` = `min(len(query)+len(doc), 8192)`. `ActivityProbe`(공유 `active`/`max_active`)를 FakeEncoder·FakeSparseEncoder·FakeReranker 가 선택적으로 받는다. fixture `multi_client`(세 모델 모두 준비된 클라이언트).

- [ ] **Step 1: 실패하는 테스트** (`tests/test_multi_model.py`)
  ```python
  def test_models_lists_three_in_load_order(multi_client, auth):
      ids = [m["id"] for m in multi_client.get("/v1/models", headers=auth).json()["data"]]
      assert ids == ["kure-v3", "kure-reranker-nano", "kure-sparse-base"]
      # task 값과 나머지 필드는 Task 1 fixture 의 models_entry 와 같다(id·task 만 다름)
  def test_health_shape_all_ready(multi_client):
      j = multi_client.get("/health").json()
      assert j["status"] == "ok" and j["device"] == "fake"
      assert j["models"]["kure-sparse-base"] == {"status": "ready", "revision": SPARSE_REVISION}
  def test_health_503_while_any_loading()            # sparse 팩토리를 Event 로 막음 → /health 503, status "loading", v3 /v1/embeddings 는 200
  def test_one_model_failure_does_not_block_others() # sparse 팩토리가 RuntimeError → /health 503·"failed", embeddings 200
  def test_embeddings_with_other_task_model_404()    # model="kure-sparse-base" → 404 model_not_found, message 에 "/v1/sparse-embeddings"
  def test_v3_only_app_serves_only_v3(client, auth)  # 기존 단일 팩토리 앱: /v1/models 1개, /health models 키 1개
  def test_body_limit_is_10mb()                       # MAX_BODY_BYTES == 10_000_000, 9.5MB 본문은 413 아님(400 이어도 됨), 10MB 초과는 413
  ```
- [ ] **Step 2:** 실패 확인 `uv run pytest tests/test_multi_model.py -v`
- [ ] **Step 3:** 위 Interfaces 대로 구현. 로더 스레드는 `MODEL_TASKS` 순서로 서빙 대상만 차례로 로드하고 예외는 모델별로 잡아 `failed` 로 남긴다(로그에 원문·비밀 없음). `test_app_basics.py` 의 health 단언을 새 형식으로 고친다.
- [ ] **Step 4:** 전체 통과 확인 `uv run pytest -q -W error`
- [ ] **Step 5: Commit** `git commit -m "feat: 다중 모델 로딩 상태·/health·/v1/models·교차 404"`

### Task 3: `POST /v1/sparse-embeddings`

**Files:**
- Modify: `src/kure_server/schemas.py`, `src/kure_server/app.py`
- Test: `tests/test_sparse_api.py`

**Interfaces:**
- Consumes: Task 2 의 `SparseEncoder`, `require_ready_for`, `resolve_model`, `run_inference`, `_log_request`, `FakeSparseEncoder`, `multi_client`; Task 1 의 `official_sparse_base.json`.
- Produces: `tests/conftest.py` 에 `SPARSE_FX = json.loads(...official_sparse_base.json)` 모듈 상수와 `sparse_fx` fixture(파라미터화는 모듈 상수 `SPARSE_FX["edge_cases"]` 로 — 수집 시점에 필요). `SparseEmbeddingRequest`(pydantic, `extra="ignore"`, frozen): `model: str`, `input: NonEmptyText | list[NonEmptyText](1..MAX_INPUTS)`, `input_type: Literal["query","document"]`(필수), `max_nnz: StrictInt | None = None`(≥ 1), `return_tokens: StrictBool = False`, `texts` 프로퍼티.
- 처리: `count_tokens` 와 `encode` 를 한 번의 `run_inference` 안에서 → 항목마다 `max_nnz` 적용(값 큰 순 N개 → 인덱스 오름차순) → `{"object": "sparse_embedding", "index", "indices", "values"}` (+`tokens`). `return_tokens` 이고 `supports_token_names` 가 False 면 400 `param="return_tokens"`. `usage.prompt_tokens = total_tokens = sum(count_tokens)`. 토큰 초과 400 없음.

- [ ] **Step 1: 실패하는 테스트**
  ```python
  def test_sparse_shape_matches_official(multi_client, auth, sparse_fx)
      # batch 요청과 같은 모양: 최상위 키 집합 == sparse_fx["batch"]["response"] 키 집합,
      # data 항목 키 집합 == 공식 항목 키 집합(return_tokens=false), index 순서, indices 오름차순, values > 0,
      # dimension == FakeSparseEncoder.dimension, usage 키 집합 == 공식
  def test_sparse_return_tokens(multi_client, auth)              # tokens 길이 == indices 길이, 이름 == f"t{i}"
  def test_sparse_return_tokens_unsupported_400()                # supports_token_names=False → 400, param "return_tokens"
  def test_sparse_max_nnz_keeps_largest(multi_client, auth)      # max_nnz=3 → 전체 응답의 상위 3개 값과 같은 집합, 인덱스 오름차순
  def test_sparse_max_nnz_larger_than_nnz(multi_client, auth)    # max_nnz=10**6 → 전체와 동일, 0 값 없음
  def test_sparse_long_input_truncated_not_rejected(multi_client, auth)  # 9,000자 → 200, prompt_tokens == 8192
  @pytest.mark.parametrize("case", <sparse_fx["edge_cases"]>)
  def test_sparse_edge_cases_match_official(multi_client, auth, case)   # 같은 요청(model 만 우리 것) → 같은 status·error.code·error.param
  def test_sparse_validation_400(...)   # max_nnz "5", return_tokens "yes", input [1] → 400, param 각각 max_nnz/return_tokens/input
  def test_sparse_wrong_model_404_hint(multi_client, auth)       # model "kure-v3" → 404, message 에 "/v1/embeddings"
  def test_sparse_503_while_sparse_loading()                     # sparse 팩토리 대기 중 → 503 api_unavailable, /v1/embeddings 200
  def test_sparse_shares_inference_lock()                        # FakeEncoder·FakeSparseEncoder(delay 0.2, 같은 probe) 동시 요청 → probe.max_active == 1
  ```
- [ ] **Step 2:** 실패 확인 `uv run pytest tests/test_sparse_api.py -v`
- [ ] **Step 3:** 스키마와 라우트 구현(`sparse_factory` 가 있을 때만 등록).
- [ ] **Step 4:** 전체 통과 `uv run pytest -q -W error`
- [ ] **Step 5: Commit** `git commit -m "feat: /v1/sparse-embeddings — 공식 KURE API 와 같은 계약"`

### Task 4: `POST /v1/rerank`

**Files:**
- Modify: `src/kure_server/schemas.py`, `src/kure_server/app.py`
- Test: `tests/test_rerank_api.py`

**Interfaces:**
- Consumes: Task 2 의 `Reranker`, `require_ready_for`, `resolve_model`, `run_inference`, `FakeReranker`, `multi_client`; Task 1 의 `official_reranker_nano.json`.
- Produces: `tests/conftest.py` 에 `RERANK_FX` 모듈 상수와 `rerank_fx` fixture(Task 3 와 같은 방식). `RerankRequest`(pydantic, `extra="ignore"`, frozen): `model: str`, `query: str`(빈 문자열 허용 여부는 fixture 의 빈 query 결과를 따른다), `documents: list[NonEmptyText]`(길이 하한은 fixture, 상한 `MAX_DOCUMENTS`), `top_n: StrictInt | None = None`(≥ 1), `return_documents: StrictBool = False`.
- 처리: `count_tokens` 와 `score` 를 한 번의 `run_inference` 안에서 → 점수 내림차순(동점은 입력 순서: `sorted(..., key=lambda i: -score[i])` 의 안정 정렬) → `top_n` 자르기 → `{"index", "relevance_score"}` (+`document: {"text"}`). 응답 `{"id": <fixture 형태>, "model", "results", "usage": {"total_tokens": sum}}`.

- [ ] **Step 1: 실패하는 테스트**
  ```python
  def test_rerank_shape_matches_official(multi_client, auth, rerank_fx)  # 최상위·results 항목·usage 키 집합이 fixture full/top_n 과 같다
  def test_rerank_sorted_desc_and_usage(multi_client, auth)    # 점수 내림차순, 결과 수 == 문서 수, total_tokens == Σ count_tokens
  def test_rerank_return_documents(multi_client, auth)         # document == {"text": 원문}
  def test_rerank_top_n(multi_client, auth)                    # top_n=2 → 상위 2개
  def test_rerank_duplicate_documents_keep_own_index(multi_client, auth)  # ["a","b","a"] → index {0,1,2} 모두, 동점 0 이 2 보다 앞
  @pytest.mark.parametrize("case", <rerank_fx["edge_cases"]>)
  def test_rerank_edge_cases_match_official(multi_client, auth, case)    # status·error.code·error.param 일치, 200 이면 결과 개수도 일치
  def test_rerank_validation_400(...)   # top_n "3", return_documents "yes", documents [1] → 400, param 각각
  def test_rerank_wrong_model_404_hint(multi_client, auth)     # model "kure-sparse-base" → 404, message 에 "/v1/sparse-embeddings"
  def test_rerank_large_body_under_limit(multi_client, auth)   # 문서 100개 × 15,000자, json.dumps(ensure_ascii=True) 로 보냄 → 200
  def test_rerank_shares_inference_lock()                      # FakeEncoder·FakeReranker(delay 0.2, 같은 probe) 동시 → max_active == 1
  ```
- [ ] **Step 2:** 실패 확인 `uv run pytest tests/test_rerank_api.py -v`
- [ ] **Step 3:** 스키마와 라우트 구현(`reranker_factory` 가 있을 때만 등록).
- [ ] **Step 4:** 전체 통과 `uv run pytest -q -W error`
- [ ] **Step 5: Commit** `git commit -m "feat: /v1/rerank — 공식 KURE API 와 같은 계약"`

### Task 5: 실제 리랭커 (`KureReranker`) + parity + 진입점 연결

**Files:**
- Modify: `src/kure_server/reranker.py`, `src/kure_server/__main__.py`
- Test: `tests/test_parity_rerank.py` (`@pytest.mark.model`)

**Interfaces:**
- Consumes: `RERANKER_MODEL_ID`, `RERANKER_REVISION`, `MAX_TOKENS`, `LONG_TEXT_TOKENS`(encoder.py), `pick_device`, Task 1 fixture.
- Produces: `class KureReranker` (`Reranker` 구현), `KureReranker.load(settings: Settings) -> KureReranker`. `__main__.main` 이 `reranker_factory=lambda: KureReranker.load(settings)` 를 넘긴다.
- 메모: `CrossEncoder(RERANKER_MODEL_ID, revision=RERANKER_REVISION, device=..., max_length=MAX_TOKENS)`. 체크포인트 dtype(fp32) 그대로. 점수는 로짓의 sigmoid — 설치된 sentence-transformers 6.3 의 `CrossEncoder.predict` 기본 활성화 함수가 이 모델(`num_labels` 1, ST 설정 파일 없음)에 무엇을 쓰는지 소스로 확인하고 sigmoid 를 명시적으로 보장한다. `count_tokens` 는 모델과 같은 쌍 토크나이즈(잘림 포함)의 길이 — 특수 토큰 포함 여부는 fixture `total_tokens` 와 맞는 쪽. 쌍 하나라도 `LONG_TEXT_TOKENS` 를 넘으면 `batch_size=1`(Task 7 에서 실측으로 조정).

- [ ] **Step 1: parity 테스트** (모듈 스코프 fixture `rr = KureReranker.load(load_settings({"KURE_SERVER_API_KEYS": "x"}))`)
  ```python
  def test_rerank_scores_match_official(rr, rerank_fx)      # full: 문서별 |점수 차| ≤ 0.01, 순서 동일
  def test_rerank_tokens_match_official(rr, rerank_fx)      # full·long: Σ count_tokens == usage.total_tokens
  def test_rerank_long_pair_matches_official(rr, rerank_fx) # long: 점수 차 ≤ 0.01
  def test_rerank_end_to_end(rr, rerank_fx)                 # create_app(..., reranker_factory=lambda: rr) POST 결과가 fixture full 과 위 기준 일치
  ```
- [ ] **Step 2:** 실패 확인 `uv run pytest -m model tests/test_parity_rerank.py -v`
- [ ] **Step 3:** 구현과 `__main__` 연결.
- [ ] **Step 4:** 통과 확인 `uv run pytest -m model tests/test_parity_rerank.py -v && uv run pytest -q -W error`
- [ ] **Step 5: Commit** `git commit -m "feat: KureReranker — 공식 API 와 점수·토큰 수 일치 검증"`

### Task 6: 실제 sparse 인코더 (`KureSparseEncoder`) + parity + 진입점 연결

**Files:**
- Modify: `src/kure_server/sparse_encoder.py`, `src/kure_server/__main__.py`
- Test: `tests/test_parity_sparse.py` (`@pytest.mark.model`)

**Interfaces:**
- Consumes: `SPARSE_MODEL_ID`, `SPARSE_REVISION`, `EN_VOCAB_REPO`, `EN_VOCAB_REVISION`, `MAX_TOKENS`, `LONG_TEXT_TOKENS`, `pick_device`, Task 1 fixture.
- Produces: `class KureSparseEncoder` (`SparseEncoder` 구현), `KureSparseEncoder.load(settings: Settings) -> KureSparseEncoder`. `__main__` 이 `sparse_factory=lambda: KureSparseEncoder.load(settings)` 를 넘긴다.
- 메모:
  - `SparseEncoder(SPARSE_MODEL_ID, revision=SPARSE_REVISION, trust_remote_code=True, device=...)`. 원격 코드가 fp32 로 올리는 것을 그대로 둔다.
  - `encode`: `encode_query`/`encode_document`(또는 `prompt_name`)로 인코딩 → 희소 텐서를 `dict[int, float]` 로(0 이하 제외).
  - `dimension = model.get_sentence_embedding_dimension()` (공식 `dimension` 280,524 와 같아야 함).
  - `token_names`: id < 30,522 는 `hf_hub_download(EN_VOCAB_REPO, "vocab.txt", revision=EN_VOCAB_REVISION)` 의 줄 번호 → `"e_" + term`, 그 이상은 모델 토크나이저 `convert_ids_to_tokens(id - 30522)` → `"m_" + token`. fixture `single` 의 tokens 와 전부 같으면 `supports_token_names = True`, 아니면 False 로 두고 상수 옆 한 줄 주석에 불일치 예를 적는다.
  - `count_tokens`: 모델 토크나이저(잘림 `max_length=MAX_TOKENS`)의 길이 — fixture `prompt_tokens`(single·long) 와 맞는 쪽.
  - 긴 입력 배치는 `batch_size=1`(Task 7 에서 조정).
- [ ] **Step 1: parity 테스트** (모듈 스코프 fixture `sp = KureSparseEncoder.load(...)`, 같은 방식)
  ```python
  def test_sparse_vectors_match_official(sp, sparse_fx)   # single 20건: 희소 코사인 ≥ 0.999, 공식 상위 20개 인덱스 ⊂ 우리 인덱스
  def test_sparse_tokens_count_match_official(sp, sparse_fx)  # single·batch·long 의 prompt_tokens 일치
  def test_sparse_token_names_match_official(sp, sparse_fx)   # supports_token_names 이면 공통 인덱스의 이름 전부 일치
  def test_sparse_long_input_matches_official(sp, sparse_fx)  # long: 코사인 ≥ 0.999
  def test_sparse_max_nnz_matches_official(sp, sparse_fx)     # 서버 경유 max_nnz=20 결과의 인덱스 집합 == 공식
  def test_sparse_dimension(sp)                               # == 280524
  ```
- [ ] **Step 2:** 실패 확인 `uv run pytest -m model tests/test_parity_sparse.py -v`
- [ ] **Step 3:** 구현과 `__main__` 연결.
- [ ] **Step 4:** 통과 확인 `uv run pytest -m model -q && uv run pytest -q -W error`
- [ ] **Step 5: Commit** `git commit -m "feat: KureSparseEncoder — 공식 API 와 희소 벡터·토큰 일치 검증"`

### Task 7: 메모리·지연 실측, 배치 임계값, README·bench

**Files:**
- Modify: `src/kure_server/reranker.py`·`src/kure_server/sparse_encoder.py`(임계값 상수만), `README.md`, `scripts/bench.py`
- Test: 기존 테스트 전체

- [ ] **Step 1:** 이 Mac 에서 세 모델을 모두 올린 서버의 유휴 `footprint`, 그리고 피크를 잰다: sparse 8건 × 약 8,000토큰(배치/한 건씩), rerank 문서 100개 × 약 500토큰, 문서 20개 × 약 4,000토큰(배치/한 건씩). 측정 스크립트는 `/tmp` 에 두고 커밋하지 않는다. 서버·프로세스를 남기지 않는다.
- [ ] **Step 2:** 측정에 따라 sparse·rerank 의 긴 입력 임계값을 정한다(피크가 유휴 대비 +3GB 를 넘지 않게). 상수 옆 한 줄 주석에 실측값.
- [ ] **Step 3:** `scripts/bench.py` 에 sparse 8건, rerank 20문서 측정을 추가(기존 출력 형식 유지).
- [ ] **Step 4:** README 갱신: 모델 표(3개·리비전·라이선스 메모: Sparse-base 영어 헤드는 splade-v3 비상업 유래), sparse·rerank curl 예시, 새 `/health` 형식, 메모리·지연 실측 표, 리랭크가 길면 임베딩 요청이 기다린다는 점.
- [ ] **Step 5:** 실제 서버 확인: 임시 키로 띄워 세 엔드포인트 curl 200, `/health` 200·`device: mps`, bench 출력. 종료 후 프로세스 없음 확인.
- [ ] **Step 6:** `uv run pytest -q -W error && uv run pytest -m model -q` 전부 통과.
- [ ] **Step 7: Commit** `git commit -m "docs: sparse·rerank 실측과 README 갱신"`
