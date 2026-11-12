# KURE-v3 로컬 임베딩 API 설계

작성일: 2026-11-12

## 1. 목적과 배경

개인 프로젝트들이 각자 임베딩 모델을 프로세스 안에 올리지 않고, 집 LAN 안의 **임베딩 서버 하나**를 HTTP 로 부르게 한다.
모델은 `nlpai-lab/KURE-v3`(1.1B, Ministral3 기반 dense, 8,192 토큰, MRL 256–2048, Apache-2.0) 하나다.

API 형식은 공식 서비스 `https://kure.kullm.ai/api/v1/embeddings` 와 **같게** 만든다.
클라이언트는 `base_url` 만 바꿔 공식 API ↔ 자체 서버를 오갈 수 있어야 한다.
공식 API 는 비상업·한도(일 400만 토큰) 제약이 있고, 자체 서버는 그 제약이 없다(가중치는 Apache-2.0).

운영 장비는 **Mac mini M4 16GB**, Docker 없이 **네이티브(MPS)** 로 상시 실행한다.
Docker on macOS 는 Linux VM 이라 MPS 를 못 쓰고, 16GB 에서 VM 메모리까지 떼면 빠듯하기 때문이다.

## 2. 목표

1. `POST /v1/embeddings` — 공식 API 와 요청·응답·에러 형식이 같다(4절).
2. `GET /v1/models` — 공식과 같은 목록 형식.
3. `GET /health` — 모델 로드 여부·장치 확인용.
4. Bearer API 키 인증.
5. 공식 API 와 **같은 벡터**를 낸다(같은 입력·`input_type`·`dimensions` 에서 코사인 ≥ 0.999 목표, 7절).
6. Mac mini 에서 `launchd` 로 부팅 시 자동 시작·죽으면 재시작.

## 3. 범위 밖 (이번에 하지 않는다)

| 항목 | 이유 |
|---|---|
| `/v1/sparse-embeddings`, `/v1/rerank` | 사용자 결정 — 이번엔 v3 만. 나중에 같은 서버에 엔드포인트로 추가할 수 있게만 둔다(구조 강제 없음). |
| Late Chunking·span/토큰 임베딩 | 사용자 결정 — 클라이언트는 장면별 임베딩 + 맥락 머리말 방식으로 간다. |
| 다른 레포(just-writer 등) 연동 코드 | 사용자 결정 — 이 레포는 서버만. |
| 양자화(GGUF/ONNX int8), Rust, Docker | 양자화하면 공식 API 벡터와 어긋난다(목표 5 위반). Rust·Docker 는 앞선 논의에서 보류. |
| rate limit, 사용량 대시보드, 키 발급 UI | LAN 단일 사용자. |
| 벡터 저장·검색 | 각 클라이언트(pgvector 등) 책임. |
| 인터넷 노출 | LAN 전용. 포트포워딩·터널 없음. |

## 4. API 계약

공식 문서(https://kure.kullm.ai/docs/embeddings, /docs/limits) 기준. 아래와 다르게 동작하는 부분은 **차이점**으로 표시했다.

### 4.1 `POST /v1/embeddings`

요청 본문:

| 필드 | 타입 | 필수 | 규칙 |
|---|---|---|---|
| `model` | string | 필수 | `kure-v3` 만 허용. 그 외 → `404 model_not_found`. |
| `input` | string \| string[] | 필수 | 배열 최대 8개, 빈 문자열 금지, 빈 배열 금지. 토큰 ID 배열(`[[1,2]]`) 미지원 → 400. |
| `input_type` | `"query"` \| `"document"` | 선택 | `query` → 접두어 `"query: "`, `document` → `"passage: "` (모델의 `config_sentence_transformers.json` prompts). 생략 시 접두어 없이 원문 그대로. |
| `dimensions` | integer | 선택 | `256`, `512`, `768`, `1024`, `2048` 중 하나. 기본 `2048`. 앞에서 자른 뒤 **다시 L2 정규화**. |
| `encoding_format` | `"float"` \| `"base64"` | 선택 | 기본 `float`. `base64` 는 little-endian float32 배열을 base64 로 인코딩한 문자열. |
| 그 외 (`user` 등) | — | — | 무시한다. |

- 텍스트 하나가 **접두어 포함 8,192 토큰** 을 넘으면 `400 context_length_exceeded`. 자르지 않는다.
- OpenAI SDK 는 `encoding_format` 을 안 주면 `base64` 로 보낸다 — 반드시 지원해야 한다.

응답:

```json
{
  "object": "list",
  "model": "kure-v3",
  "data": [{ "object": "embedding", "index": 0, "embedding": [0.0123, -0.0456] }],
  "usage": { "prompt_tokens": 12, "total_tokens": 12 }
}
```

- `data` 는 `input` 순서, `index` 는 입력 위치.
- 모든 벡터는 L2 정규화(내적 = 코사인).
- `usage.prompt_tokens` 는 접두어 포함 토큰 수의 합(특수 토큰 포함 여부는 7절 검증에서 공식 값과 맞춘다).

### 4.2 `GET /v1/models`

```json
{ "object": "list",
  "data": [{ "id": "kure-v3", "object": "model", "created": 0, "owned_by": "nlpai-lab",
             "task": "embedding", "alias_for": null, "status": "active",
             "sunset": null, "replacement": null }] }
```

**차이점**: 공식은 스냅샷 ID(`kure-v3-20261016`)도 나열하지만 여기선 `kure-v3` 하나만 둔다. 자체 서버의 고정 리비전이 공식 스냅샷과 같다는 보장이 없어서다.

### 4.3 `GET /health`

인증 없음. `{"status": "ok", "model": "kure-v3", "device": "mps", "revision": "<HF commit sha>"}`. 모델 로드 전이면 `503`.

### 4.4 인증

`Authorization: Bearer <key>`. 서버가 받아 줄 키는 환경변수 `KURE_SERVER_API_KEYS`(쉼표 구분)로 받는다.
(공식 API 를 부르는 키 `KURE_API_KEY` 와 이름을 분리한다 — 그 키는 7-3 parity 테스트에서만 쓴다.)
- 헤더 없음 → `401 missing_api_key`, 틀림 → `401 invalid_api_key`.
- 비교는 상수 시간(`hmac.compare_digest`).
- `KURE_SERVER_API_KEYS` 가 비어 있으면 **기동 실패**(인증 없는 서버를 실수로 띄우지 않게).

### 4.5 에러 형식

OpenAI 형식 그대로:

```json
{ "error": { "message": "...", "type": "invalid_request_error", "param": "input", "code": null } }
```

| 상태 | `code` | 언제 |
|---|---|---|
| 400 | `null` (`param` 에 필드명) | 형식·값 검증 실패 |
| 400 | `context_length_exceeded` | 텍스트 하나가 8,192 토큰 초과 |
| 401 | `missing_api_key` / `invalid_api_key` | 인증 |
| 404 | `model_not_found` | `model` 불일치 |
| 503 | `api_unavailable` | 모델 로드 전 |
| 500 | `worker_error` | 추론 중 예외(서버 로그에 상세, 응답엔 일반 메시지) |

FastAPI 기본 422 검증 에러는 위 400 형식으로 바꿔서 돌려준다.

## 5. 동작 방식

- 모델은 기동 시 한 번 `sentence-transformers` `SentenceTransformer` 로 로드하고, 접두어는 모델에 들어 있는 prompts(`encode_query`/`encode_document` 와 같은 값)를 쓴다. 접두어 문자열을 코드에 하드코딩하지 않는다.
- HF 모델 **리비전(commit sha)을 고정**한다. 모델이 업데이트되면 벡터가 바뀌어 클라이언트 인덱스가 깨지기 때문이다. 리비전은 설정으로 바꿀 수 있고 `/health` 에 노출한다.
- 장치: `mps` 사용 가능하면 `mps`, 아니면 `cpu`. 환경변수로 강제 가능.
- dtype: MPS 는 체크포인트 dtype(bf16), CPU 는 fp32(just-writer 실측: CPU 에서 bf16 그대로면 수 배 느림). 7절 parity 검증에서 bf16 이 기준을 못 넘으면 MPS 도 fp32 로 바꾼다 — **빌더 판단**.
- 추론은 한 번에 하나(락 또는 단일 워커 스레드)로 직렬화한다. 이벤트 루프를 막지 않게 스레드로 넘긴다. 단일 프로세스·단일 워커(uvicorn worker 1).
- 2048 차원으로 인코딩한 뒤 `dimensions` 만큼 자르고 재정규화한다(모델의 `truncate_dim` 에 맡기지 않고 요청마다 처리).
- 토큰 수 검사는 인코딩 전에 토크나이저로 한다(접두어 포함).

## 6. 설정·운영

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `KURE_SERVER_API_KEYS` | (필수) | 서버가 받아 줄 쉼표 구분 키 목록 |
| `KURE_API_KEY` | (선택) | 공식 API 키. parity 테스트(7-3)·fixture 수집에만 사용, 서버는 읽지 않는다 |
| `KURE_HOST` | `127.0.0.1` | Mac mini 운영 시 `0.0.0.0` 으로 둔다(아래 LAN 접근) |
| `KURE_PORT` | `8000` (빌더 판단) | |
| `KURE_DEVICE` | 자동 | `mps` / `cpu` |
| `KURE_MODEL_REVISION` | 고정 sha | |
| `HF_HOME` | HF 기본 | 모델 캐시 위치 |

- **LAN 접근(사용자 요구)**: NAS 의 Docker 컨테이너들이 Mac mini 서버를 `http://<mac-mini LAN IP>:<port>/v1` 로 부를 수 있어야 한다.
  - launchd 운영 설정은 `KURE_HOST=0.0.0.0`. 개발 기본값은 `127.0.0.1` 유지.
  - README 에 안내: 공유기 DHCP 예약으로 Mac mini IP 고정, macOS 방화벽에서 들어오는 연결 허용(첫 실행 시 프롬프트), 공유기 포트포워딩 **하지 않음**.
  - NAS 컨테이너(bridge 네트워크)에서 LAN IP 로 나가는 연결은 기본 허용이라 별도 설정 없음 — NAS 에서 `curl http://<ip>:<port>/health` 로 확인하는 절차를 README 에 둔다.
- `.env` 는 `.gitignore` 에 넣는다(현재 레포 루트 `.env` 에 `KURE_API_KEY` 가 있고 아직 무시 설정이 없다). `.env.example` 에 키 이름만 둔다.
- 로그에는 **입력 원문을 남기지 않는다**. 요청 시각·입력 개수·토큰 수·차원·상태·처리시간만.
- 요청 본문 크기 상한을 둔다(8개 × 8,192 토큰을 담을 만큼, 예: 2MB — 빌더 판단).
- **이 프로젝트의 Python 은 전부 `uv` 로 구축한다**(사용자 결정) — 의존성 `uv add`, 실행 `uv run`, 파이썬 설치 `uv python install`. `pip`·`venv` 직접 사용 금지. launchd 도 `uv run` 으로 서버를 띄운다. 라이브러리는 설치 시점 최신 안정판. KURE-v3 는 `sentence-transformers` 5.6.x·`transformers` 5.14.x 로 저장됐으므로 그 이상이어야 한다.
- `launchd` plist 예시와 설치·제거 방법을 README 에 둔다. Mac 잠자기 방지 설정 안내 포함.

## 7. 검증

1. **API 계약 테스트** — 모델 대신 가짜 인코더를 넣어 4절의 모든 규칙(검증·에러 코드·base64·차원 재정규화·순서·인증)을 빠르게 검사. CI·로컬에서 모델 없이 돈다.
2. **로컬 parity** — 같은 프로세스에서 `SentenceTransformer.encode_query/encode_document`(fp32, CPU) 결과와 서버 응답의 코사인 ≥ 0.999. 서버의 dtype/장치 설정(bf16·MPS)이 이 기준을 넘는지 확인한다.
3. **공식 API parity** — 키는 레포 `.env` 의 `KURE_API_KEY` 에 있다(사용자 확인). 계획 **앞쪽**에서 공식 응답 fixture 를 먼저 수집하고, `usage.prompt_tokens` 계산법·`input_type` 생략 시 동작을 그 fixture 에 맞춰 구현한다. 키가 없는 환경에선 fixture 로 오프라인 비교. 한국어 샘플 10개 × `query`/`document` × 차원 2종을 공식 API 와 비교, 코사인 ≥ 0.999, `usage.prompt_tokens` 일치 확인. 공식 응답을 fixture 로 저장해 이후엔 오프라인으로 비교해도 된다.
4. **벤치마크 스크립트** — 질의 1건(약 30토큰), 문서 1건(약 500토큰), 문서 8건 배치의 지연시간과 프로세스 최대 메모리를 출력. Mac mini 에서 사용자가 직접 돌린다.

## 8. 빌더에게 맡기는 것

프로젝트 디렉터리 구조, 라이브러리 정확한 버전, 포트 번호, 로깅 형식, 본문 크기 상한 값, launchd plist 세부, MPS dtype 최종 선택(7-2 결과 기준).

## 9. 정한 것 (2026-11-12 사용자 확인)

- 배치 상한 8·토큰 상한 8,192·자르지 않고 400 — 공식과 같게 해서 어느 쪽에 붙여도 클라이언트 동작이 같도록.
- 모델 ID 는 `kure-v3` 하나, 스냅샷 별칭 없음.
- 키가 비면 기동 실패, 기본 바인딩 `127.0.0.1`.
- `/health` 는 인증 없음.
- HF 리비전 고정 — 구현 시점의 `main` 최신 커밋 sha 를 고른다. 기존 인덱스가 없어서(just-writer 저장 글 없음) 맞춰야 할 리비전이 없다. 공식 API parity(7-3)가 통과하면 공식 스냅샷과 같은 가중치라는 근거가 된다.
- LAN 구간은 평문 HTTP(TLS 없음). 집 LAN 단일 사용자 전제. 외부 노출을 하게 되면 그때 TLS 를 붙인다.
