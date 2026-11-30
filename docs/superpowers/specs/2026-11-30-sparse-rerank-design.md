# Sparse 임베딩·Rerank 엔드포인트 추가 설계

작성일: 2026-11-30. 기존 설계(`2026-11-12-kure-v3-embedding-api-design.md`)에 엔드포인트 두 개를 더한다. 기존 설계의 원칙(공식 API 와 같은 계약, Mac mini 네이티브 MPS, uv, LAN 전용, Bearer 인증, 원문 로그 금지, 추론 직렬화)은 그대로 적용한다.

## 1. 목적과 근거

just-writer·collector 가 하이브리드 검색(dense + sparse)과 리랭크를 이 서버 하나로 쓰게 한다. 공식 API 로 잰 결과(`docs/eval/2026-11-30-sparse-rerank-eval.md`): hybrid+rerank R@1 0.83 / MRR 0.87, 리랭커가 가장 큰 개선(dense R@1 0.53 → 0.80).

## 2. 모델 (사용자 결정: v3 + Sparse-base + Reranker-nano)

| 공개 ID | HF 모델 | 고정 리비전 | 비고 |
|---|---|---|---|
| `kure-v3` | `nlpai-lab/KURE-v3` | 기존(`73d5e71…`, `KURE_MODEL_REVISION` 로 변경 가능) | 변경 없음 |
| `kure-sparse-base` | `nlpai-lab/KURE-Sparse-base` | `aea9e3ffc54cdb126753bfea2e1faae812a81b60` | MILCO 593M, **`trust_remote_code` 필요**(코드 검토 완료: 네트워크·명령 실행 없음). 원격 코드가 fp32 로 올린다. 어휘 280,524 |
| `kure-reranker-nano` | `nlpai-lab/KURE-Reranker-nano` | `ad02a90a6bb00811bc9bfe9fdf2f0fdb7f89ad64` | ModernBERT 149M 분류기(num_labels 1), 체크포인트 fp32 |

- 리비전은 코드 상수로 고정한다(원격 코드가 바뀌어도 실행되지 않게). v3 외에는 환경변수 변경 없음.
- `return_tokens` 의 영어 어휘(`e_` 접두어, id < 30,522)는 원래 `naver/splade-v3`(gated, CC BY-NC-SA) 토크나이저에서 오지만, 같은 BERT uncased 어휘인 `google-bert/bert-base-uncased`(Apache-2.0, 리비전 `86b5e0934494bd15c9632b12f734a8a67f723594`)의 `vocab.txt` 로 대체한다. 다국어 어휘(`m_` 접두어, id − 30,522)는 모델 자체 토크나이저. **공식 응답의 tokens 와 일치해야 하며, 일치하지 않으면 `return_tokens: true` 는 400 으로 거절한다.**
- 라이선스 메모: Sparse-base 의 영어 헤드는 splade-v3(비상업) 유래 — 개인 용도는 무관, 상업 용도면 확인 필요(README 에 한 줄).

## 3. API 계약 (공식 `/api/openapi.json` 기준)

### 3.1 `POST /v1/sparse-embeddings`
요청: `model`(필수, `kure-sparse-base`), `input`(필수, 문자열 또는 배열 최대 8개, 빈 문자열·빈 배열 금지), `input_type`(**필수**, `query`|`document`), `max_nnz`(선택, 정수 ≥ 1 — 가중치 큰 순 N개만), `return_tokens`(선택, 불리언, 기본 false). 그 외 필드 무시.

응답:
```json
{"object": "list", "model": "kure-sparse-base", "dimension": 280524,
 "data": [{"object": "sparse_embedding", "index": 0, "indices": [12, 845], "values": [1.83, 0.41], "tokens": ["e_x", "m_y"]}],
 "usage": {"prompt_tokens": 9, "total_tokens": 9}}
```
- `indices` 오름차순, `values` 모두 > 0, `max_nnz` 는 큰 값 N개를 고른 뒤 인덱스 오름차순으로.
- 8,192 토큰 초과 입력은 **에러 없이 잘라서** 인코딩(공식과 동일).
- `tokens` 가 false 일 때 키를 생략할지 null 로 둘지, `prompt_tokens` 계산 방식(특수 토큰·잘림 반영)은 공식 fixture 에 맞춘다.

### 3.2 `POST /v1/rerank`
요청: `model`(필수, `kure-reranker-nano`), `query`(필수), `documents`(필수, 최대 100개, 빈 문자열 금지), `top_n`(선택, 정수 ≥ 1, 기본 전부), `return_documents`(선택, 불리언, 기본 false).

응답:
```json
{"id": null, "model": "kure-reranker-nano",
 "results": [{"index": 1, "relevance_score": 0.97, "document": {"text": "..."}}],
 "usage": {"total_tokens": 120}}
```
- `results` 는 `relevance_score`(로짓의 sigmoid, 0~1) 내림차순, 동점은 입력 순서. `top_n` 이 문서 수보다 크면 전부.
- `(query, document)` 쌍이 8,192 토큰을 넘으면 잘라서 처리. `usage.total_tokens` 는 모든 쌍의 토큰 합.
- 빈 `query`, 빈 `documents`, `document` 키 생략/null, `id` 값은 공식 fixture 가 보여 준 동작에 맞춘다.

### 3.3 공통 변경
- `GET /v1/models`: 세 모델을 나열. `task` 는 `embedding` / `sparse-embedding` / `rerank`.
- 엔드포인트와 다른 작업용 모델을 보내면 `404 model_not_found`, 메시지에 맞는 엔드포인트를 적는다(공식과 동일). 모르는 모델도 404.
- 에러 봉투·순서(401 → 503 → 400 → 404 → 처리)는 기존과 같다.
- 본문 상한 `MAX_BODY_BYTES` 를 2MB → **10MB** 로 올린다(리랭크 100문서 × 긴 문서 + JSON `\uXXXX` 이스케이프 고려).

## 4. 동작 방식
- 모델은 백그라운드 스레드에서 **순서대로** 로드: `kure-v3` → `kure-reranker-nano` → `kure-sparse-base`. 모델마다 상태(`loading`/`ready`/`failed`)를 따로 둔다. 각 엔드포인트는 **자기 모델**이 준비되면 바로 동작하고, 아니면 `503 api_unavailable`. 한 모델의 로드 실패가 다른 모델을 막지 않는다.
- `/health`(인증 없음): 모든 모델이 ready 면 200, 아니면 503. 본문 `{"status": "ok"|"loading"|"failed", "device": "mps", "models": {"kure-v3": {"status": "ready", "revision": "…"}, …}}` — **기존 형식에서 바뀐다**(README 갱신). 아직 Mac mini 에 배포 전이라 이 응답을 읽는 소비자는 없다. 한 모델이 `failed` 면 `/health` 는 계속 503 이고 나머지 모델은 정상 동작한다(의도된 동작).
- 추론은 기존 `asyncio.Lock` 하나를 세 모델이 공유(메모리 피크가 겹치지 않게). 락을 얻은 뒤 연결이 끊겼으면 추론을 건너뛴다(기존과 동일).
- 긴 입력 배치는 `batch_size=1`(기존 `LONG_TEXT_TOKENS` 규칙)을 sparse·rerank 에도 적용하되, 임계값은 실측으로 정한다.
- 요청 로그 한 줄: 엔드포인트, 입력 수, 토큰 수, 상태, ms. 원문 금지.

## 5. 검증
1. 공식 API fixture 를 먼저 수집(`.env` 의 `KURE_API_KEY`): sparse 는 샘플 × `query`/`document`(+`return_tokens`), 배치, `max_nnz`, 8,192 초과 입력; rerank 는 8문서·`return_documents`, `top_n`, 8,192 초과 쌍, 그리고 경계 동작(빈 query·빈 documents·top_n 초과)의 상태 코드.
2. 가짜 인코더로 계약 테스트(검증·에러·정렬·max_nnz·top_n·tokens 생략·순서·인증·503·교차 404).
3. 실제 모델 parity(`-m model`): sparse 는 공식 대비 희소 벡터 코사인 ≥ 0.999·`prompt_tokens` 일치·tokens 이름 일치, rerank 는 점수 차 ≤ 0.01·`total_tokens` 일치.
4. 이 Mac 에서 세 모델 동시 적재 footprint, sparse 8×8,192·rerank 100문서 피크를 재고 배치 임계값과 README 메모리 표를 갱신.

## 6. 범위 밖
KURE-v2(ColBERT)·v1, Reranker-base, 모델 선택 설정(`KURE_MODELS`), 스냅샷 별칭, 다른 레포 연동.

## 7. 빌더에게 맡기는 것
파일 구조(모델별 인코더 모듈 분리 권장), 레지스트리 자료형, 정확한 임계값, 로그 형식 세부, fixture 샘플 문장.
