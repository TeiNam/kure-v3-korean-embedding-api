# API

기본 주소는 `http://127.0.0.1:8000/v1` 이다. 요청·응답·에러 형식과 Bearer 인증은 공식 KURE API(`https://kure.kullm.ai/api/v1`)를 따른다. 클라이언트는 `base_url` 과 API 키만 바꾸면 된다.

공식 API 와 다른 점은 모델 ID 다. 이 서버는 아래 세 ID 만 받고 스냅샷 별칭은 받지 않는다. 공식 API 의 Compress(베타)는 제공하지 않는다.

## 엔드포인트

| 메서드·경로 | 모델 ID | 요청 필드 | 인증 |
|---|---|---|---|
| `POST /v1/embeddings` | `kure-v3` | `input`(문자열 또는 1~8개 목록), `input_type`(`query`·`document`, 생략 가능), `dimensions`(256·512·768·1024·2048, 기본 2048), `encoding_format`(`float`·`base64`) | 필요 |
| `POST /v1/sparse-embeddings` | `kure-sparse-base` | `input`(1~8개), `input_type`(필수), `max_nnz`(값이 큰 순서로 남길 개수), `return_tokens` | 필요 |
| `POST /v1/rerank` | `kure-reranker-nano` | `query`, `documents`(1~100개), `top_n`, `return_documents` | 필요 |
| `GET /v1/models` | - | 켜진 모델 목록 | 필요 |
| `GET /health` | - | 모델별 상태와 리비전. 모두 준비되면 200, 아니면 503 | 없음 |

- 질의에는 `input_type: "query"`, 문서에는 `"document"` 를 넣는다. 모델이 둘을 다르게 인코딩하도록 학습됐다.
- 입력 하나의 한도는 8,192토큰이다. 임베딩은 넘으면 400(`context_length_exceeded`)이고, 희소 임베딩과 리랭크는 8,192토큰에서 자른다.
- 요청 본문은 10MB 까지다. 넘으면 413 이다.
- 토큰 ID 배열 입력(`input: [[1,2,3]]`)은 공식 API 와 같이 지원하지 않고 400 을 돌려준다.

## 예시

`KEY` 는 `.env` 에 넣은 API 키다.

```bash
KEY=$(sed -n 's/^KURE_SERVER_API_KEYS=//p' .env)

# 임베딩: 1024차원으로 줄여 받기
curl -s localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-v3","input":["안녕하세요"],"input_type":"query","dimensions":1024}'

# 희소 임베딩
curl -s localhost:8000/v1/sparse-embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-sparse-base","input":["안녕하세요"],"input_type":"document"}'

# 리랭크
curl -s localhost:8000/v1/rerank \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-reranker-nano","query":"서울 날씨","documents":["오늘 서울은 맑음","주식 시장 동향"]}'
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="<KEY>")
res = client.embeddings.create(
    model="kure-v3",
    input=["안녕하세요"],
    extra_body={"input_type": "query"},  # SDK 에 없는 인자라 extra_body 로 넘긴다
)
```

### LangChain

`OpenAIEmbeddings` 는 기본으로 텍스트 대신 토큰 ID 를 보내므로 `check_embedding_ctx_length=False` 로 끈다. 옵션 이름과 기본값은 langchain-openai 1.8.11 에서 확인했고, 이 서버와 함께 돌려 보지는 않았다.

## 에러

모든 에러는 `{"error": {"message", "type", "param", "code"}}` 형식이다.

| 상태 | `code` | 뜻 |
|---|---|---|
| 400 | `context_length_exceeded` 또는 없음 | 한도 초과, 잘못된 JSON·필드 |
| 401 | `missing_api_key`, `invalid_api_key` | 키가 없거나 틀림 |
| 404 | `model_not_found` | 없는 모델, 엔드포인트와 맞지 않는 모델, `KURE_PROFILE` 에서 꺼진 모델 |
| 413 | 없음 | 본문이 10MB 를 넘음 |
| 503 | `api_unavailable` | 모델을 로드하는 중이거나 로드에 실패함 |

## 동작 방식에서 알아 둘 점

- 프로세스 하나가 v3 → 리랭커 → 희소 순으로 모델을 백그라운드에서 로드한다. 켜진 모델이 모두 준비되기 전까지 `/health` 는 503 이다.
- 모델 하나의 로드가 실패해도 서버는 뜨고 나머지 모델은 동작한다. `/health` 는 계속 503 이고 `models` 에서 실패한 모델이 `failed` 로 보인다. 원인은 서버 로그에서 확인하고 재시작한다.
- 추론은 한 번에 하나만 한다. 긴 리랭크(20문서 × 약 4,300토큰, 약 14초)가 도는 동안 임베딩 요청도 기다린다. 100문서 × 8,192토큰이면 2분을 넘길 것으로 추정하므로 리랭크에는 상위 후보 20~30개만 넘기길 권한다.

## 모델과 리비전

가중치는 레포에 들어 있지 않고 실행할 때 Hugging Face 에서 고정 리비전으로 받는다.

| 모델 ID | 원본 | 고정 리비전 | 정밀도 | 라이선스(모델 카드) |
|---|---|---|---|---|
| `kure-v3` | [nlpai-lab/KURE-v3](https://huggingface.co/nlpai-lab/KURE-v3) | `73d5e710` | MPS bf16, 그 밖 fp32 | Apache-2.0. 함께 배포되는 NOTICE 와 기반 모델 고지(OpenMDW-1.1)도 확인한다 |
| `kure-reranker-nano` | [nlpai-lab/KURE-Reranker-nano](https://huggingface.co/nlpai-lab/KURE-Reranker-nano) | `ad02a90a` | fp32 | Apache-2.0 |
| `kure-sparse-base` | [nlpai-lab/KURE-Sparse-base](https://huggingface.co/nlpai-lab/KURE-Sparse-base) | `aea9e3ff` | fp32 | Apache-2.0. 아래 참고 |

- KURE-Sparse-base 의 기반인 [milco-650m](https://huggingface.co/omai-research/milco-650m) 은 영어 헤드에 [naver/splade-v3](https://huggingface.co/naver/splade-v3)(CC BY-NC-SA 4.0, 비상업)를 쓴다. 모델 카드의 표기는 Apache-2.0 이지만 상업적으로 쓰기 전에는 직접 확인한다.
- KURE-Sparse-base 는 모델에 포함된 Python 코드를 실행한다(`trust_remote_code`). 그래서 고정 리비전을 내려받은 로컬 경로로만 로드한다.
- 희소 토큰 이름은 [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) 의 `vocab.txt`(리비전 `86b5e093`)로 만든다.
