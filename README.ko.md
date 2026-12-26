<div align="center">

# KURE v3 Korean Embedding API

**한국어 임베딩·희소 임베딩·리랭크 모델을 내 Mac 에서 API 로**

[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange)](LICENSE)

![Python](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/teinam)

[Quick Start](#quick-start) · [모델](#모델과-메모리) · [API](docs/api.md) · [설정](docs/configuration.md) · [라이선스](#라이선스)

[English](README.md) · **한국어** · [日本語](README.ja.md)

<img src="docs/assets/demo.gif" alt="로컬 서버에 보낸 터미널 요청. /health 가 mps 에서 ok 로 답하고, 안녕하세요가 2,048차원 벡터로 바뀌고, 리랭커가 세종대왕이 1443년에 훈민정음을 창제했다는 문장을 0.98점으로 맨 위에 올린다" width="800">

</div>

고려대학교 NLP & AI 연구실이 공개한 검색 모델 [KURE](https://github.com/nlpai-lab/KURE) 3종을 로컬에서 프로세스 하나로 띄우는 서버다.
요청과 응답 형식이 공식 [KURE API](https://kure.kullm.ai/docs) 와 같아서, 문서를 외부 서비스로 보내지 않고 한국어 검색이나 RAG 를 만들 수 있다.

## 무엇이 좋은가

- **텍스트가 밖으로 나가지 않는다.** 모델은 내 컴퓨터에서 돌고, 요청 로그에는 입력 내용 없이 개수와 시간만 남는다.
- **주소와 키만 바꾸면 된다.** 공식 KURE API 용 클라이언트가 같은 엔드포인트, 에러 형식, Bearer 인증으로 동작한다. 임베딩은 OpenAI SDK 로도 부른다.
- **공식 API 와 결과가 맞는다.** 저장해 둔 공식 응답과 로컬 모델을 [테스트](docs/development.md)로 비교한다. 벡터는 코사인 유사도 0.999 이상, 리랭크는 순위가 같아야 통과한다.
- **검색에 필요한 모델이 한곳에 있다.** 밀집·희소 벡터로 후보를 찾고 리랭크로 다시 정렬한다. 공식 API 로 근대 단편소설을 검색한 [질의 30개 평가](docs/eval/2026-11-30-sparse-rerank-eval.md)에서 정답이 1위에 온 비율은 밀집 벡터만 쓸 때 53%, 셋을 함께 쓸 때 83% 였다.
- **필요한 모델만 올린다.** 임베딩만 쓰면 메모리 약 3GB, 세 모델을 모두 쓰면 약 6.7GB 다.

## Quick Start

[uv](https://docs.astral.sh/uv/) 가 필요하다. Python 3.15 는 uv 가 설치한다. Apple Silicon Mac 을 권한다. 첫 실행 때 모델 약 4.1GB 를 내려받는다.

```bash
git clone https://github.com/TeiNam/kure-v3-korean-embedding-api.git
cd kure-v3-korean-embedding-api
uv sync
sed "s/^KURE_SERVER_API_KEYS=.*/KURE_SERVER_API_KEYS=$(openssl rand -hex 32)/" .env.example > .env
uv run --env-file .env python -m kure_server
```

다른 터미널에서 같은 폴더로 이동해 요청을 보낸다. 모델 로드가 끝나면 `/health` 가 `"status":"ok"` 를 돌려준다.

```bash
KEY=$(sed -n 's/^KURE_SERVER_API_KEYS=//p' .env)
curl -s localhost:8000/health
curl -s localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-v3","input":["안녕하세요"],"input_type":"query"}'
```

2,048차원 벡터가 나온다(아래는 줄인 것이다).

```text
{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.0428..., 0.0170..., ...]}],"model":"kure-v3","usage":{"prompt_tokens":6,"total_tokens":6}}
```

OpenAI SDK 에서는 `base_url` 을 이 서버로 지정한다.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="<KEY>")
res = client.embeddings.create(
    model="kure-v3",
    input=["안녕하세요"],
    extra_body={"input_type": "query"},
)
```

## 검색에서 쓰이는 흐름

<img src="docs/assets/workflow.ko.svg" alt="내 앱이 문서를 조각으로 나누면 KURE 서버가 밀집·희소 벡터로 바꾸고 내 벡터 DB 가 저장한다. 사용자가 질문하면 서버가 질문을 임베딩하고, 벡터 DB 가 상위 20~30개 후보를 찾고, 서버가 후보 본문을 리랭크해 가장 맞는 문서를 점수순으로 앱에 돌려준다." width="640">

벡터 DB 와 밀집·희소 결과를 합치는 코드는 직접 준비한다. 추론은 한 번에 하나만 하므로 긴 리랭크가 돌면 다른 요청이 기다린다. 리랭크에는 상위 후보 20~30개만 넘긴다.

## 모델과 메모리

| 모델 ID | 용도 | 엔드포인트 | 가중치 라이선스 |
|---|---|---|---|
| [`kure-v3`](https://huggingface.co/nlpai-lab/KURE-v3) | 의미로 찾기, 256~2,048차원 | `/v1/embeddings` | Apache-2.0 |
| [`kure-sparse-base`](https://huggingface.co/nlpai-lab/KURE-Sparse-base) | 정확한 단어와 이름으로 찾기 | `/v1/sparse-embeddings` | Apache-2.0, [참고](#라이선스) |
| [`kure-reranker-nano`](https://huggingface.co/nlpai-lab/KURE-Reranker-nano) | 후보를 최대 100개까지 재정렬 | `/v1/rerank` | Apache-2.0 |

입력 하나는 8,192토큰까지, 임베딩 요청 한 번에는 8개까지 넣는다. 어떤 모델을 올릴지는 `.env` 의 프로파일로 고른다.

| `KURE_PROFILE` | 로드하는 모델 | 유휴 메모리 |
|---|---|---|
| `dense` | `kure-v3` | 약 3GB |
| `dense-rerank` | `kure-v3`, `kure-reranker-nano` | 약 3.6GB(추정) |
| `dense-hybrid` (기본) | 세 모델 모두 | 약 6.7GB |

메모리는 Apple Silicon Mac mini 에서 쟀다. 조건과 피크는 [메모리와 지연](docs/performance.md)에 있다.

Apple GPU(MPS)가 있으면 쓰고 없으면 CPU 로 돈다. NVIDIA GPU 는 자동으로 고르지 않으며 `KURE_DEVICE=cuda` 는 시험하지 않았다.

> [!WARNING]
> 기본으로 `127.0.0.1` 에서만 받는다. LAN 에 열면 요청 내용과 API 키가 평문 HTTP 로 오간다. 인터넷에는 노출하지 않는다.

## 문서

- [API](docs/api.md): 파라미터, 한도, 에러, LangChain, 고정된 모델 리비전
- [설정](docs/configuration.md): 환경 변수, LAN 접속, launchd 로 로그인할 때 자동 실행
- [메모리와 지연](docs/performance.md): 측정값과 다시 재는 방법
- [개발](docs/development.md): 테스트와 공식 API fixture

## 기여

이 레포는 Pull Request 를 받지 않는다. 아래 라이선스에 따라 포크해서 고쳐 쓸 수 있다.

## 라이선스

서버 코드는 [PolyForm Noncommercial 1.0.0](LICENSE) 이다. 개인·연구·교육 같은 비상업 용도로 쓸 수 있고 상업적으로는 쓸 수 없다.

모델 가중치는 레포에 없으며 각자의 라이선스를 따른다. 모델 카드 표기는 셋 다 Apache-2.0 이지만, `kure-sparse-base` 의 영어 헤드는 CC BY-NC-SA 4.0(비상업)인 [splade-v3](https://huggingface.co/naver/splade-v3) 에서 왔다. [모델 라이선스 자세히](docs/api.md#모델과-리비전).
