<div align="center">

# KURE v3 Korean Embedding API

**Run Korean embedding, sparse embedding and reranking models on your own Mac**

[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange)](LICENSE)

![Python](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/teinam)

[Quick Start](#quick-start) · [Models](#models-and-memory) · [API](docs/api.md) · [Configuration](docs/configuration.md) · [License](#license)

**English** · [한국어](README.ko.md) · [日本語](README.ja.md)

<img src="docs/assets/demo.gif" alt="Terminal session against the local server: /health answers ok on mps, a Korean greeting becomes a 2,048-dimension vector, and the reranker puts the passage saying King Sejong created Hangul in 1443 first with a score of 0.98" width="800">

</div>

This server runs the three open [KURE](https://github.com/nlpai-lab/KURE) retrieval models from Korea University's NLP & AI Lab in one local process.
It follows the request and response format of the official [KURE API](https://kure.kullm.ai/docs), so you can build Korean search or RAG without sending your documents to an outside service.

## Why use it

- **Your text stays with you.** Models run on your machine, and request logs record only counts and timings, never the input.
- **Switch by changing the URL and key.** Clients written for the official KURE API work with the same endpoints, errors and Bearer auth. The OpenAI SDK works for embeddings.
- **Results match the official API.** [Tests](docs/development.md) compare the local models with recorded official responses: cosine similarity of at least 0.999 for vectors, and the same order for reranking.
- **A full search stack in one process.** Get candidates with dense and sparse vectors, then rerank them. In a [30-query test](docs/eval/2026-11-30-sparse-rerank-eval.md) on old Korean fiction, run through the official API, the right passage came first 83% of the time with all three, against 53% with dense vectors alone.
- **Load only what you need.** Embeddings alone take about 3 GB of memory, all three models about 6.7 GB.

## Quick Start

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.15 for you. An Apple Silicon Mac is recommended. The first run downloads about 4.1 GB of models.

```bash
git clone https://github.com/TeiNam/kure-v3-korean-embedding-api.git
cd kure-v3-korean-embedding-api
uv sync
sed "s/^KURE_SERVER_API_KEYS=.*/KURE_SERVER_API_KEYS=$(openssl rand -hex 32)/" .env.example > .env
uv run --env-file .env python -m kure_server
```

In another terminal, open the same folder and make a request. `/health` returns `"status":"ok"` once the models are loaded.

```bash
KEY=$(sed -n 's/^KURE_SERVER_API_KEYS=//p' .env)
curl -s localhost:8000/health
curl -s localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-v3","input":["안녕하세요"],"input_type":"query"}'
```

You get a 2,048-dimension vector (shortened here).

```text
{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.0428..., 0.0170..., ...]}],"model":"kure-v3","usage":{"prompt_tokens":6,"total_tokens":6}}
```

With the OpenAI SDK, point `base_url` at the server.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="<KEY>")
res = client.embeddings.create(
    model="kure-v3",
    input=["안녕하세요"],
    extra_body={"input_type": "query"},
)
```

## How it fits into search

<img src="docs/assets/workflow.en.svg" alt="Your app splits documents into passages, the KURE server turns them into dense and sparse vectors, and your vector DB stores them. When a user asks a question, the server embeds it, the vector DB finds the top 20 to 30 candidates, the server reranks the candidate texts, and your app gets the best matches sorted by score." width="640">

You bring the vector database and the code that merges dense and sparse results. The server runs one inference at a time, so a long rerank makes other requests wait. Keep it to the top 20–30 candidates.

## Models and memory

| Model ID | Use | Endpoint | Weights license |
|---|---|---|---|
| [`kure-v3`](https://huggingface.co/nlpai-lab/KURE-v3) | Search by meaning, 256–2,048 dimensions | `/v1/embeddings` | Apache-2.0 |
| [`kure-sparse-base`](https://huggingface.co/nlpai-lab/KURE-Sparse-base) | Search by exact words and names | `/v1/sparse-embeddings` | Apache-2.0, [see note](#license) |
| [`kure-reranker-nano`](https://huggingface.co/nlpai-lab/KURE-Reranker-nano) | Reorder up to 100 candidates | `/v1/rerank` | Apache-2.0 |

Each input can be up to 8,192 tokens, and one embedding request takes up to 8 inputs. Set the profile in `.env` to choose which models load.

| `KURE_PROFILE` | Loads | Idle memory |
|---|---|---|
| `dense` | `kure-v3` | about 3 GB |
| `dense-rerank` | `kure-v3`, `kure-reranker-nano` | about 3.6 GB (estimate) |
| `dense-hybrid` (default) | all three | about 6.7 GB |

Memory was measured on an Apple Silicon Mac mini. See [memory and latency](docs/performance.md) for conditions and peaks.

The server uses the Apple GPU (MPS) when it is available and the CPU otherwise. NVIDIA GPUs are not picked automatically, and `KURE_DEVICE=cuda` is untested.

> [!WARNING]
> The server listens only on `127.0.0.1` by default. If you open it to your LAN, traffic and API keys travel over plain HTTP. Do not expose it to the internet.

## Documentation

These documents are in Korean.

- [API](docs/api.md): parameters, limits, errors, LangChain, pinned model revisions
- [Configuration](docs/configuration.md): environment variables, LAN access, running at login with launchd
- [Memory and latency](docs/performance.md): measurements and how to repeat them
- [Development](docs/development.md): tests and official API fixtures

## Contributing

This repository does not accept pull requests. You may fork and change it under the license below.

## License

The server code is under [PolyForm Noncommercial 1.0.0](LICENSE). Personal, research, educational and other noncommercial use is allowed. Commercial use is not.

Model weights are not included and keep their own licenses. All three model cards say Apache-2.0, but the English head of `kure-sparse-base` comes from [splade-v3](https://huggingface.co/naver/splade-v3), which is CC BY-NC-SA 4.0 (noncommercial). [More on model licenses](docs/api.md#모델과-리비전) (Korean).
