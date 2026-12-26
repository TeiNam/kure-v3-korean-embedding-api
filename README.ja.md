<div align="center">

# KURE v3 Korean Embedding API

**韓国語の埋め込み・疎埋め込み・リランクモデルを自分の Mac で API に**

[![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange)](LICENSE)

![Python](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/teinam)

[Quick Start](#quick-start) · [モデル](#モデルとメモリ) · [API](docs/api.md) · [設定](docs/configuration.md) · [ライセンス](#ライセンス)

[English](README.md) · [한국어](README.ko.md) · **日本語**

<img src="docs/assets/demo.gif" alt="ローカルサーバーへのリクエストを示すターミナル。/health が mps で ok を返し、韓国語のあいさつが 2,048 次元のベクトルになり、リランカーが「世宗大王は 1443 年に訓民正音を創製した」という文を 0.98 点で先頭に並べる" width="800">

</div>

高麗大学校 NLP & AI 研究室が公開した検索モデル [KURE](https://github.com/nlpai-lab/KURE) 3 種を、ローカルの 1 プロセスで動かすサーバーです。
リクエストとレスポンスの形式は公式の [KURE API](https://kure.kullm.ai/docs) と同じなので、文書を外部サービスに送らずに韓国語の検索や RAG を作れます。

## 特長

- **テキストが外に出ない。** モデルは自分のマシンで動き、リクエストログには入力内容ではなく件数と時間だけが残ります。
- **URL とキーを変えるだけ。** 公式 KURE API 用のクライアントが、同じエンドポイント、エラー形式、Bearer 認証で動きます。埋め込みは OpenAI SDK からも呼べます。
- **公式 API と結果が合う。** 保存した公式レスポンスとローカルのモデルを[テスト](docs/development.md)で比較します。ベクトルはコサイン類似度 0.999 以上、リランクは同じ順位が合格条件です。
- **検索に必要なモデルが 1 か所にそろう。** 密・疎ベクトルで候補を探し、リランクで並べ直します。公式 API で近代の韓国短編小説を検索した [30 問の評価](docs/eval/2026-11-30-sparse-rerank-eval.md)では、正解が 1 位になった割合は密ベクトルのみで 53%、3 つを組み合わせて 83% でした。
- **必要なモデルだけ読み込む。** 埋め込みだけならメモリ約 3GB、3 モデルすべてなら約 6.7GB です。

## Quick Start

[uv](https://docs.astral.sh/uv/) が必要です。Python 3.15 は uv がインストールします。Apple Silicon Mac を推奨します。初回起動時にモデル約 4.1GB をダウンロードします。

```bash
git clone https://github.com/TeiNam/kure-v3-korean-embedding-api.git
cd kure-v3-korean-embedding-api
uv sync
sed "s/^KURE_SERVER_API_KEYS=.*/KURE_SERVER_API_KEYS=$(openssl rand -hex 32)/" .env.example > .env
uv run --env-file .env python -m kure_server
```

別のターミナルで同じフォルダーに移動し、リクエストを送ります。モデルの読み込みが終わると `/health` が `"status":"ok"` を返します。

```bash
KEY=$(sed -n 's/^KURE_SERVER_API_KEYS=//p' .env)
curl -s localhost:8000/health
curl -s localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-v3","input":["안녕하세요"],"input_type":"query"}'
```

2,048 次元のベクトルが返ります(以下は省略したものです)。

```text
{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.0428..., 0.0170..., ...]}],"model":"kure-v3","usage":{"prompt_tokens":6,"total_tokens":6}}
```

OpenAI SDK では `base_url` にこのサーバーを指定します。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="<KEY>")
res = client.embeddings.create(
    model="kure-v3",
    input=["안녕하세요"],
    extra_body={"input_type": "query"},
)
```

## 検索での使われ方

<img src="docs/assets/workflow.ja.svg" alt="自分のアプリが文書を段落に分け、KURE サーバーが密・疎ベクトルに変換し、自分のベクトル DB が保存する。ユーザーが質問すると、サーバーが質問を埋め込み、ベクトル DB が上位 20〜30 件の候補を探し、サーバーが候補の本文をリランクして、最適な文書をスコア順にアプリへ返す。" width="640">

ベクトル DB と、密・疎の結果をまとめるコードは自分で用意します。推論は一度に 1 件だけなので、長いリランクの間はほかのリクエストが待ちます。リランクに渡すのは上位 20〜30 件にとどめてください。

## モデルとメモリ

| モデル ID | 用途 | エンドポイント | 重みのライセンス |
|---|---|---|---|
| [`kure-v3`](https://huggingface.co/nlpai-lab/KURE-v3) | 意味で探す、256〜2,048 次元 | `/v1/embeddings` | Apache-2.0 |
| [`kure-sparse-base`](https://huggingface.co/nlpai-lab/KURE-Sparse-base) | 正確な単語や名前で探す | `/v1/sparse-embeddings` | Apache-2.0、[注記](#ライセンス) |
| [`kure-reranker-nano`](https://huggingface.co/nlpai-lab/KURE-Reranker-nano) | 候補を最大 100 件まで並べ替え | `/v1/rerank` | Apache-2.0 |

入力 1 件は 8,192 トークンまで、埋め込みリクエスト 1 回には 8 件まで入れられます。読み込むモデルは `.env` のプロファイルで選びます。

| `KURE_PROFILE` | 読み込むモデル | 待機時メモリ |
|---|---|---|
| `dense` | `kure-v3` | 約 3GB |
| `dense-rerank` | `kure-v3`, `kure-reranker-nano` | 約 3.6GB(推定) |
| `dense-hybrid` (既定) | 3 モデルすべて | 約 6.7GB |

メモリは Apple Silicon の Mac mini で測定しました。条件とピークは[メモリとレイテンシ](docs/performance.md)にあります。

Apple GPU(MPS)があれば使い、なければ CPU で動きます。NVIDIA GPU は自動では選ばれず、`KURE_DEVICE=cuda` は未検証です。

> [!WARNING]
> 既定では `127.0.0.1` でのみ受け付けます。LAN に公開すると、リクエスト内容と API キーが平文の HTTP で流れます。インターネットには公開しないでください。

## ドキュメント

以下の文書は韓国語です。

- [API](docs/api.md): パラメーター、上限、エラー、LangChain、固定したモデルのリビジョン
- [設定](docs/configuration.md): 環境変数、LAN 接続、launchd によるログイン時の自動起動
- [メモリとレイテンシ](docs/performance.md): 測定値と再測定の方法
- [開発](docs/development.md): テストと公式 API の fixture

## コントリビュート

このリポジトリは Pull Request を受け付けていません。下記のライセンスに従ってフォークし、変更できます。

## ライセンス

サーバーのコードは [PolyForm Noncommercial 1.0.0](LICENSE) です。個人・研究・教育などの非商用目的で使えます。商用利用はできません。

モデルの重みは含まれておらず、それぞれのライセンスに従います。モデルカードの表記は 3 つとも Apache-2.0 ですが、`kure-sparse-base` の英語ヘッドは CC BY-NC-SA 4.0(非商用)の [splade-v3](https://huggingface.co/naver/splade-v3) に由来します。[モデルのライセンスの詳細](docs/api.md#모델과-리비전)(韓国語)。
