# KURE v3 Korean Embedding API

![Python](https://img.shields.io/badge/Python-3.15-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-EE4C2C.svg)
![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-orange.svg)

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/teinam)

KURE 모델 3종(임베딩·리랭크·희소 임베딩)을 로컬(Mac mini)에서 한 프로세스로 서빙하는 서버입니다. 공식 KURE API(`https://kure.kullm.ai/api/v1/...`)와 같은 `/v1/embeddings`, `/v1/rerank`, `/v1/sparse-embeddings` 계약을 따릅니다.

## Quick Start

[uv](https://docs.astral.sh/uv/) 가 필요합니다. 첫 실행 때 모델 약 4.1GB 를 내려받습니다.

```bash
git clone https://github.com/TeiNam/kure-v3-korean-embedding-api.git
cd kure-v3-korean-embedding-api
uv sync
sed "s/^KURE_SERVER_API_KEYS=.*/KURE_SERVER_API_KEYS=$(openssl rand -hex 32)/" .env.example > .env
uv run --env-file .env python -m kure_server
```

다른 터미널에서 같은 폴더로 이동해 첫 호출을 보냅니다(`/health` 가 `ok` 가 될 때까지 모델 로드를 기다립니다).

```bash
KEY=$(sed -n 's/^KURE_SERVER_API_KEYS=//p' .env)
curl -s localhost:8000/health
curl -s localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-v3","input":["안녕하세요"],"input_type":"query"}'
```

## 1. 개요

- 클라이언트는 `base_url` 만 바꾸면 됩니다. 요청/응답 형식, 에러 형식, Bearer 인증이 공식 API 와 같습니다.
- 차이점은 모델 ID 뿐입니다. 아래 ID 만 받고, 스냅샷 별칭은 없습니다.
- 단일 프로세스(workers=1)이며 모델은 서버 시작 시 백그라운드에서 v3 → reranker → sparse 순으로 로드합니다(`KURE_PROFILE` 로 일부만 로드할 수 있습니다). 켜진 모델이 모두 준비되기 전 `/health` 는 503 입니다.
- 모든 추론이 하나의 락을 공유합니다. 긴 rerank(예: 20문서 × 4000토큰, 약 14초) 가 돌아가는 동안 임베딩 요청도 그만큼 기다립니다.
- 최악의 경우 rerank 100문서 × 최대 8,192토큰은 한 쌍씩(512토큰 초과) 처리되어 공유 락을 몇 분간 쥘 수 있습니다(추정: 20문서 × 약 4,300토큰이 14초였으므로 100 × 8,192 는 대략 2분 이상). 그동안 임베딩 요청이 모두 기다리므로 rerank 는 상위 후보 20~30개만 넘기길 권합니다.
- 모델 하나의 로드가 실패해도 서버는 뜹니다. 이때 `/health` 는 계속 503 이고 본문 `models` 에서 실패한 모델이 `failed` 로 보이며, 나머지 모델의 엔드포인트는 정상 동작합니다. 실패한 모델의 엔드포인트는 503 `api_unavailable` 입니다. 원인은 서버 로그에서 확인하고 재시작합니다.

| 모델 ID | 엔드포인트 | 원본 | 고정 리비전 | 정밀도 | 라이선스 |
|---|---|---|---|---|---|
| `kure-v3` | `/v1/embeddings` | nlpai-lab/KURE-v3 | `73d5e710` | MPS bf16 | Apache-2.0 |
| `kure-reranker-nano` | `/v1/rerank` | nlpai-lab/KURE-Reranker-nano | `ad02a90a` | fp32 | Apache-2.0 |
| `kure-sparse-base` | `/v1/sparse-embeddings` | nlpai-lab/KURE-Sparse-base | `aea9e3ff` | fp32 | Apache-2.0 (영어 헤드는 아래 참고) |

Sparse-base 의 영어 헤드는 splade-v3(CC BY-NC-SA, 비상업) 에서 유래했습니다. 개인 용도는 문제없지만 상업 사용 전에는 라이선스를 확인하세요. Sparse 는 원격 코드를 실행하므로 고정 스냅샷의 로컬 경로로만 로드합니다.

## 2. 설치

```bash
uv sync
cp .env.example .env   # KURE_SERVER_API_KEYS 에 키를 쉼표로 구분해 입력
```

첫 실행 때 모델을 내려받습니다(KURE-v3 약 2.3GB + Sparse-base 약 1.2GB + Reranker-nano 약 0.6GB + 영어 vocab.txt 약 232KB, 합계 약 4.1GB). 환경 변수는 `KURE_SERVER_API_KEYS`(필수), `KURE_HOST`(기본 `127.0.0.1`), `KURE_PORT`(기본 `8000`), `KURE_DEVICE`(비우면 자동: MPS 는 bf16, CPU 는 fp32), `KURE_MODEL_REVISION`(비우면 코드에 고정된 리비전), `KURE_PROFILE`(아래 참고)입니다. `KURE_MODEL_REVISION` 을 바꾸면 벡터가 달라지므로 전체 재인덱싱이 필요합니다.

### 시작 프로파일 (`KURE_PROFILE`)

| 값 | 로드하는 모델 | 유휴 메모리(footprint) |
|---|---|---|
| `dense` | kure-v3 | 약 3GB (v3 단독 실측, git 이력) |
| `dense-rerank` | kure-v3 + kure-reranker-nano | 약 3.6GB (추정: 3GB + Reranker-nano 가중치 약 0.6GB) |
| `dense-hybrid` (기본) | kure-v3 + kure-sparse-base + kure-reranker-nano | 약 6.7GB (실측, 8절 기준선) |

비우거나 설정하지 않으면 `dense-hybrid` 입니다. 그 밖의 값은 시작 시 `KURE_PROFILE` 오류(허용값 목록 포함)로 종료 코드 2 로 끝납니다. 꺼진 모델의 엔드포인트도 라우트는 남아 있어서, API 키 검사 뒤에 `404 model_not_found`("The model '…' is not enabled on this server (KURE_PROFILE=…)")를 돌려줍니다. `/v1/models` 와 `/health` 에는 켜진 모델만 나옵니다.

설정은 `.env` 에 `KURE_PROFILE=dense` 처럼 쓰거나, launchd 를 쓴다면 `deploy/com.kure.embedding-server.plist` 의 `EnvironmentVariables` 딕셔너리에 `<key>KURE_PROFILE</key><string>dense</string>` 를 추가합니다(plist 는 기본값을 쓰므로 수정하지 않았습니다). 바꾼 뒤에는 서버를 재시작하세요.

API 키는 추측하기 어려운 값을 쓰세요: `openssl rand -hex 32`. LAN 구간은 평문 HTTP 이므로 키가 네트워크에 그대로 실립니다. 신뢰하는 LAN 에서만 쓰세요.

## 3. 실행과 사용

```bash
uv run --env-file .env python -m kure_server
curl -s localhost:8000/health
# {"status":"ok","device":"mps","models":{"kure-v3":{"status":"ready","revision":"73d5e7..."},"kure-reranker-nano":{...},"kure-sparse-base":{...}}}
```

```bash
curl -s localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-v3","input":["안녕하세요"],"input_type":"query","dimensions":1024}'
```

```bash
# 희소 임베딩: input_type 은 query | document
curl -s localhost:8000/v1/sparse-embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-sparse-base","input":["안녕하세요"],"input_type":"document"}'

# 리랭크: 문서 최대 100개
curl -s localhost:8000/v1/rerank \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-reranker-nano","query":"서울 날씨","documents":["오늘 서울은 맑음","주식 시장 동향"]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="<KEY>")
res = client.embeddings.create(
    model="kure-v3",
    input=["안녕하세요"],
    extra_body={"input_type": "query"},  # OpenAI SDK 는 extra_body 로 전달
)
```

토큰 ID 배열 입력(`input: [[1,2,3]]`)은 공식 API 와 같이 지원하지 않고 400 을 반환합니다. LangChain `OpenAIEmbeddings` 는 기본으로 토큰 ID 를 보내므로 `check_embedding_ctx_length=False` 로 끄세요(문서로 확인하지 못했으니 버전에 따라 이름이 다르면 토큰 ID 배열을 보내는 설정을 끄면 됩니다).

## 4. LAN 접근 (NAS 등)

1. 공유기에서 Mac mini 의 IP 를 DHCP 예약으로 고정합니다.
2. `KURE_HOST=0.0.0.0` 으로 실행하고(launchd 템플릿은 이미 설정), 처음 실행할 때 뜨는 macOS 방화벽 팝업에서 허용합니다.
3. 포트포워딩은 하지 않습니다. 인터넷에 노출하지 않고 LAN 안에서만 씁니다.
4. NAS 에서 확인합니다: `curl http://<mac-mini-ip>:8000/health`. 503 이면 응답 본문의 `models` 에서 어느 모델이 `loading` 또는 `failed` 인지 확인하세요.

## 5. launchd 로 상시 실행

```bash
sed -e "s|__UV__|$(which uv)|" -e "s|__REPO__|$PWD|" -e "s|__HOME__|$HOME|" \
  deploy/com.kure.embedding-server.plist > ~/Library/LaunchAgents/com.kure.embedding-server.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.kure.embedding-server.plist
```

제거:

```bash
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.kure.embedding-server.plist
rm ~/Library/LaunchAgents/com.kure.embedding-server.plist
```

로그는 `~/Library/Logs/kure-server.log` 입니다(요청 로그는 `endpoint=… n_inputs=… tokens=… status=… ms=…` 형식). 잠자기를 막으려면 시스템 설정 → 에너지에서 "디스플레이가 꺼져 있을 때 자동 잠자기 방지"를 켜고, 터미널에서 `sudo pmset -a sleep 0` 도 설정합니다.

### 재부팅 후 자동 시작

이 plist 는 gui LaunchAgent 라서 **사용자가 로그인한 뒤에야** 시작합니다. FileVault 가 켜져 있으면 정전 후 재부팅 시 잠금 해제 화면에서 멈춰 서버가 올라오지 않습니다.

- 정전 후 자동 부팅: `sudo pmset -a autorestart 1`
- 자동 로그인: 시스템 설정 → 사용자 및 그룹 → 자동 로그인. FileVault 와는 함께 쓸 수 없습니다. 디스크 암호화를 끄고 물리 접근 시 누구나 로그인된다는 점을 감수해야 합니다.
- 대안(미검증): `/Library/LaunchDaemons` 에 `UserName` 을 지정한 LaunchDaemon. 데몬 환경에서 MPS 가 동작하는지 테스트하지 않았으므로 권장하지 않습니다.

## 6. 테스트

```bash
uv run pytest -q              # 기본 (모델 불필요)
uv run pytest -m model -q     # 실제 모델 3종 로드(첫 실행은 내려받기 포함)
KURE_API_KEY=<공식 키> uv run python scripts/collect_official_fixtures.py --target v3|sparse|rerank   # 공식 API fixture 재수집(모델별)
```

## 7. 벤치마크

서버를 띄운 상태에서 실행합니다. 임베딩(질의 1건, 문서 1건 약 500토큰, 문서 8건 배치), sparse 8건(약 500토큰), rerank 20문서(약 500토큰)를 각 5회 측정해 p50/p95 를 출력합니다. `--pid` 를 주면 서버 RSS(MB)도 출력합니다. PID 는 `uv run` 래퍼가 아니라 python 프로세스여야 하며 `lsof -nP -iTCP:8000 -sTCP:LISTEN -t` 로 찾습니다. MPS 사용 시 RSS 가 footprint 보다 훨씬 작게 나왔으므로(실측: RSS 약 914MB, 3모델 footprint 약 6.7GB) RSS 는 참고용으로만 보고, 메모리는 `footprint <PID>` 로 확인합니다.

```bash
uv run --env-file .env python scripts/bench.py [--url http://127.0.0.1:8000/v1] [--pid <서버 PID>]
```

## 8. 메모리와 지연 (실측)

Apple Silicon Mac mini, MPS, 세 모델 로드 상태. `footprint <PID>` 의 현재값과 `phys_footprint_peak`, 요청 중 0.3초 간격 샘플링으로 쟀습니다. 예산은 16GB 기기에서 요청 하나의 피크가 유휴 대비 +3GB 이내입니다.

기준선은 3모델 유휴 footprint 6748MB 입니다. `footprint` 값은 MPS 에서 약 1GB 단위로 뛰므로 증가분은 반올림해 적습니다. 같은 서버에 요청을 이어서 보내면 절대 피크가 계속 올라가는 경향을 보여, 아래 순서대로 측정했습니다.

| 순서 | 조건 | 시간 | 요청 중 최고 footprint | 유휴 대비 |
|---|---|---|---|---|
| - | 유휴 (3모델 로드 후) | - | 6748MB (로드 중 피크 약 7.7~7.9GB) | - |
| 1 | sparse 8건 × 약 2400토큰 (한 건씩) | 4.3초 | 변화 없음 | 변화 없음 |
| 2 | sparse 8건 × 약 8000토큰 (한 건씩) | 24.6초 | 약 7925MB | 약 +1GB |
| 3 | rerank 100문서 × 약 570토큰 (2 이후 연속 측정) | 5.0초 | 변화 없음 | 약 +1GB (2 에서 올라간 수준) |
| 4 | rerank 20문서 × 약 4300토큰 (한 건씩, 연속 측정) | 14.0초 | 변화 없음 | 약 +1GB (2 에서 올라간 수준) |
| 5 | embeddings 8건 × 약 2044토큰 (v3, 배치)* | 7.4초 | 약 9004MB | 약 +2GB |

\* v3 행은 유휴가 약 7.7GB 였던 별도 실행에서 잰 절대 피크 9004MB 를 6748MB 기준선에 대어 적은 값으로, 보수적으로 잡은 것입니다.

모든 행이 +3GB 예산 안입니다. 3·4 는 앞선 요청이 이미 올려놓은 수준 안에서 끝나 단독 증가분은 측정하지 못했습니다. v3 8건 × 약 7200토큰은 세 모델을 모두 올린 상태에서 다시 재지 않았습니다. 단독 로드 측정(batch_size=1 에서 피크 약 4.2GB)은 git 이력에 있습니다.

벤치(`scripts/bench.py`, p50): 질의 1건 30ms, 문서 1건 286ms, 문서 8건 2.2초, sparse 8건 0.95초, rerank 20문서 1.0초.

긴 입력은 `batch_size=1` 로 인코딩해 피크를 줄입니다(시간은 거의 같습니다). 임계값은 `encoder.py` 의 `LONG_TEXT_TOKENS`(v3, 2048), `sparse_encoder.py` 의 `SPARSE_LONG_TEXT_TOKENS`(512), `reranker.py` 의 `RERANK_LONG_PAIR_TOKENS`(512) 입니다. fp32 모델은 배치로 처리하면 약 1000토큰 부근에서 피크가 +3GB 까지 오르는 경우가 있어 512 로 낮췄습니다. 측정에서 피크는 약 1GB 단위로 뛰었고 토큰 수에 따라 단조롭게 늘지 않았습니다.

## 9. 라이선스

이 서버 코드는 [PolyForm Noncommercial 1.0.0](LICENSE) 을 따릅니다. 개인·연구·교육 등 비상업 용도로는 자유롭게 쓰고 고칠 수 있지만, 상업적 사용은 허용하지 않습니다.

모델 가중치는 이 레포에 포함되지 않으며 실행 시 Hugging Face 에서 내려받습니다. 가중치에는 각 모델의 라이선스(1절 표, Apache-2.0)가 적용되고, Sparse-base 영어 헤드의 비상업 조건(1절 참고)도 그대로 따릅니다.

GitHub 레포는 미러이며 PR 은 받지 않습니다.
