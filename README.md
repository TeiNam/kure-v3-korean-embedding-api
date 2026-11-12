# kure-server

KURE-v3 임베딩을 로컬(Mac mini)에서 서빙하는 서버입니다. 공식 KURE API(`https://kure.kullm.ai/api/v1/embeddings`)와 같은 `/v1/embeddings` 계약을 따릅니다.

## 1. 개요

- 클라이언트는 `base_url` 만 바꾸면 됩니다. 요청/응답 형식, 에러 형식, Bearer 인증이 공식 API 와 같습니다.
- 차이점은 모델 ID 하나입니다. `kure-v3` 만 받고, 스냅샷 별칭은 없습니다.
- 단일 프로세스(workers=1)이며 모델은 서버 시작 시 백그라운드에서 로드합니다. 로드가 끝나기 전 `/health` 는 503 입니다.

## 2. 설치

```bash
uv sync
cp .env.example .env   # KURE_SERVER_API_KEYS 에 키를 쉼표로 구분해 입력
```

첫 실행 때 모델(약 2.3GB)을 내려받습니다. 환경 변수는 `KURE_SERVER_API_KEYS`(필수), `KURE_HOST`(기본 `127.0.0.1`), `KURE_PORT`(기본 `8000`), `KURE_DEVICE`(비우면 자동: MPS 는 bf16, CPU 는 fp32), `KURE_MODEL_REVISION`(비우면 코드에 고정된 리비전)입니다. `KURE_MODEL_REVISION` 을 바꾸면 벡터가 달라지므로 전체 재인덱싱이 필요합니다.

API 키는 추측하기 어려운 값을 쓰세요: `openssl rand -hex 32`. LAN 구간은 평문 HTTP 이므로 키가 네트워크에 그대로 실립니다. 신뢰하는 LAN 에서만 쓰세요.

## 3. 실행과 사용

```bash
uv run --env-file .env python -m kure_server
curl -s localhost:8000/health   # {"status":"ok","model":"kure-v3","device":"mps",...}
```

```bash
curl -s localhost:8000/v1/embeddings \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"kure-v3","input":["안녕하세요"],"input_type":"query","dimensions":1024}'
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
4. NAS 에서 확인합니다: `curl http://<mac-mini-ip>:8000/health`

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

로그는 `~/Library/Logs/kure-server.log` 입니다(요청 로그는 `n_inputs=… status=… ms=…` 형식). 잠자기를 막으려면 시스템 설정 → 에너지에서 "디스플레이가 꺼져 있을 때 자동 잠자기 방지"를 켜고, 터미널에서 `sudo pmset -a sleep 0` 도 설정합니다.

### 재부팅 후 자동 시작

이 plist 는 gui LaunchAgent 라서 **사용자가 로그인한 뒤에야** 시작합니다. FileVault 가 켜져 있으면 정전 후 재부팅 시 잠금 해제 화면에서 멈춰 서버가 올라오지 않습니다.

- 정전 후 자동 부팅: `sudo pmset -a autorestart 1`
- 자동 로그인: 시스템 설정 → 사용자 및 그룹 → 자동 로그인. FileVault 와는 함께 쓸 수 없습니다. 디스크 암호화를 끄고 물리 접근 시 누구나 로그인된다는 점을 감수해야 합니다.
- 대안(미검증): `/Library/LaunchDaemons` 에 `UserName` 을 지정한 LaunchDaemon. 데몬 환경에서 MPS 가 동작하는지 테스트하지 않았으므로 권장하지 않습니다.

## 6. 테스트

```bash
uv run pytest -q              # 기본 (모델 불필요)
uv run pytest -m model -q     # 실제 KURE-v3 로드
KURE_API_KEY=<공식 키> uv run python scripts/collect_official_fixtures.py   # 공식 API fixture 재수집
```

## 7. 벤치마크

서버를 띄운 상태에서 실행합니다. 질의 1건, 문서 1건(약 500토큰), 문서 8건 배치를 각 5회 측정해 p50/p95 를 출력합니다. `--pid` 를 주면 서버 RSS(MB)도 출력합니다. PID 는 `uv run` 래퍼가 아니라 python 프로세스여야 하며 `lsof -nP -iTCP:8000 -sTCP:LISTEN -t` 로 찾습니다. MPS 에서는 모델 가중치가 통합 메모리의 GPU 쪽에 잡혀 RSS 가 실제 사용량보다 훨씬 작게 나오므로 참고용으로만 보고, 실제 사용량은 `footprint <PID>` 로 확인합니다(실측: RSS 약 288MB, footprint 약 3GB).

```bash
uv run --env-file .env python scripts/bench.py [--url http://127.0.0.1:8000/v1] [--pid <서버 PID>]
```

## 8. 메모리 (최대 요청 기준)

계약상 최대 요청은 8건 × 8192 토큰입니다. 실측(Apple Silicon, MPS, bf16, 문서 약 7200토큰 ×8, `footprint` phys_footprint_peak 와 `torch.mps.driver_allocated_memory()`):

| 조건 | 시간 | 피크 footprint | 유휴 대비 |
|---|---|---|---|
| 1건 (7182토큰) | 4.8초 | 약 4.1GB | 약 +1GB |
| 8건, batch_size=32 (한 번에 처리) | 38.4초 | 약 10GB | 약 +7GB (driver 9.7GB) |
| 8건, batch_size=1 (적용된 동작) | 36.0초 | 약 4.2GB | 약 +1GB |

유휴 footprint 는 약 3GB(driver 2.5GB)입니다. 8건 배치에서 입력 하나라도 2048토큰을 넘으면 `batch_size=1` 로 인코딩해 16GB 기기에서도 안전하게 합니다(시간은 거의 같습니다). 2048토큰 이하 8건 배치는 피크 +2GB 안팎이라 그대로 배치합니다. 임계값은 `encoder.py` 의 `LONG_TEXT_TOKENS` 입니다.
