# 설정과 상시 실행

## 환경 변수

`.env.example` 을 `.env` 로 복사해 채운다.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `KURE_SERVER_API_KEYS` | 없음(필수) | 허용할 API 키. 쉼표로 여러 개를 넣는다. `openssl rand -hex 32` 로 만든다 |
| `KURE_HOST` | `127.0.0.1` | 받을 주소. LAN 에 열려면 `0.0.0.0` |
| `KURE_PORT` | `8000` | 포트 |
| `KURE_PROFILE` | `dense-hybrid` | 로드할 모델 묶음(아래) |
| `KURE_DEVICE` | 자동 | MPS 가 있으면 `mps`(v3 는 bf16), 없으면 `cpu`(fp32) |
| `KURE_MODEL_REVISION` | 코드에 고정 | KURE-v3 리비전. 바꾸면 벡터가 달라지므로 전체를 다시 색인해야 한다 |
| `KURE_API_KEY` | 없음 | 공식 KURE API 키. 평가·fixture 수집 스크립트에서만 쓰고 서버는 읽지 않는다 |

NVIDIA GPU 는 자동으로 고르지 않는다. `KURE_DEVICE=cuda` 를 지정하면 PyTorch 에 그대로 넘기지만 CUDA 에서는 시험하지 않았다.

## 프로파일

| `KURE_PROFILE` | 로드하는 모델 | 유휴 메모리(`footprint`) |
|---|---|---|
| `dense` | `kure-v3` | 약 3GB(v3 단독 실측) |
| `dense-rerank` | `kure-v3`, `kure-reranker-nano` | 약 3.6GB(추정) |
| `dense-hybrid`(기본) | 세 모델 모두 | 약 6.7GB([실측](performance.md)) |

그 밖의 값은 허용값 목록을 출력하고 종료 코드 2 로 끝난다. 꺼진 모델의 엔드포인트는 `404 model_not_found` 를 돌려주고, `/v1/models` 와 `/health` 에는 켜진 모델만 나온다. 바꾼 뒤에는 서버를 재시작한다.

## 내려받는 용량

첫 실행 때 KURE-v3 약 2.3GB, KURE-Sparse-base 약 1.2GB, KURE-Reranker-nano 약 0.6GB, 영어 `vocab.txt` 약 232KB, 합계 약 4.1GB 를 받는다. 꺼진 모델은 받지 않는다. 이후에는 Hugging Face 캐시를 쓴다.

## LAN 에서 접속하기

1. 공유기의 DHCP 예약으로 서버 Mac 의 IP 를 고정한다.
2. `KURE_HOST=0.0.0.0` 으로 실행하고, 처음 뜨는 macOS 방화벽 팝업에서 허용한다.
3. 다른 기기에서 `curl http://<서버 IP>:8000/health` 로 확인한다.

연결은 평문 HTTP 라 API 키가 그대로 네트워크에 실린다. 신뢰하는 LAN 안에서만 쓰고 포트포워딩은 하지 않는다.

## launchd 로 상시 실행 (macOS)

레포 루트에서 실행한다. 이 템플릿은 `KURE_HOST=0.0.0.0` 으로 LAN 에 연다. 이 값이 `.env` 보다 우선하므로, 로컬에서만 쓰려면 plist 의 값을 `127.0.0.1` 로 바꾼다.

```bash
sed -e "s|__UV__|$(which uv)|" -e "s|__REPO__|$PWD|" -e "s|__HOME__|$HOME|" \
  deploy/com.kure.embedding-server.plist > ~/Library/LaunchAgents/com.kure.embedding-server.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.kure.embedding-server.plist
```

제거한다.

```bash
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.kure.embedding-server.plist
rm ~/Library/LaunchAgents/com.kure.embedding-server.plist
```

로그는 `~/Library/Logs/kure-server.log` 에 쌓인다. 요청 로그는 `endpoint=… n_inputs=… tokens=… status=… ms=…` 형식이고 입력 텍스트는 남기지 않는다.

### 잠자기와 재부팅

- 잠자기 방지: 시스템 설정 → 에너지에서 "디스플레이가 꺼져 있을 때 자동 잠자기 방지"를 켜고 `sudo pmset -a sleep 0` 을 실행한다.
- 정전 후 자동 부팅: `sudo pmset -a autorestart 1`
- LaunchAgent 라서 **사용자가 로그인한 뒤에야** 시작한다. FileVault 가 켜져 있으면 재부팅 후 잠금 해제 화면에서 멈춘다.
- 자동 로그인을 켜면 로그인 없이 시작하지만 FileVault 와 함께 쓸 수 없다. 디스크 암호화를 끄고, 기기에 손댈 수 있는 사람은 누구나 로그인된다는 점을 감수해야 한다.
- `/Library/LaunchDaemons` 에 `UserName` 을 지정하는 방법은 데몬 환경에서 MPS 가 동작하는지 확인하지 않아 권하지 않는다.
