"""임베딩 지연 시간 벤치마크. 키는 KURE_SERVER_API_KEYS 의 첫 번째 값을 쓴다."""
import argparse
import os
import statistics
import subprocess
import sys
import time

import httpx

REPEATS = 5
QUERY = "한국어 임베딩 모델의 성능을 측정하는 짧은 질의입니다."
DOC = "한국어 문서 임베딩 지연 시간을 재기 위한 문장입니다. " * 40
CASES = {
    "질의 1건 (~30토큰)": [QUERY],
    "문서 1건 (~500토큰)": [DOC],
    "문서 8건 배치": [DOC] * 8,
}


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--pid", type=int, help="서버 PID (주어지면 RSS 를 출력)")
    args = parser.parse_args()

    keys = [k.strip() for k in os.environ.get("KURE_SERVER_API_KEYS", "").split(",") if k.strip()]
    if not keys:
        sys.exit("KURE_SERVER_API_KEYS 가 필요합니다")
    headers = {"Authorization": f"Bearer {keys[0]}"}

    with httpx.Client(base_url=args.url, headers=headers, timeout=120) as client:
        for name, texts in CASES.items():
            body = {"model": "kure-v3", "input": texts}
            client.post("/embeddings", json=body).raise_for_status()  # 워밍업
            times = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                client.post("/embeddings", json=body).raise_for_status()
                times.append((time.perf_counter() - start) * 1000)
            print(f"{name}: p50={statistics.median(times):.0f}ms p95={percentile(times, 0.95):.0f}ms")

    if args.pid:
        rss_kb = subprocess.check_output(["ps", "-o", "rss=", "-p", str(args.pid)], text=True)
        print(f"RSS: {int(rss_kb) / 1024:.0f} MB")


if __name__ == "__main__":
    main()
