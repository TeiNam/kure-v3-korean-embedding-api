import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from huggingface_hub import snapshot_download

from conftest import FakeEncoder, make_settings, wait_until_ready
from kure_server.app import create_app
from kure_server.config import SPARSE_MODEL_ID, SPARSE_PUBLIC_NAME, SPARSE_REVISION, load_settings
from kure_server.sparse_encoder import KureSparseEncoder

pytestmark = pytest.mark.model

MIN_COSINE = 0.999
TOP_K = 20
MODEL_READY_TIMEOUT_SECONDS = 900.0


@pytest.fixture(scope="module")
def sp():
    return KureSparseEncoder.load(load_settings({"KURE_SERVER_API_KEYS": "x"}))


def _official(item: dict) -> dict[int, float]:
    return dict(zip(item["indices"], item["values"]))


def _cosine(a: dict[int, float], b: dict[int, float]) -> float:
    dot = sum(v * b[i] for i, v in a.items() if i in b)
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))


def _top_indices(row: dict[int, float], k: int) -> set[int]:
    return set(i for i, _ in sorted(row.items(), key=lambda kv: (-kv[1], kv[0]))[:k])


def _check(got: dict[int, float], want_item: dict) -> float:
    want = _official(want_item)
    cos = _cosine(got, want)
    assert cos >= MIN_COSINE
    assert _top_indices(want, TOP_K) <= set(got)
    return cos


def test_sparse_vectors_match_official(sp, sparse_fx):
    cosines = []
    for s in sparse_fx["single"]:
        text = sparse_fx["samples"][int(s["text_index"])]
        got = sp.encode([text], s["input_type"])[0]
        cosines.append(_check(got, s["response"]["data"][0]))
    print(f"single ({sp.device}) min cosine: {min(cosines):.6f}")


def test_sparse_batch_matches_official(sp, sparse_fx):
    b = sparse_fx["batch"]
    rows = sp.encode([sparse_fx["samples"][i] for i in b["text_indices"]], b["input_type"])
    print("batch min cosine: %.6f" % min(_check(r, w) for r, w in zip(rows, b["response"]["data"])))


def test_sparse_tokens_count_match_official(sp, sparse_fx):
    for s in sparse_fx["single"]:
        text = sparse_fx["samples"][int(s["text_index"])]
        assert sp.count_tokens([text], s["input_type"]) == [s["response"]["usage"]["prompt_tokens"]]
    b = sparse_fx["batch"]
    counts = sp.count_tokens([sparse_fx["samples"][i] for i in b["text_indices"]], b["input_type"])
    assert sum(counts) == b["response"]["usage"]["prompt_tokens"]
    lg = sparse_fx["long"]
    assert sp.count_tokens([lg["text"]], lg["input_type"]) == [lg["response"]["usage"]["prompt_tokens"]]


def test_sparse_token_names_match_official(sp, sparse_fx):
    if not sp.supports_token_names:
        pytest.skip("supports_token_names=False")
    for s in sparse_fx["single"]:
        item = s["response"]["data"][0]
        assert sp.token_names(item["indices"]) == item["tokens"]


def test_sparse_long_input_matches_official(sp, sparse_fx):
    lg = sparse_fx["long"]
    got = sp.encode([lg["text"]], lg["input_type"])[0]
    print("long cosine: %.6f" % _check(got, lg["response"]["data"][0]))


def test_sparse_max_nnz_matches_official(sp, sparse_fx):
    body_base = {"model": SPARSE_PUBLIC_NAME}
    app = create_app(make_settings(), FakeEncoder, sparse_factory=lambda: sp)
    with TestClient(app) as client:
        wait_until_ready(client, MODEL_READY_TIMEOUT_SECONDS)
        m = sparse_fx["max_nnz"]
        body = {**body_base, "input": [sparse_fx["samples"][m["text_index"]]],
                "input_type": m["input_type"], "max_nnz": m["max_nnz"]}
        r = client.post("/v1/sparse-embeddings", json=body, headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200, r.text
    assert set(r.json()["data"][0]["indices"]) == set(m["response"]["data"][0]["indices"])


def test_sparse_dimension(sp, sparse_fx):
    assert sp.dimension == 280524 == sparse_fx["long"]["response"]["dimension"]


def test_sparse_loads_offline():
    """고정 스냅샷 밖(미고정 토크나이저 등)으로 네트워크가 나가면 오프라인 로드가 실패한다."""
    code = (
        "from kure_server.config import load_settings\n"
        "from kure_server.sparse_encoder import KureSparseEncoder\n"
        "e = KureSparseEncoder.load(load_settings({'KURE_SERVER_API_KEYS': 'x'}))\n"
        "assert e.encode(['서울 날씨'], 'query')[0]\n"
        "print(e._model.tokenizer.name_or_path)\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    # 캐시에 미고정(구) 복사본이 남아 있어도 토크나이저가 고정 스냅샷 안에서 로드됐는지 확인한다
    snapshot = os.path.realpath(snapshot_download(SPARSE_MODEL_ID, revision=SPARSE_REVISION, local_files_only=True))
    assert Path(os.path.realpath(r.stdout.strip().splitlines()[-1])).is_relative_to(snapshot)
