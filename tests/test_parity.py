import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_settings, wait_until_ready
from kure_server.app import create_app
from kure_server.config import PUBLIC_MODEL_NAME, load_settings
from kure_server.encoder import KureEncoder
from kure_server.vectors import truncate_normalize

pytestmark = pytest.mark.model

MIN_COSINE = 0.999
FIXTURE = Path(__file__).parent / "fixtures" / "official_v3.json"
MODEL_READY_TIMEOUT_SECONDS = 600.0


@pytest.fixture(scope="module")
def settings():
    return load_settings({"KURE_SERVER_API_KEYS": "test-key"})


@pytest.fixture(scope="module")
def enc(settings):
    return KureEncoder.load(settings)


@pytest.fixture(scope="module")
def fx():
    return json.loads(FIXTURE.read_text())


def row_cosines(a, b) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    return np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def test_prompt_tokens_match_official(enc, fx):
    for s in fx["single"]:
        text = fx["samples"][s["text_index"]]
        assert enc.count_tokens([text], s["input_type"]) == [s["prompt_tokens"]]


def test_vectors_match_official(enc, fx):
    cosines = []
    for s in fx["single"]:
        got = enc.encode([fx["samples"][s["text_index"]]], s["input_type"])
        cosines.append(row_cosines(got, [s["embedding"]])[0])
    print(f"min cosine single: {min(cosines):.6f}")
    assert min(cosines) >= MIN_COSINE


def test_dim256_batch_matches_official(enc, fx):
    b = fx["batch_dim256"]
    texts = [fx["samples"][i] for i in b["text_indices"]]
    got = truncate_normalize(enc.encode(texts, "document"), 256)
    cos = row_cosines(got, b["embeddings"])
    print(f"min cosine dim256: {cos.min():.6f}")
    assert cos.min() >= MIN_COSINE
    assert sum(enc.count_tokens(texts, "document")) == b["prompt_tokens"]


def test_device_dtype_vs_fp32_cpu_reference(enc, fx, settings):
    import gc

    from sentence_transformers import SentenceTransformer

    ref = SentenceTransformer(settings.model_id, revision=settings.revision, device="cpu")
    texts = fx["samples"]
    try:
        for input_type, fn in (("query", ref.encode_query), ("document", ref.encode_document)):
            want = fn(texts, normalize_embeddings=True)
            cos = row_cosines(enc.encode(texts, input_type), want)
            print(f"min cosine vs fp32 cpu ({input_type}, {enc.device}): {cos.min():.6f}")
            assert cos.min() >= MIN_COSINE
    finally:
        del ref
        gc.collect()


def test_end_to_end_server_with_real_model(enc, fx):
    s = fx["single"][0]
    text = fx["samples"][s["text_index"]]
    with TestClient(create_app(make_settings(), lambda: enc)) as client:
        wait_until_ready(client)
        body = {"model": PUBLIC_MODEL_NAME, "input": [text]}
        if s["input_type"]:
            body["input_type"] = s["input_type"]
        r = client.post("/v1/embeddings", json=body, headers={"Authorization": "Bearer test-key"})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["usage"]["prompt_tokens"] == s["prompt_tokens"]
    cos = row_cosines([data["data"][0]["embedding"]], [s["embedding"]])[0]
    assert cos >= MIN_COSINE


MIN_BATCH_COSINE = 0.9999


def test_long_batch_matches_batched_encode(enc):
    # 2048 토큰 초과 → batch_size=1 경로. 한 번에 배치한 결과와 같아야 한다
    long = "한국어 임베딩 모델의 메모리 사용량을 재기 위한 긴 문장입니다. " * 200
    texts = [long, long + " 끝", "짧은 문장"]
    assert max(enc.count_tokens(texts, None)) > 2048
    got = enc.encode(texts, None)
    ref = enc._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=8)
    # 패딩이 길어지면 bf16 노이즈가 커지므로(실측 최소 0.99974) 기존 MIN_COSINE 기준을 쓴다
    assert row_cosines(got, ref).min() >= MIN_COSINE


def test_short_batch_matches_single_encode(enc):
    texts = ["안녕하세요", "임베딩 테스트 문장입니다", "KURE"]
    got = enc.encode(texts, "document")
    singles = np.vstack([enc.encode([t], "document") for t in texts])
    assert row_cosines(got, singles).min() >= MIN_BATCH_COSINE
