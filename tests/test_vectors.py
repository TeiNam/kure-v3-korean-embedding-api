import base64
import json
from pathlib import Path

import numpy as np

from kure_server.vectors import to_base64, truncate_normalize

FIXTURE = Path(__file__).parent / "fixtures" / "official_v3.json"


def _unit(n=3):
    v = np.random.default_rng(0).normal(size=(n, 2048)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_truncate_normalize_unit_norm_and_prefix_direction():
    v = _unit()
    out = truncate_normalize(v, 256)
    head = v[:, :256]
    assert out.shape == (3, 256) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1, atol=1e-6)
    assert np.allclose(out, head / np.linalg.norm(head, axis=1, keepdims=True))


def test_truncate_normalize_does_not_mutate_input():
    v = _unit()
    before = v.copy()
    truncate_normalize(v, 256)
    assert np.array_equal(v, before)


def test_truncate_normalize_2048_is_identity():
    v = _unit()
    assert np.allclose(truncate_normalize(v, 2048), v, atol=1e-6)


def test_to_base64_roundtrip():
    v = np.array([0.5, -1.25, 3.0], dtype=np.float32)
    assert np.array_equal(np.frombuffer(base64.b64decode(to_base64(v)), dtype="<f4"), v)


def test_to_base64_matches_official_fixture():
    d = json.loads(FIXTURE.read_text())
    entry = next(e for e in d["single"] if e["text_index"] == 0 and e["input_type"] == "query")
    mine = np.frombuffer(base64.b64decode(to_base64(np.array(entry["embedding"], dtype=np.float32))), dtype="<f4")
    official = np.frombuffer(base64.b64decode(d["base64_sample"]["embedding_b64"]), dtype="<f4")
    assert mine.shape == official.shape
    assert np.allclose(mine, official, atol=1e-6)
