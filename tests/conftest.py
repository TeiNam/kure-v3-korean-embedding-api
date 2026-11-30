import hashlib
import json
import threading
import time
from contextlib import ExitStack, contextmanager

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from kure_server.app import create_app
from kure_server.config import MODEL_REVISION, MODEL_ID, Settings

PREFIXES = {"query": "query: ", "document": "passage: ", None: ""}
READY_TIMEOUT_SECONDS = 2.0
# 공식 sparse-base 수집본(수집 시점에 edge_cases 파라미터화가 필요해 모듈 상수로 둔다)
SPARSE_FX = json.loads((Path(__file__).parent / "fixtures" / "official_sparse_base.json").read_text())
RERANK_FX = json.loads((Path(__file__).parent / "fixtures" / "official_reranker_nano.json").read_text())


def make_settings() -> Settings:
    return Settings(api_keys=("test-key",), host="127.0.0.1", port=8000, device=None,
                    model_id=MODEL_ID, revision=MODEL_REVISION, profile="dense-hybrid")


def wait_until_ready(client: TestClient, timeout: float = READY_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/health").status_code == 200:
            return
        time.sleep(0.01)
    raise AssertionError("모델이 제시간에 준비되지 않았습니다")


def wait_for_status(client: TestClient, predicate, timeout: float = READY_TIMEOUT_SECONDS) -> None:
    """/health 응답 JSON 이 predicate 를 만족할 때까지 기다린다(데드라인 + sleep)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate(client.get("/health").json()):
            return
        time.sleep(0.01)
    raise AssertionError("/health 상태가 제시간에 조건을 만족하지 않았습니다")


class ActivityProbe:
    """여러 가짜 모델이 공유하는 동시 실행 계측기(전역 직렬화 검증용)."""

    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    @contextmanager
    def track(self):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            yield
        finally:
            with self._guard:
                self.active -= 1


@contextmanager
def _tracked(*probes):
    with ExitStack() as stack:
        for probe in probes:
            if probe is not None:
                stack.enter_context(probe.track())
        yield


class FakeEncoder:
    def __init__(self, device: str = "fake", delay: float = 0.0, probe: ActivityProbe | None = None) -> None:
        self.device = device
        self.delay = delay
        self.probe = probe
        self.own = ActivityProbe()

    @property
    def active(self) -> int:
        return self.own.active

    @property
    def max_active(self) -> int:
        return self.own.max_active

    def count_tokens(self, texts, input_type):
        prefix = PREFIXES[input_type]
        return [len(prefix + t) for t in texts]

    def encode(self, texts, input_type):
        with _tracked(self.own, self.probe):
            if self.delay:
                time.sleep(self.delay)
            rows = []
            for t in texts:
                seed = int.from_bytes(hashlib.sha256((PREFIXES[input_type] + t).encode()).digest()[:8], "big")
                v = np.random.default_rng(seed).standard_normal(2048).astype(np.float32)
                rows.append(v / np.linalg.norm(v))
            return np.stack(rows)


class FakeSparseEncoder:
    def __init__(self, dimension: int = 1000, supports_token_names: bool = True, delay: float = 0.0,
                 probe: ActivityProbe | None = None, device: str = "fake") -> None:
        self.device = device
        self.dimension = dimension
        self.supports_token_names = supports_token_names
        self.delay = delay
        self.probe = probe
        self.own = ActivityProbe()

    def count_tokens(self, texts, input_type):
        return [min(len(t), 8192) for t in texts]

    def encode(self, texts, input_type):
        with _tracked(self.own, self.probe):
            if self.delay:
                time.sleep(self.delay)
            rows = []
            for t in texts:
                row: dict[int, float] = {}
                for ch in t:
                    i = ord(ch) % self.dimension
                    row[i] = row.get(i, 0.0) + 1.0
                rows.append(row)
            return rows

    def token_names(self, indices):
        return [f"t{i}" for i in indices]


class FakeReranker:
    def __init__(self, delay: float = 0.0, probe: ActivityProbe | None = None, device: str = "fake") -> None:
        self.device = device
        self.delay = delay
        self.probe = probe
        self.own = ActivityProbe()

    def count_tokens(self, query, documents):
        return [min(len(query) + len(d), 8192) for d in documents]

    def score(self, query, documents):
        with _tracked(self.own, self.probe):
            if self.delay:
                time.sleep(self.delay)
            chars = set(query)
            return [len(chars & set(d)) / len(chars) if chars else 0.0 for d in documents]


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": "Bearer test-key"}


@pytest.fixture
def client():
    with TestClient(create_app(make_settings(), FakeEncoder)) as c:
        wait_until_ready(c)
        yield c


def make_multi_app(sparse_factory=FakeSparseEncoder, reranker_factory=FakeReranker, encoder_factory=FakeEncoder):
    return create_app(make_settings(), encoder_factory, reranker_factory=reranker_factory, sparse_factory=sparse_factory)


@pytest.fixture
def multi_client():
    with TestClient(make_multi_app()) as c:
        wait_until_ready(c)
        yield c


@pytest.fixture
def sparse_fx() -> dict:
    return SPARSE_FX


@pytest.fixture
def rerank_fx() -> dict:
    return RERANK_FX
