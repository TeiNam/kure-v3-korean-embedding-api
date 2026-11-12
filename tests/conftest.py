import hashlib
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from kure_server.app import create_app
from kure_server.config import MODEL_REVISION, MODEL_ID, Settings

PREFIXES = {"query": "query: ", "document": "passage: ", None: ""}
READY_TIMEOUT_SECONDS = 2.0


def make_settings() -> Settings:
    return Settings(api_keys=("test-key",), host="127.0.0.1", port=8000, device=None,
                    model_id=MODEL_ID, revision=MODEL_REVISION)


def wait_until_ready(client: TestClient, timeout: float = READY_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/health").status_code == 200:
            return
        time.sleep(0.01)
    raise AssertionError("모델이 제시간에 준비되지 않았습니다")


class FakeEncoder:
    def __init__(self, device: str = "fake", delay: float = 0.0) -> None:
        self.device = device
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def count_tokens(self, texts, input_type):
        prefix = PREFIXES[input_type]
        return [len(prefix + t) for t in texts]

    def encode(self, texts, input_type):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            rows = []
            for t in texts:
                seed = int.from_bytes(hashlib.sha256((PREFIXES[input_type] + t).encode()).digest()[:8], "big")
                v = np.random.default_rng(seed).standard_normal(2048).astype(np.float32)
                rows.append(v / np.linalg.norm(v))
            return np.stack(rows)
        finally:
            with self._guard:
                self.active -= 1


@pytest.fixture
def auth() -> dict[str, str]:
    return {"Authorization": "Bearer test-key"}


@pytest.fixture
def client():
    with TestClient(create_app(make_settings(), FakeEncoder)) as c:
        wait_until_ready(c)
        yield c
