import threading
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from conftest import FakeEncoder, FakeReranker, FakeSparseEncoder, make_settings, wait_until_ready
from kure_server.__main__ import profile_factories
from kure_server.app import create_app
from kure_server.config import PROFILES

ENDPOINTS = {
    "kure-v3": ("/v1/embeddings", {"model": "kure-v3", "input": "a"}),
    "kure-reranker-nano": ("/v1/rerank", {"model": "kure-reranker-nano", "query": "a", "documents": ["a"]}),
    "kure-sparse-base": ("/v1/sparse-embeddings", {"model": "kure-sparse-base", "input": "a", "input_type": "query"}),
}
FAKES = {"reranker_factory": FakeReranker, "sparse_factory": FakeSparseEncoder}


def _profile_app(profile: str):
    # 실제 프로파일 결정 함수가 켠 팩토리 자리에만 가짜를 끼운다
    kwargs = {k: (FAKES[k] if v is not None else None) for k, v in profile_factories(
        replace(make_settings(), profile=profile)).items()}
    return create_app(replace(make_settings(), profile=profile), FakeEncoder, **kwargs)


@pytest.mark.parametrize("profile", list(PROFILES))
def test_profile_enabled_work_disabled_404(profile, auth):
    with TestClient(_profile_app(profile)) as c:
        wait_until_ready(c)
        assert list(c.get("/health").json()["models"]) == list(PROFILES[profile])
        assert [m["id"] for m in c.get("/v1/models", headers=auth).json()["data"]] == list(PROFILES[profile])
        for model, (url, body) in ENDPOINTS.items():
            if model in PROFILES[profile]:
                assert c.post(url, headers=auth, json=body).status_code == 200
                continue
            assert c.post(url, json=body).status_code == 401
            r = c.post(url, headers=auth, json=body)
            err = r.json()["error"]
            assert r.status_code == 404 and err["code"] == "model_not_found" and err["param"] == "model"
            assert err["type"] == "invalid_request_error"
            assert f"'{model}' is not enabled" in err["message"] and f"KURE_PROFILE={profile}" in err["message"]


@pytest.mark.parametrize("url,body", [ENDPOINTS["kure-sparse-base"], ENDPOINTS["kure-reranker-nano"]],
                         ids=["sparse", "rerank"])
def test_new_endpoints_auth_before_loading_state(url, body, auth):
    gate = threading.Event()
    app = create_app(make_settings(), FakeEncoder, sparse_factory=FakeSparseEncoder,
                     reranker_factory=lambda: (gate.wait(), FakeReranker())[1])  # 로드는 순차라 sparse 도 loading
    try:
        with TestClient(app) as c:
            assert c.post(url, json=body).json()["error"]["code"] == "missing_api_key"
            r = c.post(url, headers=auth, json=body)
            assert r.status_code == 503 and r.json()["error"]["code"] == "api_unavailable"
            assert c.post(url, content=b"{not json").status_code == 401
            gate.set()
            wait_until_ready(c)
            assert c.post(url, json=body).status_code == 401
    finally:
        gate.set()
