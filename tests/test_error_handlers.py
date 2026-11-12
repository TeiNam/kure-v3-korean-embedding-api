import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from kure_server.errors import install_error_handlers


class Body(BaseModel):
    input: str


@pytest.fixture
def client():
    app = FastAPI()
    install_error_handlers(app)

    @app.post("/echo")
    def echo(body: Body):
        return body.model_dump()

    return TestClient(app)


@pytest.mark.parametrize("payload", [{}, {"input": 5}])
def test_invalid_field_is_400_with_param(client, payload):
    r = client.post("/echo", json=payload)
    err = r.json()["error"]
    assert r.status_code == 400
    assert (err["type"], err["param"], err["code"]) == ("invalid_request_error", "input", None)


def test_malformed_json_is_400_without_param(client):
    r = client.post("/echo", content=b"not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["param"] is None
