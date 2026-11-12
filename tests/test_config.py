import pytest

from kure_server.config import MODEL_REVISION, load_settings


def test_load_settings_parses_keys_and_defaults():
    s = load_settings({"KURE_SERVER_API_KEYS": " a , b ,"})
    assert s.api_keys == ("a", "b") and s.host == "127.0.0.1" and s.port == 8000
    assert s.device is None and s.revision == MODEL_REVISION


@pytest.mark.parametrize("raw", [None, "", " , "])
def test_load_settings_requires_keys(raw):
    env = {} if raw is None else {"KURE_SERVER_API_KEYS": raw}
    with pytest.raises(ValueError):
        load_settings(env)


def test_load_settings_overrides():
    s = load_settings(
        {"KURE_SERVER_API_KEYS": "a", "KURE_HOST": "0.0.0.0", "KURE_PORT": "9000", "KURE_DEVICE": "cpu"}
    )
    assert (s.host, s.port, s.device) == ("0.0.0.0", 9000, "cpu")


def test_model_revision_env_override():
    assert load_settings({"KURE_SERVER_API_KEYS": "a", "KURE_MODEL_REVISION": "abc"}).revision == "abc"
    assert load_settings({"KURE_SERVER_API_KEYS": "a", "KURE_MODEL_REVISION": ""}).revision == MODEL_REVISION
