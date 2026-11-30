import pytest

from kure_server.config import MODEL_REVISION, PROFILES, load_settings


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


def test_profile_default_and_values():
    base = {"KURE_SERVER_API_KEYS": "a"}
    assert load_settings(base).profile == "dense-hybrid"
    assert load_settings({**base, "KURE_PROFILE": ""}).profile == "dense-hybrid"
    for name in PROFILES:
        assert load_settings({**base, "KURE_PROFILE": name}).profile == name


def test_profile_invalid_names_allowed_values():
    with pytest.raises(ValueError, match="KURE_PROFILE") as e:
        load_settings({"KURE_SERVER_API_KEYS": "a", "KURE_PROFILE": "all"})
    assert all(name in str(e.value) for name in PROFILES)


def test_profile_tolerates_whitespace_and_case():
    base = {"KURE_SERVER_API_KEYS": "a"}
    assert load_settings({**base, "KURE_PROFILE": " dense "}).profile == "dense"
    assert load_settings({**base, "KURE_PROFILE": "Dense-Rerank"}).profile == "dense-rerank"
    assert load_settings({**base, "KURE_PROFILE": "  "}).profile == "dense-hybrid"
