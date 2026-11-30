import pytest

from kure_server.__main__ import main


def test_main_exits_2_without_keys(monkeypatch, capsys):
    monkeypatch.delenv("KURE_SERVER_API_KEYS", raising=False)
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and "KURE_SERVER_API_KEYS" in capsys.readouterr().err


def test_main_exits_2_with_bad_port(monkeypatch, capsys):
    monkeypatch.setenv("KURE_SERVER_API_KEYS", "k")
    monkeypatch.setenv("KURE_PORT", "abc")
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2 and "KURE_PORT" in capsys.readouterr().err


def test_main_exits_2_with_bad_profile(monkeypatch, capsys):
    monkeypatch.setenv("KURE_SERVER_API_KEYS", "k")
    monkeypatch.setenv("KURE_PROFILE", "all")
    with pytest.raises(SystemExit) as e:
        main()
    err = capsys.readouterr().err
    assert e.value.code == 2 and "KURE_PROFILE" in err and "dense-rerank" in err and "Traceback" not in err


@pytest.mark.parametrize("profile,reranker,sparse", [
    ("dense", False, False), ("dense-rerank", True, False), ("dense-hybrid", True, True),
])
def test_profile_factories(profile, reranker, sparse):
    from dataclasses import replace

    from conftest import make_settings
    from kure_server.__main__ import profile_factories

    kwargs = profile_factories(replace(make_settings(), profile=profile))
    assert (kwargs["reranker_factory"] is not None, kwargs["sparse_factory"] is not None) == (reranker, sparse)


def test_log_config_adds_kure_logger_and_asctime():
    import logging
    import logging.config

    from kure_server.__main__ import build_log_config

    config = build_log_config()
    assert config["loggers"]["kure_server"]["handlers"] == ["default"]
    assert all("%(asctime)s" in config["formatters"][n]["fmt"] for n in ("default", "access"))
    logging.config.dictConfig(config)
    try:
        logger = logging.getLogger("kure_server")
        assert logger.handlers and logger.getEffectiveLevel() == logging.INFO
    finally:
        logging.getLogger("kure_server").handlers.clear()
