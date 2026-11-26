from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from persona_bot.config import ConfigError, load_config, parse_config

ROOT = Path(__file__).resolve().parents[1]


def raw_config() -> dict:
    with (ROOT / "config.toml").open("rb") as f:
        return tomllib.load(f)


def test_project_config_loads_with_defaults() -> None:
    cfg = load_config(ROOT / "config.toml", env={})
    assert cfg.llm.model == "qwen3.5:4b"
    assert cfg.llm.provider == "ollama"
    assert cfg.llm.think is False
    assert cfg.auth.pbkdf2_iterations == 600_000
    assert cfg.storage.data_dir == ROOT / "data"


def test_env_overrides_model_and_base_url() -> None:
    env = {"PERSONA_LLM_MODEL": "qwen3.5:2b", "PERSONA_LLM_BASE_URL": "http://127.0.0.1:11500"}
    cfg = load_config(ROOT / "config.toml", env=env)
    assert cfg.llm.model == "qwen3.5:2b"
    assert cfg.llm.base_url == "http://127.0.0.1:11500"


def test_model_change_in_file(tmp_path: Path) -> None:
    text = (ROOT / "config.toml").read_text(encoding="utf-8").replace('"qwen3.5:4b"', '"qwen3.5:2b"', 1)
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    assert load_config(path, env={}).llm.model == "qwen3.5:2b"


@pytest.mark.parametrize("model", ["deepseek-v3.2:cloud", "gpt-oss:120b-cloud", "QWEN:CLOUD"])
def test_cloud_models_rejected(model: str) -> None:
    raw = raw_config()
    raw["llm"]["model"] = model
    with pytest.raises(ConfigError, match="클라우드"):
        parse_config(raw, ROOT, env={})


def test_cloud_model_rejected_from_env_too() -> None:
    with pytest.raises(ConfigError):
        load_config(ROOT / "config.toml", env={"PERSONA_LLM_MODEL": "qwen3:cloud"})


@pytest.mark.parametrize("url", ["http://192.168.0.10:11434", "http://example.com:11434"])
def test_remote_base_url_rejected_unless_allowed(url: str) -> None:
    raw = raw_config()
    raw["llm"]["base_url"] = url
    with pytest.raises(ConfigError, match="허용되지 않습니다"):
        parse_config(raw, ROOT, env={})
    raw["llm"]["allow_remote_ollama"] = True
    assert parse_config(raw, ROOT, env={}).llm.base_url == url


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434"])
def test_local_base_urls_allowed(url: str) -> None:
    raw = raw_config()
    raw["llm"]["base_url"] = url
    parse_config(raw, ROOT, env={})


def test_unknown_provider_rejected() -> None:
    raw = raw_config()
    raw["llm"]["provider"] = "openai"
    with pytest.raises(ConfigError, match="provider"):
        parse_config(raw, ROOT, env={})


def test_weak_pbkdf2_iterations_rejected() -> None:
    raw = raw_config()
    raw["auth"]["pbkdf2_iterations"] = 1000
    with pytest.raises(ConfigError, match="pbkdf2_iterations"):
        parse_config(raw, ROOT, env={})


def test_wrong_type_and_missing_section() -> None:
    raw = raw_config()
    raw["chat"]["recent_messages"] = "12"
    with pytest.raises(ConfigError, match="recent_messages"):
        parse_config(raw, ROOT, env={})
    raw = raw_config()
    del raw["storage"]
    with pytest.raises(ConfigError, match=r"\[storage\]"):
        parse_config(raw, ROOT, env={})


def test_missing_file() -> None:
    with pytest.raises(ConfigError, match="찾을 수 없습니다"):
        load_config(ROOT / "nope.toml", env={})
