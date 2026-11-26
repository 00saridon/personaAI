"""공통 픽스처. 모든 테스트는 tmp_path와 FakeLLM만 쓰며 Ollama와 실제 data/에 의존하지 않는다."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from _testenv import make_config  # noqa: E402

from persona_bot.auth import AuthService, LoginAttemptTracker  # noqa: E402
from persona_bot.config import AppConfig  # noqa: E402
from persona_bot.paths import Paths  # noqa: E402


@pytest.fixture
def cfg(tmp_path: Path) -> AppConfig:
    return make_config(tmp_path / "data")


@pytest.fixture
def paths(cfg: AppConfig) -> Paths:
    return Paths(cfg.storage.data_dir)


@pytest.fixture
def auth(cfg: AppConfig, paths: Paths) -> AuthService:
    return AuthService(cfg, paths, LoginAttemptTracker(cfg.auth.max_failed_attempts, cfg.auth.lockout_sec))
