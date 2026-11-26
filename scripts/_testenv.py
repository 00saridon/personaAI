"""스크립트·테스트가 함께 쓰는 임시 설정 생성기. 실제 data/를 건드리지 않는다."""
from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

from persona_bot.config import AppConfig, parse_config

ROOT = Path(__file__).resolve().parents[1]
FAST_ITERATIONS = 1_000  # 테스트 전용(기획서 0.1 D-6)


def make_config(data_dir: Path, *, fast_hash: bool = True, **chat_overrides: object) -> AppConfig:
    with (ROOT / "config.toml").open("rb") as f:
        raw = tomllib.load(f)
    raw["llm"]["provider"] = "fake"
    raw["storage"]["data_dir"] = str(data_dir)
    cfg = parse_config(raw, ROOT, env={})
    if fast_hash:
        cfg = dataclasses.replace(cfg, auth=dataclasses.replace(cfg.auth, pbkdf2_iterations=FAST_ITERATIONS))
    if chat_overrides:
        cfg = dataclasses.replace(cfg, chat=dataclasses.replace(cfg.chat, **chat_overrides))
    return cfg
