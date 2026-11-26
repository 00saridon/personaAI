"""특정 사용자의 조립된 프롬프트 출력(민감정보 마스킹).

사용: python scripts/prompt_preview.py <username> [--input "보낼 메시지"] [--config config.toml]
"""
from __future__ import annotations

import argparse
import re
import sys

import _bootstrap  # noqa: F401

from persona_bot import prompt_builder
from persona_bot.auth import AuthService, LoginAttemptTracker
from persona_bot.config import ConfigError, load_config
from persona_bot.paths import Paths

_MASKS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[이메일]"),
    (re.compile(r"\d{6}\s*-\s*[1-4]\d{6}"), "[주민번호]"),
    (re.compile(r"01[016789][-\s]?\d{3,4}[-\s]?\d{4}"), "[전화번호]"),
    (re.compile(r"\d[\d-]{8,}\d"), "[긴 숫자]"),
    (re.compile(r"(비밀번호|패스워드|password)\s*[:은는=]?\s*\S+", re.I), r"\1 [가림]"),
]


def mask(text: str) -> str:
    for pattern, repl in _MASKS:
        text = pattern.sub(repl, text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="조립된 프롬프트 미리보기")
    parser.add_argument("username")
    parser.add_argument("--input", default="(미리보기용 입력)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"[설정 오류] {exc}")
        return 2
    paths = Paths(cfg.storage.data_dir)
    auth = AuthService(cfg, paths, LoginAttemptTracker(cfg.auth.max_failed_attempts, cfg.auth.lockout_sec))
    user_id = auth.find_user_id(args.username)
    if not user_id:
        print(f"사용자 '{args.username}'를 찾을 수 없습니다.")
        return 1
    messages = prompt_builder.build(user_id, args.input, cfg=cfg, paths=paths)
    total = sum(len(m["content"]) for m in messages)
    print(f"사용자: {args.username} (user_id {user_id[:6]}…) · 메시지 {len(messages)}개 · 총 {total:,}자\n")
    for i, m in enumerate(messages):
        print(f"── [{i}] {m['role']} ({len(m['content'])}자) " + "─" * 30)
        print(mask(m["content"]))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
