"""data/ 아래 CSV와 memory.md 형식 점검 (data-integrity 스킬). 고치지 않고 보고만 한다.

사용: python scripts/check_data.py [--data-dir data]
종료 코드: 0 문제 없음, 1 문제 있음
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import _bootstrap  # noqa: F401

from PIL import Image, UnidentifiedImageError

from persona_bot.auth import USER_FIELDS
from persona_bot.config import DEFAULT_CONFIG_PATH, ENV_CONFIG, load_config
from persona_bot.memory import _META_RE, MemoryFormatError, parse_file
from persona_bot.paths import USER_ID_RE
from persona_bot.persona import PERSONA_FIELDS, PersonaError, from_row, validate_anchor
from persona_bot.storage import MESSAGE_FIELDS

MEMORY_MAX_CHARS = 1500  # config.toml을 읽지 못할 때만 쓰는 기본값. main()에서 [memory] max_chars로 바꾼다
HASH_RE = re.compile(r"^pbkdf2_sha256\$\d+\$[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+$")


def read_rows(path: Path, problems: list[str]) -> tuple[list[str], list[list[str]]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            raw = f.read()
    except UnicodeDecodeError:
        problems.append(f"{path}: UTF-8로 읽을 수 없음")
        return [], []
    if raw.startswith("﻿"):
        problems.append(f"{path}: BOM이 들어 있음")
        raw = raw[1:]
    rows = list(csv.reader(io.StringIO(raw, newline="")))
    if not rows:
        return [], []
    header, body = rows[0], [r for r in rows[1:] if r]
    for i, r in enumerate(body, start=2):
        if len(r) != len(header):
            problems.append(f"{path}: {i}번째 행 열 개수 {len(r)} (헤더 {len(header)})")
    return header, [r for r in body if len(r) == len(header)]


def check_header(path: Path, header: list[str], expected: list[str], problems: list[str]) -> None:
    if header and header != expected:
        problems.append(f"{path}: 헤더 불일치 {header} (기대 {expected})")


def check_users(data_dir: Path, problems: list[str]) -> set[str]:
    path = data_dir / "users.csv"
    if not path.exists():
        print("- users.csv 없음(아직 가입자 없음)")
        return set()
    header, rows = read_rows(path, problems)
    # google_sub는 구글 로그인(D-29)에 추가된 마지막 열이다. 그 전에 만든 파일(열 없음)도 정상으로 본다(다음 저장 때 추가됨).
    expected = USER_FIELDS if "google_sub" in header else [f for f in USER_FIELDS if f != "google_sub"]
    check_header(path, header, expected, problems)
    ids: set[str] = set()
    names: dict[str, int] = defaultdict(int)
    subs: dict[str, int] = defaultdict(int)
    for r in rows:
        rec = dict(zip(header, r))
        uid, name, pw = rec.get("user_id", ""), rec.get("username", ""), rec.get("password_hash", "")
        if not USER_ID_RE.fullmatch(uid):
            problems.append(f"users.csv: user_id 형식 오류 {uid[:8]}…")
        if uid in ids:
            problems.append(f"users.csv: user_id 중복 {uid[:8]}…")
        ids.add(uid)
        names[name] += 1
        sub = rec.get("google_sub", "")
        if sub:
            subs[sub] += 1
            if pw:  # 구글 계정은 비밀번호 없이 만든다
                problems.append(f"users.csv: 구글 계정 {name}에 password_hash가 있음")
        elif not HASH_RE.fullmatch(pw):
            problems.append(f"users.csv: {name}의 password_hash가 pbkdf2_sha256$ 형식이 아님")
    for name, count in names.items():
        if count > 1:
            problems.append(f"users.csv: username '{name}' 중복 {count}건")
    if any(count > 1 for count in subs.values()):
        problems.append("users.csv: 같은 구글 계정(google_sub)에 연결된 행이 여러 개")
    print(f"- users.csv: 사용자 {len(rows)}명")
    return ids


def check_personas(data_dir: Path, user_ids: set[str], problems: list[str]) -> set[str]:
    """personas.csv 점검. avatar=custom인 user_id 집합을 돌려준다."""
    path = data_dir / "personas.csv"
    custom: set[str] = set()
    if not path.exists():
        print("- personas.csv 없음(2단계에서 생성)")
        return custom
    header, rows = read_rows(path, problems)
    # avatar_anchor는 5단계에 추가된 마지막 열이다. 4단계까지 만든 파일(열 없음)도 정상으로 본다(다음 저장 때 추가됨).
    legacy = [f for f in PERSONA_FIELDS if f != "avatar_anchor"]
    expected = PERSONA_FIELDS if "avatar_anchor" in header else legacy
    check_header(path, header, expected, problems)
    seen: set[str] = set()
    for r in rows:
        rec = dict(zip(header, r))
        uid = rec.get("user_id", "")
        try:
            from_row(rec)
        except PersonaError as exc:
            problems.append(f"personas.csv: {uid[:8]}… 값 오류 - {exc}")
        try:
            validate_anchor(rec.get("avatar_anchor", ""))
        except PersonaError:
            problems.append(f"personas.csv: {uid[:8]}… avatar_anchor 값 오류(앱은 기본 위치로 표시)")
        if uid not in user_ids:
            problems.append(f"personas.csv: users.csv에 없는 user_id {uid[:8]}…")
        if uid in seen:
            problems.append(f"personas.csv: user_id 중복 {uid[:8]}…")
        seen.add(uid)
        if rec.get("avatar") == "custom":
            custom.add(uid)
    print(f"- personas.csv: {len(rows)}행 (업로드 아바타 {len(custom)}명)")
    return custom


def check_avatar(user_dir: Path, is_custom: bool, max_px: int, problems: list[str]) -> None:
    """avatar.png가 앱이 다시 저장한 형식(PNG, 한 변 max_px 이하)인지, avatar 열과 맞는지 확인한다."""
    path = user_dir / "avatar.png"
    if not path.exists():
        if is_custom:
            problems.append(f"users/{user_dir.name[:8]}…: avatar=custom인데 avatar.png 없음(기본 아바타로 표시됨)")
        return
    if not is_custom:
        # 문제는 아니다(첫 설정 중 업로드만 하고 저장 안 함, 되돌리기 중 삭제 실패). 화면에는 기본 아바타가 보인다.
        print(f"  (참고) users/{user_dir.name[:8]}…: avatar=custom이 아닌데 avatar.png가 남아 있음")
    try:
        with Image.open(path) as img:
            fmt, size = img.format, img.size
    except (UnidentifiedImageError, OSError):
        problems.append(f"{path}: 이미지로 열 수 없음")
        return
    if fmt != "PNG" or max(size) > max_px:
        problems.append(f"{path}: 형식 {fmt}, 크기 {size[0]}x{size[1]} (기대: PNG, 한 변 {max_px}px 이하)")


def check_memory(path: Path, problems: list[str], max_chars: int | None = None) -> None:
    """앱과 같은 파서로 검사한다: 메타 주석, '# 기억', 고정 제목 4개, '- ' 불릿, config의 max_chars 이하."""
    text = path.read_text(encoding="utf-8")
    first = text.partition("\n")[0].strip()
    if not _META_RE.match(first):
        problems.append(f"{path}: 첫 줄 메타 주석 없음 또는 형식 오류")
    try:
        parse_file(text, max_chars or MEMORY_MAX_CHARS)
    except MemoryFormatError as exc:
        problems.append(f"{path}: {exc}")


def check_user_dirs(
    data_dir: Path, user_ids: set[str], custom_ids: set[str], max_px: int, problems: list[str],
    mem_chars: int | None = None,
) -> None:
    root = data_dir / "users"
    if not root.exists():
        return
    dirs = [p for p in root.iterdir() if p.is_dir()]
    total_msgs = 0
    for d in dirs:
        if d.name not in user_ids:
            problems.append(f"고아 폴더: users/{d.name[:8]}… (users.csv에 없음)")
        msg = d / "messages.csv"
        if msg.exists():
            header, rows = read_rows(msg, problems)
            check_header(msg, header, MESSAGE_FIELDS, problems)
            per_req: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            msg_ids: set[str] = set()
            for r in rows:
                rec = dict(zip(header, r))
                per_req[rec["request_id"]][rec["role"]] += 1
                if rec["message_id"] in msg_ids:
                    problems.append(f"{msg}: message_id 중복")
                msg_ids.add(rec["message_id"])
                if rec["status"] not in ("ok", "partial", "error"):
                    problems.append(f"{msg}: 알 수 없는 status {rec['status']!r}")
                if rec["role"] not in ("user", "assistant"):
                    problems.append(f"{msg}: 알 수 없는 role {rec['role']!r}")
            for req, roles in per_req.items():
                if roles.get("user", 0) != 1 or roles.get("assistant", 0) > 1:
                    problems.append(
                        f"{msg}: request_id {req[:8]}… user {roles.get('user', 0)}개, assistant {roles.get('assistant', 0)}개"
                    )
            total_msgs += len(rows)
        mem = d / "memory.md"
        if mem.exists():
            check_memory(mem, problems, mem_chars)
        check_avatar(d, d.name in custom_ids, max_px, problems)
    print(f"- 사용자 폴더 {len(dirs)}개, 메시지 {total_msgs}행")


def main() -> int:
    parser = argparse.ArgumentParser(description="data/ 형식 점검")
    parser.add_argument("--data-dir", default=str(_bootstrap.ROOT / "data"))
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    print(f"점검 대상: {data_dir}")
    if not data_dir.exists():
        print("data 폴더가 없습니다(아직 실행 전). 문제 없음.")
        return 0
    problems: list[str] = []
    user_ids = check_users(data_dir, problems)
    custom_ids = check_personas(data_dir, user_ids, problems)
    app_cfg = load_config(os.environ.get(ENV_CONFIG) or DEFAULT_CONFIG_PATH)
    check_user_dirs(data_dir, user_ids, custom_ids, app_cfg.avatar.max_size_px, problems, app_cfg.memory.max_chars)
    if problems:
        print(f"\n[문제 {len(problems)}건]")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\n[통과] 문제 없음")
    return 0


if __name__ == "__main__":
    sys.exit(main())
