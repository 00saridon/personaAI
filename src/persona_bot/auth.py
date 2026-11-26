"""비밀번호 해시, 회원가입, 로그인 (기획서 F-02, F-03, 6.2, 12장)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass

from .config import AppConfig
from .memory import make_store as make_memory_store
from .paths import Paths
from .storage import atomic_write_csv, locked, now_iso, read_csv

USERNAME_RE = re.compile(r"^[a-z0-9_]{4,20}$")
USER_FIELDS = ["user_id", "username", "password_hash", "created_at", "last_login_at"]
HASH_ALGO = "pbkdf2_sha256"
SALT_BYTES = 16
LOGIN_FAILED_MESSAGE = "아이디 또는 비밀번호가 올바르지 않습니다."


class AuthError(Exception):
    """화면에 그대로 보여 줄 한국어 메시지를 담는다."""


@dataclass(frozen=True)
class User:
    user_id: str
    username: str


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def hash_password(password: str, iterations: int) -> str:
    salt = secrets.token_bytes(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{HASH_ALGO}${iterations}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iter_s, salt_b64, hash_b64 = stored.split("$")
        if algo != HASH_ALGO:
            return False
        iterations = int(iter_s)
        salt = base64.b64decode(salt_b64, validate=True)
        expected = base64.b64decode(hash_b64, validate=True)
    except (ValueError, TypeError):
        return False
    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


def validate_username(username: str) -> None:
    if not USERNAME_RE.fullmatch(username or ""):
        raise AuthError("아이디는 영문 소문자·숫자·밑줄(_)로 4~20자여야 합니다.")


def validate_password(password: str, confirm: str, min_len: int) -> None:
    if len(password or "") < min_len:
        raise AuthError(f"비밀번호는 {min_len}자 이상이어야 합니다.")
    if password != confirm:
        raise AuthError("비밀번호와 비밀번호 확인이 일치하지 않습니다.")


class LoginAttemptTracker:
    """아이디별 연속 실패 횟수. 프로세스 메모리에만 둔다(기획서 0.1 D-2)."""

    def __init__(self, max_failed: int, lockout_sec: float, clock=time.monotonic) -> None:  # type: ignore[no-untyped-def]
        self._max_failed = max_failed
        self._lockout_sec = lockout_sec
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._locked_until: dict[str, float] = {}

    def remaining_lock_sec(self, username: str) -> float:
        with self._lock:
            until = self._locked_until.get(username, 0.0)
            remaining = until - self._clock()
            if remaining <= 0 and username in self._locked_until:
                del self._locked_until[username]
                self._failures.pop(username, None)
            return max(0.0, remaining)

    def record_failure(self, username: str) -> None:
        with self._lock:
            count = self._failures.get(username, 0) + 1
            self._failures[username] = count
            if count >= self._max_failed:
                self._locked_until[username] = self._clock() + self._lockout_sec

    def reset(self, username: str) -> None:
        with self._lock:
            self._failures.pop(username, None)
            self._locked_until.pop(username, None)


class AuthService:
    def __init__(self, cfg: AppConfig, paths: Paths, tracker: LoginAttemptTracker) -> None:
        self._cfg = cfg
        self._paths = paths
        self._tracker = tracker
        # 존재하지 않는 아이디로 로그인할 때도 같은 시간이 걸리도록 쓰는 가짜 해시
        self._dummy_hash = hash_password(secrets.token_hex(8), cfg.auth.pbkdf2_iterations)

    def _users_lock(self):  # type: ignore[no-untyped-def]
        return locked(self._paths.lock("users"), self._cfg.storage.lock_timeout_sec)

    def signup(self, username: str, password: str, confirm: str) -> User:
        username = (username or "").strip()
        validate_username(username)
        validate_password(password, confirm, self._cfg.auth.min_password_len)
        # 해시는 잠금 밖에서 계산해 잠금 시간을 짧게 유지한다.
        password_hash = hash_password(password, self._cfg.auth.pbkdf2_iterations)
        user = User(user_id=uuid.uuid4().hex, username=username)
        with self._users_lock():
            rows = read_csv(self._paths.users_csv, USER_FIELDS).rows
            if any(r["username"] == username for r in rows):
                raise AuthError("이미 사용 중인 아이디입니다.")
            created = now_iso()
            rows.append(
                {
                    "user_id": user.user_id,
                    "username": username,
                    "password_hash": password_hash,
                    "created_at": created,
                    "last_login_at": created,
                }
            )
            atomic_write_csv(self._paths.users_csv, USER_FIELDS, rows)
        self._paths.ensure_user_dir(user.user_id)
        make_memory_store(self._cfg, self._paths).ensure(user.user_id)  # 가입 시 memory.md 템플릿
        return user

    def login(self, username: str, password: str) -> User:
        username = (username or "").strip()
        remaining = self._tracker.remaining_lock_sec(username)
        if remaining > 0:
            raise AuthError(f"로그인 시도가 너무 많아요. {int(remaining) + 1}초 후 다시 시도해 주세요.")
        with self._users_lock():
            rows = read_csv(self._paths.users_csv, USER_FIELDS).rows
        row = next((r for r in rows if r["username"] == username), None)
        ok = verify_password(password or "", row["password_hash"] if row else self._dummy_hash)
        if not row or not ok:
            self._tracker.record_failure(username)
            raise AuthError(LOGIN_FAILED_MESSAGE)
        self._tracker.reset(username)
        self._touch_last_login(row["user_id"])
        self._paths.ensure_user_dir(row["user_id"])
        make_memory_store(self._cfg, self._paths).ensure(row["user_id"])  # 이전 단계에서 가입한 계정 대비
        return User(user_id=row["user_id"], username=row["username"])

    def _touch_last_login(self, user_id: str) -> None:
        with self._users_lock():
            rows = read_csv(self._paths.users_csv, USER_FIELDS).rows
            for r in rows:
                if r["user_id"] == user_id:
                    r["last_login_at"] = now_iso()
            atomic_write_csv(self._paths.users_csv, USER_FIELDS, rows)

    def find_user_id(self, username: str) -> str | None:
        """점검 스크립트용(prompt_preview). 화면 코드에서는 쓰지 않는다."""
        with self._users_lock():
            rows = read_csv(self._paths.users_csv, USER_FIELDS).rows
        row = next((r for r in rows if r["username"] == username), None)
        return row["user_id"] if row else None
