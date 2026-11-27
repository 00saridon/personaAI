"""비밀번호 해시, 회원가입, 로그인 (기획서 F-02, F-03, 6.2, 12장)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass

from .config import MAX_PBKDF2_ITERATIONS, MIN_PBKDF2_ITERATIONS, AppConfig
from .memory import make_store as make_memory_store
from .paths import InvalidUserId, Paths, validate_user_id
from .storage import (
    DamagedFile,
    StorageError,
    backup_damaged,
    locked,
    now_iso,
    read_csv,
    rejected_signature,
    rewrite_csv,
)

USERNAME_RE = re.compile(r"^[a-z0-9_]{4,20}$")
USER_FIELDS = ["user_id", "username", "password_hash", "created_at", "last_login_at"]
USER_REQUIRED = ("user_id", "username", "password_hash")
log = logging.getLogger(__name__)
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


def verify_password(password: str, stored: str, *, min_iterations: int = MIN_PBKDF2_ITERATIONS) -> bool:
    """저장 형식(기획서 6.2)과 맞지 않는 해시는 모두 실패로 본다.

    반복 수가 min_iterations(운영 600,000, 테스트 전용 설정만 낮춤 — D-6)보다 낮은 약한 해시, salt가 16바이트가 아닌 해시, 반복 수가 비정상적으로 커서
    로그인 요청을 오래 붙잡는 해시(손으로 고친 users.csv 등)를 받아들이지 않는다.
    """
    try:
        algo, iter_s, salt_b64, hash_b64 = stored.split("$")
        if algo != HASH_ALGO:
            return False
        iterations = int(iter_s)
        salt = base64.b64decode(salt_b64, validate=True)
        expected = base64.b64decode(hash_b64, validate=True)
        if not min_iterations <= iterations <= MAX_PBKDF2_ITERATIONS or len(salt) != SALT_BYTES:
            log.warning("users.csv의 비밀번호 해시 형식이 올바르지 않습니다(반복 수 또는 salt 길이).")
            return False
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    except (ValueError, TypeError, OverflowError):
        return False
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
        """형식에 맞는 아이디만 센다. 임의의 긴 문자열로 실패를 반복해 메모리가 끝없이 늘지 않게 한다."""
        if not USERNAME_RE.fullmatch(username):
            return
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
            result = read_csv(self._paths.users_csv, USER_FIELDS, required=USER_REQUIRED)
            rows = result.rows
            # 손상돼 건너뛴 행에 같은 아이디가 있어도 사용 중으로 본다(원래 주인의 아이디를 빼앗지 않게).
            if any(r["username"] == username for r in rows) or result.rejected_contains(username):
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
            rewrite_csv(self._paths.users_csv, USER_FIELDS, rows, source=result)
        self._paths.ensure_user_dir(user.user_id)
        make_memory_store(self._cfg, self._paths).ensure(user.user_id)  # 가입 시 memory.md 템플릿
        return user

    def login(self, username: str, password: str) -> User:
        username = (username or "").strip()
        remaining = self._tracker.remaining_lock_sec(username)
        if remaining > 0:
            raise AuthError(f"로그인 시도가 너무 많아요. {int(remaining) + 1}초 후 다시 시도해 주세요.")
        with self._users_lock():
            result = read_csv(self._paths.users_csv, USER_FIELDS, required=USER_REQUIRED)
        rows = result.rows
        row = next((r for r in rows if r["username"] == username), None)
        ok = verify_password(  # 없는 아이디·손상 안내 경로도 같은 시간이 걸리도록 항상 계산한다(12장)
            password or "",
            row["password_hash"] if row else self._dummy_hash,
            min_iterations=min(MIN_PBKDF2_ITERATIONS, self._cfg.auth.pbkdf2_iterations),
        )
        if row is None and (result.unreadable or result.rejected_contains(username)):
            # 파일 전체를 못 읽었거나 이 아이디의 행이 손상됨: '비밀번호 틀림'으로 보이거나 잠기지 않게 한다.
            # 다른 행만 손상된 경우는 없는 아이디와 똑같이 답해 가입 여부가 드러나지 않게 한다.
            raise DamagedFile("users.csv")
        if not row or not ok:
            self._tracker.record_failure(username)
            raise AuthError(LOGIN_FAILED_MESSAGE)
        self._tracker.reset(username)
        try:
            validate_user_id(row["user_id"])  # 손으로 고친 파일 등으로 user_id가 깨졌으면 로그인시키지 않는다
        except InvalidUserId as exc:
            log.warning("users.csv의 user_id 형식이 올바르지 않습니다.")
            with self._users_lock():
                # 안내 문구대로 백업을 남긴다. 지문은 이 행 기준(다른 사람 로그인으로 파일이 바뀌어도 쌓이지 않게)
                backup_damaged(self._paths.users_csv, rejected_signature([list(row.values())]))
            raise DamagedFile("users.csv") from exc
        self._touch_last_login(row["user_id"])
        self._paths.ensure_user_dir(row["user_id"])
        make_memory_store(self._cfg, self._paths).ensure(row["user_id"])  # 이전 단계에서 가입한 계정 대비
        return User(user_id=row["user_id"], username=row["username"])

    def _touch_last_login(self, user_id: str) -> None:
        """마지막 로그인 시각 기록. 실패해도 로그인은 막지 않는다(손상 파일은 다시 쓰지 않음)."""
        try:
            with self._users_lock():
                result = read_csv(self._paths.users_csv, USER_FIELDS, required=USER_REQUIRED)
                for r in result.rows:
                    if r["user_id"] == user_id:
                        r["last_login_at"] = now_iso()
                rewrite_csv(self._paths.users_csv, USER_FIELDS, result.rows, source=result)
        except StorageError as exc:
            log.warning("마지막 로그인 시각을 기록하지 못했습니다: %s", type(exc).__name__)

    def find_user_id(self, username: str) -> str | None:
        """점검 스크립트용(prompt_preview). 화면 코드에서는 쓰지 않는다."""
        with self._users_lock():
            rows = read_csv(self._paths.users_csv, USER_FIELDS, required=USER_REQUIRED).rows
        row = next((r for r in rows if r["username"] == username), None)
        return row["user_id"] if row else None
