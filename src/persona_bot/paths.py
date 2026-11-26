"""user_id → 안전한 경로 (기획서 6.1, 7장 2번)."""
from __future__ import annotations

import re
from pathlib import Path

USER_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class InvalidUserId(ValueError):
    """user_id가 32자 16진수가 아니거나 data/users 밖을 가리킬 때."""


_WIN_EXTENDED_PREFIX = "\\\\?\\"


def _resolve(path: Path) -> Path:
    """Path.resolve()에서 Windows 확장 경로 접두사(\\\\?\\)를 떼어 낸다.

    여러 스레드가 같은 폴더를 동시에 만들 때 Windows의 resolve()가 가끔 접두사가 붙은 경로를
    돌려줘서, 같은 폴더인데도 범위 검사에서 '밖'으로 판정되는 문제가 있었다(2단계 동시성 점검).
    """
    resolved = str(path.resolve())
    if resolved.startswith(_WIN_EXTENDED_PREFIX) and not resolved.startswith(_WIN_EXTENDED_PREFIX + "UNC\\"):
        resolved = resolved[len(_WIN_EXTENDED_PREFIX):]
    return Path(resolved)


def validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not USER_ID_RE.fullmatch(user_id):
        raise InvalidUserId("user_id 형식이 잘못되었습니다.")
    return user_id


class Paths:
    """data/ 아래 모든 파일 경로를 한곳에서 만든다."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    @property
    def users_csv(self) -> Path:
        return self.data_dir / "users.csv"

    @property
    def personas_csv(self) -> Path:
        return self.data_dir / "personas.csv"

    @property
    def locks_dir(self) -> Path:
        return self.data_dir / "locks"

    @property
    def users_root(self) -> Path:
        return self.data_dir / "users"

    def user_dir(self, user_id: str) -> Path:
        validate_user_id(user_id)
        root = _resolve(self.users_root)
        candidate = _resolve(self.users_root / user_id)
        if not candidate.is_relative_to(root) or candidate == root:
            raise InvalidUserId("사용자 폴더가 data/users 밖을 가리킵니다.")
        return candidate

    def ensure_user_dir(self, user_id: str) -> Path:
        path = self.user_dir(user_id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def messages_csv(self, user_id: str) -> Path:
        return self.user_dir(user_id) / "messages.csv"

    def memory_md(self, user_id: str) -> Path:
        return self.user_dir(user_id) / "memory.md"

    def avatar_png(self, user_id: str) -> Path:
        """사용자 업로드 아바타. 파일 이름은 고정이고 업로드한 파일 이름은 쓰지 않는다."""
        return self.user_dir(user_id) / "avatar.png"

    def lock(self, name: str) -> Path:
        """잠금 파일 경로. name은 'users', 'messages_<user_id>'처럼 코드에서 만든 값만 넣는다."""
        if not re.fullmatch(r"[a-z]+(_[0-9a-f]{32})?", name):
            raise ValueError(f"잘못된 잠금 이름: {name!r}")
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        return self.locks_dir / f"{name}.lock"

    def user_lock(self, kind: str, user_id: str) -> Path:
        return self.lock(f"{kind}_{validate_user_id(user_id)}")
