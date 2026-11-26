"""CSV·텍스트 읽기/쓰기, 원자적 쓰기, 파일 잠금 (기획서 10.1).

- 잠금: filelock.FileLock을 data/locks/ 아래 파일별로 둔다.
- 전체 다시 쓰기: 같은 폴더의 임시 파일 → os.replace.
- 이어쓰기: 잠금 안에서 append → flush → os.fsync.
- CSV: UTF-8(BOM 없음), newline="", csv.QUOTE_ALL.
"""
from __future__ import annotations

import contextlib
import csv
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

from filelock import FileLock, Timeout

log = logging.getLogger(__name__)

_REPLACE_RETRIES = 10
_REPLACE_RETRY_SEC = 0.05


class StorageLockTimeout(Exception):
    """잠금 대기 시간 초과. 화면에는 '저장이 잠시 지연되고 있어요' 안내."""


class LockBusy(Exception):
    """대기 없이(timeout=0) 잠금을 시도했는데 다른 쪽이 잡고 있을 때."""


@dataclass
class CsvReadResult:
    path: Path
    rows: list[dict[str, str]] = field(default_factory=list)
    corrupt_rows: int = 0
    backup_path: Path | None = None

    @property
    def has_warning(self) -> bool:
        return self.corrupt_rows > 0


def now_iso() -> str:
    """로컬 시간대가 붙은 ISO 8601 (밀리초)."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def timestamp_slug() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


# preserve_lock_file=True: filelock 4.x는 Windows에서 잠금을 풀 때 잠금 파일을 지우는데,
# 그 순간 다른 스레드가 같은 파일을 열면 PermissionError(액세스 거부)가 난다(2단계 동시성 점검).
# 잠금 파일은 data/locks/ 아래 빈 파일로 남겨 둔다.


@contextlib.contextmanager
def locked(lock_path: Path, timeout: float) -> Iterator[None]:
    """잠금을 잡고 실행한다. timeout 초과 시 StorageLockTimeout."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path), timeout=timeout, preserve_lock_file=True)
    try:
        lock.acquire()
    except Timeout as exc:
        raise StorageLockTimeout(str(lock_path.name)) from exc
    try:
        yield
    finally:
        lock.release()


@contextlib.contextmanager
def try_locked(lock_path: Path) -> Iterator[None]:
    """대기 없이 잠금을 시도한다. 이미 잡혀 있으면 LockBusy."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path), timeout=0, blocking=False, preserve_lock_file=True)
    try:
        lock.acquire()
    except Timeout as exc:
        raise LockBusy(str(lock_path.name)) from exc
    try:
        yield
    finally:
        lock.release()


def _replace(src: Path, dst: Path) -> None:
    """os.replace. Windows에서 다른 쪽이 대상 파일을 잠깐 열고 있으면 PermissionError가 나므로 짧게 재시도."""
    for attempt in range(_REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_RETRIES - 1:
                raise
            time.sleep(_REPLACE_RETRY_SEC)


def _write_temp_then_replace(path: Path, write: callable) -> None:  # type: ignore[valid-type]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """바이너리 파일(업로드 아바타 PNG)을 임시 파일 → os.replace로 쓴다. 호출하는 쪽이 잠금을 잡는다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def atomic_write_text(path: Path, text: str) -> None:
    _write_temp_then_replace(path, lambda f: f.write(text))


def atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, str]]) -> None:
    def write(f) -> None:  # type: ignore[no-untyped-def]
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), quoting=csv.QUOTE_ALL, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    _write_temp_then_replace(path, write)


def append_csv_row(path: Path, fieldnames: Sequence[str], row: Mapping[str, str]) -> None:
    """한 행을 이어 쓴다. 호출하는 쪽이 잠금을 잡고 있어야 한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), quoting=csv.QUOTE_ALL, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})
        f.flush()
        os.fsync(f.fileno())


def _backup_corrupt(path: Path) -> Path:
    """손상 원본을 복사한다. 같은 상태의 원본 백업이 이미 있으면 그것을 재사용한다(매 화면 갱신마다 쌓이지 않게)."""
    stat = path.stat()
    for existing in sorted(path.parent.glob(f"{path.name}.corrupt-*"), reverse=True):
        if existing.stat().st_size == stat.st_size and existing.stat().st_mtime >= stat.st_mtime:
            return existing
    backup = path.with_name(f"{path.name}.corrupt-{timestamp_slug()}")
    shutil.copy2(path, backup)
    return backup


def read_csv(path: Path, fieldnames: Sequence[str]) -> CsvReadResult:
    """CSV를 읽는다. 열 개수가 맞지 않는 행은 건너뛰고 원본을 *.corrupt-<시각>으로 복사한다.

    헤더에 없는 열은 빈 문자열로 채운다(나중에 열이 추가돼도 옛 파일을 읽을 수 있게).
    """
    result = CsvReadResult(path=path)
    if not path.exists():
        return result
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                return result
            for values in reader:
                if not values:
                    continue
                if len(values) != len(header):
                    result.corrupt_rows += 1
                    continue
                record = dict(zip(header, values))
                result.rows.append({k: record.get(k, "") for k in fieldnames})
    except (UnicodeDecodeError, csv.Error) as exc:
        log.warning("CSV 읽기 실패 %s: %s", path.name, exc)
        result.corrupt_rows += 1
    if result.corrupt_rows:
        result.backup_path = _backup_corrupt(path)
        log.warning("손상된 행 %d개를 건너뜀: %s (백업 %s)", result.corrupt_rows, path.name, result.backup_path.name)
    return result


MESSAGE_FIELDS = ["message_id", "request_id", "created_at", "role", "content", "status", "model"]


class MessageStore:
    """사용자별 messages.csv (기획서 6.4). 모든 메서드는 user_id를 인자로 받는다."""

    def __init__(self, paths, lock_timeout_sec: float) -> None:  # type: ignore[no-untyped-def]
        self._paths = paths
        self._timeout = lock_timeout_sec

    def path(self, user_id: str) -> Path:
        return self._paths.messages_csv(user_id)

    def load(self, user_id: str) -> CsvReadResult:
        return read_csv(self.path(user_id), MESSAGE_FIELDS)

    def append(self, user_id: str, row: Mapping[str, str]) -> None:
        self._paths.ensure_user_dir(user_id)
        with locked(self._paths.user_lock("messages", user_id), self._timeout):
            append_csv_row(self.path(user_id), MESSAGE_FIELDS, row)

    def archive(self, user_id: str) -> str:
        """대화 기록 초기화: messages.csv → messages.<시각>.csv.bak, 헤더만 있는 새 파일 생성(기획서 9.4).

        반환: done / empty(지울 기록 없음)
        """
        path = self.path(user_id)
        with locked(self._paths.user_lock("messages", user_id), self._timeout):
            if not path.exists() or not read_csv(path, MESSAGE_FIELDS).rows:
                return "empty"
            backup = path.with_name(f"messages.{timestamp_slug()}.csv.bak")
            _replace(path, backup)
            atomic_write_csv(path, MESSAGE_FIELDS, [])
        return "done"
