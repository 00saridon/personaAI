"""CSV·텍스트 읽기/쓰기, 원자적 쓰기, 파일 잠금 (기획서 10.1).

- 잠금: filelock.FileLock을 data/locks/ 아래 파일별로 둔다.
- 전체 다시 쓰기: 같은 폴더의 임시 파일 → os.replace.
- 이어쓰기: 잠금 안에서 append → flush → os.fsync.
- CSV: UTF-8(BOM 없음), newline="", csv.QUOTE_ALL.
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import logging
import os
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


class StorageError(Exception):
    """저장소 문제. 화면에는 user_message를 보여 준다(상세는 로그에만)."""

    user_message = "파일을 읽거나 쓰는 중 문제가 생겼어요. 잠시 후 다시 시도해 주세요."


class StorageLockTimeout(StorageError):
    """잠금 대기 시간 초과. 화면에는 '저장이 잠시 지연되고 있어요' 안내."""

    user_message = "저장이 잠시 지연되고 있어요. 다시 시도해 주세요."


class DamagedFile(StorageError):
    """파일 전체를 믿을 수 없을 때(필수 열 없음·인코딩 오류·user_id 깨짐). 백업을 만든 뒤에만 던진다."""

    user_message = (
        "데이터 파일 일부가 손상돼 저장하지 않았어요. 백업 파일을 만들어 두었으니 선생님(관리자)에게 알려 주세요."
    )


class LockBusy(Exception):
    """대기 없이(timeout=0) 잠금을 시도했는데 다른 쪽이 잡고 있을 때."""


@dataclass
class CsvReadResult:
    path: Path
    rows: list[dict[str, str]] = field(default_factory=list)
    corrupt_rows: int = 0
    backup_path: Path | None = None
    # 열 개수가 맞지 않아 건너뛴 행의 원래 값. 다시 쓸 때 그대로 되살려 다른 사용자의 행을 지우지 않는다.
    rejected: list[list[str]] = field(default_factory=list)
    # 헤더에 필수 열이 없거나 인코딩·CSV 문법 오류로 끝까지 읽지 못함 → 다시 쓰면 안 된다.
    unreadable: bool = False
    header: list[str] = field(default_factory=list)  # 파일에 실제로 있던 열 이름(다시 쓸 때 열 수 비교용)

    def rejected_contains(self, value: str) -> bool:
        """건너뛴 손상 행의 어느 칸이든 value와 같으면 True(예: 손상된 계정 행의 아이디)."""
        return any(cell.strip() == value for values in self.rejected for cell in values)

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


def backup_damaged(path: Path, signature: bytes | None = None) -> Path:
    """손상 원본을 *.corrupt-<시각>-<지문>으로 복사한다. 호출하는 쪽이 그 파일의 잠금을 잡고 있어야 한다.

    signature(기본: 파일 전체)의 지문이 같은 백업이 이미 있으면 재사용한다. 그래서 화면을 갱신하거나
    깨진 행을 보존한 채 다른 행을 고쳐 써도 같은 손상에 대해 백업이 쌓이지 않는다.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw if signature is None else signature).hexdigest()[:12]
    existing = sorted(path.parent.glob(f"{path.name}.corrupt-*-{digest}"))
    if existing:
        return existing[-1]
    backup = path.with_name(f"{path.name}.corrupt-{timestamp_slug()}-{digest}")
    atomic_write_bytes(backup, raw)
    return backup


def rejected_signature(rejected: Sequence[Sequence[str]]) -> bytes:
    buf = io.StringIO()
    csv.writer(buf, quoting=csv.QUOTE_ALL).writerows(rejected)
    return buf.getvalue().encode("utf-8")


def read_csv(path: Path, fieldnames: Sequence[str], *, required: Sequence[str] = ()) -> CsvReadResult:
    """CSV를 읽는다. 열 개수가 맞지 않는 행은 건너뛰고 원본을 *.corrupt-<시각>-<지문>으로 복사한다.

    손상 백업도 쓰기이므로 호출하는 쪽이 그 파일의 잠금을 잡고 있어야 한다(10.1, 절대 규칙 5).

    - 헤더에 없는 열은 빈 문자열로 채운다(나중에 열이 추가돼도 옛 파일을 읽을 수 있게).
    - 앞에 BOM이 붙은 파일(엑셀의 'CSV UTF-8' 저장)도 읽는다(utf-8-sig). 쓰기는 항상 BOM 없이 한다.
    - required 열이 헤더에 없으면 모든 행을 손상으로 보고 아무 행도 돌려주지 않는다
      (예: user_id 열이 없는데 빈 user_id로 읽고 다시 써서 계정 연결이 끊기는 것을 막음).
    """
    result = CsvReadResult(path=path)
    if not path.exists():
        return result
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                return result
            result.header = list(header)
            missing = [c for c in required if c not in header]
            if missing:
                result.corrupt_rows = max(1, sum(1 for values in reader if values))
                result.unreadable = True
                log.warning("CSV 필수 열 없음 %s: %s", path.name, ", ".join(missing))
                reader = iter(())
            for values in reader:
                if not values:
                    continue
                if len(values) != len(header):
                    result.corrupt_rows += 1
                    result.rejected.append(values)
                    continue
                record = dict(zip(header, values))
                result.rows.append({k: record.get(k, "") for k in fieldnames})
    except (UnicodeDecodeError, csv.Error) as exc:
        log.warning("CSV 읽기 실패 %s: %s", path.name, exc)
        result.corrupt_rows += 1
        result.unreadable = True
    if result.corrupt_rows:
        signature = None if result.unreadable else rejected_signature(result.rejected)
        result.backup_path = backup_damaged(path, signature)
        log.warning("손상된 행 %d개를 건너뜀: %s (백업 %s)", result.corrupt_rows, path.name, result.backup_path.name)
    return result


def rewrite_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, str]],
    *,
    source: CsvReadResult,
) -> None:
    """읽은 결과(source)를 바탕으로 파일 전체를 다시 쓴다. 호출하는 쪽이 잠금을 잡고 있어야 한다.

    - 열 개수가 맞지 않아 건너뛴 행(source.rejected)은 원래 값 그대로 뒤에 붙여 쓴다. 공용 파일
      (users.csv, personas.csv)의 행 하나가 깨졌다고 다른 사용자의 저장·가입까지 막지 않고, 깨진 행도 지우지 않는다.
    - 파일 전체를 읽지 못했으면(source.unreadable) 다시 쓰면 내용이 사라지므로 DamagedFile(쓰지 않음).
      원본 백업은 read_csv가 이미 만들었다.
    """
    if source.unreadable:
        raise DamagedFile(path.name)
    if source.rejected and len(source.header) != len(fieldnames):
        # 옛 헤더(예: avatar_anchor 열이 없던 personas.csv)와 열 수가 다르면, 새 헤더로 다시 쓰는 순간
        # 열 수가 우연히 맞는 손상 행이 정상 행으로 되살아나 남의 user_id로 읽힐 수 있다. 쓰지 않는다.
        raise DamagedFile(path.name)

    def write(f) -> None:  # type: ignore[no-untyped-def]
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), quoting=csv.QUOTE_ALL, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
        csv.writer(f, quoting=csv.QUOTE_ALL).writerows(source.rejected)

    _write_temp_then_replace(path, write)


MESSAGE_FIELDS = ["message_id", "request_id", "created_at", "role", "content", "status", "model"]


class MessageStore:
    """사용자별 messages.csv (기획서 6.4). 모든 메서드는 user_id를 인자로 받는다."""

    def __init__(self, paths, lock_timeout_sec: float) -> None:  # type: ignore[no-untyped-def]
        self._paths = paths
        self._timeout = lock_timeout_sec

    def path(self, user_id: str) -> Path:
        return self._paths.messages_csv(user_id)

    def load(self, user_id: str) -> CsvReadResult:
        # 잠금 안에서 읽는다: 다른 탭이 이어쓰는 중인 반쪽 행을 손상으로 오인하지 않고, 손상 백업도 잠금 안에서 만든다.
        with locked(self._paths.user_lock("messages", user_id), self._timeout):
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
            current = read_csv(path, MESSAGE_FIELDS) if path.exists() else None
            if current is None or (not current.rows and not current.corrupt_rows):
                return "empty"
            backup = path.with_name(f"messages.{timestamp_slug()}.csv.bak")
            _replace(path, backup)
            atomic_write_csv(path, MESSAGE_FIELDS, [])
        return "done"
