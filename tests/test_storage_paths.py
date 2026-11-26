from __future__ import annotations

import threading
from pathlib import Path

import pytest

from persona_bot.paths import InvalidUserId, Paths
from persona_bot.storage import (
    MESSAGE_FIELDS,
    LockBusy,
    StorageLockTimeout,
    append_csv_row,
    atomic_write_csv,
    locked,
    read_csv,
    try_locked,
)

TRICKY = [
    "쉼표, 가 들어간 문장",
    '따옴표 "인용" 문장',
    "줄바꿈\n두 줄\r\n세 줄",
    "",
    "=SUM(A1) 수식처럼 보이는 글",
]


def _row(i: int, content: str) -> dict[str, str]:
    return {"message_id": f"m{i}", "request_id": f"r{i}", "created_at": "2026-11-25T10:00:00.000+09:00",
            "role": "user", "content": content, "status": "ok", "model": ""}


def test_csv_roundtrip_with_tricky_content(tmp_path: Path) -> None:
    path = tmp_path / "messages.csv"
    for i, text in enumerate(TRICKY):
        append_csv_row(path, MESSAGE_FIELDS, _row(i, text))
    result = read_csv(path, MESSAGE_FIELDS)
    assert [r["content"] for r in result.rows] == TRICKY
    assert result.corrupt_rows == 0
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")  # BOM 없음
    assert raw.startswith(b'"message_id"')  # QUOTE_ALL


def test_atomic_write_leaves_no_temp_files(tmp_path: Path) -> None:
    path = tmp_path / "users.csv"
    atomic_write_csv(path, ["a", "b"], [{"a": "1", "b": "2"}])
    atomic_write_csv(path, ["a", "b"], [{"a": "3", "b": "4"}])
    assert read_csv(path, ["a", "b"]).rows == [{"a": "3", "b": "4"}]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["users.csv"]


def test_corrupt_rows_skipped_and_backed_up_once(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text('"a","b"\n"1","2"\n"broken"\n"3","4"\n', encoding="utf-8")
    first = read_csv(path, ["a", "b"])
    assert first.rows == [{"a": "1", "b": "2"}, {"a": "3", "b": "4"}]
    assert first.corrupt_rows == 1 and first.backup_path and first.backup_path.exists()
    second = read_csv(path, ["a", "b"])
    assert second.backup_path == first.backup_path  # 매번 새 백업을 만들지 않음
    assert len(list(tmp_path.glob("x.csv.corrupt-*"))) == 1


def test_missing_columns_read_as_empty(tmp_path: Path) -> None:
    path = tmp_path / "old.csv"
    path.write_text('"a"\n"1"\n', encoding="utf-8")
    assert read_csv(path, ["a", "new_col"]).rows == [{"a": "1", "new_col": ""}]


def test_lock_timeout_and_busy(tmp_path: Path) -> None:
    lock_path = tmp_path / "locks" / "t.lock"
    holding = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with locked(lock_path, timeout=5):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    holding.wait(5)
    try:
        with pytest.raises(StorageLockTimeout):
            with locked(lock_path, timeout=0.2):
                pass
        with pytest.raises(LockBusy):
            with try_locked(lock_path):
                pass
    finally:
        release.set()
        t.join()
    with try_locked(lock_path):  # 풀린 뒤에는 바로 잡힘
        pass


@pytest.mark.parametrize("bad", ["../" + "a" * 29, "A" * 32, "a" * 31, "student01", "", "a" * 32 + "/x"])
def test_user_dir_rejects_bad_ids(tmp_path: Path, bad: str) -> None:
    with pytest.raises(InvalidUserId):
        Paths(tmp_path).user_dir(bad)


def test_user_dir_inside_users_root(tmp_path: Path) -> None:
    p = Paths(tmp_path / "data")
    d = p.user_dir("0123456789abcdef" * 2)
    assert d.parent == (tmp_path / "data" / "users").resolve()


def test_lock_name_validation(tmp_path: Path) -> None:
    p = Paths(tmp_path)
    with pytest.raises(ValueError):
        p.lock("../evil")
    assert p.user_lock("gen", "f" * 32).name == f"gen_{'f' * 32}.lock"


def test_resolve_strips_windows_extended_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """동시 생성 중 Windows resolve()가 확장 경로 접두사를 붙여도 범위 검사가 통과해야 한다(2단계 동시성 버그)."""
    from persona_bot import paths as paths_mod

    real_resolve = Path.resolve

    def flaky_resolve(self: Path, strict: bool = False) -> Path:
        result = real_resolve(self, strict)
        if self.name == "a" * 32:
            return Path(r"\\?" + "\\" + str(result))
        return result

    monkeypatch.setattr(Path, "resolve", flaky_resolve)
    p = paths_mod.Paths(tmp_path / "data")
    assert p.user_dir("a" * 32).name == "a" * 32


def test_lock_file_preserved_after_release(tmp_path: Path) -> None:
    lock_path = tmp_path / "locks" / "keep.lock"
    with locked(lock_path, timeout=1):
        pass
    assert lock_path.exists()
