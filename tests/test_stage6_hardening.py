"""6단계 전체 보안 재검토에서 고친 항목의 회귀 테스트(tmp_path만 사용)."""
from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from persona_bot.auth import AuthService, verify_password
from persona_bot.config import AppConfig
from persona_bot.memory import is_sensitive, make_store, mask_input
from persona_bot.paths import Paths
from persona_bot.persona import DEFAULT_PERSONA, PERSONA_FIELDS, PersonaStore
from persona_bot.storage import DamagedFile, StorageError, StorageLockTimeout, read_csv

BOM = b"\xef\xbb\xbf"


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _png_bytes(color: tuple[int, int, int] = (200, 120, 80)) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def _add_bom(path: Path) -> None:
    path.write_bytes(BOM + path.read_bytes())


# ── BOM(엑셀 'CSV UTF-8' 저장)에도 계정 연결이 끊기지 않음 ──────────────


def test_users_csv_with_bom_login_keeps_user_ids(auth: AuthService, paths: Paths) -> None:
    alice = auth.signup("alice1", "password123", "password123")
    bob = auth.signup("bobby1", "password123", "password123")
    _add_bom(paths.users_csv)
    user = auth.login("alice1", "password123")
    assert user.user_id == alice.user_id
    raw = paths.users_csv.read_bytes()
    assert not raw.startswith(BOM)  # 다시 쓸 때는 BOM 없이
    assert {r["user_id"] for r in _rows(paths.users_csv)} == {alice.user_id, bob.user_id}
    assert auth.signup("carol1", "password123", "password123")  # 가입도 정상


def test_personas_csv_with_bom_is_read(auth: AuthService, paths: Paths, cfg: AppConfig) -> None:
    uid = auth.signup("alice1", "password123", "password123").user_id
    store = PersonaStore(paths, cfg.storage.lock_timeout_sec)
    store.save(uid, DEFAULT_PERSONA)
    _add_bom(paths.personas_csv)
    assert store.get(uid) is not None
    store.set_avatar(uid, "default")
    assert _rows(paths.personas_csv)[0]["user_id"] == uid


# ── 필수 열이 없거나 손상 행이 있는 파일은 통째로 다시 쓰지 않음 ─────────


def test_missing_required_column_is_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "users.csv"
    path.write_text('"id","username"\n"x","alice1"\n', encoding="utf-8")
    result = read_csv(path, ["user_id", "username"], required=("user_id",))
    assert result.rows == [] and result.corrupt_rows == 1 and result.backup_path is not None


def test_signup_works_and_keeps_damaged_row(auth: AuthService, paths: Paths) -> None:
    """공용 users.csv에 깨진 행이 하나 있어도 다른 사람의 가입은 되고, 깨진 행은 원문 그대로 남는다."""
    auth.signup("alice1", "password123", "password123")
    with paths.users_csv.open("a", encoding="utf-8") as f:
        f.write('"깨진 행"\n')  # 열 개수가 다른 행
    bob = auth.signup("bobby1", "password123", "password123")
    assert '"깨진 행"' in paths.users_csv.read_text(encoding="utf-8")
    assert {r["username"] for r in _rows(paths.users_csv) if r.get("password_hash")} == {"alice1", "bobby1"}
    assert auth.login("bobby1", "password123").user_id == bob.user_id
    assert auth.login("alice1", "password123")
    # 같은 손상에 대해 백업은 한 번만(가입·로그인으로 파일이 여러 번 다시 쓰여도)
    assert len(list(paths.users_csv.parent.glob("users.csv.corrupt-*"))) == 1


def test_signup_refused_when_users_csv_unreadable(auth: AuthService, paths: Paths) -> None:
    """필수 열이 없어 파일 전체를 믿을 수 없으면 다시 쓰지 않는다(쓰면 계정이 사라짐)."""
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.users_csv.write_text('"id","username"\n"x","alice1"\n', encoding="utf-8")
    before = paths.users_csv.read_bytes()
    with pytest.raises(DamagedFile) as info:
        auth.signup("bobby1", "password123", "password123")
    assert isinstance(info.value, StorageError) and "백업" in info.value.user_message
    assert paths.users_csv.read_bytes() == before
    assert list(paths.users_csv.parent.glob("users.csv.corrupt-*"))


def test_login_when_own_row_damaged_is_not_wrong_password(auth: AuthService, paths: Paths) -> None:
    """내 행이 깨져 건너뛰어졌으면 '비밀번호 틀림'·잠금 대신 손상 안내를 보인다."""
    auth.signup("alice1", "password123", "password123")
    with paths.users_csv.open("a", encoding="utf-8") as f:
        f.write('"x","carol1","pbkdf2_sha256$1$a$b"\n')  # carol1의 행이 열 부족으로 손상
    for _ in range(10):
        with pytest.raises(DamagedFile):
            auth.login("carol1", "password123")
    assert auth.login("alice1", "password123")


def test_login_with_invalid_user_id_is_refused_without_rewrite(auth: AuthService, paths: Paths) -> None:
    auth.signup("alice1", "password123", "password123")
    text = paths.users_csv.read_text(encoding="utf-8")
    uid = _rows(paths.users_csv)[0]["user_id"]
    paths.users_csv.write_text(text.replace(uid, "../../etc"), encoding="utf-8")
    before = paths.users_csv.read_bytes()
    with pytest.raises(DamagedFile):
        auth.login("alice1", "password123")
    assert paths.users_csv.read_bytes() == before


def test_persona_save_works_when_other_row_damaged(auth: AuthService, paths: Paths, cfg: AppConfig) -> None:
    a = auth.signup("alice1", "password123", "password123").user_id
    b = auth.signup("bobby1", "password123", "password123").user_id
    store = PersonaStore(paths, cfg.storage.lock_timeout_sec)
    store.save(a, DEFAULT_PERSONA)
    store.save(b, DEFAULT_PERSONA)
    with paths.personas_csv.open("a", encoding="utf-8") as f:
        f.write('"깨진","행"\n')
    store.save(a, replace(DEFAULT_PERSONA, bot_name="미소"))
    assert store.set_avatar(b, "custom")
    text = paths.personas_csv.read_text(encoding="utf-8")
    assert '"깨진","행"' in text  # 깨진 행은 지우지 않는다
    assert store.get(a).bot_name == "미소" and store.get(b).avatar == "custom"
    assert len(list(paths.personas_csv.parent.glob("personas.csv.corrupt-*"))) == 1


def test_avatar_upload_rolls_back_file_when_persona_update_fails(
    auth: AuthService, paths: Paths, cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persona_bot.avatar import AvatarService, AvatarStore

    uid = auth.signup("alice1", "password123", "password123").user_id
    personas = PersonaStore(paths, cfg.storage.lock_timeout_sec)
    personas.save(uid, DEFAULT_PERSONA)
    store = AvatarStore(paths, cfg.storage.lock_timeout_sec)
    svc = AvatarService(cfg.avatar, store, personas)

    def fail(*_a: object, **_k: object) -> bool:
        raise DamagedFile("personas.csv")

    monkeypatch.setattr(personas, "set_avatar", fail)
    with pytest.raises(DamagedFile):
        svc.upload(uid, "me.png", _png_bytes())
    assert store.read(uid) is None  # 'default'인데 avatar.png만 남지 않음

    monkeypatch.undo()
    assert svc.upload(uid, "me.png", _png_bytes())
    previous = store.read(uid)
    monkeypatch.setattr(personas, "set_avatar", fail)
    with pytest.raises(DamagedFile):
        svc.upload(uid, "other.png", _png_bytes((10, 200, 30)))
    assert store.read(uid) == previous  # 이전에 올린 이미지는 그대로


def test_persona_header_without_user_id_not_rewritten(paths: Paths, cfg: AppConfig) -> None:
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    header = ",".join(f'"{f}"' for f in PERSONA_FIELDS if f != "user_id")
    paths.personas_csv.write_text(header + '\n"하람","neutral","20s","","haeyo","default","",""\n', encoding="utf-8")
    store = PersonaStore(paths, cfg.storage.lock_timeout_sec)
    with pytest.raises(DamagedFile):
        store.save("a" * 32, DEFAULT_PERSONA)


def test_storage_errors_share_user_message() -> None:
    assert issubclass(StorageLockTimeout, StorageError) and issubclass(DamagedFile, StorageError)
    assert StorageLockTimeout("x").user_message == "저장이 잠시 지연되고 있어요. 다시 시도해 주세요."


# ── 해시 반복 수가 잘못된 값이어도 예외 없이 실패 ─────────────────────


@pytest.mark.parametrize("iterations", ["0", "-5", "9" * 400])
def test_verify_password_bad_iterations_is_false(iterations: str) -> None:
    assert verify_password("pw", f"pbkdf2_sha256${iterations}$c2FsdA==$aGFzaA==") is False


# ── 민감정보 2중 방어 보강(L1) ─────────────────────────────────────


@pytest.mark.parametrize(
    "item",
    [
        "- 와이파이 암호: abcd1234",
        "- 사는 곳: 역삼동 123-45",
        "- ADHD 진단을 받음",
        "- 땅콩 알레르기가 있음",
        "- 임신 중임",
        "- 휴대폰 비밀 코드는 0000임",
    ],
)
def test_new_sensitive_items_detected(item: str) -> None:
    assert is_sensitive(item)


def test_mask_input_hides_wifi_password() -> None:
    masked = mask_input("우리집 와이파이 암호는 abcd1234야")
    assert "abcd1234" not in masked and "[가림]" in masked


# ── memory.md가 깨진 채로 덮이면 깨진 원본을 따로 남김(L8) ─────────────


def test_corrupt_memory_original_kept_on_write(cfg: AppConfig, paths: Paths) -> None:
    uid = "c" * 32
    paths.ensure_user_dir(uid)
    store = make_store(cfg, paths)
    store.ensure(uid)
    path = paths.user_dir(uid) / "memory.md"
    path.write_text("이건 기억 형식이 아님", encoding="utf-8")
    store.write(uid, store.read(uid))  # 깨진 파일은 빈 기억으로 읽혀 저장된다
    kept = list(path.parent.glob("memory.md.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "이건 기억 형식이 아님"
    store.write(uid, store.read(uid))  # 두 번째 저장에서 .bak이 바뀌어도 깨진 원본은 남아 있음
    assert kept[0].exists()


# ── 화면: 손상 파일이면 기본 오류 화면 대신 안내 문구 ───────────────────


def test_ui_signup_with_damaged_users_csv_shows_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    text = (root / "config.toml").read_text(encoding="utf-8")
    text = text.replace('provider = "ollama"', 'provider = "fake"', 1)
    text = text.replace('data_dir = "data"', f'data_dir = "{data.as_posix()}"', 1)
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("PERSONA_CONFIG", str(tmp_path / "config.toml"))
    data.mkdir(parents=True)
    # 필수 열(user_id)이 없어 파일 전체를 읽을 수 없는 경우: 가입을 거부하고 안내한다.
    (data / "users.csv").write_text('"id","username","password_hash"\n"x","alice1","h"\n', encoding="utf-8")
    at = AppTest.from_file(str(root / "app.py"), default_timeout=60)
    at.run()
    at.text_input(key="signup_username").input("newbie1")
    at.text_input(key="signup_password").input("password123")
    at.text_input(key="signup_confirm").input("password123")
    next(b for b in at.button if b.label == "가입하기").click().run()
    assert not at.exception
    assert any("손상" in e.value for e in at.error)
    assert "user_id" not in at.session_state


# ── 재검토 낮음 항목 ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "item",
    ["- 진단평가 준비 중", "- 장애물 달리기 좋아함", "- 장애인 봉사활동 함", "- 생리학 공부 중",
     "- 암호화폐 투자에 관심 있음", "- 방탈출 비밀 코드 찾기 좋아함", "- 동생 1명 있음", "- 을지로 3가 회사 다님",
     "- 좋아하는 숫자가 7", "- 주말 운동 3", "- 장애인 복지관에서 일함"],
)
def test_ordinary_items_not_flagged(item: str) -> None:
    assert not is_sensitive(item)


def test_mask_input_keeps_ordinary_words() -> None:
    assert mask_input("암호화폐 공부 중") == "암호화폐 공부 중"
    assert mask_input("방탈출 비밀 코드 찾기") == "방탈출 비밀 코드 찾기"
    assert "0000" not in mask_input("비밀 코드는 0000이야")


def test_memory_with_bom_is_read(cfg: AppConfig, paths: Paths) -> None:
    uid = "d" * 32
    paths.ensure_user_dir(uid)
    store = make_store(cfg, paths)
    store.ensure(uid)
    path = paths.user_dir(uid) / "memory.md"
    text = path.read_text(encoding="utf-8").replace("## 사용자 정보\n", "## 사용자 정보\n- 이름: 서연\n", 1)
    path.write_bytes(BOM + text.encode("utf-8"))
    assert "서연" in store.read(uid).render()


def test_memory_not_utf8_reads_empty_and_keeps_original(cfg: AppConfig, paths: Paths) -> None:
    uid = "e" * 32
    paths.ensure_user_dir(uid)
    store = make_store(cfg, paths)
    path = paths.user_dir(uid) / "memory.md"
    raw = "# 기억\n- 이름: 서연".encode("cp949")
    path.write_bytes(raw)
    doc = store.read(uid)  # 예외 없이 빈 기억
    store.write(uid, doc)
    kept = list(path.parent.glob("memory.md.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_bytes() == raw


def test_archive_allows_fully_corrupt_messages(paths: Paths, cfg: AppConfig) -> None:
    from persona_bot.storage import MessageStore

    uid = "f" * 32
    paths.ensure_user_dir(uid)
    path = paths.messages_csv(uid)
    path.write_text('"message_id","request_id"\n"깨진"\n', encoding="utf-8")
    store = MessageStore(paths, cfg.storage.lock_timeout_sec)
    assert store.archive(uid) == "done"
    assert list(path.parent.glob("messages.*.csv.bak"))


def test_login_when_users_csv_unreadable_shows_damaged(auth: AuthService, paths: Paths) -> None:
    auth.signup("alice1", "password123", "password123")
    paths.users_csv.write_text('"id","name"\n"x","alice1"\n', encoding="utf-8")
    with pytest.raises(DamagedFile):
        auth.login("alice1", "password123")


# ── 6단계 전체 검수 후속 수정 ─────────────────────────────────────────


@pytest.mark.parametrize("item", ["- 장애인 등록을 했다", "- 역삼동 123-4에 삶", "- 역삼동 12에 삶", "- 종로3가 12 거주"])
def test_followup_sensitive_items_detected(item: str) -> None:
    assert is_sensitive(item)


def test_verify_password_rejects_weak_short_salt_and_huge_hashes() -> None:
    import base64
    import hashlib

    def make(iterations: int, salt: bytes) -> str:
        digest = hashlib.pbkdf2_hmac("sha256", b"pw", salt, iterations)
        return f"pbkdf2_sha256${iterations}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"

    weak = make(1000, b"s" * 16)
    assert verify_password("pw", weak) is False  # 운영 기준(600,000) 미만
    assert verify_password("pw", weak, min_iterations=1000) is True  # 테스트 전용 설정(D-6)
    assert verify_password("pw", make(1000, b"s" * 8), min_iterations=1000) is False  # salt 8바이트
    huge = "pbkdf2_sha256$2000000000$" + base64.b64encode(b"s" * 16).decode() + "$aGFzaA=="
    assert verify_password("pw", huge) is False  # 계산하지 않고 바로 거부


def test_login_tracker_ignores_malformed_usernames() -> None:
    from persona_bot.auth import LoginAttemptTracker

    tracker = LoginAttemptTracker(max_failed=3, lockout_sec=60)
    for i in range(500):
        tracker.record_failure(f"BAD NAME {i} " + "x" * 1000)
    assert tracker._failures == {}  # 형식이 틀린 아이디는 세지 않음
    for _ in range(3):
        tracker.record_failure("alice1")
    assert tracker.remaining_lock_sec("alice1") > 0


def test_config_rejects_too_many_iterations(tmp_path: Path) -> None:
    import tomllib

    from persona_bot.config import ConfigError, parse_config

    root = Path(__file__).resolve().parents[1]
    raw = tomllib.loads((root / "config.toml").read_text(encoding="utf-8"))
    raw["auth"]["pbkdf2_iterations"] = 60_000_000
    with pytest.raises(ConfigError):
        parse_config(raw, root, env={})


def test_login_with_invalid_user_id_leaves_backup(auth: AuthService, paths: Paths) -> None:
    auth.signup("alice1", "password123", "password123")
    uid = _rows(paths.users_csv)[0]["user_id"]
    paths.users_csv.write_text(paths.users_csv.read_text(encoding="utf-8").replace(uid, "abc"), encoding="utf-8")
    with pytest.raises(DamagedFile):
        auth.login("alice1", "password123")
    assert list(paths.users_csv.parent.glob("users.csv.corrupt-*"))  # 안내 문구의 '백업'이 실제로 있음


def test_rows_with_invalid_user_id_are_kept_on_rewrite(auth: AuthService, paths: Paths) -> None:
    auth.signup("alice1", "password123", "password123")
    with paths.users_csv.open("a", encoding="utf-8") as f:
        f.write('"abc","olduser","pbkdf2_sha256$600000$a$b","",""\n')
    auth.signup("bobby1", "password123", "password123")
    assert {r["username"] for r in _rows(paths.users_csv)} == {"alice1", "olduser", "bobby1"}


def test_message_load_takes_user_lock(paths: Paths, cfg: AppConfig) -> None:
    from persona_bot.storage import MessageStore, StorageLockTimeout, locked

    uid = "e" * 32
    paths.ensure_user_dir(uid)
    store = MessageStore(paths, 0.2)
    with locked(paths.user_lock("messages", uid), 1):
        with pytest.raises(StorageLockTimeout):
            store.load(uid)  # 이어쓰기 중에는 반쪽 행을 읽지 않고 기다린다
    assert store.load(uid).rows == []


def test_login_failure_clears_password_from_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parents[1]
    data = tmp_path / "data"
    text = (root / "config.toml").read_text(encoding="utf-8")
    text = text.replace('provider = "ollama"', 'provider = "fake"', 1)
    text = text.replace('data_dir = "data"', f'data_dir = "{data.as_posix()}"', 1)
    (tmp_path / "config.toml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("PERSONA_CONFIG", str(tmp_path / "config.toml"))
    at = AppTest.from_file(str(root / "app.py"), default_timeout=60)
    at.run()
    at.text_input(key="login_username").input("nobody1")
    at.text_input(key="login_password").input("secret-pass-123")
    next(b for b in at.button if b.label == "로그인").click().run()
    assert not at.exception
    assert any("올바르지 않습니다" in e.value for e in at.error)
    # 실패해 로그인 화면에 머물러도 평문 비밀번호가 session_state에 남지 않는다
    assert "login_password" not in at.session_state or at.session_state["login_password"] != "secret-pass-123"


# ── 보안 재검토(깨진 행 보존 방식) 후속 ───────────────────────────────


def test_old_header_with_rejected_row_is_not_resurrected(auth: AuthService, paths: Paths, cfg: AppConfig) -> None:
    """M1: 열이 하나 적던 옛 personas.csv의 손상 행이 새 헤더로 다시 쓰이며 정상 행이 되지 않는다."""
    a = auth.signup("alice1", "password123", "password123").user_id
    b = auth.signup("bobby1", "password123", "password123").user_id
    legacy = [f for f in PERSONA_FIELDS if f != "avatar_anchor"]
    row = '"' + b + '","하람","neutral","20s","","haeyo","default",""'
    injected = '"' + a + '","주입봇","neutral","20s","","haeyo","default","","x"'  # 새 헤더 길이(9열)와 같은 손상 행
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.personas_csv.write_text(",".join(f'"{f}"' for f in legacy) + "\n" + row + "\n" + injected + "\n", encoding="utf-8")
    store = PersonaStore(paths, cfg.storage.lock_timeout_sec)
    with pytest.raises(DamagedFile):
        store.save(b, DEFAULT_PERSONA)
    assert store.get(a) is None  # 주입된 행이 alice의 페르소나가 되지 않음


def test_legacy_header_without_damage_still_upgrades(auth: AuthService, paths: Paths, cfg: AppConfig) -> None:
    b = auth.signup("bobby1", "password123", "password123").user_id
    legacy = [f for f in PERSONA_FIELDS if f != "avatar_anchor"]
    paths.personas_csv.write_text(
        ",".join(f'"{f}"' for f in legacy) + '\n"' + b + '","하람","neutral","20s","","haeyo","default",""\n', encoding="utf-8"
    )
    store = PersonaStore(paths, cfg.storage.lock_timeout_sec)
    store.save(b, DEFAULT_PERSONA)
    assert paths.personas_csv.read_text(encoding="utf-8").splitlines()[0].endswith('"avatar_anchor"')


def test_signup_cannot_take_username_of_damaged_row(auth: AuthService, paths: Paths) -> None:
    """M2: 손상돼 건너뛴 계정 행의 아이디로는 새로 가입할 수 없다."""
    from persona_bot.auth import AuthError

    auth.signup("bobby1", "password123", "password123")
    with paths.users_csv.open("a", encoding="utf-8") as f:
        f.write('"' + "c" * 32 + '","alice1","pbkdf2_sha256$600000$a$b"\n')  # alice1 행이 열 부족으로 손상
    with pytest.raises(AuthError, match="이미 사용 중"):
        auth.signup("alice1", "password123", "password123")
    assert auth.signup("carol1", "password123", "password123")  # 다른 아이디는 가입됨


def test_other_damaged_row_does_not_reveal_unknown_username(auth: AuthService, paths: Paths) -> None:
    """M3: 남의 행만 손상됐으면 없는 아이디도 '비밀번호 틀림'과 같은 문구로 답한다."""
    from persona_bot.auth import LOGIN_FAILED_MESSAGE, AuthError

    auth.signup("alice1", "password123", "password123")
    with paths.users_csv.open("a", encoding="utf-8") as f:
        f.write('"깨진 행"\n')
    for name in ("alice1", "nobody1"):
        with pytest.raises(AuthError) as info:
            auth.login(name, "wrong-password")
        assert str(info.value) == LOGIN_FAILED_MESSAGE


def test_invalid_user_id_login_does_not_pile_up_backups(auth: AuthService, paths: Paths) -> None:
    """L1: 다른 사람이 로그인해 파일이 바뀌어도 같은 손상에 대한 백업은 하나."""
    auth.signup("alice1", "password123", "password123")
    auth.signup("bobby1", "password123", "password123")
    rows = _rows(paths.users_csv)
    text = paths.users_csv.read_text(encoding="utf-8").replace(rows[0]["user_id"], "abc")
    paths.users_csv.write_text(text, encoding="utf-8")
    for _ in range(3):
        with pytest.raises(DamagedFile):
            auth.login("alice1", "password123")
        auth.login("bobby1", "password123")  # last_login_at이 바뀌어 파일 전체 내용이 달라짐
    assert len(list(paths.users_csv.parent.glob("users.csv.corrupt-*"))) == 1


def test_avatar_rollback_does_not_overwrite_newer_upload(paths: Paths, cfg: AppConfig) -> None:
    """L4: 되돌리기 전에 다른 탭이 새 이미지를 올렸으면 그 이미지를 덮지 않는다."""
    from persona_bot.avatar import AvatarStore

    uid = "d" * 32
    store = AvatarStore(paths, cfg.storage.lock_timeout_sec)
    store.save(uid, b"mine")
    store.save(uid, b"other-tab")
    store.restore_if_unchanged(uid, expected=b"mine", previous=None)
    assert store.read(uid) == b"other-tab"
    store.restore_if_unchanged(uid, expected=b"other-tab", previous=b"old")
    assert store.read(uid) == b"old"
