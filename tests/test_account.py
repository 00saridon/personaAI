"""비밀번호 변경·구글 로그인(기획서 0.1 D-29). FakeLLM·tmp_path만 쓰고 실제 구글에 연결하지 않는다."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from persona_bot.auth import USER_FIELDS, AuthError, AuthService
from persona_bot.paths import Paths
from persona_bot.storage import DamagedFile

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
SUB = "109876543210987654321"


def _rows(paths: Paths) -> list[dict[str, str]]:
    with paths.users_csv.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------- 비밀번호 변경 ----------


def test_change_password_then_login_with_new(auth: AuthService) -> None:
    user = auth.signup("student01", "password123", "password123")
    auth.change_password(user.user_id, "password123", "newpass456", "newpass456")
    assert auth.login("student01", "newpass456").user_id == user.user_id
    with pytest.raises(AuthError):
        auth.login("student01", "password123")


def test_change_password_wrong_current(auth: AuthService, paths: Paths) -> None:
    user = auth.signup("student01", "password123", "password123")
    before = _rows(paths)[0]["password_hash"]
    with pytest.raises(AuthError, match="현재 비밀번호"):
        auth.change_password(user.user_id, "wrong-pass", "newpass456", "newpass456")
    assert _rows(paths)[0]["password_hash"] == before


@pytest.mark.parametrize(
    ("new", "confirm", "message"),
    [("short", "short", "8자 이상"), ("newpass456", "different1", "일치하지"), ("password123", "password123", "같아요")],
)
def test_change_password_validation(auth: AuthService, new: str, confirm: str, message: str) -> None:
    user = auth.signup("student01", "password123", "password123")
    with pytest.raises(AuthError, match=message):
        auth.change_password(user.user_id, "password123", new, confirm)


def test_change_password_wrong_current_locks_out(auth: AuthService) -> None:
    user = auth.signup("student01", "password123", "password123")
    for _ in range(5):
        with pytest.raises(AuthError, match="현재 비밀번호"):
            auth.change_password(user.user_id, "wrong-pass", "newpass456", "newpass456")
    # 잠긴 동안에는 맞는 비밀번호로도 바꿀 수 없다(무차별 대입 방지)
    with pytest.raises(AuthError, match="너무 많아요"):
        auth.change_password(user.user_id, "password123", "newpass456", "newpass456")


def test_change_password_keeps_other_users(auth: AuthService, paths: Paths) -> None:
    a = auth.signup("student01", "password123", "password123")
    auth.signup("student02", "password123", "password123")
    other_before = _rows(paths)[1]
    auth.change_password(a.user_id, "password123", "newpass456", "newpass456")
    assert _rows(paths)[1] == other_before
    assert auth.login("student02", "password123")


def test_change_password_not_stored_plain(auth: AuthService, paths: Paths) -> None:
    user = auth.signup("student01", "password123", "password123")
    auth.change_password(user.user_id, "password123", "newpass456", "newpass456")
    text = paths.users_csv.read_text(encoding="utf-8")
    assert "newpass456" not in text
    assert _rows(paths)[0]["password_hash"].startswith("pbkdf2_sha256$")


def test_change_password_concurrent_change_not_overwritten(
    auth: AuthService, paths: Paths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """확인과 저장 사이에 다른 창이 먼저 바꾸면 덮어쓰지 않는다."""
    import persona_bot.auth as auth_mod

    user = auth.signup("student01", "password123", "password123")
    real_hash = auth_mod.hash_password
    calls = {"n": 0}

    def racing_hash(password: str, iterations: int) -> str:
        if calls["n"] == 0:  # 이 창이 새 해시를 계산하는 사이 다른 창이 먼저 바꾼다
            calls["n"] += 1
            monkeypatch.setattr(auth_mod, "hash_password", real_hash)
            auth.change_password(user.user_id, "password123", "otherpass789", "otherpass789")
        return real_hash(password, iterations)

    monkeypatch.setattr(auth_mod, "hash_password", racing_hash)
    with pytest.raises(AuthError, match="먼저 바뀌었어요"):
        auth.change_password(user.user_id, "password123", "newpass456", "newpass456")
    assert auth.login("student01", "otherpass789")


# ---------- 구글 로그인 ----------


def test_google_first_login_creates_account(auth: AuthService, paths: Paths) -> None:
    user = auth.login_google(SUB)
    assert user.google
    assert user.username.startswith("g_")
    row = _rows(paths)[0]
    assert row["google_sub"] == SUB and row["password_hash"] == ""
    assert list(row) == USER_FIELDS
    assert paths.memory_md(user.user_id).exists()


def test_google_second_login_same_account(auth: AuthService) -> None:
    first = auth.login_google(SUB)
    again = auth.login_google(SUB)
    assert again.user_id == first.user_id and again.google
    assert auth.login_google("another-sub-1").user_id != first.user_id


def test_google_account_cannot_password_login(auth: AuthService) -> None:
    user = auth.login_google(SUB)
    for password in ("", "anything123"):
        with pytest.raises(AuthError, match="올바르지 않습니다"):
            auth.login(user.username, password)


def test_google_account_cannot_change_password(auth: AuthService) -> None:
    user = auth.login_google(SUB)
    with pytest.raises(AuthError, match="구글로 가입한"):
        auth.change_password(user.user_id, "", "newpass456", "newpass456")


@pytest.mark.parametrize("sub", ["", "a" * 256, "12 34", "../x", "1,2"])
def test_google_invalid_sub_rejected(auth: AuthService, paths: Paths, sub: str) -> None:
    with pytest.raises(AuthError):
        auth.login_google(sub)
    assert not paths.users_csv.exists()


def test_signup_rejects_google_prefix(auth: AuthService) -> None:
    with pytest.raises(AuthError, match="구글 계정용"):
        auth.signup("g_0123456789ab", "password123", "password123")


def test_google_not_linked_to_existing_username(auth: AuthService) -> None:
    """이메일·아이디로 기존 계정에 자동 연결하지 않는다."""
    local = auth.signup("student01", "password123", "password123")
    assert auth.login_google(SUB).user_id != local.user_id


def test_google_damaged_own_row_not_recreated(auth: AuthService, paths: Paths) -> None:
    """내 행이 손상돼 안 보이면 새 계정을 만들지 않는다(이전 대화와 끊기지 않게)."""
    paths.users_csv.parent.mkdir(parents=True, exist_ok=True)
    header = ",".join(f'"{c}"' for c in USER_FIELDS)
    paths.users_csv.write_text(header + "\n" + f'"0123","g_abc","{SUB}"' + "\n", encoding="utf-8")
    with pytest.raises(DamagedFile):
        auth.login_google(SUB)
    assert paths.users_csv.read_text(encoding="utf-8").count(SUB) == 1  # 새 행을 만들지 않음


def test_legacy_users_csv_without_google_column(auth: AuthService, paths: Paths) -> None:
    """google_sub 열이 없던 파일도 그대로 로그인되고, 다음 저장 때 열이 붙는다."""
    auth.signup("student01", "password123", "password123")
    rows = _rows(paths)
    legacy = [f for f in USER_FIELDS if f != "google_sub"]
    with paths.users_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=legacy, quoting=csv.QUOTE_ALL, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    user = auth.login("student01", "password123")
    assert not user.google
    assert list(_rows(paths)[0]) == USER_FIELDS


# ---------- 화면 ----------


@pytest.fixture
def app_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    text = (ROOT / "config.toml").read_text(encoding="utf-8")
    text = text.replace('provider = "ollama"', 'provider = "fake"', 1)
    text = text.replace('data_dir = "data"', f'data_dir = "{(tmp_path / "data").as_posix()}"', 1)
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("PERSONA_CONFIG", str(path))
    return path


def _signed_in() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.text_input(key="signup_username").input("student01")
    at.text_input(key="signup_password").input("password123")
    at.text_input(key="signup_confirm").input("password123")
    next(b for b in at.button if b.label == "가입하기").click().run()
    assert not at.exception and "user_id" in at.session_state
    return at


def _change(at: AppTest, current: str, new: str, confirm: str) -> None:
    at.text_input(key="pw_current").input(current)
    at.text_input(key="pw_new").input(new)
    at.text_input(key="pw_confirm").input(confirm)
    next(b for b in at.button if b.label == "비밀번호 바꾸기").click().run()
    assert not at.exception


def test_ui_password_change_success(app_config: Path) -> None:
    at = _signed_in()
    _change(at, "password123", "newpass456", "newpass456")
    assert any("비밀번호를 바꿨어요" in s.value for s in at.success)
    for key in ("pw_current", "pw_new", "pw_confirm"):
        assert key not in at.session_state or not at.session_state[key]


def test_ui_password_change_wrong_current(app_config: Path) -> None:
    at = _signed_in()
    _change(at, "wrong-pass", "newpass456", "newpass456")
    assert any("현재 비밀번호" in e.value for e in at.error)
    for key in ("pw_current", "pw_new", "pw_confirm"):
        assert key not in at.session_state or not at.session_state[key]


def test_ui_google_not_configured_shows_hint(app_config: Path) -> None:
    at = AppTest.from_file(APP, default_timeout=60)
    # 내용이 있는 secrets를 주면 실제 .streamlit/secrets.toml 대신 이것만 쓴다(PC에 설정이 있어도 같은 결과).
    at.secrets["unrelated"] = "x"
    at.run()
    assert not at.exception
    assert any("구글 로그인은 아직 설정되지 않았어요" in c.value for c in at.caption)
    assert not any(b.label == "구글로 로그인" for b in at.button)


def test_ui_google_button_when_configured(app_config: Path) -> None:
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["auth"] = {
        "redirect_uri": "http://localhost:8501/oauth2callback",
        "cookie_secret": "test-secret",
        "google": {
            "client_id": "id.apps.googleusercontent.com",
            "client_secret": "secret",
            "server_metadata_url": "https://accounts.google.com/.well-known/openid-configuration",
        },
    }
    at.run()
    assert not at.exception
    assert any(b.label == "구글로 로그인" for b in at.button)


def test_ui_google_disabled_by_config(app_config: Path) -> None:
    text = app_config.read_text(encoding="utf-8")
    assert "google_login = true" in text
    app_config.write_text(text.replace("google_login = true", "google_login = false", 1), encoding="utf-8")
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not any("구글" in c.value for c in at.caption)
    assert not any("구글" in b.label for b in at.button)
