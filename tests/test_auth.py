from __future__ import annotations

import base64
import csv
import threading

import pytest

from persona_bot.auth import (
    LOGIN_FAILED_MESSAGE,
    AuthError,
    AuthService,
    LoginAttemptTracker,
    hash_password,
    verify_password,
)


def test_hash_roundtrip_and_format_with_real_iterations() -> None:
    stored = hash_password("비밀번호123!", 600_000)
    algo, iterations, salt_b64, _hash_b64 = stored.split("$")
    assert (algo, iterations) == ("pbkdf2_sha256", "600000")
    assert len(base64.b64decode(salt_b64)) == 16
    assert verify_password("비밀번호123!", stored)
    assert not verify_password("비밀번호123?", stored)


def test_salt_is_random() -> None:
    a, b = hash_password("same-password", 1000), hash_password("same-password", 1000)
    assert a != b
    assert a.split("$")[2] != b.split("$")[2]


@pytest.mark.parametrize("bad", ["", "plain", "md5$1$a$b", "pbkdf2_sha256$x$y$z", "pbkdf2_sha256$1000$!!$??"])
def test_verify_rejects_malformed_hash(bad: str) -> None:
    assert verify_password("anything", bad) is False


def test_signup_login_and_no_plaintext(auth: AuthService, paths) -> None:  # type: ignore[no-untyped-def]
    user = auth.signup("student01", "password123", "password123")
    assert len(user.user_id) == 32
    assert auth.login("student01", "password123") == user
    assert "password123" not in paths.users_csv.read_text(encoding="utf-8")
    with paths.users_csv.open(encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["password_hash"].startswith("pbkdf2_sha256$")
    assert paths.user_dir(user.user_id).is_dir()


@pytest.mark.parametrize("username", ["abc", "Student01", "학생01", "a" * 21, "user-01", "../etc"])
def test_username_rules(auth: AuthService, username: str) -> None:
    with pytest.raises(AuthError, match="아이디"):
        auth.signup(username, "password123", "password123")


def test_password_rules(auth: AuthService) -> None:
    with pytest.raises(AuthError, match="8자"):
        auth.signup("student01", "short", "short")
    with pytest.raises(AuthError, match="일치"):
        auth.signup("student01", "password123", "password124")


def test_duplicate_username(auth: AuthService) -> None:
    auth.signup("student01", "password123", "password123")
    with pytest.raises(AuthError, match="이미 사용"):
        auth.signup("student01", "password456", "password456")


def test_login_failure_message_is_uniform(auth: AuthService) -> None:
    auth.signup("student01", "password123", "password123")
    with pytest.raises(AuthError) as wrong_pw:
        auth.login("student01", "wrongpass1")
    with pytest.raises(AuthError) as no_user:
        auth.login("nobody_here", "password123")
    assert str(wrong_pw.value) == str(no_user.value) == LOGIN_FAILED_MESSAGE


def test_lockout_after_five_failures(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    now = [1000.0]
    tracker = LoginAttemptTracker(5, 60, clock=lambda: now[0])
    auth = AuthService(cfg, paths, tracker)
    auth.signup("student01", "password123", "password123")
    for _ in range(5):
        with pytest.raises(AuthError, match="올바르지"):
            auth.login("student01", "wrongpass1")
    with pytest.raises(AuthError, match="초 후"):
        auth.login("student01", "password123")  # 맞는 비밀번호여도 대기 중에는 거부
    now[0] += 61
    assert auth.login("student01", "password123").username == "student01"


def test_concurrent_signup_same_username(auth: AuthService, paths) -> None:  # type: ignore[no-untyped-def]
    barrier = threading.Barrier(10)
    results: list[str] = []

    def worker() -> None:
        barrier.wait()
        try:
            auth.signup("race_user", "password123", "password123")
            results.append("ok")
        except AuthError:
            results.append("dup")

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 1 and results.count("dup") == 9
    with paths.users_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["username"] for r in rows] == ["race_user"]
