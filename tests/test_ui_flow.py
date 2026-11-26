"""Streamlit AppTest로 화면 흐름 확인(FakeLLM, 임시 data_dir)."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from persona_bot.ui.markdown_safe import escape_markdown, neutralize_images


def test_escape_markdown_in_rule_sentences() -> None:
    assert escape_markdown("[a](http://e.kr) **굵게**") == r"\[a\]\(http://e\.kr\) \*\*굵게\*\*"
    assert escape_markdown("안녕하세요 하람이에요") == "안녕하세요 하람이에요"

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


def test_neutralize_images() -> None:
    assert neutralize_images("![x](http://evil.example/a.png)") == r"!\[x](http://evil.example/a.png)"
    assert neutralize_images("[링크](http://a.b) 그대로") == "[링크](http://a.b) 그대로"


@pytest.fixture
def app_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    text = (ROOT / "config.toml").read_text(encoding="utf-8")
    text = text.replace('provider = "ollama"', 'provider = "fake"', 1)
    text = text.replace('data_dir = "data"', f'data_dir = "{(tmp_path / "data").as_posix()}"', 1)
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("PERSONA_CONFIG", str(path))
    return path


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def _signup(at: AppTest, username: str) -> None:
    at.text_input(key="signup_username").input(username)
    at.text_input(key="signup_password").input("password123")
    at.text_input(key="signup_confirm").input("password123")
    next(b for b in at.button if b.label == "가입하기").click().run()
    assert not at.exception


def test_signup_chat_logout_relogin(app_config: Path) -> None:
    # 중복 창 검사가 전체 실행 속도에 흔들리지 않게, 이 테스트에서만 창을 넉넉히 둔다(의도: 창 안의 같은 내용은 무시).
    text = app_config.read_text(encoding="utf-8")
    assert "duplicate_window_sec = 3" in text
    app_config.write_text(text.replace("duplicate_window_sec = 3", "duplicate_window_sec = 600", 1), encoding="utf-8")
    at = _app()
    assert [t.label for t in at.tabs] == ["로그인", "회원가입"]
    _signup(at, "student01")
    assert "user_id" in at.session_state
    # 페르소나가 없으므로 설정 화면으로 이동, 기본값 그대로 저장
    assert at.title[0].value == "페르소나 설정"
    next(b for b in at.button if b.label == "저장").click().run()
    assert not at.exception
    assert "하람" in at.chat_message[0].markdown[0].value  # 저장하지 않는 첫 인사

    at.chat_input[0].set_value("안녕, 첫 메시지야").run()
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert at.chat_input[0].disabled is False  # 처리 후 다시 활성화

    at.chat_input[0].set_value("안녕, 첫 메시지야").run()  # 3초 안 같은 내용
    assert any("이미 보냈" in i.value for i in at.info)
    assert len(at.chat_message) == 2

    next(b for b in at.sidebar.button if b.label == "로그아웃").click().run()
    assert "user_id" not in at.session_state

    again = _app()
    again.text_input(key="login_username").input("student01")
    again.text_input(key="login_password").input("password123")
    next(b for b in again.button if b.label == "로그인").click().run()
    assert [m.markdown[0].value for m in again.chat_message][0] == "안녕, 첫 메시지야"


def test_wrong_password_message(app_config: Path) -> None:
    at = _app()
    _signup(at, "student02")
    at2 = _app()
    at2.text_input(key="login_username").input("student02")
    at2.text_input(key="login_password").input("wrong-pass")
    next(b for b in at2.button if b.label == "로그인").click().run()
    assert [e.value for e in at2.error] == ["아이디 또는 비밀번호가 올바르지 않습니다."]


def test_bad_config_stops_app_with_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = (ROOT / "config.toml").read_text(encoding="utf-8").replace('"qwen3.5:4b"', '"qwen3:cloud"', 1)
    path = tmp_path / "bad.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("PERSONA_CONFIG", str(path))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert any("클라우드" in e.value for e in at.error)
    assert len(at.tabs) == 0  # 로그인 화면으로 넘어가지 않음


# ── 2단계: 페르소나 화면 흐름 ─────────────────────────────────────────


def _button(at: AppTest, label: str, *, sidebar: bool = False):  # type: ignore[no-untyped-def]
    buttons = at.sidebar.button if sidebar else at.button
    return next(b for b in buttons if b.label == label)


def _login(username: str) -> AppTest:
    at = _app()
    at.text_input(key="login_username").input(username)
    at.text_input(key="login_password").input("password123")
    _button(at, "로그인").click().run()
    assert not at.exception
    return at


def _personas_csv(app_config: Path) -> Path:
    return app_config.parent / "data" / "personas.csv"


def test_signup_goes_to_persona_form(app_config: Path) -> None:
    at = _app()
    _signup(at, "persona01")
    assert at.title[0].value == "페르소나 설정"
    assert len(at.chat_input) == 0
    assert not _personas_csv(app_config).exists()


@pytest.mark.parametrize(
    "name",
    [
        "<script>alert(1)</script>",  # 클라이언트 max_chars를 우회해 서버로 그대로 온 경우
        "<script>alert(1)</sc",  # 브라우저가 20자로 자른 경우
    ],
)
def test_script_name_rejected_not_saved(app_config: Path, name: str) -> None:
    at = _app()
    _signup(at, "persona02")
    # AppTest의 input()은 max_chars를 넘으면 값을 무시하므로 set_value로 직접 넣는다.
    at.text_input(key="pf_name").set_value(name).run()
    assert any("<, >" in w.value for w in at.warning)  # 저장 전 예시 자리에 경고
    _button(at, "저장").click().run()
    assert not at.exception
    assert any("<, >" in e.value for e in at.error)
    assert at.title[0].value == "페르소나 설정"  # 화면 유지
    assert len(at.chat_input) == 0
    assert not _personas_csv(app_config).exists()


def test_persona_save_edit_and_relogin(app_config: Path) -> None:
    at = _app()
    _signup(at, "persona03")
    at.text_input(key="pf_name").input("미소").run()
    at.selectbox(key="pf_age").select("30s").run()
    at.radio(key="pf_speech").set_value("banmal").run()
    assert any("나는 미소야" in i.value for i in at.info)  # 저장 전 예시 문장
    _button(at, "저장").click().run()
    assert not at.exception
    assert len(at.chat_input) == 1  # 채팅 화면
    assert "미소 · 30대" in [t.value for t in at.text]
    assert "나는 미소야" in at.chat_message[0].markdown[0].value

    at.chat_input[0].set_value("기억할 첫 대화").run()
    assert [m.name for m in at.chat_message] == ["user", "assistant"]

    _button(at, "페르소나 수정", sidebar=True).click().run()
    assert at.title[0].value == "페르소나 설정"
    assert at.text_input(key="pf_name").value == "미소"  # 저장된 값으로 채워짐
    at.text_input(key="pf_name").input("하람").run()
    at.selectbox(key="pf_age").select("50plus").run()
    _button(at, "저장").click().run()
    assert not at.exception
    assert len(at.chat_input) == 1
    assert "하람 · 50대 이상" in [t.value for t in at.text]
    assert at.chat_message[0].markdown[0].value == "기억할 첫 대화"  # 이전 기록 유지
    assert len(at.chat_message) == 2

    rows = _personas_csv(app_config).read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2  # 헤더 + 한 행(덮어쓰기)

    _button(at, "로그아웃", sidebar=True).click().run()
    again = _login("persona03")
    assert not any(t.value == "페르소나 설정" for t in again.title)  # 설정 화면을 거치지 않음
    assert len(again.chat_input) == 1
    assert "하람 · 50대 이상" in [t.value for t in again.text]
    assert again.chat_message[0].markdown[0].value == "기억할 첫 대화"


def test_persona_edit_cancel_returns_to_chat(app_config: Path) -> None:
    at = _app()
    _signup(at, "persona04")
    _button(at, "저장").click().run()
    _button(at, "페르소나 수정", sidebar=True).click().run()
    at.text_input(key="pf_name").input("버릴이름").run()
    _button(at, "취소").click().run()
    assert not at.exception
    assert len(at.chat_input) == 1
    assert "하람 · 20대" in [t.value for t in at.text]


# ── 3단계: 기억 화면 흐름 ─────────────────────────────────────────────

MEMO = (
    "# 기억\n\n## 사용자 정보\n- 이름은 민지\n\n## 선호와 관심사\n- 고양이 나비를 키움\n\n"
    "## 이어지는 이야기\n- \n\n## 약속·할 일\n- \n"
)


@pytest.fixture
def memory_config(app_config: Path) -> Path:
    """summarize_every_turns=2로 낮춘 임시 config."""
    text = app_config.read_text(encoding="utf-8")
    assert "summarize_every_turns = 10" in text
    app_config.write_text(text.replace("summarize_every_turns = 10", "summarize_every_turns = 2", 1), encoding="utf-8")
    return app_config


@pytest.fixture
def summary_llm(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """요약 요청에는 형식에 맞는 기억 메모를, 대화에는 짧은 답을 주는 FakeLLM으로 바꾼다."""
    from persona_bot.llm import FakeLLM
    from persona_bot.memory import SUMMARY_SYSTEM
    from persona_bot.ui import context

    def responder(messages):  # type: ignore[no-untyped-def]
        if messages[0]["content"].startswith(SUMMARY_SYSTEM[:20]):
            return MEMO
        return "좋아요, 기억해 둘게요."

    monkeypatch.setattr(context, "create_llm", lambda cfg: FakeLLM(responder=responder))


def _chat_ready(username: str) -> AppTest:
    at = _app()
    _signup(at, username)
    _button(at, "저장").click().run()  # 기본 페르소나
    assert not at.exception and len(at.chat_input) == 1
    return at


def _say(at: AppTest, text: str) -> None:
    at.chat_input[0].set_value(text).run()
    assert not at.exception


def _user_dir(app_config: Path, at: AppTest) -> Path:
    return app_config.parent / "data" / "users" / at.session_state["user_id"]


def _sidebar_text(at: AppTest) -> str:
    parts = [m.value for m in at.sidebar.markdown] + [c.value for c in at.sidebar.caption]
    return "\n".join(parts)


def test_summary_failure_shows_deferred(memory_config: Path) -> None:
    # provider=fake 기본 응답은 요약 형식이 아니므로 failed 경로(기존 기억 유지)
    at = _chat_ready("memui01")
    memory_md = _user_dir(memory_config, at) / "memory.md"
    before = memory_md.read_text(encoding="utf-8")
    _say(at, "내 이름은 민지야")
    assert "memory_deferred" not in at.session_state
    _say(at, "나는 고양이를 키워")
    assert at.session_state["memory_deferred"] is True
    assert "기억 정리 보류" in _sidebar_text(at)
    assert memory_md.read_text(encoding="utf-8") == before
    assert [m.name for m in at.chat_message] == ["user", "assistant", "user", "assistant"]  # 대화는 계속
    assert at.chat_input[0].disabled is False


def test_summary_updates_memory_and_sidebar(memory_config: Path, summary_llm) -> None:  # type: ignore[no-untyped-def]
    at = _chat_ready("memui02")
    memory_md = _user_dir(memory_config, at) / "memory.md"
    assert "아직 기억이 없어요" in _sidebar_text(at)
    _say(at, "내 이름은 민지야")
    _say(at, "나는 고양이를 키워")
    text = memory_md.read_text(encoding="utf-8")
    assert "- 이름은 민지" in text and "- 고양이 나비를 키움" in text
    assert (memory_md.parent / "memory.md.bak").exists()
    assert "memory_deferred" not in at.session_state
    shown = _sidebar_text(at)
    assert "이름은 민지" in shown and "고양이 나비를 키움" in shown and "<!--" not in shown
    assert "마지막 갱신" in shown
    assert "이름은 민지" in at.sidebar.text_area[0].value  # 편집 칸도 새 내용


def test_memory_edit_success_and_format_error(memory_config: Path) -> None:
    at = _chat_ready("memui03")
    memory_md = _user_dir(memory_config, at) / "memory.md"
    at.sidebar.text_area[0].set_value(MEMO).run()
    _button(at, "기억 저장", sidebar=True).click().run()
    assert not at.exception
    assert any("기억을 저장했어요" in s.value for s in at.sidebar.success)
    saved = memory_md.read_text(encoding="utf-8")
    assert "- 이름은 민지" in saved
    assert "이름은 민지" in _sidebar_text(at)

    at.sidebar.text_area[0].set_value(MEMO.replace("## 약속·할 일\n", "")).run()
    _button(at, "기억 저장", sidebar=True).click().run()
    assert not at.exception
    errors = [e.value for e in at.sidebar.error]
    assert any("저장하지 않았어요" in e and "제목이 빠졌어요" in e for e in errors)
    assert memory_md.read_text(encoding="utf-8") == saved

    at.sidebar.text_area[0].set_value(MEMO.replace("- 이름은 민지", "이름은 민지")).run()
    _button(at, "기억 저장", sidebar=True).click().run()
    assert any("저장하지 않았어요" in e.value for e in at.sidebar.error)
    assert memory_md.read_text(encoding="utf-8") == saved

    # 민감정보 항목은 사용자 편집으로도 저장하지 않음(code=sensitive)
    at.sidebar.text_area[0].set_value(MEMO.replace("- 이름은 민지", "- 비밀번호는 hunter2")).run()
    _button(at, "기억 저장", sidebar=True).click().run()
    assert not at.exception
    errors = [e.value for e in at.sidebar.error]
    assert any("민감정보" in e for e in errors) and not any("hunter2" in e for e in errors)
    assert memory_md.read_text(encoding="utf-8") == saved

    # 오류 문구 안의 입력 일부는 마크다운으로 해석되지 않게 이스케이프
    at.sidebar.text_area[0].set_value(MEMO.replace("- 이름은 민지", "![x](http://evil.example/a.png)")).run()
    _button(at, "기억 저장", sidebar=True).click().run()
    errors = [e.value for e in at.sidebar.error]
    assert errors and all("![x](" not in e for e in errors)
    assert memory_md.read_text(encoding="utf-8") == saved


def test_memory_reset_requires_checkbox(memory_config: Path) -> None:
    at = _chat_ready("memui04")
    memory_md = _user_dir(memory_config, at) / "memory.md"
    at.sidebar.text_area[0].set_value(MEMO).run()
    _button(at, "기억 저장", sidebar=True).click().run()
    _say(at, "초기화 전 대화")
    assert _button(at, "기억 초기화", sidebar=True).disabled is True
    assert at.checkbox(key="confirm_memory_reset").label == "기억을 빈 상태로 되돌릴게요 (직전 기억은 백업 파일로 남아요)"
    at.checkbox(key="confirm_memory_reset").check().run()
    assert _button(at, "기억 초기화", sidebar=True).disabled is False
    _button(at, "기억 초기화", sidebar=True).click().run()
    assert not at.exception
    assert any("기억을 초기화했어요" in s.value for s in at.sidebar.success)
    text = memory_md.read_text(encoding="utf-8")
    assert "이름은 민지" not in text
    from persona_bot.memory import parse_file

    doc = parse_file(text, 1500)
    assert not doc.has_content
    assert doc.last_summarized_message_id  # 마지막 메시지로 이동(D-15)
    assert "아직 기억이 없어요" in _sidebar_text(at)
    assert at.checkbox(key="confirm_memory_reset").value is False  # 확인 체크 해제
    assert _button(at, "기억 초기화", sidebar=True).disabled is True
    assert "이름은 민지" in (memory_md.parent / "memory.md.bak").read_text(encoding="utf-8")  # 직전 기억 백업


def test_clear_history_flow(memory_config: Path) -> None:
    at = _chat_ready("memui05")
    user_dir = _user_dir(memory_config, at)
    at.sidebar.text_area[0].set_value(MEMO).run()
    _button(at, "기억 저장", sidebar=True).click().run()
    memory_before = (user_dir / "memory.md").read_text(encoding="utf-8")
    _say(at, "지워질 대화")
    assert len(at.chat_message) == 2
    assert _button(at, "대화 기록 초기화", sidebar=True).disabled is True
    at.checkbox(key="confirm_history_reset").check().run()
    _button(at, "대화 기록 초기화", sidebar=True).click().run()
    assert not at.exception
    assert any("대화 기록을 초기화했어요" in s.value for s in at.sidebar.success)
    assert len(at.chat_message) == 1  # 채팅 영역이 비고 첫 인사만
    assert at.chat_message[0].name == "assistant"
    assert "하람" in at.chat_message[0].markdown[0].value
    assert len(list(user_dir.glob("messages.*.csv.bak"))) == 1
    assert (user_dir / "memory.md").read_text(encoding="utf-8") == memory_before  # 기억 유지
    assert _button(at, "대화 기록 초기화", sidebar=True).disabled is True

    _say(at, "새 대화")
    assert [m.markdown[0].value for m in at.chat_message][0] == "새 대화"
