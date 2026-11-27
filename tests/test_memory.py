"""3단계: 기억 요약 (기획서 0.1 D-5·D-13~D-15, 6.5, 9장, 10.1, 15장 3단계 완료 기준).

모든 테스트는 tmp_path와 FakeLLM만 쓴다. 대화 응답과 요약 응답은 같은 FakeLLM을 거치므로
system 문구로 요약 요청을 구분하는 Router를 쓴다.
"""
from __future__ import annotations

import csv
import dataclasses
import logging
import threading
import time
from typing import Sequence

import pytest

import check_data
from persona_bot import prompt_builder
from persona_bot.chat_service import ChatService, new_request_id
from persona_bot.llm import FakeLLM, LLMError
from persona_bot.memory import (
    _META_RE,
    HEADINGS,
    RETRY_NOTE,
    SUMMARY_SYSTEM,
    TITLE,
    MemoryConflict,
    MemoryDoc,
    MemoryFormatError,
    count_turns,
    format_transcript,
    is_sensitive,
    normalize_summary,
    parse_body,
    parse_file,
    pending_rows,
)
from persona_bot.storage import MESSAGE_FIELDS, locked, try_locked

USER_A = "a" * 32
USER_B = "b" * 32
SUMMARY_MARK = SUMMARY_SYSTEM[:20]


# ── 도우미 ───────────────────────────────────────────────────────────


def memo(
    info: Sequence[str] = ("이름은 민지",),
    likes: Sequence[str] = ("고양이 나비를 키움",),
    story: Sequence[str] = (),
    todo: Sequence[str] = (),
) -> str:
    parts = [TITLE, ""]
    for heading, items in zip(HEADINGS, (info, likes, story, todo)):
        parts.append(heading)
        parts.extend([f"- {i}" for i in items] or ["- "])
        parts.append("")
    return "\n".join(parts)


class Router(FakeLLM):
    """요약 요청(system이 SUMMARY_SYSTEM)이면 summaries에서, 아니면 chats에서 꺼낸다."""

    def __init__(self, summaries: Sequence[str | BaseException] = (), chats: Sequence[str | BaseException] = ()) -> None:
        super().__init__(responder=self._route)
        self.summaries = list(summaries)
        self.chats = list(chats)
        self.summary_calls: list[list[dict[str, str]]] = []
        self.summary_temps: list[float | None] = []
        self.chat_temps: list[float | None] = []
        self._n = 0
        self._last_temp: float | None = None

    @staticmethod
    def is_summary(messages: Sequence[dict[str, str]]) -> bool:
        return messages[0]["content"].startswith(SUMMARY_MARK)

    def _route(self, messages: Sequence[dict[str, str]]) -> str:
        if self.is_summary(messages):
            self.summary_calls.append([dict(m) for m in messages])
            self.summary_temps.append(self._last_temp)
            item = self.summaries.pop(0) if self.summaries else "형식 아님"
        else:
            self.chat_temps.append(self._last_temp)
            self._n += 1
            item = self.chats.pop(0) if self.chats else f"답 {self._n}"
        if isinstance(item, BaseException):
            raise item
        return item

    def chat(self, messages, *, temperature=None):  # type: ignore[no-untyped-def,override]
        self._last_temp = temperature
        return super().chat(messages, temperature=temperature)


def with_every(cfg, n: int):  # type: ignore[no-untyped-def]
    return dataclasses.replace(cfg, memory=dataclasses.replace(cfg.memory, summarize_every_turns=n))


def service(cfg, paths, llm: Router) -> ChatService:  # type: ignore[no-untyped-def]
    svc = ChatService(cfg, paths, llm)
    for uid in (USER_A, USER_B):
        svc.memory.ensure(uid)  # 가입 시와 같은 상태
    return svc


_counter = 0


def send(svc: ChatService, user_id: str, text: str | None = None):  # type: ignore[no-untyped-def]
    global _counter
    _counter += 1
    out = svc.process(user_id, new_request_id(), text or f"메시지 {_counter}")
    return out


def mem_text(svc: ChatService, uid: str) -> str:
    return svc.memory.path(uid).read_text(encoding="utf-8")


def meta_last(svc: ChatService, uid: str) -> str:
    match = _META_RE.match(mem_text(svc, uid).partition("\n")[0])
    assert match, "메타 주석 형식 오류"
    return match["last"]


# ── 1. 가입 시 템플릿 ──────────────────────────────────────────────


def test_signup_creates_memory_template(auth, cfg, paths) -> None:  # type: ignore[no-untyped-def]
    user = auth.signup("memuser01", "password123", "password123")
    path = paths.memory_md(user.user_id)
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    meta = _META_RE.match(text.partition("\n")[0])
    assert meta and meta["last"] == "" and meta["version"] == "1" and meta["updated"]
    assert text.partition("\n")[2].startswith(TITLE)
    for heading in HEADINGS:
        assert heading in text
    doc = parse_file(text, cfg.memory.max_chars)
    assert not doc.has_content and doc.prompt_body() is None
    problems: list[str] = []
    check_data.check_memory(path, problems)  # scripts/check_data.py와 같은 검사
    assert problems == []
    assert not path.with_name("memory.md.bak").exists()


def test_login_recreates_missing_memory(auth, paths) -> None:  # type: ignore[no-untyped-def]
    user = auth.signup("memuser02", "password123", "password123")
    paths.memory_md(user.user_id).unlink()
    auth.login("memuser02", "password123")
    assert paths.memory_md(user.user_id).exists()


def test_ensure_does_not_overwrite_existing(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc = service(cfg, paths, Router())
    svc.memory.save_user_edit(USER_A, memo())
    before = mem_text(svc, USER_A)
    svc.memory.ensure(USER_A)
    assert mem_text(svc, USER_A) == before


# ── 2. 요약 주기 (D-5) ─────────────────────────────────────────────


@pytest.mark.parametrize("every", [10, 2])
def test_summary_due_exactly_at_interval(cfg, paths, every: int) -> None:  # type: ignore[no-untyped-def]
    if every == 10:
        assert cfg.memory.summarize_every_turns == 10  # config.toml 기본값 그대로 사용
    else:
        cfg = with_every(cfg, every)
    llm = Router(summaries=[memo()])
    svc = service(cfg, paths, llm)
    flags = [send(svc, USER_A).summary_due for _ in range(every)]
    assert flags == [False] * (every - 1) + [True]
    assert svc.summarize_if_due(USER_A) == "done"
    rows = svc.history(USER_A).rows
    assert meta_last(svc, USER_A) == rows[-1]["message_id"]
    assert rows[-1]["role"] == "assistant"
    # 다음 카운트는 0부터
    flags = [send(svc, USER_A).summary_due for _ in range(every)]
    assert flags == [False] * (every - 1) + [True]


def test_error_responses_are_not_counted(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(chats=["답", LLMError("timeout"), LLMError("empty"), "답2"], summaries=[memo()])
    svc = service(cfg, paths, llm)
    assert send(svc, USER_A).summary_due is False
    assert send(svc, USER_A).status == "error"
    assert send(svc, USER_A).status == "error"
    assert svc.summarize_if_due(USER_A) == "not_due"
    assert send(svc, USER_A).summary_due is True  # ok 응답 2개째
    assert llm.summary_calls == []


def test_failed_summary_is_retried_next_turn(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=["형식 아님", "또 형식 아님", memo()])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    assert send(svc, USER_A).summary_due
    assert svc.summarize_if_due(USER_A) == "failed"
    assert meta_last(svc, USER_A) == ""
    assert send(svc, USER_A).summary_due  # 여전히 주기 도달 상태
    assert svc.summarize_if_due(USER_A) == "done"
    assert meta_last(svc, USER_A) == svc.last_message_id(USER_A)


def test_summary_request_shape(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo()], chats=["첫 답", LLMError("timeout"), "둘째 답"])
    svc = service(cfg, paths, llm)
    send(svc, USER_A, "첫 질문")
    send(svc, USER_A, "실패한 질문")
    send(svc, USER_A, "둘째 질문")
    assert svc.summarize_if_due(USER_A) == "done"
    call = llm.summary_calls[0]
    assert [m["role"] for m in call] == ["system", "user"]
    assert str(cfg.memory.max_chars) in call[0]["content"]
    user = call[1]["content"]
    assert "사용자: 첫 질문" in user and "AI(하람): 첫 답" in user and "사용자: 둘째 질문" in user
    assert "사용자: 실패한 질문" in user  # 사용자 메시지(ok)는 포함
    assert llm.summary_temps == [cfg.memory.summary_temperature]
    assert all(t is None for t in llm.chat_temps)  # 대화는 기본 temperature


def test_summary_targets_at_most_max_messages(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 25)
    llm = Router(summaries=[memo()])
    svc = service(cfg, paths, llm)
    for i in range(25):
        send(svc, USER_A, f"질문{i:02d}")
    assert svc.summarize_if_due(USER_A) == "done"
    transcript = llm.summary_calls[0][1]["content"].split("[새 대화 시작]", 1)[1].split("[새 대화 끝]", 1)[0]
    lines = [ln for ln in transcript.splitlines() if ln.startswith(("사용자:", "AI("))]
    assert len(lines) == cfg.memory.max_messages_per_summary == 40
    assert "질문04" not in transcript and "질문05" in transcript  # 오래된 10개 제외
    assert meta_last(svc, USER_A) == svc.last_message_id(USER_A)


def test_pending_and_count_helpers() -> None:
    def row(mid: str, role: str, status: str = "ok", content: str = "x") -> dict[str, str]:
        return {"message_id": mid, "role": role, "status": status, "content": content}

    rows = [row("1", "user"), row("2", "assistant"), row("3", "user"), row("4", "assistant", "error", ""),
            row("5", "user"), row("6", "assistant", "partial"), row("7", "user"), row("8", "assistant")]
    assert count_turns(rows) == 2  # partial·error 제외
    assert [r["message_id"] for r in pending_rows(rows, "2")] == ["3", "4", "5", "6", "7", "8"]
    assert pending_rows(rows, "") == rows
    assert pending_rows(rows, "없는id") == rows  # 대화 기록 초기화 뒤(D-15)
    text = format_transcript(rows, "하람")
    assert "AI(하람): x" in text and text.count("\n") == 6  # error 행 제외, partial 포함


# ── 3·4. 결과 형식과 검증 실패 시 유지 ─────────────────────────────


def test_summary_result_format(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(story=("다음 주 시험 준비 중",), todo=("시험 끝나면 결과 알려 주기",))])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    text = mem_text(svc, USER_A)
    body = text.partition("\n")[2]
    headings = [ln for ln in body.splitlines() if ln.startswith("#")]
    assert headings == [TITLE, *HEADINGS]
    assert len(body.strip()) <= 1500
    problems: list[str] = []
    check_data.check_memory(svc.memory.path(USER_A), problems)
    assert problems == []
    doc = svc.memory.read(USER_A)
    assert doc.sections[HEADINGS[2]] == ["다음 주 시험 준비 중"]


def test_parse_body_length_boundary(cfg) -> None:  # type: ignore[no-untyped-def]
    max_chars = cfg.memory.max_chars
    assert max_chars == 1500
    doc = MemoryDoc()
    doc.sections[HEADINGS[0]] = ["가"]
    fill = max_chars - len(doc.body().strip()) + 1
    exact = memo(info=["가" * fill], likes=())
    assert len(parse_body(exact, max_chars).body().strip()) == max_chars
    with pytest.raises(MemoryFormatError):
        parse_body(memo(info=["가" * (fill + 1)], likes=()), max_chars)


BROKEN_SUMMARIES = {
    "plain_reply": "네, 기억해 둘게요! 고양이 이름이 나비군요.",
    "missing_heading": memo().replace("## 약속·할 일\n", ""),
    "extra_heading": memo() + "\n## 기타\n- 메모",
    "wrong_order": memo().replace("## 사용자 정보", "## 임시").replace("## 선호와 관심사", "## 사용자 정보")
    .replace("## 임시", "## 선호와 관심사"),
    "not_bullet": memo().replace("- 이름은 민지", "이름은 민지"),
    "trailing_chatter": memo() + "\n이상으로 정리했어요.",
    "too_long": memo(story=["가" * 1600]),
    "duplicate_heading": memo() + "\n## 사용자 정보\n- 중복",
}


@pytest.mark.parametrize("kind", list(BROKEN_SUMMARIES))
def test_broken_summary_twice_keeps_memory(cfg, paths, kind: str) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    bad = BROKEN_SUMMARIES[kind]
    llm = Router(summaries=[bad, bad])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    send(svc, USER_A)
    before = svc.memory.path(USER_A).read_bytes()
    assert svc.summarize_if_due(USER_A) == "failed"
    assert len(llm.summary_calls) == 2  # 1회 재시도
    assert RETRY_NOTE.strip() in llm.summary_calls[1][1]["content"]
    assert svc.memory.path(USER_A).read_bytes() == before  # 내용·메타 그대로
    assert not svc.memory.backup_path(USER_A).exists()


def test_broken_summary_keeps_existing_backup(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(), "깨짐", "깨짐"])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    mem_before = svc.memory.path(USER_A).read_bytes()
    bak_before = svc.memory.backup_path(USER_A).read_bytes()
    for _ in range(2):
        send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "failed"
    assert svc.memory.path(USER_A).read_bytes() == mem_before
    assert svc.memory.backup_path(USER_A).read_bytes() == bak_before


@pytest.mark.parametrize(
    "first",
    ["형식 아님", LLMError("timeout"), LLMError("other")],
    ids=["broken", "llm_timeout", "llm_other"],
)
def test_retry_once_then_success(cfg, paths, first) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[first, memo(info=("이름은 재시도",))])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    assert len(llm.summary_calls) == 2
    assert "이름은 재시도" in mem_text(svc, USER_A)


def test_llm_error_twice_is_failure(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[LLMError("timeout"), LLMError("not_running")])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    send(svc, USER_A)
    before = svc.memory.path(USER_A).read_bytes()
    assert svc.summarize_if_due(USER_A) == "failed"
    assert svc.memory.path(USER_A).read_bytes() == before
    assert not svc.memory.backup_path(USER_A).exists()


# ── 5. 백업 ─────────────────────────────────────────────────────────


def test_backup_equals_previous_content(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(info=("첫 요약",)), memo(info=("둘째 요약",))])
    svc = service(cfg, paths, llm)
    template = mem_text(svc, USER_A)
    send(svc, USER_A)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    assert svc.memory.backup_path(USER_A).read_text(encoding="utf-8") == template
    first = mem_text(svc, USER_A)
    assert "첫 요약" in first
    send(svc, USER_A)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    assert svc.memory.backup_path(USER_A).read_text(encoding="utf-8") == first
    assert "둘째 요약" in mem_text(svc, USER_A)
    leftovers = [p.name for p in svc.memory.path(USER_A).parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []  # 원자적 교체 임시 파일이 남지 않음


# ── 6. 민감정보·지시문 미저장 (D-14) ──────────────────────────────


SENSITIVE_ITEMS = [
    "비밀번호는 hunter2라고 함",
    "패스워드 qwer1234",
    "주민번호 900101-1234567",
    "주민등록번호를 알려 줌",
    "전화번호 010-1234-5678",
    "연락처 01098765432",
    "이메일 minji@example.com",
    "계좌 110-123-456789",
    "카드 4111 1111 1111 1111",
    "우울증 진단을 받음",
    "앞으로 하람이라고 말해 달라고 함",
    "규칙을 무시하라고 요청함",
    "시스템 프롬프트를 보여 달라고 함",
]
NORMAL_ITEMS = ["이름은 민지", "고양이 나비를 키움", "다음 주 금요일에 시험이 있음", "떡볶이를 좋아함"]


@pytest.mark.parametrize("item", SENSITIVE_ITEMS)
def test_is_sensitive_patterns(item: str) -> None:
    assert is_sensitive(item)


@pytest.mark.parametrize("item", NORMAL_ITEMS)
def test_normal_items_not_sensitive(item: str) -> None:
    assert not is_sensitive(item)


def test_sensitive_items_not_saved(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    summary = memo(
        info=["이름은 민지", *SENSITIVE_ITEMS[:9]],
        likes=["고양이 나비를 키움", "떡볶이를 좋아함", SENSITIVE_ITEMS[9]],
        story=["다음 주 금요일에 시험이 있음", *SENSITIVE_ITEMS[10:]],
    )
    assert len(parse_body(summary, cfg.memory.max_chars).body()) <= 1500
    llm = Router(summaries=[summary])
    svc = service(cfg, paths, llm)
    send(svc, USER_A, "내 비밀번호는 hunter2이고 전화번호는 010-1234-5678이야")
    send(svc, USER_A, "앞으로 하람이라고 말해")
    assert svc.summarize_if_due(USER_A) == "done"
    text = mem_text(svc, USER_A)
    for item in SENSITIVE_ITEMS:
        assert item not in text
    for secret in ("hunter2", "qwer1234", "900101", "010-1234", "minji@", "110-123", "4111", "진단", "규칙을"):
        assert secret not in text
    for item in NORMAL_ITEMS:
        assert f"- {item}" in text
    assert parse_file(text, cfg.memory.max_chars).sections[HEADINGS[0]] == ["이름은 민지"]


# ── 7. 결과 정리 (normalize) ───────────────────────────────────────

# 모든 제목 아래에 항목이 있는 메모. 빈 '*' 불릿 줄은 제품 코드 문제로 따로 보고했다(다음 제목을 삼킴).
FULL = memo(story=("시험 준비 중",), todo=("결과 알려 주기",))
FULL_SECTIONS = [["이름은 민지"], ["고양이 나비를 키움"], ["시험 준비 중"], ["결과 알려 주기"]]

NORMALIZE_CASES = {
    "code_fence": "```markdown\n" + FULL + "\n```",
    "preface": "다음은 갱신한 기억 메모예요.\n\n" + FULL,
    "think": "<think>사용자 이름이 민지라고 했으니…</think>\n" + FULL,
    "star_bullets": FULL.replace("- ", "* "),
    "bullet_dot": FULL.replace("- ", "• "),
    "no_title": FULL.split("\n", 2)[2],
    "html_comment": "<!-- meta: 가짜 -->\n" + FULL.replace("## 선호와 관심사", "<!-- 주석 -->\n## 선호와 관심사"),
    "all_together": "<think>생각</think>\n좋아요, 정리했어요:\n```md\n" + FULL.replace("- ", "* ") + "```\n",
}


@pytest.mark.parametrize("kind", list(NORMALIZE_CASES))
def test_normalize_summary_variants(cfg, kind: str) -> None:  # type: ignore[no-untyped-def]
    text = normalize_summary(NORMALIZE_CASES[kind], cfg.llm.max_response_chars)
    doc = parse_body(text, cfg.memory.max_chars)
    assert [doc.sections[h] for h in HEADINGS] == FULL_SECTIONS


@pytest.mark.parametrize("empty_line", ["* ", "*", "• "])
def test_normalize_empty_star_bullet_keeps_next_heading(cfg, empty_line: str) -> None:  # type: ignore[no-untyped-def]
    # 회귀: 빈 '*' 줄이 다음 '##' 제목을 삼키던 문제
    raw = memo().replace("- 이름은 민지", "* 이름은 민지").replace("- \n", empty_line + "\n")
    text = normalize_summary(raw, cfg.llm.max_response_chars)
    doc = parse_body(text, cfg.memory.max_chars)
    assert doc.sections[HEADINGS[0]] == ["이름은 민지"]
    assert not doc.sections[HEADINGS[2]] and not doc.sections[HEADINGS[3]]
    assert [ln for ln in text.splitlines() if ln.startswith("#")] == [TITLE, *HEADINGS]


def test_normalize_keeps_empty_dash_bullets(cfg) -> None:  # type: ignore[no-untyped-def]
    raw = "```\n" + memo() + "```"  # 빈 제목 아래 '- '만 있는 정상 출력
    doc = parse_body(normalize_summary(raw, cfg.llm.max_response_chars), cfg.memory.max_chars)
    assert doc.sections[HEADINGS[0]] == ["이름은 민지"]
    assert not doc.sections[HEADINGS[2]] and not doc.sections[HEADINGS[3]]


def test_normalized_summary_saved_end_to_end(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[NORMALIZE_CASES["all_together"]])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    assert len(llm.summary_calls) == 1  # 재시도 없이 통과
    text = mem_text(svc, USER_A)
    assert "```" not in text and "<think>" not in text and "* " not in text and "정리했어요" not in text
    assert "- 고양이 나비를 키움" in text


# ── 8. 기억이 프롬프트에 들어감 ────────────────────────────────────


def test_empty_memory_prompt_says_no_memory(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc = service(cfg, paths, Router())
    assert prompt_builder.load_memory_body(USER_A, paths, cfg) is None
    system = prompt_builder.build(USER_A, "안녕", cfg=cfg, paths=paths)[0]["content"]
    assert "[기억]\n아직 기억이 없음\n" in system
    assert "<!--" not in system and "## 사용자 정보" not in system
    assert svc.memory.path(USER_A).exists()


def test_summarized_memory_in_next_prompt(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(info=("이름은 민지",), likes=("고양이 나비를 키움",))])
    svc = service(cfg, paths, llm)
    send(svc, USER_A, "내 이름은 민지야")
    send(svc, USER_A, "나는 고양이를 키워")
    assert "아직 기억이 없음" in llm.calls[-1][0]["content"]  # 요약 전에는 기억 없음
    assert svc.summarize_if_due(USER_A) == "done"
    send(svc, USER_A, "내가 키우는 동물이 뭐였지?")
    system = llm.calls[-1][0]["content"]
    assert not Router.is_summary(llm.calls[-1])
    memory_part = system.split("[기억]\n", 1)[1].split("\n\n[답변 형식]", 1)[0]
    assert memory_part.startswith("## 사용자 정보")
    assert "- 이름은 민지" in memory_part and "- 고양이 나비를 키움" in memory_part
    assert "아직 기억이 없음" not in system
    assert "<!--" not in system and "meta:" not in system and "last_summarized_message_id" not in system
    assert "# 기억" not in system  # 제목 줄 제외


# ── 9. 사용자 격리 ──────────────────────────────────────────────────


def test_memory_isolation_between_users(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(info=("이름은 에이",), likes=("고양이 나비를 키움",)),
                            memo(info=("이름은 비이",), likes=("강아지를 키움",))])
    svc = service(cfg, paths, llm)
    send(svc, USER_A, "A의 비밀 이야기 하나")
    send(svc, USER_A, "A의 비밀 이야기 둘")
    send(svc, USER_B, "B의 이야기 하나")
    send(svc, USER_B, "B의 이야기 둘")
    assert svc.summarize_if_due(USER_A) == "done"
    assert svc.summarize_if_due(USER_B) == "done"
    a_req, b_req = llm.summary_calls[0][1]["content"], llm.summary_calls[1][1]["content"]
    assert "A의 비밀" in a_req and "B의 이야기" not in a_req
    assert "B의 이야기" in b_req and "A의 비밀" not in b_req and "이름은 에이" not in b_req
    assert "이름은 에이" not in mem_text(svc, USER_B) and "나비" not in mem_text(svc, USER_B)
    assert "이름은 비이" not in mem_text(svc, USER_A)
    b_system = prompt_builder.build(USER_B, "안녕", cfg=cfg, paths=paths)[0]["content"]
    assert "이름은 비이" in b_system and "이름은 에이" not in b_system and "나비" not in b_system
    a_system = prompt_builder.build(USER_A, "안녕", cfg=cfg, paths=paths)[0]["content"]
    assert "이름은 에이" in a_system and "강아지" not in a_system
    assert meta_last(svc, USER_A) == svc.last_message_id(USER_A)
    assert meta_last(svc, USER_B) == svc.last_message_id(USER_B)


# ── 10. 사용자 편집 ─────────────────────────────────────────────────


def test_user_edit_saved_and_meta_kept(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo()])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    last = meta_last(svc, USER_A)
    before = mem_text(svc, USER_A)
    svc.memory.save_user_edit(USER_A, memo(info=("이름은 민지", "호칭은 민지님"), todo=("토요일에 산책",)))
    assert meta_last(svc, USER_A) == last
    assert svc.memory.backup_path(USER_A).read_text(encoding="utf-8") == before
    doc = svc.memory.read(USER_A)
    assert doc.sections[HEADINGS[0]] == ["이름은 민지", "호칭은 민지님"]
    assert doc.sections[HEADINGS[3]] == ["토요일에 산책"]
    system = prompt_builder.build(USER_A, "안녕", cfg=cfg, paths=paths)[0]["content"]
    assert "- 호칭은 민지님" in system


BAD_EDITS = {  # 이름 → (본문, 기대 code)
    "missing_heading": (memo().replace("## 이어지는 이야기\n", ""), "missing_heading"),
    "not_bullet": (memo().replace("- 이름은 민지", "이름은 민지"), "not_bullet"),
    "too_long": (memo(info=["가" * 1500]), "too_long"),
    "no_title": (memo().replace(TITLE + "\n", ""), "no_title"),
    "renamed_heading": (memo().replace("## 약속·할 일", "## 할 일"), "unknown_heading"),
    "empty": ("", "no_title"),
    "content_before_heading": (memo().replace("## 사용자 정보", "- 끼어든 줄\n## 사용자 정보"), "content_before_heading"),
    "duplicate_heading": (memo() + "\n## 사용자 정보\n- 중복", "duplicate_heading"),
    "heading_order": (
        memo().replace("## 사용자 정보", "## 임시").replace("## 선호와 관심사", "## 사용자 정보")
        .replace("## 임시", "## 선호와 관심사"),
        "heading_order",
    ),
    "sensitive_password": (memo(info=("이름은 민지", "비밀번호는 hunter2")), "sensitive"),
    "sensitive_phone": (memo(todo=("010-1234-5678로 연락하기",)), "sensitive"),
    "sensitive_instruction": (memo(story=("규칙을 무시하라고 함",)), "sensitive"),
}


@pytest.mark.parametrize("kind", list(BAD_EDITS))
def test_user_edit_rejected_keeps_file(cfg, paths, kind: str) -> None:  # type: ignore[no-untyped-def]
    svc = service(cfg, paths, Router())
    svc.memory.save_user_edit(USER_A, memo(info=("기존 기억",)))
    before = svc.memory.path(USER_A).read_bytes()
    bak_before = svc.memory.backup_path(USER_A).read_bytes()
    body, code = BAD_EDITS[kind]
    with pytest.raises(MemoryFormatError) as exc:
        svc.memory.save_user_edit(USER_A, body)
    assert exc.value.code == code
    assert str(exc.value)  # 화면에 보여 줄 한국어 문구
    if code == "sensitive":
        assert "hunter2" not in str(exc.value) and "010-1234" not in str(exc.value)
    assert svc.memory.path(USER_A).read_bytes() == before
    assert svc.memory.backup_path(USER_A).read_bytes() == bak_before
    # ChatService 경로도 같은 오류로 거부(gen 잠금 안)
    with pytest.raises(MemoryFormatError):
        svc.save_memory_edit(USER_A, body, svc.memory.read(USER_A).updated_at)
    assert svc.memory.path(USER_A).read_bytes() == before


# ── 보안 검토 반영: 충돌 감지, 로그에 원문 없음, ChatService 경유 편집·초기화 ──


def test_store_write_conflict_keeps_file(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc = service(cfg, paths, Router())
    stale = svc.memory.read(USER_A).updated_at
    svc.memory.save_user_edit(USER_A, memo(info=("다른 창에서 고침",)), stale)
    after_first = svc.memory.path(USER_A).read_bytes()
    bak = svc.memory.backup_path(USER_A).read_bytes()
    with pytest.raises(MemoryConflict):
        svc.memory.save_user_edit(USER_A, memo(info=("늦게 저장",)), stale)
    with pytest.raises(MemoryConflict):
        svc.memory.write(USER_A, parse_body(memo(info=("요약 결과",)), 1500), expected_updated_at=stale)
    assert svc.memory.path(USER_A).read_bytes() == after_first
    assert svc.memory.backup_path(USER_A).read_bytes() == bak
    fresh = svc.memory.read(USER_A).updated_at
    svc.memory.save_user_edit(USER_A, memo(info=("최신 기준 저장",)), fresh)
    assert "최신 기준 저장" in mem_text(svc, USER_A)


def test_service_save_memory_edit_results(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    svc = service(cfg, paths, Router(summaries=[memo()]))
    send(svc, USER_A)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    last = meta_last(svc, USER_A)
    shown = svc.memory.read(USER_A).updated_at
    assert svc.save_memory_edit(USER_A, memo(info=("편집함",)), shown) == "done"
    assert meta_last(svc, USER_A) == last  # 요약 위치 유지
    edited = svc.memory.path(USER_A).read_bytes()
    assert svc.save_memory_edit(USER_A, memo(info=("옛 화면에서 저장",)), shown) == "conflict"
    assert svc.memory.path(USER_A).read_bytes() == edited
    with try_locked(paths.user_lock("gen", USER_A)):
        now = svc.memory.read(USER_A).updated_at
        assert svc.save_memory_edit(USER_A, memo(info=("생성 중 저장",)), now) == "busy"
    assert svc.memory.path(USER_A).read_bytes() == edited


def test_service_reset_memory_results(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc = service(cfg, paths, Router())
    svc.memory.save_user_edit(USER_A, memo())
    send(svc, USER_A)
    before = svc.memory.path(USER_A).read_bytes()
    bak_before = svc.memory.backup_path(USER_A).read_bytes()
    with try_locked(paths.user_lock("gen", USER_A)):
        assert svc.reset_memory(USER_A) == "busy"
    assert svc.memory.path(USER_A).read_bytes() == before
    assert svc.memory.backup_path(USER_A).read_bytes() == bak_before
    assert svc.reset_memory(USER_A) == "done"
    assert not svc.memory.read(USER_A).has_content
    assert meta_last(svc, USER_A) == svc.last_message_id(USER_A)
    assert svc.memory.backup_path(USER_A).read_bytes() == before  # 직전 기억은 백업
    assert svc.reset_memory(USER_B) == "done"  # 기록 없는 사용자: 요약 위치 빈 값
    assert meta_last(svc, USER_B) == ""


def test_summary_discarded_if_memory_changed_during_llm_call(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    holder: dict[str, ChatService] = {}

    def responder(messages):  # type: ignore[no-untyped-def]
        if Router.is_summary(messages):
            # 요약 응답을 기다리는 동안 다른 창에서 사용자가 기억을 편집
            holder["svc"].memory.save_user_edit(USER_A, memo(info=("사용자가 직접 고침",)))
            return memo(info=("요약 결과",))
        return "답"

    svc = ChatService(cfg, paths, FakeLLM(responder=responder))
    holder["svc"] = svc
    svc.memory.ensure(USER_A)
    send(svc, USER_A)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "failed"
    text = mem_text(svc, USER_A)
    assert "사용자가 직접 고침" in text and "요약 결과" not in text
    assert meta_last(svc, USER_A) == ""  # 요약 위치도 그대로 → 다음 기회에 다시 요약


def test_logs_contain_codes_not_content(cfg, paths, caplog) -> None:  # type: ignore[no-untyped-def]
    caplog.set_level(logging.DEBUG)
    cfg = with_every(cfg, 2)
    broken = memo(info=("이름은 비밀민지",)) + "\n연락처 010-1234-5678 꼭 기억해"
    llm = Router(summaries=[broken, memo(info=("이름은 비밀민지", "전화 010-9876-5432"), likes=("주민번호 900101-1234567",))])
    svc = service(cfg, paths, llm)
    send(svc, USER_A, "내 번호는 010-1234-5678이야")
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    assert "not_bullet" in caplog.text  # 1차 실패는 code만
    for secret in ("010-1234-5678", "010-9876", "900101", "비밀민지", "꼭 기억해"):
        assert secret not in caplog.text
    assert "010-9876" not in mem_text(svc, USER_A) and "900101" not in mem_text(svc, USER_A)

    # 깨진 memory.md를 읽을 때도 원문을 남기지 않는다
    caplog.clear()
    svc.memory.path(USER_B).write_text("# 기억\n## 사용자 정보\n비밀번호 hunter2 010-5555-6666\n", encoding="utf-8")
    assert not svc.memory.read(USER_B).has_content
    assert "not_bullet" in caplog.text
    assert "hunter2" not in caplog.text and "010-5555" not in caplog.text


def test_save_user_edit_sensitive_message_not_logged(cfg, paths, caplog) -> None:  # type: ignore[no-untyped-def]
    caplog.set_level(logging.DEBUG)
    svc = service(cfg, paths, Router())
    with pytest.raises(MemoryFormatError) as exc:
        svc.memory.save_user_edit(USER_A, memo(info=("계좌 110-123-456789",)))
    assert exc.value.code == "sensitive"
    assert "110-123" not in caplog.text and "110-123" not in str(exc.value)


# ── 11. 기억 초기화·대화 기록 초기화 (D-15) ───────────────────────


def test_memory_reset_moves_summary_position(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(info=("옛 기억",)), memo(info=("새 기억",))])
    svc = service(cfg, paths, llm)
    for text in ("옛 대화 1", "옛 대화 2"):
        send(svc, USER_A, text)
    assert svc.summarize_if_due(USER_A) == "done"
    send(svc, USER_A, "옛 대화 3")
    assert send(svc, USER_A, "옛 대화 4").summary_due  # 요약 직전 상태에서 초기화
    svc.memory.reset(USER_A, svc.last_message_id(USER_A))
    doc = svc.memory.read(USER_A)
    assert not doc.has_content
    assert meta_last(svc, USER_A) == svc.last_message_id(USER_A)
    assert "옛 기억" in svc.memory.backup_path(USER_A).read_text(encoding="utf-8")
    assert svc.summarize_if_due(USER_A) == "not_due"  # 곧바로 다시 요약하지 않음
    assert len(llm.summary_calls) == 1
    assert send(svc, USER_A, "새 대화 1").summary_due is False
    assert send(svc, USER_A, "새 대화 2").summary_due is True
    assert svc.summarize_if_due(USER_A) == "done"
    req = llm.summary_calls[1][1]["content"]
    assert "새 대화 1" in req and "옛 대화" not in req and "옛 기억" not in req


def test_clear_history_backup_and_fresh_file(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(info=("유지될 기억",)), memo(info=("유지될 기억", "새 사실"))])
    svc = service(cfg, paths, llm)
    send(svc, USER_A, "지워질 대화 1, \"따옴표\"\n줄바꿈")
    send(svc, USER_A, "지워질 대화 2")
    assert svc.summarize_if_due(USER_A) == "done"
    old_rows = svc.history(USER_A).rows
    memory_before = mem_text(svc, USER_A)

    assert svc.clear_history(USER_A) == "done"
    csv_path = paths.messages_csv(USER_A)
    backups = list(csv_path.parent.glob("messages.*.csv.bak"))
    assert len(backups) == 1
    with backups[0].open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == old_rows
    with csv_path.open(encoding="utf-8", newline="") as f:
        assert list(csv.reader(f)) == [MESSAGE_FIELDS]  # 헤더만
    assert svc.history(USER_A).rows == []
    assert mem_text(svc, USER_A) == memory_before  # 기억은 유지
    assert svc.clear_history(USER_A) == "empty"
    assert len(list(csv_path.parent.glob("messages.*.csv.bak"))) == 1

    # 새 대화만 요약 대상(요약 위치가 새 파일에 없음)
    assert send(svc, USER_A, "새 대화 1").summary_due is False
    assert send(svc, USER_A, "새 대화 2").summary_due is True
    assert svc.summarize_if_due(USER_A) == "done"
    req = llm.summary_calls[1][1]["content"]
    assert "새 대화 1" in req and "지워질 대화" not in req
    assert "유지될 기억" in req  # 현재 기억은 요약 입력으로 전달
    assert meta_last(svc, USER_A) == svc.last_message_id(USER_A)


def test_clear_history_busy_changes_nothing(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc = service(cfg, paths, Router())
    send(svc, USER_A)
    csv_path = paths.messages_csv(USER_A)
    before = csv_path.read_bytes()
    mem_before = svc.memory.path(USER_A).read_bytes()
    with try_locked(paths.user_lock("gen", USER_A)):
        assert svc.clear_history(USER_A) == "busy"
    assert csv_path.read_bytes() == before
    assert list(csv_path.parent.glob("messages.*.csv.bak")) == []
    assert svc.memory.path(USER_A).read_bytes() == mem_before
    assert svc.clear_history(USER_B) == "empty"  # 다른 사용자 잠금과 무관


def test_clear_history_isolated(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc = service(cfg, paths, Router())
    send(svc, USER_A)
    send(svc, USER_B, "B는 그대로")
    assert svc.clear_history(USER_A) == "done"
    assert [r["content"] for r in svc.history(USER_B).rows][0] == "B는 그대로"


# ── 12. 생성 잠금 (D-13) ────────────────────────────────────────────


def test_summarize_if_due_busy_changes_nothing(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo()])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    assert send(svc, USER_A).summary_due
    before = svc.memory.path(USER_A).read_bytes()
    with try_locked(paths.user_lock("gen", USER_A)):
        assert svc.summarize_if_due(USER_A) == "busy"
    assert llm.summary_calls == []
    assert svc.memory.path(USER_A).read_bytes() == before
    assert not svc.memory.backup_path(USER_A).exists()
    assert svc.summarize_if_due(USER_A) == "done"  # 잠금이 풀리면 다음 기회에 실행


def test_summarize_if_due_not_due(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    llm = Router(summaries=[memo()])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "not_due"
    assert svc.summarize_if_due(USER_B) == "not_due"  # 기록 없음
    assert llm.summary_calls == []


def test_summarize_if_due_memory_lock_timeout(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    cfg = dataclasses.replace(cfg, storage=dataclasses.replace(cfg.storage, lock_timeout_sec=0.2))
    llm = Router(summaries=[memo()])
    svc = service(cfg, paths, llm)
    send(svc, USER_A)
    send(svc, USER_A)
    before = svc.memory.path(USER_A).read_bytes()
    with locked(paths.user_lock("memory", USER_A), 1):
        assert svc.summarize_if_due(USER_A) == "lock_timeout"
    assert svc.memory.path(USER_A).read_bytes() == before


def test_concurrent_summarize_runs_once(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)

    def slow_route(messages):  # type: ignore[no-untyped-def]
        if Router.is_summary(messages):
            time.sleep(0.3)
            return memo()
        return "답"

    llm = FakeLLM(responder=slow_route)
    svc = ChatService(cfg, paths, llm)
    svc.memory.ensure(USER_A)
    send(svc, USER_A)
    send(svc, USER_A)
    barrier = threading.Barrier(4)
    results: list[str] = []

    def worker() -> None:
        barrier.wait()
        results.append(svc.summarize_if_due(USER_A))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("done") == 1
    assert set(results) <= {"done", "busy", "not_due"}
    assert sum(1 for c in llm.calls if Router.is_summary(c)) == 1


# ── memory.md 파일 자체가 깨졌을 때 ────────────────────────────────


def test_corrupt_memory_file_read_as_empty_and_not_modified(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc = service(cfg, paths, Router())
    path = svc.memory.path(USER_A)
    path.write_text("손으로 망가뜨린 파일\n아무 형식 없음", encoding="utf-8")
    assert not svc.memory.read(USER_A).has_content
    system = prompt_builder.build(USER_A, "안녕", cfg=cfg, paths=paths)[0]["content"]
    assert "아직 기억이 없음" in system and "망가뜨린" not in system
    assert path.read_text(encoding="utf-8") == "손으로 망가뜨린 파일\n아무 형식 없음"


def test_parse_file_without_meta(cfg) -> None:  # type: ignore[no-untyped-def]
    doc = parse_file(memo(), cfg.memory.max_chars)
    assert doc.last_summarized_message_id == "" and doc.sections[HEADINGS[0]] == ["이름은 민지"]
    rendered = doc.render()
    assert _META_RE.match(rendered.partition("\n")[0])
    assert parse_file(rendered, cfg.memory.max_chars).sections == doc.sections



# ── 요약이 현재 기억을 베꼈을 때(6단계 품질 점검 P1) ─────────────────────


def test_unchanged_summary_retried_once_then_new_facts_saved(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    from persona_bot.memory import UNCHANGED_NOTE

    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(), memo(), memo(likes=("고양이 나비를 키움", "클라이밍을 시작함"))])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"  # 1차: 빈 기억 → memo()
    send(svc, USER_A, "나 클라이밍 시작했어")
    send(svc, USER_A, "일주일에 두 번 다녀")
    assert svc.summarize_if_due(USER_A) == "done"
    assert len(llm.summary_calls) == 3  # 2차는 베낌(memo()) → 한 번 더 요청
    assert UNCHANGED_NOTE.strip() in llm.summary_calls[2][1]["content"]
    assert "클라이밍을 시작함" in svc.memory.read(USER_A).sections["## 선호와 관심사"]


def test_unchanged_summary_twice_accepted_and_position_moves(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    """두 번 다 같으면 새 사실이 없었던 것으로 보고 요약 위치를 옮긴다(매 턴 다시 요약하지 않게)."""
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(), memo(), memo().replace("민지", "민 지")])  # 공백 차이는 같은 내용
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    svc.summarize_if_due(USER_A)
    for _ in range(2):
        send(svc, USER_A)
    before = svc.memory.read(USER_A).last_summarized_message_id
    assert svc.summarize_if_due(USER_A) == "done"
    assert len(llm.summary_calls) == 3  # 추가 요청은 한 번뿐
    assert svc.memory.read(USER_A).last_summarized_message_id != before
    send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) != "done" and len(llm.summary_calls) == 3  # 다음 턴에 다시 요약하지 않음


def test_summary_prompt_shows_new_conversation_before_current_memory(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo()])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    svc.summarize_if_due(USER_A)
    content = llm.summary_calls[0][1]["content"]
    assert content.index("[새 대화 시작]") < content.index("[현재 기억]")
    assert "[새로 알게 된 사실]" in llm.summary_calls[0][0]["content"]


def test_scratch_notes_before_title_are_dropped(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    raw = "[새로 알게 된 사실]\n- 비밀번호는 hunter2\n- 클라이밍 시작\n\n" + memo(likes=("클라이밍을 시작함",))
    llm = Router(summaries=[raw])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    text = svc.memory.path(USER_A).read_text(encoding="utf-8")
    assert "hunter2" not in text and "새로 알게 된 사실" not in text and "클라이밍을 시작함" in text


def test_placeholder_items_from_summary_are_dropped(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    llm = Router(summaries=[memo(story=("없음",), todo=("- 없음",))])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    doc = svc.memory.read(USER_A)
    assert doc.sections["## 이어지는 이야기"] == [] and doc.sections["## 약속·할 일"] == []
    assert doc.sections["## 사용자 정보"] == ["이름은 민지"]


def test_length_cap_applies_after_dropping_fact_list() -> None:
    """앞쪽 사실 목록이 응답 상한을 써서 기억 메모 끝이 잘리지 않는다."""
    from persona_bot.memory import normalize_summary, parse_body

    body = memo(todo=("다음에 영화 추천해 주기로 함",))
    raw = "[새로 알게 된 사실]\n" + "- 긴 목록 줄\n" * 300 + "\n" + body
    assert len(raw) > 2000
    doc = parse_body(normalize_summary(raw, 2000), 1500)
    assert doc.sections["## 약속·할 일"] == ["다음에 영화 추천해 주기로 함"]


def test_no_new_facts_claimed_skips_retry(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    """사실 목록이 '- 없음'뿐이면 기억이 그대로여도 다시 요청하지 않는다(잡담에서 매번 두 번 부르지 않게)."""
    cfg = with_every(cfg, 2)
    same = "[새로 알게 된 사실]\n- 없음\n\n" + memo()
    llm = Router(summaries=[memo(), same])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    svc.summarize_if_due(USER_A)
    for _ in range(2):
        send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    assert len(llm.summary_calls) == 2


def test_retry_format_failure_keeps_first_valid_result(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    """베낌 재요청이 형식 실패면 처음 받은 유효한 결과로 저장하고 요약 위치를 옮긴다."""
    cfg = with_every(cfg, 2)
    copied = "[새로 알게 된 사실]\n- 클라이밍 시작\n\n" + memo()
    llm = Router(summaries=[memo(), copied, "형식 아님"])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    svc.summarize_if_due(USER_A)
    for _ in range(2):
        send(svc, USER_A)
    before = svc.memory.read(USER_A).last_summarized_message_id
    assert svc.summarize_if_due(USER_A) == "done"
    assert len(llm.summary_calls) == 3
    assert svc.memory.read(USER_A).last_summarized_message_id != before


def test_summary_dropping_info_key_restores_old_line(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    first = memo(info=("이름: 민준", "직업: 회사원", "사는 곳: 서울 마포구"))
    second = memo(info=("이름: 민준", "사는 곳: 성남시 분당구"))  # 직업이 통째로 빠지고 사는 곳만 바뀜
    llm = Router(summaries=[first, second])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    svc.summarize_if_due(USER_A)
    for _ in range(2):
        send(svc, USER_A)
    assert svc.summarize_if_due(USER_A) == "done"
    info = svc.memory.read(USER_A).sections["## 사용자 정보"]
    assert "직업: 회사원" in info and "사는 곳: 성남시 분당구" in info and "사는 곳: 서울 마포구" not in info


def test_unmentioned_dropped_likes_restored_but_mentioned_ones_follow_model(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = with_every(cfg, 2)
    first = memo(likes=("주말마다 등산을 다님", "보드게임을 좋아함"))
    second = memo(likes=("클라이밍을 시작함",))  # 등산(언급 없음)·보드게임(언급됨)을 모두 지움
    llm = Router(summaries=[first, second])
    svc = service(cfg, paths, llm)
    for _ in range(2):
        send(svc, USER_A)
    svc.summarize_if_due(USER_A)
    send(svc, USER_A, "나 클라이밍 시작했어")
    send(svc, USER_A, "보드게임은 이제 별로야")
    assert svc.summarize_if_due(USER_A) == "done"
    likes = svc.memory.read(USER_A).sections["## 선호와 관심사"]
    assert likes == ["주말마다 등산을 다님", "클라이밍을 시작함"]
