"""5단계 스트리밍·애니메이션 테스트 (기획서 5.3, 10.2-5, 13.2, 13.3, 0.1 D-21~D-24).

FakeLLM과 tmp_path만 쓴다. OllamaClient는 내부 `_client`를 가짜 객체로 바꿔 실제 서버 없이 확인한다.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import re
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import httpx
import ollama
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import check_data
from persona_bot.avatar import AVATAR_CSS, STATES, AvatarService, AvatarView, image_tag, load_default_svg, make_service, render_html
from persona_bot.chat_service import ChatService, new_request_id
from persona_bot.config import ConfigError, load_config, parse_config
from persona_bot.llm import FakeLLM, LLMError, OllamaClient, StreamCleaner
from persona_bot.paths import Paths
from persona_bot.persona import (
    PERSONA_FIELDS,
    Anchor,
    PersonaError,
    PersonaStore,
    format_anchor,
    make_persona,
    parse_anchor,
    validate_anchor,
)
from persona_bot.storage import LockBusy, try_locked
from persona_bot.ui.chat import safe_stream

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
ASSETS = ROOT / "assets" / "avatars"
USER_A = "a" * 32
USER_B = "b" * 32


# ── 1. StreamCleaner ──────────────────────────────────────────────────


def _run(pieces: list[str], max_chars: int = 2000) -> tuple[list[str], str]:
    """조각별 출력 목록과 finish 출력."""
    c = StreamCleaner(max_chars)
    outs = [c.feed(p) for p in pieces]
    return outs, c.finish()


def _joined(pieces: list[str], max_chars: int = 2000) -> str:
    outs, tail = _run(pieces, max_chars)
    return "".join(outs) + tail


def test_cleaner_open_tag_split_across_chunks() -> None:
    outs, tail = _run(["앞<th", "ink>생각", "중</th", "ink>뒤"])
    assert "".join(outs) + tail == "앞뒤"
    assert outs[0] == "앞"  # 태그 앞부분 "<th"는 보류
    assert "생각" not in "".join(outs) and "<" not in "".join(outs)


def test_cleaner_tag_split_one_char_at_a_time() -> None:
    text = "안녕<think>비밀 생각</think>하세요"
    assert _joined(list(text)) == "안녕하세요"


def test_cleaner_case_insensitive() -> None:
    assert _joined(["<THINK>숨김</Think>보임"]) == "보임"
    assert _joined(["<Th", "InK>숨김</tHI", "nk>보임"]) == "보임"


def test_cleaner_close_tag_only_drops_tag() -> None:
    # 여는 태그 없이 닫는 태그만: 이미 보인 글자는 되돌릴 수 없으니 태그만 버린다(D-21)
    assert _joined(["이미 보인 글", "</think>이어짐"]) == "이미 보인 글이어짐"
    assert _joined(["생각</th", "ink>답"]) == "생각답"


def test_cleaner_unclosed_think_is_dropped() -> None:
    outs, tail = _run(["답 먼저 ", "<think>끝나지 않은 생각", " 계속"])
    assert "".join(outs) == "답 먼저 "
    assert tail == ""


@pytest.mark.parametrize("pieces,expected", [(["a<t"], "a<t"), (["끝<thi"], "끝<thi"), (["x</thin"], "x</thin"), (["a", "<"], "a<")])
def test_cleaner_tag_prefix_tail_released_on_finish(pieces: list[str], expected: str) -> None:
    outs, tail = _run(pieces)
    assert "".join(outs) + tail == expected
    assert tail  # 보류했던 꼬리가 finish에서 나온다


def test_cleaner_plain_angle_brackets_pass() -> None:
    text = "3 < 5 이고 a<b, <tag> 와 <thinker>도 그대로"
    assert _joined([text]) == text
    assert _joined(list(text)) == text


def test_cleaner_strips_leading_whitespace_only() -> None:
    assert _joined(["  ", "\n", " 안녕 ", " 하세요 "]) == "안녕  하세요 "
    assert _joined(["<think>x</think>\n\n", "답"]) == "답"


def test_cleaner_max_chars_exact_and_full() -> None:
    c = StreamCleaner(5)
    assert c.feed("abc") == "abc" and not c.full
    assert c.feed("defg") == "de"
    assert c.full and c.emitted == 5
    assert c.feed("더") == "" and c.finish() == ""


def test_cleaner_max_chars_counts_after_strip_and_think() -> None:
    c = StreamCleaner(4)
    assert c.feed("  <think>생각생각생각</think>가나") == "가나"
    assert not c.full
    assert c.feed("다라마") == "다라"
    assert c.full and c.emitted == 4


# ── 2. ReplyTurn / ChatService ─────────────────────────────────────────


def _svc(cfg, paths, **kw) -> tuple[ChatService, FakeLLM]:  # type: ignore[no-untyped-def]
    llm = FakeLLM(**kw)
    return ChatService(cfg, paths, llm), llm


def _rows(svc: ChatService, uid: str = USER_A) -> list[tuple[str, str, str]]:
    return [(r["role"], r["content"], r["status"]) for r in svc.history(uid).rows]


def _lock_free(paths: Paths, uid: str = USER_A) -> bool:
    try:
        with try_locked(paths.user_lock("gen", uid)):
            return True
    except LockBusy:
        return False


def test_stream_ok_saved(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths, responses=["반가워요, 오늘 어때요?"], chunk_size=2)
    rid = new_request_id()
    with svc.stream_reply(USER_A, rid, "안녕") as turn:
        assert turn.started
        assert _lock_free(paths) is False  # 스트리밍 중 잠금 유지
        assert _rows(svc) == [("user", "안녕", "ok")]  # 들어갈 때 사용자 메시지 저장
        chunks = list(turn.chunks())
    assert len(chunks) > 1 and "".join(chunks) == "반가워요, 오늘 어때요?"
    assert turn.received == "반가워요, 오늘 어때요?"
    assert turn.outcome.status == "ok" and turn.outcome.reply == "반가워요, 오늘 어때요?"
    assert _rows(svc) == [("user", "안녕", "ok"), ("assistant", "반가워요, 오늘 어때요?", "ok")]
    assert {r["request_id"] for r in svc.history(USER_A).rows} == {rid}
    assert _lock_free(paths) and llm.closed_early == 0


def test_stream_mid_error_saves_partial(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths, responses=[["앞부분 ", "답변이", LLMError("timeout"), "안 옴"]])
    out = svc.process(USER_A, new_request_id(), "길게 말해 줘")
    assert out.status == "partial" and out.reply == "앞부분 답변이"
    assert out.message and out.message.startswith("답변이 중간에 끊겼어요")
    assert cfg.llm.small_model_hint in out.message  # timeout 안내도 함께
    assert out.retryable is True and out.summary_due is False
    assert _rows(svc) == [("user", "길게 말해 줘", "ok"), ("assistant", "앞부분 답변이", "partial")]
    assert _lock_free(paths)


def test_stream_error_before_first_chunk_saves_error_row(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths, responses=[[LLMError("not_running"), "x"]])
    out = svc.process(USER_A, new_request_id(), "안녕")
    assert out.status == "error" and "ollama serve" in (out.message or "") and out.retryable
    assert _rows(svc) == [("user", "안녕", "ok"), ("assistant", "", "error")]
    assert _lock_free(paths)


def test_stream_model_missing_not_retryable(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths, responses=[LLMError("model_missing")])
    out = svc.process(USER_A, new_request_id(), "안녕")
    assert out.status == "error" and out.retryable is False


def test_stream_think_only_is_empty_error(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths, responses=[["<think>생각만", " 하다가</think>", "   "]])
    out = svc.process(USER_A, new_request_id(), "안녕")
    assert out.status == "error" and out.message == "답변을 만들지 못했어요. 다시 보내 주세요."
    assert out.retryable
    assert _rows(svc) == [("user", "안녕", "ok"), ("assistant", "", "error")]


class FakeStop(BaseException):
    """Streamlit StopException(BaseException) 흉내."""


def test_base_exception_mid_stream_saves_partial_and_propagates(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths, responses=["가나다라마바사아자차"], chunk_size=2)
    with pytest.raises(FakeStop):
        with svc.stream_reply(USER_A, new_request_id(), "새로고침") as turn:
            for i, _chunk in enumerate(turn.chunks()):
                if i == 1:
                    raise FakeStop()
    assert turn.outcome.status == "partial" and turn.outcome.reply == "가나다라"
    assert _rows(svc)[-1] == ("assistant", "가나다라", "partial")
    assert llm.closed_early == 1  # LLM 스트림을 닫아 생성을 멈춤
    assert _lock_free(paths)
    # 다음 요청은 정상
    assert svc.process(USER_A, new_request_id(), "다시").status == "ok"


def test_base_exception_before_any_chunk_saves_error(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths, responses=["답"])
    with pytest.raises(FakeStop):
        with svc.stream_reply(USER_A, new_request_id(), "바로 중단") as turn:
            raise FakeStop()
    assert turn.outcome.status == "error"
    assert _rows(svc) == [("user", "바로 중단", "ok"), ("assistant", "", "error")]
    assert _lock_free(paths)


def test_exception_after_full_receive_saves_ok(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths, responses=["다 받은 답"])
    with pytest.raises(FakeStop):
        with svc.stream_reply(USER_A, new_request_id(), "질문") as turn:
            assert "".join(turn.chunks()) == "다 받은 답"
            raise FakeStop()
    assert turn.outcome.status == "ok"
    assert _rows(svc)[-1] == ("assistant", "다 받은 답", "ok")
    assert _lock_free(paths) and llm.closed_early == 0


def test_second_request_busy_while_streaming(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths, responses=["첫 번째 답변입니다"], chunk_size=3)
    other_tab = ChatService(cfg, paths, FakeLLM())  # 같은 사용자의 다른 창
    streaming, release = threading.Event(), threading.Event()
    result: dict[str, Any] = {}

    def worker() -> None:
        try:
            with svc.stream_reply(USER_A, new_request_id(), "첫 요청") as turn:
                for i, _ in enumerate(turn.chunks()):
                    if i == 0:
                        streaming.set()
                        release.wait(10)
            result["outcome"] = turn.outcome
        except BaseException as exc:  # noqa: BLE001
            result["error"] = exc
            streaming.set()

    t = threading.Thread(target=worker)
    t.start()
    try:
        assert streaming.wait(10)
        busy = other_tab.process(USER_A, new_request_id(), "두 번째 요청")
        assert busy.status == "busy" and busy.keep_input
        assert other_tab.process(USER_B, new_request_id(), "나는 B").status == "ok"  # 다른 사용자는 무관
    finally:
        release.set()
        t.join(10)
    assert "error" not in result and result["outcome"].status == "ok"
    assert [r[1] for r in _rows(svc)] == ["첫 요청", "첫 번째 답변입니다"]  # 두 번째 요청은 저장되지 않음
    # 끝난 뒤에는 잠금이 풀려 다음 요청이 처리됨
    assert other_tab.process(USER_A, new_request_id(), "두 번째 요청").status == "ok"


def test_other_user_lock_does_not_block(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths, responder=lambda m: f"{m[-1]['content'][0]} 답")
    with svc.stream_reply(USER_A, new_request_id(), "A 질문") as turn_a:
        assert turn_a.started
        out_b = svc.process(USER_B, new_request_id(), "B 질문")
        assert out_b.status == "ok"
        list(turn_a.chunks())
    assert _rows(svc, USER_A)[-1][2] == "ok"
    assert [r[1] for r in _rows(svc, USER_B)] == ["B 질문", "B 답"]
    assert all("A" not in r[1] for r in _rows(svc, USER_B))


def test_max_response_chars_truncates_as_ok(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths, responses=["가" * 30], max_chars=10, chunk_size=4)
    out = svc.process(USER_A, new_request_id(), "길게")
    assert out.status == "ok" and out.reply == "가" * 10
    assert _rows(svc)[-1] == ("assistant", "가" * 10, "ok")
    assert llm.closed_early == 0


def test_partial_and_error_do_not_advance_summary(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    cfg = dataclasses.replace(cfg, memory=dataclasses.replace(cfg.memory, summarize_every_turns=2))
    svc, _ = _svc(cfg, paths, responses=["첫 답", ["끊긴", LLMError("other")], LLMError("timeout"), "둘째 답"])
    assert svc.process(USER_A, new_request_id(), "1").summary_due is False
    assert svc.process(USER_A, new_request_id(), "2").status == "partial"
    assert svc.process(USER_A, new_request_id(), "3").status == "error"
    rows = svc.history(USER_A).rows
    assert svc._summarizer.is_due(USER_A, rows) is False  # ok 1개뿐(D-5)
    out = svc.process(USER_A, new_request_id(), "4")
    assert out.status == "ok" and out.summary_due is True


def test_rejected_paths_do_not_start_or_hold_lock(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths, responses=["답"])
    rid = new_request_id()
    assert svc.process(USER_A, rid, "처음").status == "ok"
    n_calls = len(llm.calls)

    cases = [
        (rid, "다른 내용", "duplicate_request"),
        (new_request_id(), "처음", "duplicate_content"),
        (new_request_id(), "   ", "invalid"),
        (new_request_id(), "x" * (cfg.chat.max_input_chars + 1), "invalid"),
    ]
    for request_id, text, status in cases:
        with svc.stream_reply(USER_A, request_id, text) as turn:
            assert turn.started is False
            assert list(turn.chunks()) == []
            assert _lock_free(paths)
        assert turn.outcome.status == status, (text[:10], turn.outcome)
        assert _lock_free(paths)
    assert len(svc.history(USER_A).rows) == 2  # 아무것도 더 저장하지 않음
    assert len(llm.calls) == n_calls  # LLM을 부르지 않음


def test_busy_path_does_not_start(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths)
    with try_locked(paths.user_lock("gen", USER_A)):
        with svc.stream_reply(USER_A, new_request_id(), "다른 창") as turn:
            assert turn.started is False
        assert turn.outcome.status == "busy"
    assert svc.history(USER_A).rows == [] and llm.calls == []
    assert _lock_free(paths)


def test_prompt_build_lock_timeout_saves_nothing(cfg, paths, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from persona_bot import chat_service
    from persona_bot.storage import StorageLockTimeout

    def boom(*a, **kw):  # type: ignore[no-untyped-def]
        raise StorageLockTimeout("personas.lock")

    monkeypatch.setattr(chat_service.prompt_builder, "build", boom)
    svc, llm = _svc(cfg, paths)
    with svc.stream_reply(USER_A, new_request_id(), "보낼 말") as turn:
        assert turn.started is False
    assert turn.outcome.status == "lock_timeout" and turn.outcome.keep_input
    assert svc.history(USER_A).rows == [] and llm.calls == []  # 답 없는 사용자 메시지가 남지 않음
    assert _lock_free(paths)


def test_prompt_build_other_error_propagates_without_user_row(cfg, paths, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from persona_bot import chat_service

    def boom(*a, **kw):  # type: ignore[no-untyped-def]
        raise RuntimeError("조립 실패")

    monkeypatch.setattr(chat_service.prompt_builder, "build", boom)
    svc, _ = _svc(cfg, paths)
    with pytest.raises(RuntimeError):
        svc.process(USER_A, new_request_id(), "보낼 말")
    assert svc.history(USER_A).rows == []
    assert _lock_free(paths)


@pytest.mark.parametrize("exc_type", ["oserror", "lock_timeout"])
def test_is_due_failure_still_ok(cfg, paths, monkeypatch, exc_type: str) -> None:  # type: ignore[no-untyped-def]
    from persona_bot.storage import StorageLockTimeout

    svc, _ = _svc(cfg, paths, responses=["저장된 답"])

    def broken(*a, **kw):  # type: ignore[no-untyped-def]
        raise OSError("disk") if exc_type == "oserror" else StorageLockTimeout("memory.lock")

    monkeypatch.setattr(svc._summarizer, "is_due", broken)
    out = svc.process(USER_A, new_request_id(), "질문")
    assert out.status == "ok" and out.reply == "저장된 답" and out.summary_due is False
    assert _rows(svc)[-1] == ("assistant", "저장된 답", "ok")
    assert _lock_free(paths)


def test_reply_turn_cannot_be_reentered(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths, responses=["한 번", "두 번"])
    turn = svc.stream_reply(USER_A, new_request_id(), "질문")
    with turn:
        list(turn.chunks())
    assert turn.outcome.status == "ok"
    with pytest.raises(RuntimeError):
        with turn:
            pass
    assert len(svc.history(USER_A).rows) == 2 and len(llm.calls) == 1
    assert _lock_free(paths)


def test_reply_turn_rejected_turn_cannot_be_reentered(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths)
    turn = svc.stream_reply(USER_A, new_request_id(), "  ")
    with turn:
        pass
    with pytest.raises(RuntimeError):
        turn.__enter__()


def test_chunks_after_exit_does_not_call_llm(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths, responses=["답"])
    with svc.stream_reply(USER_A, new_request_id(), "질문") as turn:
        pending = turn.chunks()  # 만들기만 하고 읽지 않음
    assert turn.outcome.status == "error"  # 0자 → error 행
    assert list(pending) == [] and list(turn.chunks()) == []
    assert llm.calls == []  # 잠금 없이 스트림을 열지 않음
    assert _rows(svc)[-1] == ("assistant", "", "error")


def test_chunks_resumed_after_exit_yields_nothing_more(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = _svc(cfg, paths, responses=["가나다라마바"], chunk_size=2)
    with svc.stream_reply(USER_A, new_request_id(), "질문") as turn:
        it = turn.chunks()
        assert next(it) == "가나"
    assert turn.outcome.status == "partial" and llm.closed_early == 1
    assert list(it) == []  # with 밖에서 이어 읽어도 더 나오지 않음
    assert turn.outcome.status == "partial" and len(svc.history(USER_A).rows) == 2


def test_fake_llm_record_calls_and_closed_early(cfg) -> None:  # type: ignore[no-untyped-def]
    from persona_bot.llm import create_llm

    quiet = FakeLLM(responses=["답"], record_calls=False)
    assert "".join(quiet.stream_chat(MSG)) == "답" and quiet.calls == []
    loud = FakeLLM(responses=["답"])
    loud.chat(MSG)
    assert loud.calls == [MSG]
    app_llm = create_llm(cfg.llm)  # provider=fake 앱 경로
    assert isinstance(app_llm, FakeLLM)
    list(app_llm.stream_chat(MSG))
    app_llm.chat(MSG)
    assert app_llm.calls == []

    mid = FakeLLM(responses=[["앞", LLMError("other")]])
    with pytest.raises(LLMError):
        list(mid.stream_chat(MSG))
    assert mid.closed_early == 1  # 중간 예외도 '끝까지 가지 못한 스트림'
    full = FakeLLM(responses=["가" * 20], max_chars=5)
    assert "".join(full.stream_chat(MSG)) == "가" * 5 and full.closed_early == 0  # 길이 제한은 정상 종료
    empty = FakeLLM(responses=["<think>x</think>"])
    with pytest.raises(LLMError):
        list(empty.stream_chat(MSG))
    assert empty.closed_early == 0


def test_retry_allow_repeat_skips_duplicate_window(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = _svc(cfg, paths, responses=[LLMError("timeout"), "다시 받은 답"])
    assert svc.process(USER_A, new_request_id(), "질문").status == "error"
    assert svc.process(USER_A, new_request_id(), "질문").status == "duplicate_content"
    out = svc.process(USER_A, new_request_id(), "질문", allow_repeat=True)
    assert out.status == "ok" and out.reply == "다시 받은 답"


# ── 3. OllamaClient.stream_chat (가짜 _client) ─────────────────────────


def _part(text: str) -> SimpleNamespace:
    return SimpleNamespace(message=SimpleNamespace(content=text))


class FakeStream:
    """ollama 스트림 흉내. 원소가 예외면 그 자리에서 발생. close 호출을 기록한다."""

    def __init__(self, items: list[Any]) -> None:
        self._items = list(items)
        self.closed = False
        self.consumed = 0

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        if not self._items:
            raise StopIteration
        item = self._items.pop(0)
        if isinstance(item, BaseException):
            raise item
        self.consumed += 1
        return _part(item)

    def close(self) -> None:
        self.closed = True


class FakeOllama:
    def __init__(self, *streams: FakeStream) -> None:
        self.streams = list(streams)
        self.calls: list[dict[str, Any]] = []

    def chat(self, **kw: Any) -> FakeStream:
        self.calls.append(kw)
        return self.streams.pop(0)


def _client(cfg, monkeypatch, *streams: FakeStream, **llm_overrides) -> tuple[OllamaClient, FakeOllama]:  # type: ignore[no-untyped-def]
    client = OllamaClient(dataclasses.replace(cfg.llm, **llm_overrides))
    fake = FakeOllama(*streams)
    monkeypatch.setattr(client, "_client", fake)
    return client, fake


MSG = [{"role": "user", "content": "안녕"}]


def test_ollama_stream_passes_chunks(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    stream = FakeStream(["<think>숨김</think>", "  안녕", "하세", "요"])
    client, fake = _client(cfg, monkeypatch, stream)
    assert list(client.stream_chat(MSG, temperature=0.3)) == ["안녕", "하세", "요"]
    kw = fake.calls[0]
    assert kw["stream"] is True and kw["think"] is False
    assert kw["options"] == {"temperature": 0.3, "num_ctx": cfg.llm.num_ctx}
    assert stream.closed  # 끝나면 응답 스트림을 닫음


def test_ollama_stream_retries_without_think(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    first = FakeStream([ollama.ResponseError('"qwen" does not support thinking', 400)])
    second = FakeStream(["답", "이에요"])
    client, fake = _client(cfg, monkeypatch, first, second)
    assert "".join(client.stream_chat(MSG)) == "답이에요"
    assert len(fake.calls) == 2
    assert "think" in fake.calls[0] and "think" not in fake.calls[1]
    assert fake.calls[1]["stream"] is True


def test_ollama_stream_other_response_error_not_retried(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    client, fake = _client(cfg, monkeypatch, FakeStream([ollama.ResponseError("model 'x' not found", 404)]))
    with pytest.raises(LLMError) as exc:
        list(client.stream_chat(MSG))
    assert exc.value.kind == "model_missing" and len(fake.calls) == 1


def test_ollama_stream_consumer_close_closes_response(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    stream = FakeStream(["하나", "둘", "셋", "넷"])
    client, _ = _client(cfg, monkeypatch, stream)
    gen = client.stream_chat(MSG)
    assert next(gen) == "하나"
    assert not stream.closed
    gen.close()
    assert stream.closed
    assert stream.consumed <= 2  # 더 읽지 않음


def test_ollama_stream_max_chars_stops_and_closes(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    stream = FakeStream(["가나다", "라마바", "사아자", "차카타"])
    client, _ = _client(cfg, monkeypatch, stream, max_response_chars=5)
    assert "".join(client.stream_chat(MSG)) == "가나다라마"
    assert stream.closed and stream.consumed == 2


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("refused"),
        httpx.ConnectTimeout("timeout on connect"),
        ConnectionRefusedError("refused"),
    ],
)
def test_ollama_stream_connection_error_not_running(cfg, monkeypatch, exc: BaseException) -> None:  # type: ignore[no-untyped-def]
    client, _ = _client(cfg, monkeypatch, FakeStream([exc]))
    with pytest.raises(LLMError) as err:
        list(client.stream_chat(MSG))
    assert err.value.kind == "not_running"


def test_ollama_stream_mid_error_classified(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    stream = FakeStream(["앞부분", httpx.ReadTimeout("slow")])
    client, _ = _client(cfg, monkeypatch, stream)
    got: list[str] = []
    with pytest.raises(LLMError) as err:
        for chunk in client.stream_chat(MSG):
            got.append(chunk)
    assert got == ["앞부분"] and err.value.kind == "timeout"


@pytest.mark.parametrize("items", [[], ["   "], ["<think>생각만</think>", "\n"]])
def test_ollama_stream_zero_chars_is_empty(cfg, monkeypatch, items: list[str]) -> None:  # type: ignore[no-untyped-def]
    client, _ = _client(cfg, monkeypatch, FakeStream(items))
    with pytest.raises(LLMError) as err:
        list(client.stream_chat(MSG))
    assert err.value.kind == "empty"


# ── 4. avatar render_html / resolve_anchor ─────────────────────────────


def _png(size: tuple[int, int] = (16, 16)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 100, 50)).save(buf, "PNG")
    return buf.getvalue()


def _image_view(anchor: tuple[int, ...] | None) -> AvatarView:
    return AvatarView(kind="image", markup=image_tag(_png()), anchor=Anchor(*anchor) if anchor else None)


_ON_ATTR = re.compile(r"\son[a-z]+\s*=", re.I)


def _classes(html: str) -> str:
    """래퍼 div의 class 값(CSS 안의 선택자 이름과 구분)."""
    m = re.search(r'<div class="([^"]*)" role="img"', html)
    assert m, html[-200:]
    return m.group(1)


def _assert_safe(html: str) -> None:
    assert "<script" not in html.lower() and "javascript:" not in html.lower()
    assert not _ON_ATTR.search(html)
    assert "http" not in html
    assert "\n" not in html and "\r" not in html


def test_states_constant() -> None:
    assert STATES == ("idle", "thinking", "speaking", "error")


@pytest.mark.parametrize("state", ["idle", "thinking", "speaking", "error"])
@pytest.mark.parametrize("gender", ["female", "male", "neutral"])
def test_render_html_states_svg(state: str, gender: str) -> None:
    html = render_html(load_default_svg(ASSETS, gender), state)
    assert f'class="pb-avatar state-{state}"' in html
    assert sum(f"state-{s}\"" in html for s in STATES) == 1
    _assert_safe(html)


@pytest.mark.parametrize("state", ["idle", "thinking", "speaking", "error"])
def test_render_html_states_image(state: str) -> None:
    html = render_html(_image_view((38, 68, True)), state)
    assert f"pb-avatar state-{state} pb-raster" in html
    _assert_safe(html)


@pytest.mark.parametrize("bad", ["talking", "", "IDLE", "idle "])
def test_render_html_unknown_state(bad: str) -> None:
    with pytest.raises(ValueError):
        render_html(load_default_svg(ASSETS, "neutral"), bad)


def test_render_html_overlay_on_positions() -> None:
    html = render_html(_image_view((40, 70, True)), "speaking")
    assert html.count('class="pb-lid pb-lid-l" style="left:25.00%;top:36.00%;width:20.00%;height:9.00%"') == 1
    assert html.count('class="pb-lid pb-lid-r" style="left:55.00%;top:36.00%;width:20.00%;height:9.00%"') == 1
    assert 'class="pb-mouth" style="left:41.00%;top:67.00%;width:18.00%;height:7.00%"' in html
    assert _classes(html) == "pb-avatar state-speaking pb-raster"


def test_render_html_overlay_off() -> None:
    html = render_html(_image_view((40, 70, False)), "idle")
    assert _classes(html) == "pb-avatar state-idle pb-raster pb-no-overlay"
    assert 'class="pb-lid' not in html and 'class="pb-mouth' not in html and 'class="pb-dots' not in html
    # 오버레이가 없는 이미지에는 guide를 붙이지 않는다
    assert "pb-guide" not in _classes(render_html(_image_view((40, 70, False)), "idle", guide=True))


def test_render_html_image_without_anchor_has_no_overlay() -> None:
    html = render_html(_image_view(None), "idle")
    assert "pb-no-overlay" in _classes(html) and 'class="pb-lid' not in html


def test_render_html_guide_class() -> None:
    html = render_html(_image_view((38, 68, True)), "idle", guide=True)
    assert _classes(html) == "pb-avatar state-idle pb-raster pb-guide"
    svg_html = render_html(load_default_svg(ASSETS, "female"), "idle", guide=True)
    assert _classes(svg_html) == "pb-avatar state-idle"  # SVG에는 오버레이가 없음


def test_css_has_keyframes_and_no_js() -> None:
    for name in ("pb-blink", "pb-dot", "pb-open", "pb-closed", "pb-lid", "pb-breathe"):
        assert f"@keyframes {name}{{" in AVATAR_CSS
    assert "<script" not in AVATAR_CSS.lower() and "javascript:" not in AVATAR_CSS.lower()
    assert "<" not in AVATAR_CSS and "http" not in AVATAR_CSS
    assert "prefers-reduced-motion" in AVATAR_CSS
    for state in STATES:
        assert f"state-{state}" in AVATAR_CSS
    # 오른쪽 눈만 0.08초 늦게, 같은 9초 주기(D-23)
    assert "pb-blink 9s infinite" in AVATAR_CSS and "pb-blink 9s .08s infinite" in AVATAR_CSS
    # 입 0.18초 교대(0.36초 주기의 절반)
    assert "pb-open .36s steps(1,end)" in AVATAR_CSS


def _blink_times(css: str) -> list[float]:
    m = re.search(r"@keyframes pb-blink\{(.*?)\}\}?", css)
    assert m
    closed = re.search(r"([\d.%,]+)\{transform:scaleY\(\.1\)\}", css)
    assert closed
    return [float(p.rstrip("%")) for p in closed.group(1).split(",")]


def test_blink_interval_between_3_and_6_sec() -> None:
    pcts = _blink_times(AVATAR_CSS)
    assert len(pcts) == 2
    period = 9.0
    gaps = [(pcts[1] - pcts[0]) / 100 * period, (100 - pcts[1] + pcts[0]) / 100 * period]
    assert all(3 <= g <= 6 for g in gaps), gaps


@pytest.fixture
def svc(cfg, paths) -> AvatarService:  # type: ignore[no-untyped-def]
    return make_service(cfg.avatar, paths, cfg.storage.lock_timeout_sec)


def _persona(anchor: str = "", avatar: str = "custom"):  # type: ignore[no-untyped-def]
    p = make_persona("하람", "female", "20s", [], "haeyo", avatar=avatar)
    return dataclasses.replace(p, avatar_anchor=anchor)


def test_resolve_anchor_default_saved_invalid(cfg, svc: AvatarService) -> None:  # type: ignore[no-untyped-def]
    default = Anchor(cfg.avatar.overlay_eye_pct, cfg.avatar.overlay_mouth_pct, True)
    assert svc.resolve_anchor(_persona("")) == default
    assert svc.resolve_anchor(_persona("50|80|off")) == Anchor(50, 80, False)
    for bad in ("99|68|on", "abc", "38|68", "38|68|yes", "-1|68|on"):
        assert svc.resolve_anchor(_persona(bad)) == default


def test_resolve_anchor_uses_config_default(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    c = dataclasses.replace(cfg, avatar=dataclasses.replace(cfg.avatar, overlay_eye_pct=20, overlay_mouth_pct=40))
    s = make_service(c.avatar, paths, c.storage.lock_timeout_sec)
    assert s.resolve_anchor(_persona("")) == Anchor(20, 40, True)


def test_view_carries_anchor_for_image(cfg, paths, svc: AvatarService) -> None:  # type: ignore[no-untyped-def]
    uid = uuid.uuid4().hex
    store = PersonaStore(paths, 5)
    store.save(uid, make_persona("하람", "female", "20s", [], "haeyo", avatar_anchor="45|75|on"))
    svc.upload(uid, "me.png", _png((64, 64)))
    p = store.get(uid)
    assert p is not None and p.avatar == "custom" and p.avatar_anchor == "45|75|on"
    view = svc.view(uid, p)
    assert view.kind == "image" and view.anchor == Anchor(45, 75, True)
    assert 'style="left:25.00%;top:41.00%;width:20.00%;height:9.00%"' in render_html(view, "idle")
    # SVG 보기에는 anchor가 없음
    assert svc.view(uid, p, use_custom=False).anchor is None


# ── 5. persona anchor / config ─────────────────────────────────────────


def test_anchor_format_and_parse() -> None:
    assert format_anchor(38, 68, True) == "38|68|on"
    assert format_anchor(15, 90, False) == "15|90|off"
    assert parse_anchor("") is None and parse_anchor("   ") is None
    assert parse_anchor("38|68|on") == Anchor(38, 68, True)
    assert parse_anchor(" 15|35|off ") == Anchor(15, 35, False)
    assert parse_anchor("70|90|on") == Anchor(70, 90, True)


def test_anchor_layout_format_and_parse() -> None:
    """가로 위치·눈 간격·크기(D-30). 기본 배치면 옛 3칸 형식 그대로 저장한다."""
    assert format_anchor(38, 68, True, 50, 30, 100) == "38|68|on"
    assert format_anchor(31, 66, True, 50, 18, 70) == "31|66|on|50|18|70"
    assert parse_anchor("31|66|on|50|18|70") == Anchor(31, 66, True, 50, 18, 70)
    assert validate_anchor("31|66|on|050|18|070") == "31|66|on|50|18|70"
    assert validate_anchor("38|68|on|50|30|100") == "38|68|on"


@pytest.mark.parametrize(
    "bad", ["38|68|on|24|30|100", "38|68|on|76|30|100", "38|68|on|50|7|100", "38|68|on|50|51|100",
            "38|68|on|50|30|39", "38|68|on|50|30|201", "38|68|on|50|30", "38|68|on|50|30|100|1", "38|68|on|a|30|100"],
)
def test_anchor_layout_invalid(bad: str) -> None:
    with pytest.raises(PersonaError):
        parse_anchor(bad)


def test_overlay_layout_geometry() -> None:
    """얼굴 가운데 50, 눈 간격 18, 크기 50% → 눈꺼풀 폭 10%, 중심 41%·59%, 입 폭 9%."""
    html = render_html(_image_view((31, 66, True, 50, 18, 50)), "idle")
    assert 'class="pb-lid pb-lid-l" style="left:36.00%;top:29.00%;width:10.00%;height:4.50%"' in html
    assert 'class="pb-lid pb-lid-r" style="left:54.00%;top:29.00%;width:10.00%;height:4.50%"' in html
    assert 'class="pb-mouth" style="left:45.50%;top:64.50%;width:9.00%;height:3.50%"' in html
    # 옛 3칸 값은 5단계와 같은 자리에 그린다
    legacy = render_html(_image_view((38, 68, True)), "idle")
    assert 'style="left:25.00%;top:34.00%;width:20.00%;height:9.00%"' in legacy
    assert 'style="left:41.00%;top:65.00%;width:18.00%;height:7.00%"' in legacy


def test_anchor_normalized() -> None:
    assert validate_anchor("038|068|on") == "38|68|on"
    assert validate_anchor("  40|70|off\t") == "40|70|off"
    assert validate_anchor("") == ""
    assert make_persona("하람", "female", "20s", [], "haeyo", avatar_anchor="040|70|on").avatar_anchor == "40|70|on"


@pytest.mark.parametrize(
    "bad",
    ["14|68|on", "71|68|on", "38|34|on", "38|91|on", "38|68", "38|68|on|x", "38|68|ON", "38|68|true",
     "a|68|on", "38.5|68|on", "-5|68|on", "38,68,on", "38|6 8|on", "３８|68|on",
     # ASCII 0-9 1~3자리만(보안 검토): 위첨자·4자리 이상·아주 긴 숫자열
     "²|68|on", "38|¹|on", "٣٨|68|on", "0038|68|on", "1" * 5000 + "|68|on", "38|" + "9" * 5000 + "|on"],
)
def test_anchor_invalid(bad: str) -> None:
    with pytest.raises(PersonaError):
        parse_anchor(bad)
    with pytest.raises(PersonaError):
        make_persona("하람", "female", "20s", [], "haeyo", avatar_anchor=bad)


def test_anchor_surrounding_whitespace_is_trimmed() -> None:
    # 앞뒤 공백·줄바꿈은 strip으로 정리된다(값 자체는 올바름)
    assert parse_anchor("38|68|on\n") == Anchor(38, 68, True)


@pytest.mark.parametrize("bad", ["²|68|on", "1" * 5000 + "|68|on", "0038|68|on"])
def test_bad_digit_anchor_row_reads_default(paths, bad: str) -> None:  # type: ignore[no-untyped-def]
    """'²'·아주 긴 숫자열이 든 행에서 from_row·get이 예외로 멈추지 않고 기본 위치로 읽으며, check_data는 오류로 보고."""
    from persona_bot.persona import from_row, to_row

    uid = uuid.uuid4().hex
    row = to_row(uid, make_persona("하람", "female", "20s", ["다정한"], "haeyo"))
    row["avatar_anchor"] = bad
    p = from_row(row)
    assert p.bot_name == "하람" and p.avatar_anchor == ""

    paths.personas_csv.parent.mkdir(parents=True, exist_ok=True)
    with paths.personas_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PERSONA_FIELDS)
        w.writeheader()
        w.writerow(row)
    got = PersonaStore(paths, 5).get(uid)
    assert got is not None and got.bot_name == "하람" and got.avatar_anchor == ""
    s = make_service(load_config(ROOT / "config.toml", env={}).avatar, paths, 5)
    assert s.resolve_anchor(dataclasses.replace(got, avatar_anchor=bad)) == Anchor(38, 68, True)

    problems: list[str] = []
    check_data.check_personas(paths.data_dir, {uid}, problems)
    assert len(problems) == 1 and "avatar_anchor" in problems[0]


def test_persona_fields_anchor_last() -> None:
    assert PERSONA_FIELDS[-1] == "avatar_anchor"


LEGACY_FIELDS = [f for f in PERSONA_FIELDS if f != "avatar_anchor"]


def _write_legacy(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEGACY_FIELDS)
        w.writeheader()
        w.writerows(rows)


def _legacy_row(uid: str, name: str) -> dict[str, str]:
    return {
        "user_id": uid, "bot_name": name, "gender_expression": "female", "age_group": "20s",
        "personality": "다정한", "speech_style": "haeyo", "avatar": "default", "updated_at": "2026-01-01T00:00:00+09:00",
    }


def test_legacy_personas_csv_read_and_upgraded_on_save(paths) -> None:  # type: ignore[no-untyped-def]
    a, b = uuid.uuid4().hex, uuid.uuid4().hex
    _write_legacy(paths.personas_csv, [_legacy_row(a, "옛에이"), _legacy_row(b, "옛비")])
    store = PersonaStore(paths, 5)
    pa = store.get(a)
    assert pa is not None and pa.bot_name == "옛에이" and pa.avatar_anchor == ""
    store.save(a, dataclasses.replace(pa, avatar_anchor="40|70|off"))
    with paths.personas_csv.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == PERSONA_FIELDS
        rows = {r["user_id"]: r for r in reader}
    assert rows[a]["avatar_anchor"] == "40|70|off"
    assert rows[b]["avatar_anchor"] == "" and rows[b]["bot_name"] == "옛비"  # 다른 행도 새 헤더로 유지
    assert store.get(b).bot_name == "옛비"  # type: ignore[union-attr]


def test_legacy_personas_csv_passes_check_data(paths, capsys) -> None:  # type: ignore[no-untyped-def]
    a = uuid.uuid4().hex
    _write_legacy(paths.personas_csv, [_legacy_row(a, "옛에이")])
    problems: list[str] = []
    check_data.check_personas(paths.data_dir, {a}, problems)
    assert problems == []


def test_bad_anchor_row_still_reads_persona(paths) -> None:  # type: ignore[no-untyped-def]
    store = PersonaStore(paths, 5)
    bad, good = uuid.uuid4().hex, uuid.uuid4().hex
    store.save(bad, make_persona("깨진", "male", "30s", [], "banmal"))
    store.save(good, make_persona("정상", "female", "20s", [], "haeyo", avatar_anchor="38|68|on"))
    with paths.personas_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["user_id"] == bad:
            r["avatar_anchor"] = "999|<b>|on"
    with paths.personas_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=PERSONA_FIELDS)
        w.writeheader()
        w.writerows(rows)
    p = store.get(bad)
    assert p is not None and p.bot_name == "깨진" and p.avatar_anchor == ""
    assert store.get(good).avatar_anchor == "38|68|on"  # type: ignore[union-attr]
    problems: list[str] = []
    check_data.check_personas(paths.data_dir, {bad, good}, problems)
    assert len(problems) == 1 and "avatar_anchor" in problems[0] and "<b>" not in problems[0]


def _raw() -> dict:
    import tomllib

    with (ROOT / "config.toml").open("rb") as f:
        return tomllib.load(f)


@pytest.mark.parametrize(
    "key,value",
    [("overlay_eye_pct", 14), ("overlay_eye_pct", 71), ("overlay_mouth_pct", 34), ("overlay_mouth_pct", 91),
     ("overlay_eye_pct", "38"), ("overlay_mouth_pct", 68.5)],
)
def test_config_overlay_out_of_range_rejected(key: str, value: object) -> None:
    raw = _raw()
    raw["avatar"][key] = value
    with pytest.raises(ConfigError):
        parse_config(raw, ROOT, env={})


def test_config_overlay_bounds_accepted() -> None:
    raw = _raw()
    raw["avatar"]["overlay_eye_pct"], raw["avatar"]["overlay_mouth_pct"] = 15, 90
    cfg = parse_config(raw, ROOT, env={})
    assert (cfg.avatar.overlay_eye_pct, cfg.avatar.overlay_mouth_pct) == (15, 90)
    assert load_config(ROOT / "config.toml", env={}).avatar.overlay_eye_pct == 38


def test_config_overlay_missing_rejected() -> None:
    raw = _raw()
    del raw["avatar"]["overlay_mouth_pct"]
    with pytest.raises(ConfigError):
        parse_config(raw, ROOT, env={})


# ── 7. safe_stream ──────────────────────────────────────────────────────


def test_safe_stream_joins_split_image_syntax() -> None:
    out = list(safe_stream(["보세요", "!", "[x](http://e/a.png)"]))
    assert "".join(out) == r"보세요!\[x](http://e/a.png)"
    assert "![" not in "".join(out)


def test_safe_stream_split_after_bracket_and_double_bang() -> None:
    assert "![" not in "".join(safe_stream(["와!", "!", "[", "x](http://e/a.png)"]))
    assert "".join(safe_stream(["![x", "](http://e/a.png)"])) == r"!\[x](http://e/a.png)"


def test_safe_stream_on_first_called_once() -> None:
    calls: list[int] = []
    out = list(safe_stream(["가", "나", "다"], lambda: calls.append(1)))
    assert out == ["가", "나", "다"] and calls == [1]


def test_safe_stream_on_first_waits_for_text() -> None:
    calls: list[str] = []

    def chunks() -> Iterator[str]:
        yield "!"
        calls.append("after-first-chunk")
        yield "안녕"

    out = list(safe_stream(chunks(), lambda: calls.append("first")))
    assert out == ["!안녕"]
    assert calls == ["after-first-chunk", "first"]  # "!"만 왔을 때는 아직 부르지 않음


def test_safe_stream_trailing_bang_emitted() -> None:
    calls: list[int] = []
    assert list(safe_stream(["좋아요", "!"], lambda: calls.append(1))) == ["좋아요", "!"]
    assert calls == [1]
    calls.clear()
    assert list(safe_stream(["!"], lambda: calls.append(1))) == ["!"]  # "!" 하나뿐이어도 나오고 on_first 1번
    assert calls == [1]
    assert list(safe_stream([])) == []


# ── 6. UI (AppTest) ─────────────────────────────────────────────────────


@pytest.fixture
def ui_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    text = (ROOT / "config.toml").read_text(encoding="utf-8")
    text = text.replace('provider = "ollama"', 'provider = "fake"', 1)
    text = text.replace('data_dir = "data"', f'data_dir = "{(tmp_path / "data").as_posix()}"', 1)
    assert 'assets_dir = "assets/avatars"' in text and "duplicate_window_sec = 3" in text
    text = text.replace('assets_dir = "assets/avatars"', f'assets_dir = "{ASSETS.as_posix()}"', 1)
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("PERSONA_CONFIG", str(path))
    return path


def _use_llm(monkeypatch: pytest.MonkeyPatch, llm: FakeLLM) -> None:
    from persona_bot.ui import context

    monkeypatch.setattr(context, "create_llm", lambda cfg: llm)


def _button(at: AppTest, label: str, *, sidebar: bool = False):  # type: ignore[no-untyped-def]
    buttons = at.sidebar.button if sidebar else at.button
    return next(b for b in buttons if b.label == label)


def _chat_ready(username: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    at.text_input(key="signup_username").input(username)
    at.text_input(key="signup_password").input("password123")
    at.text_input(key="signup_confirm").input("password123")
    _button(at, "가입하기").click().run()
    _button(at, "저장").click().run()
    assert not at.exception and len(at.chat_input) == 1
    return at


def _left_captions(at: AppTest) -> list[str]:
    return [c.value for c in at.columns[0].caption]


def _left_avatar(at: AppTest) -> str:
    htmls = [m.value for m in at.columns[0].markdown if "pb-avatar" in m.value]
    assert len(htmls) == 1
    return htmls[0]


def _messages_csv(ui_config: Path, at: AppTest) -> list[dict[str, str]]:
    path = ui_config.parent / "data" / "users" / at.session_state["user_id"] / "messages.csv"
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_ui_stream_ok_returns_to_idle(ui_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_llm(monkeypatch, FakeLLM(responses=["스트리밍으로 온 답이에요"], chunk_size=2))
    at = _chat_ready("stream01")
    assert "상태: 대기 중" in _left_captions(at)
    at.chat_input[0].set_value("안녕").run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert at.chat_message[1].markdown[0].value == "스트리밍으로 온 답이에요"
    assert "상태: 대기 중" in _left_captions(at)
    assert "state-idle" in _left_avatar(at)
    assert at.chat_input[0].disabled is False
    assert "pending" not in at.session_state and at.session_state["generating"] is False
    rows = _messages_csv(ui_config, at)
    assert [(r["role"], r["content"], r["status"]) for r in rows] == [
        ("user", "안녕", "ok"), ("assistant", "스트리밍으로 온 답이에요", "ok"),
    ]


def test_ui_stream_image_syntax_neutralized(ui_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_llm(monkeypatch, FakeLLM(responses=[["그림", "!", "[x](http://evil.example/a.png)"]]))
    at = _chat_ready("stream02")
    at.chat_input[0].set_value("그림 보여 줘").run()
    assert not at.exception
    shown = at.chat_message[1].markdown[0].value
    assert "![" not in shown and r"!\[x]" in shown
    assert all(not m.proto.allow_html for m in at.chat_message[1].markdown)


def test_ui_error_shows_notice_status_and_retry(ui_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_llm(monkeypatch, FakeLLM(responses=[LLMError("not_running"), "다시 받은 답"]))
    at = _chat_ready("stream03")
    at.chat_input[0].set_value("응답해 줘").run()
    assert not at.exception
    assert any("ollama serve" in e.value for e in at.error)
    assert "상태: 연결 오류" in _left_captions(at)
    assert "state-error" in _left_avatar(at)
    assert any("답변을 만들지 못했어요" in c.value for c in at.chat_message[1].caption)
    at.run()  # 다시 그려도 error 표정 유지
    assert "상태: 연결 오류" in _left_captions(at)

    _button(at, "다시 보내기").click().run()
    assert not at.exception
    assert "상태: 대기 중" in _left_captions(at)
    assert not any("ollama serve" in e.value for e in at.error)
    rows = _messages_csv(ui_config, at)
    assert [(r["role"], r["status"]) for r in rows] == [
        ("user", "ok"), ("assistant", "error"), ("user", "ok"), ("assistant", "ok"),
    ]
    assert rows[-1]["content"] == "다시 받은 답"


def test_ui_partial_shows_cut_notice(ui_config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_llm(monkeypatch, FakeLLM(responses=[["앞부분 ", "답변", LLMError("timeout")]]))
    at = _chat_ready("stream04")
    at.chat_input[0].set_value("길게").run()
    assert not at.exception
    assert any(e.value.startswith("답변이 중간에 끊겼어요") for e in at.error)
    assert any(b.label == "다시 보내기" for b in at.button)
    assert "상태: 연결 오류" in _left_captions(at)
    assert at.chat_message[1].markdown[0].value == "앞부분 답변"
    assert any("중간에 끊겼어요" in c.value for c in at.chat_message[1].caption)
    rows = _messages_csv(ui_config, at)
    assert rows[-1]["status"] == "partial" and rows[-1]["content"] == "앞부분 답변"


def _personas_rows(ui_config: Path) -> dict[str, dict[str, str]]:
    with (ui_config.parent / "data" / "personas.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == PERSONA_FIELDS
        return {r["user_id"]: r for r in reader}


def test_ui_overlay_controls_saved(ui_config: Path) -> None:
    at = _chat_ready("stream05")
    uid = at.session_state["user_id"]
    c = load_config(ui_config)
    make_service(c.avatar, Paths(c.storage.data_dir), 5).upload(uid, "me.png", _png((128, 128)))
    at.run()
    assert 'class="pb-lid pb-lid-l" style="left:25.00%;top:34.00%;width:20.00%;height:9.00%"' in _left_avatar(at)  # 기본 위치(38-4)로 오버레이
    _button(at, "페르소나 수정", sidebar=True).click().run()
    assert not at.exception
    assert at.toggle(key="pf_overlay").value is True
    assert at.slider(key="pf_eye").value == 38 and at.slider(key="pf_mouth").value == 68
    assert (at.slider(key="pf_eye").min, at.slider(key="pf_eye").max) == (15, 70)
    assert (at.slider(key="pf_mouth").min, at.slider(key="pf_mouth").max) == (35, 90)

    at.slider(key="pf_eye").set_value(45).run()
    at.slider(key="pf_mouth").set_value(80).run()
    preview = [m.value for m in at.markdown if "pb-avatar" in m.value]
    assert len(preview) == 1 and "pb-guide" in _classes(preview[0]) and 'style="left:25.00%;top:41.00%;width:20.00%;height:9.00%"' in preview[0]
    assert _personas_rows(ui_config)[uid]["avatar_anchor"] == ""  # 저장 전에는 반영 안 됨
    _button(at, "저장").click().run()
    assert not at.exception
    assert _personas_rows(ui_config)[uid]["avatar_anchor"] == "45|80|on"
    main = _left_avatar(at)
    assert 'style="left:25.00%;top:41.00%;width:20.00%;height:9.00%"' in main and 'style="left:41.00%;top:77.00%;width:18.00%;height:7.00%"' in main and "pb-guide" not in _classes(main)

    _button(at, "페르소나 수정", sidebar=True).click().run()
    assert at.slider(key="pf_eye").value == 45
    at.toggle(key="pf_overlay").set_value(False).run()
    assert not at.exception
    assert not [s for s in at.slider if s.key in ("pf_eye", "pf_mouth")]  # 끄면 슬라이더 숨김
    _button(at, "저장").click().run()
    assert not at.exception
    assert _personas_rows(ui_config)[uid]["avatar_anchor"] == "45|80|off"
    main = _left_avatar(at)
    assert "pb-no-overlay" in _classes(main) and 'class="pb-lid' not in main


def test_ui_overlay_layout_sliders_saved(ui_config: Path) -> None:
    """가로 위치·눈 간격·크기 슬라이더(D-30)도 미리보기와 저장에 반영된다."""
    at = _chat_ready("stream08")
    uid = at.session_state["user_id"]
    c = load_config(ui_config)
    make_service(c.avatar, Paths(c.storage.data_dir), 5).upload(uid, "me.png", _png((128, 128)))
    at.run()
    _button(at, "페르소나 수정", sidebar=True).click().run()
    assert (at.slider(key="pf_center").value, at.slider(key="pf_gap").value, at.slider(key="pf_size").value) == (50, 30, 100)
    at.slider(key="pf_gap").set_value(18).run()
    at.slider(key="pf_size").set_value(50).run()
    at.slider(key="pf_center").set_value(52).run()
    preview = [m.value for m in at.markdown if "pb-avatar" in m.value][0]
    assert 'class="pb-lid pb-lid-l" style="left:38.00%;top:36.00%;width:10.00%;height:4.50%"' in preview
    _button(at, "저장").click().run()
    assert not at.exception
    assert _personas_rows(ui_config)[uid]["avatar_anchor"] == "38|68|on|52|18|50"
    _button(at, "페르소나 수정", sidebar=True).click().run()
    assert at.slider(key="pf_gap").value == 18 and at.slider(key="pf_size").value == 50


def test_ui_overlay_toggle_keeps_unsaved_slider_values(ui_config: Path) -> None:
    """저장 전에 슬라이더를 옮기고 오버레이를 껐다 켜도 옮긴 값이 남고, 끈 채 저장해도 그 값으로 저장된다."""
    at = _chat_ready("stream07")
    uid = at.session_state["user_id"]
    c = load_config(ui_config)
    make_service(c.avatar, Paths(c.storage.data_dir), 5).upload(uid, "me.png", _png((128, 128)))
    at.run()
    _button(at, "페르소나 수정", sidebar=True).click().run()
    at.slider(key="pf_eye").set_value(50).run()
    at.slider(key="pf_mouth").set_value(75).run()
    at.toggle(key="pf_overlay").set_value(False).run()
    at.toggle(key="pf_overlay").set_value(True).run()
    assert not at.exception
    assert at.slider(key="pf_eye").value == 50 and at.slider(key="pf_mouth").value == 75
    at.toggle(key="pf_overlay").set_value(False).run()
    _button(at, "저장").click().run()
    assert not at.exception
    assert _personas_rows(ui_config)[uid]["avatar_anchor"] == "50|75|off"


def test_ui_default_svg_user_has_no_overlay_controls(ui_config: Path) -> None:
    at = _chat_ready("stream06")
    _button(at, "페르소나 수정", sidebar=True).click().run()
    assert not at.exception
    assert len(at.toggle) == 0 and len(at.slider) == 0
    _button(at, "저장").click().run()
    assert _personas_rows(ui_config)[at.session_state["user_id"]]["avatar_anchor"] == ""
