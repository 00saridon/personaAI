from __future__ import annotations

import threading
import time

import pytest

from persona_bot import prompt_builder
from persona_bot.chat_service import ChatService, new_request_id
from persona_bot.llm import FakeLLM, LLMError
from persona_bot.storage import MessageStore, try_locked

USER_A = "a" * 32
USER_B = "b" * 32


def make_service(cfg, paths, **llm_kwargs) -> tuple[ChatService, FakeLLM]:  # type: ignore[no-untyped-def]
    llm = FakeLLM(**llm_kwargs)
    return ChatService(cfg, paths, llm), llm


def test_basic_send_saves_user_then_assistant(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = make_service(cfg, paths, responses=["반가워요!"])
    out = svc.process(USER_A, new_request_id(), "안녕")
    assert out.status == "ok" and out.reply == "반가워요!"
    rows = svc.history(USER_A).rows
    assert [(r["role"], r["content"], r["status"]) for r in rows] == [
        ("user", "안녕", "ok"),
        ("assistant", "반가워요!", "ok"),
    ]
    assert rows[0]["request_id"] == rows[1]["request_id"]
    assert rows[1]["model"] == "fake-model"


def test_history_survives_new_service_instance(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = make_service(cfg, paths)
    svc.process(USER_A, new_request_id(), "기억해 줘")
    fresh, _ = make_service(cfg, paths)  # 재접속(새 세션) 흉내
    assert [r["content"] for r in fresh.history(USER_A).rows][0] == "기억해 줘"


def test_request_id_is_idempotent(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = make_service(cfg, paths)
    rid = new_request_id()
    assert svc.process(USER_A, rid, "한 번만").status == "ok"
    assert svc.process(USER_A, rid, "한 번만").status == "duplicate_request"
    assert len(svc.history(USER_A).rows) == 2
    assert len(llm.calls) == 1


def test_same_content_within_window_ignored(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = make_service(cfg, paths)
    assert svc.process(USER_A, new_request_id(), "연타").status == "ok"
    out = svc.process(USER_A, new_request_id(), "연타")
    assert out.status == "duplicate_content" and "이미 보냈" in (out.message or "")
    assert svc.process(USER_A, new_request_id(), "연타", allow_repeat=True).status == "ok"  # 재시도 버튼


def test_same_content_after_window_allowed(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    import dataclasses

    cfg = dataclasses.replace(cfg, chat=dataclasses.replace(cfg.chat, duplicate_window_sec=0.2))
    svc, _ = make_service(cfg, paths)
    svc.process(USER_A, new_request_id(), "다시")
    time.sleep(0.3)
    assert svc.process(USER_A, new_request_id(), "다시").status == "ok"


def test_generation_lock_blocks_second_tab(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, _ = make_service(cfg, paths)
    with try_locked(paths.user_lock("gen", USER_A)):
        out = svc.process(USER_A, new_request_id(), "다른 탭")
    assert out.status == "busy" and out.keep_input
    assert svc.history(USER_A).rows == []
    # 다른 사용자는 영향 없음
    assert svc.process(USER_B, new_request_id(), "나는 B").status == "ok"


def test_concurrent_same_request(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    def slow(_):  # type: ignore[no-untyped-def]
        time.sleep(0.2)
        return "답"

    svc, _ = make_service(cfg, paths, responder=slow)
    rid = new_request_id()
    barrier = threading.Barrier(5)
    statuses: list[str] = []

    def worker() -> None:
        barrier.wait()
        statuses.append(svc.process(USER_A, rid, "동시에").status)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert statuses.count("ok") == 1
    assert set(statuses) <= {"ok", "busy", "duplicate_request"}
    assert len(svc.history(USER_A).rows) == 2


@pytest.mark.parametrize("kind", ["not_running", "model_missing", "timeout", "empty"])
def test_llm_error_saves_user_and_error_row(cfg, paths, kind: str) -> None:  # type: ignore[no-untyped-def]
    svc, _ = make_service(cfg, paths, responses=[LLMError(kind)])
    out = svc.process(USER_A, new_request_id(), "응답해 줘")
    assert out.status == "error" and out.message
    rows = svc.history(USER_A).rows
    assert [(r["role"], r["status"]) for r in rows] == [("user", "ok"), ("assistant", "error")]
    assert rows[1]["content"] == ""


def test_input_validation(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = make_service(cfg, paths)
    assert svc.process(USER_A, new_request_id(), "   ").status == "invalid"
    out = svc.process(USER_A, new_request_id(), "가" * (cfg.chat.max_input_chars + 5))
    assert out.status == "invalid" and "5자" in (out.message or "")
    assert svc.process(USER_A, new_request_id(), "가" * cfg.chat.max_input_chars).status == "ok"
    assert len(llm.calls) == 1


def test_prompt_excludes_current_request_and_errors(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    svc, llm = make_service(cfg, paths, responses=["첫 답", LLMError("timeout"), "셋째 답"])
    svc.process(USER_A, new_request_id(), "첫 질문")
    svc.process(USER_A, new_request_id(), "둘째 질문")
    svc.process(USER_A, new_request_id(), "셋째 질문")
    sent = llm.calls[-1]
    assert sent[0]["role"] == "system"
    assert [m["content"] for m in sent[1:]] == ["첫 질문", "첫 답", "둘째 질문", "셋째 질문"]
    assert sum(1 for m in sent if m["content"] == "셋째 질문") == 1  # D-1: 이번 입력은 한 번만


def test_recent_selection_budget(cfg) -> None:  # type: ignore[no-untyped-def]
    rows = [
        {"request_id": f"r{i}", "role": "user" if i % 2 == 0 else "assistant", "content": "가" * 100,
         "status": "ok"}
        for i in range(30)
    ]
    picked = prompt_builder.select_recent(rows, exclude_request_id=None, max_count=12, max_chars=6000)
    assert len(picked) == 12
    picked = prompt_builder.select_recent(rows, exclude_request_id=None, max_count=12, max_chars=350)
    assert len(picked) == 3  # 최신 3개(300자)까지, 4번째부터 예산 초과로 제외
    assert picked[-1]["role"] == "assistant"  # 가장 최근 메시지가 마지막


def test_system_prompt_has_default_persona_and_no_memory(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    messages = prompt_builder.build(USER_A, "안녕", cfg=cfg, paths=paths)
    system = messages[0]["content"]
    assert '"하람"' in system and "20대" in system and "다정한, 호기심 많은" in system
    assert "~해요" in system and "아직 기억이 없음" in system
    assert messages[-1] == {"role": "user", "content": "안녕"}


def test_message_store_rejects_bad_user_id(cfg, paths) -> None:  # type: ignore[no-untyped-def]
    store = MessageStore(paths, cfg.storage.lock_timeout_sec)
    with pytest.raises(ValueError):
        store.load("../" + "a" * 29)
