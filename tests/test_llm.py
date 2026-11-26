from __future__ import annotations

import httpx
import ollama
import pytest

from persona_bot.llm import LLMError, OllamaClient, _classify, clean_response, user_facing_message


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>생각</think>안녕하세요", "안녕하세요"),
        ("<THINK>a\nb</THINK>\n  답변  ", "답변"),
        ("앞<think>x</think>뒤", "앞뒤"),
        ("생각만 하다 끝</think>최종 답", "최종 답"),
        ("답변<think>닫히지 않은 생각", "답변"),
        ("<think>전부 생각</think>", ""),
        ("  평범한 답변 \n", "평범한 답변"),
    ],
)
def test_clean_response_removes_think(raw: str, expected: str) -> None:
    assert clean_response(raw, 2000) == expected


def test_clean_response_truncates() -> None:
    assert clean_response("가" * 50, 10) == "가" * 10


def test_error_classification() -> None:
    assert _classify(ConnectionError("x")).kind == "not_running"
    assert _classify(httpx.ReadTimeout("t")).kind == "timeout"
    assert _classify(ollama.ResponseError("model 'x' not found", 404)).kind == "model_missing"
    assert _classify(ollama.ResponseError("model requires more system memory", 500)).kind == "resource"
    assert _classify(ValueError("?")).kind == "other"


def test_user_messages_follow_spec(cfg) -> None:  # type: ignore[no-untyped-def]
    llm = cfg.llm
    assert "ollama serve" in user_facing_message(LLMError("not_running"), llm)
    assert f"ollama pull {llm.model}" in user_facing_message(LLMError("model_missing"), llm)
    assert llm.small_model_hint in user_facing_message(LLMError("timeout"), llm)
    assert llm.small_model_hint in user_facing_message(LLMError("resource"), llm)
    assert "다시 보내" in user_facing_message(LLMError("empty"), llm)


def test_ollama_client_unreachable_raises_not_running(cfg) -> None:  # type: ignore[no-untyped-def]
    import dataclasses

    # 아무도 듣지 않는 포트. Ollama가 꺼진 상황을 흉내 낸다.
    llm_cfg = dataclasses.replace(cfg.llm, base_url="http://127.0.0.1:9", request_timeout_sec=2)
    client = OllamaClient(llm_cfg)
    with pytest.raises(LLMError) as exc:
        client.chat([{"role": "user", "content": "안녕"}])
    assert exc.value.kind == "not_running"
    assert client.health().kind == "not_running"


def test_ollama_client_sends_think_and_options(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[dict] = []

    class Resp:
        class message:  # noqa: N801
            content = "<think>숨김</think>안녕하세요"

    client = OllamaClient(cfg.llm)
    monkeypatch.setattr(client._client, "chat", lambda **kw: calls.append(kw) or Resp())
    assert client.chat([{"role": "user", "content": "hi"}], temperature=0.2) == "안녕하세요"
    assert calls[0]["think"] is False
    assert calls[0]["options"] == {"temperature": 0.2, "num_ctx": cfg.llm.num_ctx}
    assert "think" not in calls[0]["options"]


def test_ollama_client_retries_without_think(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls: list[dict] = []

    class Resp:
        class message:  # noqa: N801
            content = "답"

    def fake_chat(**kw):  # type: ignore[no-untyped-def]
        calls.append(kw)
        if "think" in kw:
            raise ollama.ResponseError('"x" does not support thinking', 400)
        return Resp()

    client = OllamaClient(cfg.llm)
    monkeypatch.setattr(client._client, "chat", fake_chat)
    assert client.chat([{"role": "user", "content": "hi"}]) == "답"
    assert len(calls) == 2 and "think" not in calls[1]


def test_empty_response_is_error(cfg, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    class Resp:
        class message:  # noqa: N801
            content = "<think>생각만</think>   "

    client = OllamaClient(cfg.llm)
    monkeypatch.setattr(client._client, "chat", lambda **kw: Resp())
    with pytest.raises(LLMError) as exc:
        client.chat([{"role": "user", "content": "hi"}])
    assert exc.value.kind == "empty"
