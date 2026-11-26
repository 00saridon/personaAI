"""LLM 호출 (기획서 5.3, 0.1 D-3·D-4).

- OllamaClient: 로컬 Ollama. 매 요청마다 messages 전체를 보낸다(무상태).
- FakeLLM: 테스트 전용. Ollama 없이 동작한다.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Iterator, Protocol, Sequence

import httpx
import ollama

from .config import LLMConfig

log = logging.getLogger(__name__)

Message = dict[str, str]

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN_TAIL = re.compile(r"<think>.*\Z", re.S | re.I)


class LLMError(Exception):
    """kind: not_running / model_missing / resource / timeout / empty / other"""

    def __init__(self, kind: str, detail: str = "") -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


@dataclass(frozen=True)
class HealthStatus:
    ok: bool
    kind: str  # ok / not_running / model_missing / other
    detail: str = ""


def clean_response(text: str, max_chars: int) -> str:
    """<think>…</think> 제거, 앞뒤 공백 정리, 최대 길이 자르기."""
    text = _THINK_BLOCK.sub("", text or "")
    if "</think>" in text.lower():  # 여는 태그 없이 닫는 태그만 남은 경우: 그 앞은 생각 내용
        text = re.split(r"</think>", text, flags=re.I)[-1]
    text = _THINK_OPEN_TAIL.sub("", text)  # 닫히지 않은 생각 블록
    text = text.strip()
    return text[:max_chars].rstrip() if len(text) > max_chars else text


def user_facing_message(err: LLMError, cfg: LLMConfig) -> str:
    """기획서 11장 안내 문구."""
    if err.kind == "not_running":
        return "Ollama가 실행 중이 아니에요. 터미널에서 `ollama serve`를 실행하거나 Ollama 앱을 켜 주세요."
    if err.kind == "model_missing":
        return f"`ollama pull {cfg.model}`로 모델을 내려받아 주세요."
    if err.kind in ("resource", "timeout"):
        return (
            "PC 사양이 부족할 수 있어요. config.toml의 model을 "
            f"`{cfg.small_model_hint}`로 바꾸고 다시 실행해 보세요."
        )
    if err.kind == "empty":
        return "답변을 만들지 못했어요. 다시 보내 주세요."
    return "답변을 만드는 중 문제가 생겼어요. 잠시 후 다시 보내 주세요."


class LLMClient(Protocol):
    model: str

    def chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> str: ...

    def stream_chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> Iterator[str]: ...

    def health(self) -> HealthStatus: ...


def _classify(exc: BaseException) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    # Windows에서는 닫힌 포트로 연결하면 거부 대신 연결 시간 초과(ConnectTimeout)가 나기도 한다.
    if isinstance(exc, (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout)):
        return LLMError("not_running", str(exc))
    if isinstance(exc, httpx.TimeoutException):
        return LLMError("timeout", str(exc))
    if isinstance(exc, ollama.ResponseError):
        msg = (exc.error or "").lower()
        if exc.status_code == 404 or "not found" in msg:
            return LLMError("model_missing", exc.error)
        if "memory" in msg or "out of memory" in msg or "insufficient" in msg:
            return LLMError("resource", exc.error)
        return LLMError("other", exc.error)
    if isinstance(exc, httpx.HTTPError):
        return LLMError("not_running", str(exc))
    return LLMError("other", repr(exc))


class OllamaClient:
    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg
        self.model = cfg.model
        self._client = ollama.Client(host=cfg.base_url, timeout=cfg.request_timeout_sec)

    def _options(self, temperature: float | None) -> dict[str, float | int]:
        return {
            "temperature": self._cfg.temperature if temperature is None else temperature,
            "num_ctx": self._cfg.num_ctx,
        }

    def _request(self, messages: Sequence[Message], temperature: float | None, stream: bool):  # type: ignore[no-untyped-def]
        kwargs = dict(model=self.model, messages=list(messages), stream=stream, options=self._options(temperature))
        try:
            return self._client.chat(think=self._cfg.think, **kwargs)
        except ollama.ResponseError as exc:
            # think 인자를 지원하지 않는 모델이면 think 없이 1회 재요청(D-4)
            if "think" in (exc.error or "").lower():
                log.info("모델이 think 인자를 지원하지 않아 think 없이 다시 요청합니다.")
                return self._client.chat(**kwargs)
            raise

    def chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> str:
        try:
            response = self._request(messages, temperature, stream=False)
            content = response.message.content or ""
        except Exception as exc:  # noqa: BLE001 - 모든 오류를 안내 문구 종류로 분류
            err = _classify(exc)
            log.warning("LLM 호출 실패 (%s): %s", err.kind, err.detail)
            raise err from exc
        cleaned = clean_response(content, self._cfg.max_response_chars)
        if not cleaned:
            raise LLMError("empty", "후처리 후 응답이 비어 있음")
        return cleaned

    def stream_chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> Iterator[str]:
        """1단계: 한 번에 받은 응답을 한 조각으로 돌려준다. 토큰 스트리밍은 5단계에서 구현."""
        yield self.chat(messages, temperature=temperature)

    def health(self) -> HealthStatus:
        try:
            listed = self._client.list()
        except Exception as exc:  # noqa: BLE001
            err = _classify(exc)
            return HealthStatus(ok=False, kind=err.kind if err.kind == "not_running" else "other", detail=err.detail)
        names = {m.model for m in listed.models if m.model}
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if self.model in names or wanted in names:
            return HealthStatus(ok=True, kind="ok")
        return HealthStatus(ok=False, kind="model_missing", detail=self.model)


class FakeLLM:
    """테스트 전용 LLM. responses(문자열·예외) 목록을 차례로 쓰거나 responder 함수를 쓴다."""

    def __init__(
        self,
        responses: Sequence[str | BaseException] | None = None,
        responder: Callable[[Sequence[Message]], str] | None = None,
        model: str = "fake-model",
        max_chars: int = 2000,
    ) -> None:
        self.model = model
        self._responses = list(responses or [])
        self._responder = responder
        self._max_chars = max_chars
        self.calls: list[list[Message]] = []

    def _next(self, messages: Sequence[Message]) -> str:
        self.calls.append([dict(m) for m in messages])
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, BaseException):
                raise item
            raw = item
        elif self._responder:
            raw = self._responder(messages)
        else:
            raw = f"(가짜 응답) {messages[-1]['content'][:50]}"
        cleaned = clean_response(raw, self._max_chars)
        if not cleaned:
            raise LLMError("empty", "가짜 응답이 비어 있음")
        return cleaned

    def chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> str:
        return self._next(messages)

    def stream_chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> Iterator[str]:
        yield self._next(messages)

    def health(self) -> HealthStatus:
        return HealthStatus(ok=True, kind="ok")


def create_llm(cfg: LLMConfig) -> LLMClient:
    if cfg.provider == "ollama":
        return OllamaClient(cfg)
    if cfg.provider == "fake":
        return FakeLLM(model="fake-model", max_chars=cfg.max_response_chars)
    raise ValueError(f"지원하지 않는 provider: {cfg.provider}")
