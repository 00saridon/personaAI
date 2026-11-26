"""LLM 호출 (기획서 5.3, 0.1 D-3·D-4).

- OllamaClient: 로컬 Ollama. 매 요청마다 messages 전체를 보낸다(무상태).
- FakeLLM: 테스트 전용. Ollama 없이 동작한다.
- StreamCleaner: 스트림 조각에서 <think> 구간을 거르고 최대 길이에서 멈춘다(5단계).
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Protocol, Sequence, Union

import httpx
import ollama

from .config import LLMConfig

log = logging.getLogger(__name__)

Message = dict[str, str]

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN_TAIL = re.compile(r"<think>.*\Z", re.S | re.I)
_TAG_OPEN = "<think>"
_TAG_CLOSE = "</think>"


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


class StreamCleaner:
    """스트림 조각을 화면에 내보낼 글자로 바꾼다(기획서 5.3의 후처리를 스트림에 적용, 0.1 D-21).

    - <think>…</think> 구간은 내보내지 않는다. 태그가 조각 경계에 걸쳐도 걸러지도록,
      태그 앞부분일 수 있는 꼬리(최대 7자)는 다음 조각이 올 때까지 보류한다.
    - 여는 태그 없이 닫는 태그만 오면 태그만 버린다(이미 내보낸 글자는 되돌릴 수 없음).
    - 첫 글자 앞의 공백은 버리고, max_chars에 닿으면 full이 True가 된다(호출하는 쪽이 스트림을 멈춘다).
    """

    def __init__(self, max_chars: int) -> None:
        self._max = max_chars
        self._buf = ""
        self._inside = False
        self.emitted = 0

    @property
    def full(self) -> bool:
        return self.emitted >= self._max

    def _emit(self, text: str) -> str:
        if not self.emitted:
            text = text.lstrip()
        text = text[: max(0, self._max - self.emitted)]
        self.emitted += len(text)
        return text

    @staticmethod
    def _held_tail(buf: str) -> int:
        """buf 끝에서 태그의 앞부분일 수 있는 글자 수."""
        lower = buf.lower()
        for n in range(min(len(buf), len(_TAG_CLOSE) - 1), 0, -1):
            tail = lower[-n:]
            if _TAG_OPEN.startswith(tail) or _TAG_CLOSE.startswith(tail):
                return n
        return 0

    def feed(self, piece: str) -> str:
        if self.full:
            return ""
        self._buf += piece or ""
        out: list[str] = []
        while self._buf:
            lower = self._buf.lower()
            if self._inside:
                idx = lower.find(_TAG_CLOSE)
                if idx < 0:
                    self._buf = self._buf[-(len(_TAG_CLOSE) - 1):]  # 닫는 태그가 걸쳐 있을 수 있는 꼬리만 남김
                    break
                self._buf = self._buf[idx + len(_TAG_CLOSE):]
                self._inside = False
                continue
            hits = [(lower.find(tag), tag) for tag in (_TAG_OPEN, _TAG_CLOSE) if lower.find(tag) >= 0]
            if hits:
                idx, tag = min(hits)
                out.append(self._buf[:idx])
                self._buf = self._buf[idx + len(tag):]
                self._inside = tag == _TAG_OPEN
                continue
            keep = self._held_tail(self._buf)
            out.append(self._buf[: len(self._buf) - keep])
            self._buf = self._buf[len(self._buf) - keep:]
            break
        return self._emit("".join(out))

    def finish(self) -> str:
        """스트림이 끝났을 때 보류한 꼬리를 내보낸다. 닫히지 않은 생각 구간은 버린다."""
        rest = "" if self._inside else self._buf
        self._buf = ""
        return self._emit(rest) if rest and not self.full else ""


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


def _close(obj: object) -> None:
    close = getattr(obj, "close", None)
    if callable(close):
        close()


def _prepend(first: Any, rest: Iterator[Any]) -> Iterator[Any]:
    """첫 조각을 앞에 붙인 반복자. 닫으면 원래 스트림도 닫는다."""
    try:
        yield first
        yield from rest
    finally:
        _close(rest)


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

    def _open_stream(self, messages: Sequence[Message], temperature: float | None) -> Iterator[Any]:
        """stream=True 요청을 연다. 파이썬 클라이언트는 첫 조각을 읽을 때 HTTP 요청을 보내므로
        think 미지원 오류(D-4)도 첫 조각에서 확인하고, 그때는 think 없이 1회 다시 연다."""
        kwargs = dict(model=self.model, messages=list(messages), stream=True, options=self._options(temperature))
        try:
            stream = iter(self._client.chat(think=self._cfg.think, **kwargs))  # 호출 즉시 오류를 내는 버전도 대비
            first = next(stream)
        except StopIteration:
            return iter(())
        except ollama.ResponseError as exc:
            if "think" not in (exc.error or "").lower():
                raise
            log.info("모델이 think 인자를 지원하지 않아 think 없이 다시 요청합니다.")
            return iter(self._client.chat(**kwargs))
        return _prepend(first, stream)

    def stream_chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> Iterator[str]:
        """토큰 조각을 차례로 돌려준다(기획서 5.3, stream=True). <think> 구간은 거르고 max_response_chars에서 멈춘다.

        소비하는 쪽이 중간에 멈추면(generator close) 응답 스트림을 닫아 Ollama 생성도 멈춘다.
        보이는 글자가 하나도 없으면 LLMError("empty").
        """
        cleaner = StreamCleaner(self._cfg.max_response_chars)
        stream: Iterator[Any] | None = None
        try:
            stream = self._open_stream(messages, temperature)
            for part in stream:
                text = cleaner.feed(part.message.content or "")
                if text:
                    yield text
                if cleaner.full:
                    break
            else:
                tail = cleaner.finish()
                if tail:
                    yield tail
        except Exception as exc:  # noqa: BLE001 - 모든 오류를 안내 문구 종류로 분류
            err = _classify(exc)
            log.warning("LLM 스트림 실패 (%s): %s", err.kind, err.detail)
            raise err from exc
        finally:
            _close(stream)
        if not cleaner.emitted:
            raise LLMError("empty", "후처리 후 응답이 비어 있음")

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


# FakeLLM 응답 한 건: 문자열 / 예외 / 스트림 조각 목록(문자열과 예외를 섞어 중간 실패를 흉내 냄)
FakeItem = Union[str, BaseException, Sequence[Union[str, BaseException]]]


class FakeLLM:
    """테스트 전용 LLM. responses 목록을 차례로 쓰거나 responder 함수를 쓴다.

    - 문자열: chat은 그대로, stream_chat은 chunk_size 글자씩 나눠 보낸다(chunk_delay 초 간격).
    - 예외: 호출 즉시 발생.
    - 목록(list/tuple): stream_chat이 원소를 차례로 보내고, 예외 원소를 만나면 그 자리에서 발생시킨다.
    """

    def __init__(
        self,
        responses: Sequence[FakeItem] | None = None,
        responder: Callable[[Sequence[Message]], str] | None = None,
        model: str = "fake-model",
        max_chars: int = 2000,
        chunk_size: int = 3,
        chunk_delay: float = 0.0,
        record_calls: bool = True,
    ) -> None:
        self.model = model
        self._responses = list(responses or [])
        self._responder = responder
        self._max_chars = max_chars
        self._chunk_size = max(1, chunk_size)
        self._chunk_delay = chunk_delay
        self.calls: list[list[Message]] = []  # 테스트 확인용. 앱에서 쓸 때(create_llm)는 기록하지 않는다
        self._record_calls = record_calls
        self.closed_early = 0  # 끝까지 가지 못한 스트림 수(소비하는 쪽이 닫음 또는 중간 예외)

    def _take(self, messages: Sequence[Message]) -> str | Sequence[str | BaseException]:
        if self._record_calls:
            self.calls.append([dict(m) for m in messages])
        if self._responses:
            item = self._responses.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        if self._responder:
            return self._responder(messages)
        return f"(가짜 응답) {messages[-1]['content'][:50]}"

    def chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> str:
        item = self._take(messages)
        if not isinstance(item, str):
            for piece in item:
                if isinstance(piece, BaseException):
                    raise piece
            item = "".join(p for p in item if isinstance(p, str))
        cleaned = clean_response(item, self._max_chars)
        if not cleaned:
            raise LLMError("empty", "가짜 응답이 비어 있음")
        return cleaned

    def _pieces(self, item: str | Sequence[str | BaseException]) -> Iterable[str | BaseException]:
        if isinstance(item, str):
            n = self._chunk_size
            return [item[i : i + n] for i in range(0, len(item), n)]
        return item

    def stream_chat(self, messages: Sequence[Message], *, temperature: float | None = None) -> Iterator[str]:
        item = self._take(messages)
        cleaner = StreamCleaner(self._max_chars)
        finished = False
        try:
            for piece in self._pieces(item):
                if isinstance(piece, BaseException):
                    raise piece
                if self._chunk_delay:
                    time.sleep(self._chunk_delay)
                text = cleaner.feed(piece)
                if text:
                    yield text
                if cleaner.full:
                    break
            else:
                tail = cleaner.finish()
                if tail:
                    yield tail
            finished = True
        finally:
            if not finished:
                self.closed_early += 1
        if not cleaner.emitted:
            raise LLMError("empty", "가짜 응답이 비어 있음")

    def health(self) -> HealthStatus:
        return HealthStatus(ok=True, kind="ok")


def create_llm(cfg: LLMConfig) -> LLMClient:
    if cfg.provider == "ollama":
        return OllamaClient(cfg)
    if cfg.provider == "fake":
        # 앱 전역(st.cache_resource)에 들어가므로 사용자 메시지를 쌓아 두지 않는다(절대 규칙 4번)
        return FakeLLM(model="fake-model", max_chars=cfg.max_response_chars, record_calls=False)
    raise ValueError(f"지원하지 않는 provider: {cfg.provider}")
