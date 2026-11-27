"""전송 처리: 중복 방지와 저장 순서 (기획서 10.2, F-04~F-06, 11장).

저장 순서: 사용자 메시지 저장(ok) → LLM 스트리밍 → AI 응답 저장(ok/partial/error) → 잠금 해제
→ (요약 주기 도달 시) 생성 잠금을 다시 잡고 기억 요약(summarize_if_due).
스트리밍 중 중단되면 받은 부분까지 partial로 저장하고 잠금을 푼다(기획서 10.2-5, ReplyTurn).
"""
from __future__ import annotations

import contextlib
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator

from . import prompt_builder
from .config import AppConfig
from .llm import LLMClient, LLMError, user_facing_message
from .memory import MemoryConflict, Summarizer
from .memory import make_store as make_memory_store
from .paths import Paths
from .storage import CsvReadResult, LockBusy, MessageStore, StorageLockTimeout, now_iso, try_locked

log = logging.getLogger(__name__)

LOCK_TIMEOUT_MESSAGE = StorageLockTimeout.user_message  # 문구는 storage.py 한 곳에서 관리
BUSY_MESSAGE = "다른 창에서 답변을 만드는 중이에요. 잠시 후 다시 보내 주세요."
DUPLICATE_MESSAGE = "같은 메시지를 이미 보냈어요."
RETRYABLE_KINDS = ("empty", "timeout", "other", "not_running", "resource")


def new_request_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True)
class SendOutcome:
    """status: ok / partial(중간에 끊김) / error / duplicate_request / duplicate_content / busy / lock_timeout / invalid"""

    status: str
    reply: str | None = None
    message: str | None = None  # 화면 안내 문구
    retryable: bool = False
    summary_due: bool = False  # True면 화면이 '기억을 정리하는 중…'을 보이며 summarize_if_due를 부른다

    @property
    def keep_input(self) -> bool:
        """입력 내용을 입력창 위에 보존해야 하는 경우."""
        return self.status in ("lock_timeout", "busy")


class ChatService:
    def __init__(self, cfg: AppConfig, paths: Paths, llm: LLMClient) -> None:
        self._cfg = cfg
        self._paths = paths
        self._llm = llm
        self._store = MessageStore(paths, cfg.storage.lock_timeout_sec)
        self.memory = make_memory_store(cfg, paths)
        self._summarizer = Summarizer(cfg, self.memory, llm)

    def history(self, user_id: str) -> CsvReadResult:
        return self._store.load(user_id)

    def validate_input(self, text: str) -> str | None:
        """문제가 있으면 안내 문구, 없으면 None."""
        if not text or not text.strip():
            return "메시지를 입력해 주세요."
        over = len(text) - self._cfg.chat.max_input_chars
        if over > 0:
            return f"메시지는 {self._cfg.chat.max_input_chars:,}자까지 보낼 수 있어요. {over:,}자를 줄여 주세요."
        return None

    def _is_duplicate_content(self, rows: list[dict[str, str]], text: str) -> bool:
        window = self._cfg.chat.duplicate_window_sec
        if window <= 0:
            return False
        last_user = next((r for r in reversed(rows) if r["role"] == "user"), None)
        if not last_user or last_user["content"] != text:
            return False
        try:
            sent_at = datetime.fromisoformat(last_user["created_at"])
        except ValueError:
            return False
        return (datetime.now().astimezone() - sent_at).total_seconds() < window

    def _row(self, request_id: str, role: str, content: str, status: str, model: str = "") -> dict[str, str]:
        return {
            "message_id": uuid.uuid4().hex,
            "request_id": request_id,
            "created_at": now_iso(),
            "role": role,
            "content": content,
            "status": status,
            "model": model,
        }

    def stream_reply(self, user_id: str, request_id: str, text: str, *, allow_repeat: bool = False) -> ReplyTurn:
        """스트리밍 전송. 반드시 with 블록으로 쓴다(기획서 10.2, 0.1 D-22).

            with svc.stream_reply(uid, rid, text) as turn:
                if turn.started:
                    for chunk in turn.chunks(): ...
            outcome = turn.outcome

        with에 들어갈 때 생성 잠금을 잡고 사용자 메시지를 저장한다. 거부되면(중복·잠금 등) started=False이고
        outcome이 바로 정해진다. with를 나갈 때는 예외(새로고침으로 인한 Streamlit 중단 포함)가 나도
        받은 부분까지 저장(ok/partial/error)하고 생성 잠금을 반드시 푼다.
        """
        return ReplyTurn(self, user_id, request_id, text, allow_repeat)

    def process(self, user_id: str, request_id: str, text: str, *, allow_repeat: bool = False) -> SendOutcome:
        """한 번의 전송을 끝까지 처리한다(화면 없이 쓰는 경로). allow_repeat=True(재시도 버튼)이면 3초 중복 창 검사를 건너뛴다."""
        with self.stream_reply(user_id, request_id, text, allow_repeat=allow_repeat) as turn:
            for _ in turn.chunks():
                pass
        return turn.outcome

    # ReplyTurn이 부르는 내부 단계 ─────────────────────────────────────

    def _begin_locked(self, user_id: str, request_id: str, text: str, allow_repeat: bool) -> SendOutcome | list:  # type: ignore[type-arg]
        """생성 잠금 안: 중복 확인 → 프롬프트 조립 → 사용자 메시지 저장. 거부하면 SendOutcome.

        조립을 저장보다 먼저 한다. 조립은 이번 request_id의 행을 빼고 이번 입력을 따로 붙이므로(D-1) 결과가 같고,
        조립이 실패(잠금 대기 초과 등)해도 답 없는 사용자 메시지가 남지 않는다.
        """
        rows = self._store.load(user_id).rows
        if any(r["request_id"] == request_id for r in rows):
            return SendOutcome("duplicate_request")
        if not allow_repeat and self._is_duplicate_content(rows, text):
            return SendOutcome("duplicate_content", message=DUPLICATE_MESSAGE)
        messages = prompt_builder.build(user_id, text, cfg=self._cfg, paths=self._paths, request_id=request_id)
        self._store.append(user_id, self._row(request_id, "user", text, "ok"))
        return messages

    def _finish_locked(
        self, user_id: str, request_id: str, reply: str, *, completed: bool, error: LLMError | None
    ) -> SendOutcome:
        """생성 잠금 안: 받은 만큼 저장한다. 끝까지 받았으면 ok, 중간에 끊겼으면 partial, 0자면 error."""
        model = self._llm.model
        reply = reply.rstrip()
        if completed and reply:
            self._store.append(user_id, self._row(request_id, "assistant", reply, "ok", model))
            try:
                due = self._summarizer.is_due(user_id, self._store.load(user_id).rows)
            except (OSError, StorageLockTimeout) as exc:  # 응답은 이미 저장됨. 요약은 다음 응답 뒤에 다시 판단
                log.warning("요약 주기 확인 실패 (user=%s…): %s", user_id[:6], type(exc).__name__)
                due = False
            return SendOutcome("ok", reply=reply, summary_due=due)
        err = error or LLMError("other", "스트림 중단")
        if reply:
            self._store.append(user_id, self._row(request_id, "assistant", reply, "partial", model))
            return SendOutcome(
                "partial",
                reply=reply,
                message=f"답변이 중간에 끊겼어요. {user_facing_message(err, self._cfg.llm)}",
                retryable=True,
            )
        self._store.append(user_id, self._row(request_id, "assistant", "", "error", model))
        return SendOutcome(
            "error",
            message=user_facing_message(err, self._cfg.llm),
            retryable=err.kind in RETRYABLE_KINDS,
        )

    # ── 기억 요약 (기획서 9.1, 0.1 D-13) ─────────────────────────────

    def summarize_if_due(self, user_id: str) -> str:
        """요약 주기에 도달했으면 생성 잠금 안에서 요약한다.

        반환: done(저장함) / failed(형식 검증 2회 실패, 기존 유지) / not_due / busy(다른 창이 생성 중) / lock_timeout
        """
        try:
            with try_locked(self._paths.user_lock("gen", user_id)):
                rows = self._store.load(user_id).rows
                if not self._summarizer.is_due(user_id, rows):
                    return "not_due"
                bot_name = prompt_builder.load_persona(user_id, self._paths, self._cfg.storage.lock_timeout_sec).bot_name
                return "done" if self._summarizer.summarize(user_id, rows, bot_name) else "failed"
        except LockBusy:
            return "busy"
        except StorageLockTimeout:
            return "lock_timeout"

    # ── 대화 기록 초기화 (기획서 9.4) ────────────────────────────────

    def clear_history(self, user_id: str) -> str:
        """messages.csv를 messages.<시각>.csv.bak으로 옮기고 새 파일을 만든다.

        반환: done / busy(생성 중) / lock_timeout / empty(지울 기록 없음)
        """
        try:
            with try_locked(self._paths.user_lock("gen", user_id)):
                return self._store.archive(user_id)
        except LockBusy:
            return "busy"
        except StorageLockTimeout:
            return "lock_timeout"

    # ── 기억 편집·초기화 (기획서 9.4) — 요약과 겹치지 않게 생성 잠금 안에서 ──

    def save_memory_edit(self, user_id: str, body: str, expected_updated_at: str) -> str:
        """반환: done / conflict(그사이 바뀜) / busy / lock_timeout. 형식·민감정보 오류는 MemoryFormatError."""
        try:
            with try_locked(self._paths.user_lock("gen", user_id)):
                self.memory.save_user_edit(user_id, body, expected_updated_at)
                return "done"
        except MemoryConflict:
            return "conflict"
        except LockBusy:
            return "busy"
        except StorageLockTimeout:
            return "lock_timeout"

    def reset_memory(self, user_id: str) -> str:
        """반환: done / busy / lock_timeout"""
        try:
            with try_locked(self._paths.user_lock("gen", user_id)):
                self.memory.reset(user_id, self.last_message_id(user_id))
                return "done"
        except LockBusy:
            return "busy"
        except StorageLockTimeout:
            return "lock_timeout"

    def last_message_id(self, user_id: str) -> str:
        rows = self._store.load(user_id).rows
        return rows[-1]["message_id"] if rows else ""


class ReplyTurn:
    """스트리밍 한 번(사용자 메시지 1개 + AI 응답 최대 1개). ChatService.stream_reply로 만든다.

    생성 잠금은 __enter__에서 잡아 __exit__에서 푼다. 스트림을 다 읽기 전에 with를 나가면
    (Streamlit StopException·RerunException 같은 BaseException 포함) 받은 부분을 partial로 저장한다.
    """

    def __init__(self, svc: ChatService, user_id: str, request_id: str, text: str, allow_repeat: bool) -> None:
        self._svc = svc
        self._user_id = user_id
        self._request_id = request_id
        self._text = text
        self._allow_repeat = allow_repeat
        self._stack = contextlib.ExitStack()
        self._messages: list | None = None  # type: ignore[type-arg]
        self._parts: list[str] = []
        self._completed = False
        self._error: LLMError | None = None
        self._iter: Iterator[str] | None = None
        self._entered = False
        self._closed = False
        self.outcome: SendOutcome = SendOutcome("invalid", message="전송을 시작하지 않았어요.")

    @property
    def started(self) -> bool:
        """사용자 메시지를 저장하고 응답을 받을 준비가 됐으면 True."""
        return self._messages is not None

    @property
    def received(self) -> str:
        return "".join(self._parts)

    def __enter__(self) -> ReplyTurn:
        if self._entered:
            raise RuntimeError("ReplyTurn은 한 번만 쓸 수 있어요.")
        self._entered = True
        svc = self._svc
        problem = svc.validate_input(self._text)
        if problem:
            self.outcome = SendOutcome("invalid", message=problem)
            return self
        try:
            self._stack.enter_context(try_locked(svc._paths.user_lock("gen", self._user_id)))
            begun = svc._begin_locked(self._user_id, self._request_id, self._text, self._allow_repeat)
        except LockBusy:
            self.outcome = SendOutcome("busy", message=BUSY_MESSAGE)
            return self
        except StorageLockTimeout:
            self._stack.close()
            log.warning("잠금 대기 초과 (user=%s…)", self._user_id[:6])
            self.outcome = SendOutcome("lock_timeout", message=LOCK_TIMEOUT_MESSAGE)
            return self
        except BaseException:
            self._stack.close()
            raise
        if isinstance(begun, SendOutcome):
            self._stack.close()
            self.outcome = begun
            return self
        self._messages = begun
        return self

    def chunks(self) -> Iterator[str]:
        """화면에 보일 응답 조각. LLM 오류는 밖으로 던지지 않고 기록만 한 뒤 멈춘다(저장은 __exit__)."""
        if self._messages is None or self._iter is not None or self._closed:
            return  # 거부됐거나, 이미 읽었거나, with를 나간 뒤(잠금 없이 스트림을 열지 않음)
        self._iter = self._svc._llm.stream_chat(self._messages)
        try:
            for chunk in self._iter:
                self._parts.append(chunk)
                yield chunk
            self._completed = not self._closed  # with를 나간 뒤 이어 읽은 경우는 완료로 보지 않음
        except LLMError as err:
            self._error = err

    def __exit__(self, exc_type, exc, tb) -> bool:  # type: ignore[no-untyped-def]
        try:
            if self._messages is not None:
                if self._iter is not None:
                    self._iter.close()  # 중간에 나가면 LLM 스트림을 닫아 생성을 멈춘다
                if exc_type is not None:
                    log.info("스트리밍 중단 (user=%s…): %s", self._user_id[:6], exc_type.__name__)
                try:
                    self.outcome = self._svc._finish_locked(
                        self._user_id, self._request_id, self.received,
                        completed=self._completed, error=self._error,  # 다 받은 뒤의 중단은 ok로 저장
                    )
                except StorageLockTimeout:
                    log.warning("응답 저장 잠금 대기 초과 (user=%s…)", self._user_id[:6])
                    self.outcome = SendOutcome("lock_timeout", message=LOCK_TIMEOUT_MESSAGE)
        finally:
            self._closed = True
            self._stack.close()  # 생성 잠금 해제
        return False
