"""전송 처리: 중복 방지와 저장 순서 (기획서 10.2, F-04~F-06, 11장).

저장 순서: 사용자 메시지 저장(ok) → LLM 호출 → AI 응답 저장 → 잠금 해제
→ (요약 주기 도달 시) 생성 잠금을 다시 잡고 기억 요약(summarize_if_due).
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime

from . import prompt_builder
from .config import AppConfig
from .llm import LLMClient, LLMError, user_facing_message
from .memory import MemoryConflict, Summarizer
from .memory import make_store as make_memory_store
from .paths import Paths
from .storage import CsvReadResult, LockBusy, MessageStore, StorageLockTimeout, now_iso, try_locked

log = logging.getLogger(__name__)

LOCK_TIMEOUT_MESSAGE = "저장이 잠시 지연되고 있어요. 다시 시도해 주세요."
BUSY_MESSAGE = "다른 창에서 답변을 만드는 중이에요. 잠시 후 다시 보내 주세요."
DUPLICATE_MESSAGE = "같은 메시지를 이미 보냈어요."


def new_request_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True)
class SendOutcome:
    """status: ok / error / duplicate_request / duplicate_content / busy / lock_timeout / invalid"""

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

    def process(self, user_id: str, request_id: str, text: str, *, allow_repeat: bool = False) -> SendOutcome:
        """한 번의 전송을 처리한다. allow_repeat=True(재시도 버튼)이면 3초 중복 창 검사를 건너뛴다."""
        problem = self.validate_input(text)
        if problem:
            return SendOutcome("invalid", message=problem)
        try:
            with try_locked(self._paths.user_lock("gen", user_id)):
                return self._process_locked(user_id, request_id, text, allow_repeat)
        except LockBusy:
            return SendOutcome("busy", message=BUSY_MESSAGE)
        except StorageLockTimeout:
            log.warning("잠금 대기 초과 (user=%s…)", user_id[:6])
            return SendOutcome("lock_timeout", message=LOCK_TIMEOUT_MESSAGE)

    def _process_locked(self, user_id: str, request_id: str, text: str, allow_repeat: bool) -> SendOutcome:
        rows = self._store.load(user_id).rows
        if any(r["request_id"] == request_id for r in rows):
            return SendOutcome("duplicate_request")
        if not allow_repeat and self._is_duplicate_content(rows, text):
            return SendOutcome("duplicate_content", message=DUPLICATE_MESSAGE)

        self._store.append(user_id, self._row(request_id, "user", text, "ok"))
        messages = prompt_builder.build(user_id, text, cfg=self._cfg, paths=self._paths, request_id=request_id)
        model = self._llm.model
        try:
            reply = self._llm.chat(messages)
        except LLMError as err:
            self._store.append(user_id, self._row(request_id, "assistant", "", "error", model))
            return SendOutcome(
                "error",
                message=user_facing_message(err, self._cfg.llm),
                retryable=err.kind in ("empty", "timeout", "other", "not_running", "resource"),
            )
        self._store.append(user_id, self._row(request_id, "assistant", reply, "ok", model))
        due = self._summarizer.is_due(user_id, self._store.load(user_id).rows)
        return SendOutcome("ok", reply=reply, summary_due=due)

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
