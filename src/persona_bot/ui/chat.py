"""메인 화면: 왼쪽 아바타 자리 1 : 오른쪽 채팅 2 (기획서 4.3, 10.2).

보류 패턴: 입력 → pending 저장 + generating=True → st.rerun() → 입력창 비활성 상태에서 pending 처리.
5단계: 응답은 st.write_stream으로 흘려 보이고, 왼쪽 아바타는 st.empty() 자리에 상태가 바뀔 때만 다시 그린다
(전송 직후 thinking → 첫 조각 speaking → 완료 idle / 실패 error, 0.1 D-7).
"""
from __future__ import annotations

from typing import Callable, Iterable, Iterator

import streamlit as st

from ..avatar import AvatarView, render_html
from ..chat_service import ChatService, SendOutcome, new_request_id
from ..persona import DEFAULT_PERSONA, Persona, greeting
from .context import AppContext
from .markdown_safe import escape_markdown, neutralize_images

CHAT_HEIGHT = 520
STATUS_KO = {"idle": "대기 중", "thinking": "생각 중…", "speaking": "답변 중", "error": "연결 오류"}
AVATAR_STATE_KEY = "avatar_state"  # 화면 상태(사용자 데이터 아님): 실패 뒤 다시 그려도 error 표정을 유지
FAILED_STATUSES = ("error", "partial")


class AvatarSlot:
    """왼쪽 열 아바타 자리. show(state)는 상태가 바뀔 때만 다시 그린다(다시 그리면 CSS 애니메이션이 처음부터 시작됨)."""

    def __init__(self, view: AvatarView, persona: Persona) -> None:
        self._view = view
        self._image = st.empty()
        # 이름은 HTML·마크다운으로 해석되지 않게 st.text로 따로 표시한다(0.1 D-12).
        st.text(f"{persona.bot_name} · {persona.age_ko}")
        self._status = st.empty()
        self.state: str | None = None

    def show(self, state: str) -> None:
        if state == self.state:
            return
        self.state = state
        # unsafe_allow_html은 아바타 SVG·CSS에만 쓴다(기획서 12장). 이 HTML에는 사용자·모델 텍스트가 없다.
        self._image.markdown(render_html(self._view, state), unsafe_allow_html=True)
        self._status.caption(f"상태: {STATUS_KO[state]}")


def safe_stream(chunks: Iterable[str], on_first: Callable[[], None] | None = None) -> Iterator[str]:
    """화면에 흘려 보낼 조각. 마크다운 이미지 문법이 조각 경계에서 나뉘어도 외부 이미지를 불러오지 않게,
    끝의 "!"는 다음 조각과 붙여서 바꾼다(neutralize_images). on_first는 첫 글자가 나올 때 한 번 부른다."""
    carry = ""
    first = True
    for chunk in chunks:
        text = carry + chunk
        carry = "!" if text.endswith("!") else ""
        text = text[:-1] if carry else text
        if not text:
            continue
        if first and on_first:
            on_first()
        first = False
        yield neutralize_images(text)
    if carry:
        if first and on_first:
            on_first()
        yield carry


def _set_notice(level: str, text: str, *, keep_text: str | None = None, retry_text: str | None = None) -> None:
    st.session_state["notice"] = {"level": level, "text": text, "keep_text": keep_text, "retry_text": retry_text}


def _queue(text: str, *, allow_repeat: bool = False) -> None:
    st.session_state["pending"] = {"request_id": new_request_id(), "text": text, "allow_repeat": allow_repeat}
    st.session_state["generating"] = True
    st.session_state.pop("notice", None)
    st.session_state.pop(AVATAR_STATE_KEY, None)
    st.rerun()


def _apply_outcome(outcome: SendOutcome, text: str) -> None:
    if outcome.status in ("ok", "duplicate_request"):
        st.session_state.pop("notice", None)
    elif outcome.status == "duplicate_content":
        _set_notice("info", outcome.message or "")
    elif outcome.keep_input:
        _set_notice("warning", outcome.message or "", keep_text=text)
    elif outcome.status in FAILED_STATUSES:
        _set_notice("error", outcome.message or "", retry_text=text if outcome.retryable else None)
    else:
        _set_notice("warning", outcome.message or "")
    if outcome.status in FAILED_STATUSES:
        st.session_state[AVATAR_STATE_KEY] = "error"


def _render_notice() -> None:
    notice = st.session_state.get("notice")
    if not notice:
        return
    getattr(st, notice["level"])(notice["text"])
    if notice.get("keep_text"):
        st.caption("보내지 못한 메시지(복사해서 다시 보낼 수 있어요):")
        st.code(notice["keep_text"], language=None, wrap_lines=True)
    if notice.get("retry_text") and st.button("다시 보내기", key="retry_button"):
        _queue(notice["retry_text"], allow_repeat=True)


def _render_row(row: dict[str, str]) -> None:
    role = "user" if row["role"] == "user" else "assistant"
    with st.chat_message(role):
        if row["status"] == "error" and not row["content"]:
            st.caption("(답변을 만들지 못했어요)")
        else:
            st.markdown(neutralize_images(row["content"]))  # unsafe_allow_html 사용 안 함(기획서 12장)
            if row["status"] == "partial":
                st.caption("(답변이 중간에 끊겼어요)")


def _stream_pending(svc: ChatService, user_id: str, pending: dict, avatar: AvatarSlot) -> SendOutcome:  # type: ignore[type-arg]
    """pending 한 건을 스트리밍한다. 새로고침 등으로 중단되면 ReplyTurn이 받은 부분을 저장하고 잠금을 푼다."""
    with st.chat_message("user"):
        st.markdown(neutralize_images(pending["text"]))
    with st.chat_message("assistant"):
        waiting = st.empty()
        waiting.caption("생각 중…")
        avatar.show("thinking")

        def on_first() -> None:
            waiting.empty()
            avatar.show("speaking")

        with svc.stream_reply(
            user_id, pending["request_id"], pending["text"], allow_repeat=pending.get("allow_repeat", False)
        ) as turn:
            if turn.started:
                st.write_stream(safe_stream(turn.chunks(), on_first))
        waiting.empty()
    return turn.outcome


def _process_pending(svc: ChatService, user_id: str, avatar: AvatarSlot) -> None:
    pending = st.session_state["pending"]
    try:
        outcome = _stream_pending(svc, user_id, pending, avatar)
    except Exception:
        # 저장소 오류 등으로 끝나면 pending을 지워 입력창이 잠긴 채 같은 실패를 되풀이하지 않게 한다.
        # (Streamlit 중단·rerun은 BaseException이라 여기서 잡지 않는다. 그때는 다음 실행이 duplicate_request로 정리.)
        st.session_state.pop("pending", None)
        st.session_state["generating"] = False
        st.session_state[AVATAR_STATE_KEY] = "error"
        raise
    _apply_outcome(outcome, pending["text"])
    avatar.show("error" if outcome.status in FAILED_STATUSES else "idle")
    if outcome.summary_due:
        # 요약은 스트리밍이 끝나고 생성 잠금을 푼 뒤에만 실행한다. 그동안 위의 대화 내용은 그대로 보인다(9.1, D-13).
        with st.spinner("기억을 정리하는 중…"):
            result = svc.summarize_if_due(user_id)
        if result == "failed":
            st.session_state["memory_deferred"] = True  # 사이드바에 '기억 정리 보류' 작은 표시
        elif result == "done":
            st.session_state.pop("memory_deferred", None)
            st.session_state.pop("mem_edit_base", None)  # 이 창에서 요약했으니 편집 칸을 새 기억으로 다시 채움
    st.session_state.pop("pending", None)
    st.session_state["generating"] = False
    st.rerun()


def render(ctx: AppContext) -> None:
    user_id: str = st.session_state["user_id"]
    svc = ctx.chat_service()
    generating = bool(st.session_state.get("pending"))
    st.session_state["generating"] = generating

    persona = ctx.persona_store().get(user_id) or DEFAULT_PERSONA

    left, right = st.columns([1, 2])
    with left:
        avatar = AvatarSlot(ctx.avatar_service().view(user_id, persona), persona)
        avatar.show("thinking" if generating else st.session_state.get(AVATAR_STATE_KEY, "idle"))

    with right:
        history = svc.history(user_id)
        # 화면 표시 직전 격리 확인(기획서 7장 5번)
        # assert는 python -O에서 사라지므로 항상 실행되는 검사로 둔다.
        if history.path != ctx.paths.messages_csv(user_id):
            raise RuntimeError("세션 사용자와 읽은 파일이 다릅니다.")
        if history.has_warning:
            st.warning("일부 기록을 읽지 못했어요. 백업 파일을 만들었어요.")

        box = st.container(height=CHAT_HEIGHT)
        notice_area = st.container()
        prompt = st.chat_input(
            "답변을 만드는 중이에요…" if generating else "메시지를 입력하세요",
            max_chars=ctx.cfg.chat.max_input_chars,
            disabled=generating,
        )

        with box:
            rows = history.rows[-ctx.cfg.chat.display_history :]
            if not rows and not generating:
                with st.chat_message("assistant"):
                    st.markdown(escape_markdown(greeting(persona)))
            for row in rows:
                _render_row(row)
            if generating:
                _process_pending(svc, user_id, avatar)

        with notice_area:
            _render_notice()

        if prompt is not None and not generating:
            problem = svc.validate_input(prompt)
            if problem:
                _set_notice("warning", problem)
                st.rerun()
            _queue(prompt)
