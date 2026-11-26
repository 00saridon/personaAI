"""메인 화면: 왼쪽 아바타 자리 1 : 오른쪽 채팅 2 (기획서 4.3, 10.2).

보류 패턴: 입력 → pending 저장 + generating=True → st.rerun() → 입력창 비활성 상태에서 pending 처리.
"""
from __future__ import annotations

import streamlit as st

from ..avatar import render_html
from ..chat_service import ChatService, SendOutcome, new_request_id
from ..persona import DEFAULT_PERSONA, Persona, greeting
from .context import AppContext
from .markdown_safe import escape_markdown, neutralize_images

CHAT_HEIGHT = 520
STATUS_IDLE = "대기 중"  # 5단계에서 생각 중… / 답변 중 / 연결 오류가 추가된다(기획서 4.3)


def _set_notice(level: str, text: str, *, keep_text: str | None = None, retry_text: str | None = None) -> None:
    st.session_state["notice"] = {"level": level, "text": text, "keep_text": keep_text, "retry_text": retry_text}


def _queue(text: str, *, allow_repeat: bool = False) -> None:
    st.session_state["pending"] = {"request_id": new_request_id(), "text": text, "allow_repeat": allow_repeat}
    st.session_state["generating"] = True
    st.session_state.pop("notice", None)
    st.rerun()


def _apply_outcome(outcome: SendOutcome, text: str) -> None:
    if outcome.status in ("ok", "duplicate_request"):
        st.session_state.pop("notice", None)
    elif outcome.status == "duplicate_content":
        _set_notice("info", outcome.message or "")
    elif outcome.keep_input:
        _set_notice("warning", outcome.message or "", keep_text=text)
    elif outcome.status == "error":
        _set_notice("error", outcome.message or "", retry_text=text if outcome.retryable else None)
    else:
        _set_notice("warning", outcome.message or "")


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


def _render_avatar(ctx: AppContext, user_id: str, persona: Persona) -> None:
    view = ctx.avatar_service().view(user_id, persona)
    # unsafe_allow_html은 아바타 SVG·CSS에만 쓴다(기획서 12장). 이 HTML에는 사용자·모델 텍스트가 없다.
    st.markdown(render_html(view, "idle"), unsafe_allow_html=True)
    # 이름은 HTML·마크다운으로 해석되지 않게 st.text로 따로 표시한다(0.1 D-12).
    st.text(f"{persona.bot_name} · {persona.age_ko}")
    st.caption(f"상태: {STATUS_IDLE}")


def _process_pending(svc: ChatService, user_id: str) -> None:
    pending = st.session_state["pending"]
    with st.chat_message("user"):
        st.markdown(neutralize_images(pending["text"]))
    with st.chat_message("assistant"):
        with st.spinner("생각 중…"):
            outcome = svc.process(
                user_id, pending["request_id"], pending["text"], allow_repeat=pending.get("allow_repeat", False)
            )
    _apply_outcome(outcome, pending["text"])
    if outcome.summary_due:
        # 요약 중에도 위의 대화 내용은 그대로 보인다(기획서 9.1).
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
        _render_avatar(ctx, user_id, persona)

    with right:
        history = svc.history(user_id)
        # 화면 표시 직전 격리 확인(기획서 7장 5번)
        assert history.path == ctx.paths.messages_csv(user_id), "세션 사용자와 읽은 파일이 다릅니다."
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
                _process_pending(svc, user_id)

        with notice_area:
            _render_notice()

        if prompt is not None and not generating:
            problem = svc.validate_input(prompt)
            if problem:
                _set_notice("warning", problem)
                st.rerun()
            _queue(prompt)
