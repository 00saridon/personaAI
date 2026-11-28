"""사이드바: 사용자명, 모델 상태, 페르소나 수정, 기억 보기·편집·초기화, 대화 기록 초기화, 비밀번호 변경, 로그아웃 (기획서 4.3, 9.4, 0.1 D-29)."""
from __future__ import annotations

import streamlit as st

from ..auth import AuthError
from ..llm import LLMError, user_facing_message
from ..memory import MemoryFormatError
from ..storage import StorageError, StorageLockTimeout
from . import login, persona_form
from .context import AppContext, health_label, model_health
from .markdown_safe import escape_markdown, neutralize_images

_CLEAR_RESULT = {
    "done": ("success", "대화 기록을 초기화했어요. 이전 기록은 백업 파일로 남아 있어요."),
    "empty": ("info", "지울 대화 기록이 없어요."),
    "busy": ("warning", "답변을 만드는 중이라 지금은 초기화할 수 없어요. 잠시 후 다시 시도해 주세요."),
    "lock_timeout": ("warning", StorageLockTimeout.user_message),
}


EDIT_BASE_KEY = "mem_edit_base"  # 편집 칸을 열 때의 기억 updated_at

_MEMORY_RESULT = {
    "conflict": "편집하는 동안 기억이 새로 정리됐어요. 바뀐 내용을 확인한 뒤 다시 편집해 주세요.",
    "busy": "답변을 만들거나 기억을 정리하는 중이에요. 잠시 후 다시 시도해 주세요.",
    "lock_timeout": StorageLockTimeout.user_message,
}


def logout() -> None:
    # 사용자 관련 키를 모두 삭제한다(기획서 7장 7번).
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    if login.google_identity() is not None:
        # 구글 쿠키가 남아 있으면 계정 종류와 상관없이 지운다(구글 버튼만 누르고 아이디로 로그인한 경우 포함).
        # 공용 PC에서 다음 사람이 '계속하기' 한 번으로 남의 구글 계정에 들어오지 않게 한다.
        st.logout()
    st.rerun()


PASSWORD_CHANGE_KEYS = ("pw_current", "pw_new", "pw_confirm")


def _password_section(ctx: AppContext, user_id: str) -> None:
    with st.expander("비밀번호 변경"):
        if st.session_state.get("google_account"):
            st.caption("구글로 가입한 계정은 비밀번호가 없어요. 구글 계정에서 관리해 주세요.")
            return
        st.caption(f"새 비밀번호: {ctx.cfg.auth.min_password_len}자 이상")
        with st.form("password_form", clear_on_submit=True):
            current = st.text_input("현재 비밀번호", type="password", key="pw_current")
            new = st.text_input("새 비밀번호", type="password", key="pw_new")
            confirm = st.text_input("새 비밀번호 확인", type="password", key="pw_confirm")
            submitted = st.form_submit_button("비밀번호 바꾸기", width="stretch")
        if not submitted:
            return
        for key in PASSWORD_CHANGE_KEYS:  # 평문 비밀번호를 세션에 남기지 않는다(D-26)
            st.session_state.pop(key, None)
        try:
            ctx.auth.change_password(user_id, current, new, confirm)
        except AuthError as exc:
            st.error(str(exc))
            return
        except StorageError as exc:
            st.error(exc.user_message)
            return
        _flash("success", "비밀번호를 바꿨어요. 다음 로그인부터 새 비밀번호를 쓰세요.")
        st.rerun()


def _flash(level: str, text: str) -> None:
    st.session_state["sidebar_flash"] = (level, text)


def _show_flash() -> None:
    flash = st.session_state.pop("sidebar_flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])


def _memory_section(ctx: AppContext, user_id: str, busy: bool) -> None:
    svc = ctx.chat_service()
    store = svc.memory
    doc = store.read(user_id)
    with st.expander("기억 보기·편집"):
        if st.session_state.get("memory_deferred"):
            st.caption("⏸ 기억 정리 보류 (다음 요약 때 다시 시도해요)")
        if doc.updated_at:
            st.caption(f"마지막 갱신: {doc.updated_at[:16].replace('T', ' ')}")
        if doc.has_content:
            st.markdown(neutralize_images(doc.prompt_body() or ""))  # 사용자 대화에서 나온 내용: HTML 미허용
        else:
            st.caption("아직 기억이 없어요. 대화가 쌓이면 자동으로 정리돼요.")

        st.divider()
        # 편집 칸을 처음 그릴 때의 updated_at을 고정해 둔다. 다시 그릴 때마다 최신 값을 쓰면
        # 다른 창·요약이 바꾼 내용을 감지하지 못하고 사용자 입력이 조용히 버려진다(3단계 테스트에서 발견).
        base = st.session_state.setdefault(EDIT_BASE_KEY, doc.updated_at)
        edited = st.text_area("직접 편집", value=doc.body(), height=260, key=f"mem_edit_{base}")
        st.caption("고정 제목 4개를 유지하고, 각 항목은 '- '로 시작하는 한 줄로 써 주세요.")
        if st.button("기억 저장", width="stretch", disabled=busy):
            try:
                result = svc.save_memory_edit(user_id, edited, base)
            except MemoryFormatError as exc:
                # 오류 문구에 입력 일부가 들어가므로 마크다운으로 해석되지 않게 한다(외부 이미지 요청 방지).
                st.error(escape_markdown(f"저장하지 않았어요. {exc}"))
            else:
                if result == "done":
                    st.session_state.pop(EDIT_BASE_KEY, None)
                    _flash("success", "기억을 저장했어요. 다음 답변부터 반영돼요.")
                    st.rerun()
                st.warning(_MEMORY_RESULT[result])
                if result == "conflict":
                    st.session_state.pop(EDIT_BASE_KEY, None)  # 다음 화면에서 최신 내용으로 다시 채움
                    st.caption("저장하지 못한 편집 내용(복사해 두세요):")
                    st.code(edited, language=None, wrap_lines=True)

        st.divider()
        confirm = st.checkbox("기억을 빈 상태로 되돌릴게요 (직전 기억은 백업 파일로 남아요)", key="confirm_memory_reset")
        if st.button("기억 초기화", width="stretch", disabled=busy or not confirm):
            result = svc.reset_memory(user_id)
            if result == "done":
                st.session_state.pop("confirm_memory_reset", None)
                st.session_state.pop("memory_deferred", None)
                st.session_state.pop(EDIT_BASE_KEY, None)
                _flash("success", "기억을 초기화했어요.")
                st.rerun()
            st.warning(_MEMORY_RESULT[result])


def _history_section(ctx: AppContext, user_id: str, busy: bool) -> None:
    with st.expander("대화 기록 초기화"):
        st.caption("화면과 다음 답변에 쓰는 대화 기록을 비워요. 기존 기록은 백업 파일로 남고, 기억(memory.md)은 그대로예요.")
        confirm = st.checkbox("대화 기록을 모두 지울게요", key="confirm_history_reset")
        if st.button("대화 기록 초기화", width="stretch", disabled=busy or not confirm):
            result = ctx.chat_service().clear_history(user_id)
            st.session_state.pop("confirm_history_reset", None)
            st.session_state.pop("notice", None)
            _flash(*_CLEAR_RESULT[result])
            st.rerun()


def render(ctx: AppContext) -> None:
    user_id: str = st.session_state["user_id"]
    busy = bool(st.session_state.get("generating", False))
    with st.sidebar:
        shown = st.session_state.get("google_email") or st.session_state["username"]
        prefix = "구글 " if st.session_state.get("google_account") else ""
        st.markdown(f"**{prefix}로그인:** `{shown.replace('`', '')}`")
        status = model_health(ctx)
        st.markdown(f"**모델:** `{ctx.cfg.llm.model}` {health_label(status)}")
        if not status.ok:
            kind = "model_missing" if status.kind == "model_missing" else "not_running"
            st.caption(user_facing_message(LLMError(kind), ctx.cfg.llm))
        _show_flash()
        st.divider()
        editing = st.session_state.get(persona_form.VIEW_KEY) == persona_form.VIEW_PERSONA
        if st.button("페르소나 수정", width="stretch", disabled=busy or editing):
            persona_form.open_form()
            st.rerun()
        _memory_section(ctx, user_id, busy)
        _history_section(ctx, user_id, busy)
        _password_section(ctx, user_id)
        st.divider()
        if st.button("로그아웃", width="stretch", disabled=busy):
            logout()
