"""로그인 / 회원가입 화면 (기획서 4.1)."""
from __future__ import annotations

import streamlit as st

from ..auth import AuthError, User
from ..storage import StorageError
from .context import AppContext, health_label, model_health


def _start_session(user: User) -> None:
    # user_id는 로그인 성공 시 여기에서만 session_state에 기록한다(기획서 7장 1번).
    st.session_state["user_id"] = user.user_id
    st.session_state["username"] = user.username
    st.session_state["generating"] = False
    st.rerun()


PASSWORD_KEYS = ("login_password", "signup_password", "signup_confirm")


def _forget_passwords() -> None:
    """제출을 처리한 뒤 평문 비밀번호를 session_state에서 지운다(실패해 화면에 머물러도 남지 않게)."""
    for key in PASSWORD_KEYS:
        st.session_state.pop(key, None)


def _login_tab(ctx: AppContext) -> None:
    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("아이디", key="login_username")
        password = st.text_input("비밀번호", type="password", key="login_password")
        submitted = st.form_submit_button("로그인", type="primary", width="stretch")
    if submitted:
        _forget_passwords()
        try:
            user = ctx.auth.login(username, password)
        except AuthError as exc:
            st.error(str(exc))
            return
        except StorageError as exc:
            st.error(exc.user_message)
            return
        _start_session(user)


def _signup_tab(ctx: AppContext) -> None:
    min_len = ctx.cfg.auth.min_password_len
    st.caption(f"아이디: 영문 소문자·숫자·밑줄(_) 4~20자 · 비밀번호: {min_len}자 이상")
    with st.form("signup_form", clear_on_submit=False):
        username = st.text_input("아이디", key="signup_username")
        password = st.text_input("비밀번호", type="password", key="signup_password")
        confirm = st.text_input("비밀번호 확인", type="password", key="signup_confirm")
        submitted = st.form_submit_button("가입하기", type="primary", width="stretch")
    if submitted:
        _forget_passwords()
        try:
            user = ctx.auth.signup(username, password, confirm)
        except AuthError as exc:
            st.error(str(exc))
            return
        except StorageError as exc:
            st.error(exc.user_message)
            return
        _start_session(user)


def render(ctx: AppContext) -> None:
    st.title("개인 페르소나 챗봇")
    login_tab, signup_tab = st.tabs(["로그인", "회원가입"])
    with login_tab:
        _login_tab(ctx)
    with signup_tab:
        _signup_tab(ctx)
    st.divider()
    st.caption(f"모델: {ctx.cfg.llm.model} · 연결 상태: {health_label(model_health(ctx))}")
