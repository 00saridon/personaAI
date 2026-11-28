"""로그인 / 회원가입 / 구글 로그인 화면 (기획서 4.1, 0.1 D-29)."""
from __future__ import annotations

import streamlit as st

from ..auth import AuthError, User
from ..storage import StorageError
from .context import AppContext, health_label, model_health
from .markdown_safe import escape_markdown

GOOGLE_PROVIDER = "google"  # .streamlit/secrets.toml의 [auth.google]


def _start_session(user: User) -> None:
    # user_id는 로그인 성공 시 여기에서만 session_state에 기록한다(기획서 7장 1번).
    st.session_state["user_id"] = user.user_id
    st.session_state["username"] = user.username
    st.session_state["google_account"] = user.google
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


def google_configured() -> bool:
    """secrets.toml에 구글 로그인 연결 정보가 모두 있는지. 파일이 없으면 False(오류로 멈추지 않음)."""
    try:
        section = st.secrets.get("auth")
        if not section:
            return False
        provider = section.get(GOOGLE_PROVIDER)
        return bool(
            section.get("redirect_uri")
            and section.get("cookie_secret")
            and provider
            and provider.get("client_id")
            and provider.get("client_secret")
        )
    except Exception:  # secrets.toml 없음·형식 오류
        return False


def google_identity() -> tuple[str, str] | None:
    """구글 로그인을 마친 브라우저면 (sub, email). 아니면 None."""
    try:
        if not st.user.is_logged_in:
            return None
        return str(st.user.get("sub") or ""), str(st.user.get("email") or "")
    except Exception:  # 구글 로그인 설정이 없을 때 등
        return None


def _google_section(ctx: AppContext) -> None:
    if not ctx.cfg.auth.google_login:
        return
    st.divider()
    if not google_configured():
        st.caption("구글 로그인은 아직 설정되지 않았어요. 설정 방법은 README의 '구글 로그인 설정'을 보세요.")
        return
    identity = google_identity()
    if identity is None:
        if st.button("구글로 로그인", width="stretch", key="google_login"):
            st.login(GOOGLE_PROVIDER)
        return
    sub, email = identity
    st.caption("공용 PC라면 다 쓴 뒤 꼭 사이드바의 로그아웃을 눌러 주세요. 창만 닫으면 다음 사람이 이 구글 계정으로 들어올 수 있어요.")
    label = escape_markdown(email) if email else "구글 계정"  # 버튼 글자는 마크다운으로 해석된다
    if st.button(f"{label}(으)로 계속하기", type="primary", width="stretch", key="google_continue"):
        try:
            user = ctx.auth.login_google(sub)
        except AuthError as exc:
            st.error(str(exc))
            return
        except StorageError as exc:
            st.error(exc.user_message)
            return
        st.session_state["google_email"] = email
        _start_session(user)
    if st.button("다른 구글 계정으로 로그인", width="stretch", key="google_switch"):
        st.logout()


def render(ctx: AppContext) -> None:
    st.title("개인 페르소나 챗봇")
    login_tab, signup_tab = st.tabs(["로그인", "회원가입"])
    with login_tab:
        _login_tab(ctx)
    with signup_tab:
        _signup_tab(ctx)
    _google_section(ctx)
    st.divider()
    st.caption(f"모델: {ctx.cfg.llm.model} · 연결 상태: {health_label(model_health(ctx))}")
