"""페르소나 설정 화면 (기획서 4.2, 2.1-3).

st.form을 쓰지 않아 값을 바꿀 때마다 아래 예시 문장이 바로 바뀐다.
"""
from __future__ import annotations

from dataclasses import replace

import streamlit as st

from ..avatar import ALLOWED_EXTENSIONS, AvatarError, render_html, upload_error_message
from ..config import ANCHOR_CENTER_RANGE, ANCHOR_EYE_RANGE, ANCHOR_GAP_RANGE, ANCHOR_MOUTH_RANGE, ANCHOR_SIZE_RANGE
from ..persona import (
    AGE_KO,
    Anchor,
    DEFAULT_PERSONA,
    GENDER_KO,
    NAME_MAX,
    PERSONALITY_MAX,
    PERSONALITY_OPTIONS,
    SPEECH_KO,
    Persona,
    PersonaError,
    example_sentence,
    format_anchor,
    make_persona,
)
from ..storage import StorageError
from .context import AppContext
from .markdown_safe import escape_markdown

VIEW_KEY = "view"
VIEW_PERSONA = "persona"
_PREFIX = "pf_"


def open_form() -> None:
    st.session_state[VIEW_KEY] = VIEW_PERSONA
    _clear_widgets()


def _close_form() -> None:
    st.session_state.pop(VIEW_KEY, None)
    _clear_widgets()


def _clear_widgets() -> None:
    for key in [k for k in st.session_state.keys() if str(k).startswith(_PREFIX)]:
        del st.session_state[key]


def is_open(ctx: AppContext) -> bool:
    """설정 화면을 보여야 하면 True: 사용자가 '페르소나 수정'을 눌렀거나 아직 페르소나가 없을 때."""
    if st.session_state.get(VIEW_KEY) == VIEW_PERSONA:
        return True
    return ctx.persona_store().get(st.session_state["user_id"]) is None


def _init_widgets(base: Persona) -> None:
    """처음 그릴 때만 저장된 값(없으면 기본값)으로 채운다. 이후에는 사용자가 바꾼 값을 유지한다."""
    defaults = {
        "pf_name": base.bot_name,
        "pf_gender": base.gender_expression,
        "pf_age": base.age_group,
        "pf_traits": list(base.personality),
        "pf_speech": base.speech_style,
        "pf_avatar": base.avatar,
        "pf_upload_n": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def render(ctx: AppContext) -> None:
    user_id: str = st.session_state["user_id"]
    store = ctx.persona_store()
    current = store.get(user_id)
    onboarding = current is None
    _init_widgets(current or DEFAULT_PERSONA)

    st.title("페르소나 설정")
    if onboarding:
        st.info("대화 상대의 이름과 성격, 말투를 정해 주세요. 기본값 그대로 저장해도 돼요.")

    st.text_input(
        "챗봇 이름", key="pf_name", max_chars=NAME_MAX,
        help=f"1~{NAME_MAX}자. 줄바꿈과 <, > 기호는 쓸 수 없어요.",
    )
    st.radio("성별 표현", list(GENDER_KO), format_func=GENDER_KO.__getitem__, key="pf_gender", horizontal=True)
    st.selectbox("연령대", list(AGE_KO), format_func=AGE_KO.__getitem__, key="pf_age")
    st.multiselect(
        f"성격 (최대 {PERSONALITY_MAX}개)", PERSONALITY_OPTIONS, key="pf_traits", max_selections=PERSONALITY_MAX,
    )
    st.radio("말투", list(SPEECH_KO), format_func=SPEECH_KO.__getitem__, key="pf_speech", horizontal=True)
    anchor = _render_avatar_section(ctx, user_id, current)

    error: str | None = None
    preview: Persona | None = None
    try:
        preview = make_persona(
            st.session_state["pf_name"],
            st.session_state["pf_gender"],
            st.session_state["pf_age"],
            st.session_state["pf_traits"],
            st.session_state["pf_speech"],
            avatar=current.avatar if current else st.session_state["pf_avatar"],
            avatar_anchor=anchor,
        )
    except PersonaError as exc:
        error = str(exc)

    save_col, cancel_col = st.columns(2)
    with save_col:
        save = st.button("저장", type="primary", width="stretch")
    with cancel_col:
        cancel = (not onboarding) and st.button("취소", width="stretch")

    st.markdown("**이 설정으로 말하면 이렇게 들려요**")
    if preview:
        st.info(escape_markdown(example_sentence(preview)))
    else:
        st.warning(error or "")

    if cancel:
        _close_form()
        st.rerun()
    if save:
        if preview is None:
            st.error(error or "입력값을 확인해 주세요.")
            return
        try:
            # 다른 창에서 아바타를 바꿨을 수 있으므로 기존 페르소나의 avatar 값은 잠금 안에서 다시 읽어 유지한다.
            store.save(user_id, preview, keep_avatar=not onboarding)
        except StorageError as exc:
            st.error(exc.user_message)
            return
        _close_form()
        st.toast("페르소나를 저장했어요. 다음 답변부터 반영돼요.")
        st.rerun()


def _set_avatar_flash(level: str, text: str) -> None:
    st.session_state["pf_avatar_flash"] = (level, text)


def _form_anchor(use_custom: bool, current: Persona | None) -> str:
    """저장할 오버레이 위치. 업로드 이미지를 쓸 때만 슬라이더 값을 쓰고, 아니면 저장된 값을 그대로 둔다."""
    if not use_custom:
        return current.avatar_anchor if current else ""
    return format_anchor(st.session_state["pf_eye"], st.session_state["pf_mouth"], st.session_state["pf_overlay"],
                         st.session_state["pf_center"], st.session_state["pf_gap"], st.session_state["pf_size"])


def _render_avatar_section(ctx: AppContext, user_id: str, current: Persona | None) -> str:
    """아바타 미리보기(지금 고른 성별 표현 기준)와 업로드·되돌리기·오버레이 위치 (기획서 4.2, 13.1, 13.2).

    반환: 저장할 avatar_anchor 값.
    """
    svc = ctx.avatar_service()
    use_custom = (current.avatar if current else st.session_state["pf_avatar"]) == "custom"
    saved = svc.resolve_anchor(current or DEFAULT_PERSONA)
    # 오버레이를 끄면 슬라이더가 그려지지 않아 위젯 값이 지워지므로, 저장 전 값은 pf_*_keep에 따로 보관한다.
    for key, value in _slider_defaults(saved):
        st.session_state.setdefault(key, st.session_state.get(f"{key}_keep", value))
    st.session_state.setdefault("pf_overlay", saved.overlay)
    anchor = _form_anchor(use_custom, current)
    preview_persona = replace(
        DEFAULT_PERSONA, gender_expression=st.session_state["pf_gender"], avatar_anchor=anchor if use_custom else ""
    )
    view = svc.view(user_id, preview_persona, use_custom=use_custom)

    st.markdown("**아바타**")
    preview_col, control_col = st.columns([1, 2])
    with preview_col:
        # 아바타 HTML에는 사용자 텍스트가 없다(기획서 12장: unsafe_allow_html은 아바타 SVG·CSS에만).
        st.markdown(render_html(view, "idle", guide=view.kind == "image"), unsafe_allow_html=True)
    with control_col:
        if view.kind == "image":
            st.caption("올린 이미지를 쓰고 있어요.")
            _render_overlay_controls()
        else:
            st.caption("성별 표현에 맞는 기본 아바타예요. 내 이미지를 올려 바꿀 수 있어요.")
        mb = f"{ctx.cfg.avatar.max_upload_mb:g}"
        uploaded = st.file_uploader(
            f"이미지 올리기 (PNG, JPG, WEBP · {mb}MB 이하)",
            type=[ext.lstrip(".") for ext in ALLOWED_EXTENSIONS],
            key=f"pf_upload_{st.session_state['pf_upload_n']}",
        )
        if st.button("이 이미지로 바꾸기", disabled=uploaded is None, key="pf_avatar_apply"):
            _apply_upload(ctx, user_id, uploaded)
        if use_custom and st.button("기본 아바타로 되돌리기", key="pf_avatar_reset"):
            _reset_avatar(ctx, user_id)
        flash = st.session_state.pop("pf_avatar_flash", None)
        if flash:
            getattr(st, flash[0])(flash[1])
    return anchor


def _slider_defaults(anchor: Anchor) -> tuple[tuple[str, int], ...]:
    return (
        ("pf_eye", anchor.eye),
        ("pf_mouth", anchor.mouth),
        ("pf_center", anchor.center),
        ("pf_gap", anchor.gap),
        ("pf_size", anchor.size),
    )


# (위젯 키, 이름, 범위, 도움말)
_SLIDERS = (
    ("pf_eye", "눈 높이(%)", ANCHOR_EYE_RANGE, "위에서부터 눈동자까지의 높이"),
    ("pf_mouth", "입 높이(%)", ANCHOR_MOUTH_RANGE, "위에서부터 입술 선까지의 높이"),
    ("pf_center", "얼굴 가로 위치(%)", ANCHOR_CENTER_RANGE, "왼쪽 끝에서 코(얼굴 가운데)까지. 50이 이미지 가운데"),
    ("pf_gap", "눈 사이 간격(%)", ANCHOR_GAP_RANGE, "두 눈동자 사이 거리. 얼굴이 작게 찍혔으면 줄이세요"),
    ("pf_size", "눈·입 크기(%)", ANCHOR_SIZE_RANGE, "점선 타원의 크기. 100이 기본"),
)


def _render_overlay_controls() -> None:
    """업로드 이미지 위 눈꺼풀·입 오버레이 켜기와 위치·간격·크기(기획서 13.2, D-30). 저장을 눌러야 반영된다."""
    st.toggle("눈 깜빡임·입 움직임 오버레이", key="pf_overlay", help="끄면 이미지 전체가 천천히 숨 쉬듯 움직여요.")
    if st.session_state["pf_overlay"]:
        st.caption("미리보기의 점선을 이미지 속 눈과 입에 맞춰 주세요. 높이 → 가로 위치 → 간격 → 크기 순서로 맞추면 쉬워요. 저장을 눌러야 반영돼요.")
        for key, label, (low, high), help_text in _SLIDERS:
            st.slider(label, low, high, key=key, help=help_text)
            st.session_state[f"{key}_keep"] = st.session_state[key]


def _apply_upload(ctx: AppContext, user_id: str, uploaded) -> None:  # type: ignore[no-untyped-def]
    if uploaded is None:
        return
    try:
        ctx.avatar_service().upload(user_id, uploaded.name, uploaded.getvalue())
    except AvatarError:
        _set_avatar_flash("error", upload_error_message(ctx.cfg.avatar))
        st.rerun()
    except StorageError as exc:
        _set_avatar_flash("error", exc.user_message)
        st.rerun()
    st.session_state["pf_avatar"] = "custom"
    st.session_state["pf_upload_n"] += 1  # 업로드 칸을 비운다
    _set_avatar_flash("success", "아바타를 바꿨어요.")
    st.rerun()


def _reset_avatar(ctx: AppContext, user_id: str) -> None:
    try:
        ctx.avatar_service().reset(user_id)
    except StorageError as exc:
        _set_avatar_flash("error", exc.user_message)
        st.rerun()
    st.session_state["pf_avatar"] = "default"
    _set_avatar_flash("success", "기본 아바타로 되돌렸어요.")
    st.rerun()
