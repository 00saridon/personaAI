"""Streamlit 진입점: 화면 전환만 담당한다.

실행: streamlit run app.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from persona_bot.storage import StorageError  # noqa: E402
from persona_bot.ui import chat, login, persona_form, sidebar  # noqa: E402
from persona_bot.ui.context import get_context  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="개인 페르소나 챗봇", page_icon="💬", layout="wide")

ctx = get_context()
log = logging.getLogger("persona_bot.app")

try:
    if "user_id" not in st.session_state:
        login.render(ctx)
    else:
        sidebar.render(ctx)
        if persona_form.is_open(ctx):  # 페르소나가 없거나 '페르소나 수정'을 눌렀을 때
            persona_form.render(ctx)
        else:
            chat.render(ctx)
except StorageError as exc:
    # 화면마다 잡지 못한 저장소 문제(잠금 대기 초과·손상 파일)도 기본 오류 화면 대신 안내 문구로(기획서 11장).
    log.warning("저장소 문제로 화면을 끝까지 그리지 못했습니다: %s", type(exc).__name__, exc_info=True)
    st.error(exc.user_message)
except OSError as exc:  # Windows에서 백신 등이 파일을 붙잡아 os.replace·읽기가 실패한 경우
    log.warning("파일 접근 오류로 화면을 끝까지 그리지 못했습니다: %s", type(exc).__name__, exc_info=True)
    st.error("파일을 읽거나 쓰는 중 문제가 생겼어요. 잠시 후 새로고침해 주세요.")
