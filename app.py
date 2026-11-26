"""Streamlit 진입점: 화면 전환만 담당한다.

실행: streamlit run app.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from persona_bot.ui import chat, login, persona_form, sidebar  # noqa: E402
from persona_bot.ui.context import get_context  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="개인 페르소나 챗봇", page_icon="💬", layout="wide")

ctx = get_context()

if "user_id" not in st.session_state:
    login.render(ctx)
else:
    sidebar.render(ctx)
    if persona_form.is_open(ctx):  # 페르소나가 없거나 '페르소나 수정'을 눌렀을 때
        persona_form.render(ctx)
    else:
        chat.render(ctx)
