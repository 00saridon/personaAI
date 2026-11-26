"""앱 전역 객체(설정, Ollama 클라이언트, 로그인 시도 카운터) 생성.

st.cache_resource에는 사용자 데이터가 없는 객체만 둔다(기획서 7장 3번, 0.1 D-2).
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import streamlit as st

from ..auth import AuthService, LoginAttemptTracker
from ..avatar import AvatarService, make_service
from ..chat_service import ChatService
from ..config import DEFAULT_CONFIG_PATH, ENV_CONFIG, AppConfig, ConfigError, load_config
from ..llm import HealthStatus, LLMClient, create_llm
from ..paths import Paths
from ..persona import PersonaStore

HEALTH_TTL_SEC = 15


@dataclass(frozen=True)
class AppContext:
    cfg: AppConfig
    paths: Paths
    llm: LLMClient
    auth: AuthService

    def chat_service(self) -> ChatService:
        return ChatService(self.cfg, self.paths, self.llm)

    def persona_store(self) -> PersonaStore:
        return PersonaStore(self.paths, self.cfg.storage.lock_timeout_sec)

    def avatar_service(self) -> AvatarService:
        return make_service(self.cfg.avatar, self.paths, self.cfg.storage.lock_timeout_sec)


@st.cache_resource(show_spinner=False)
def _build_context(config_path: str) -> AppContext:
    cfg = load_config(config_path)
    paths = Paths(cfg.storage.data_dir)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    tracker = LoginAttemptTracker(cfg.auth.max_failed_attempts, cfg.auth.lockout_sec)
    return AppContext(cfg=cfg, paths=paths, llm=create_llm(cfg.llm), auth=AuthService(cfg, paths, tracker))


def get_context() -> AppContext:
    config_path = os.environ.get(ENV_CONFIG) or str(DEFAULT_CONFIG_PATH)
    try:
        return _build_context(config_path)
    except ConfigError as exc:
        logging.getLogger(__name__).error("설정 오류: %s", exc)
        st.error(f"설정 오류로 앱을 시작할 수 없어요.\n\n{exc}")
        st.stop()
        raise  # st.stop()은 예외로 실행을 끝내지만 타입 검사기를 위해 남긴다


def model_health(ctx: AppContext) -> HealthStatus:
    """모델 연결 상태. 세션별로 HEALTH_TTL_SEC 동안 재사용한다."""
    cached = st.session_state.get("_health")
    if cached and time.monotonic() - cached[0] < HEALTH_TTL_SEC:
        return cached[1]
    status = ctx.llm.health()
    st.session_state["_health"] = (time.monotonic(), status)
    return status


def health_label(status: HealthStatus) -> str:
    if status.ok:
        return "🟢 정상"
    if status.kind == "model_missing":
        return "🟠 모델 없음"
    return "🔴 연결 안 됨"
