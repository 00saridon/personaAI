"""config.toml 로드·검증 (기획서 5.2, F-01)."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"

ALLOWED_PROVIDERS = ("ollama", "fake")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
MIN_PBKDF2_ITERATIONS = 600_000
# 저장된 해시를 검증할 때 받아들이는 최대 반복 수. 손으로 고친 users.csv가 로그인을 몇 분씩 붙잡지 않게 한다.
MAX_PBKDF2_ITERATIONS = 6_000_000

ENV_MODEL = "PERSONA_LLM_MODEL"
ENV_BASE_URL = "PERSONA_LLM_BASE_URL"
ENV_CONFIG = "PERSONA_CONFIG"


class ConfigError(Exception):
    """설정 값이 잘못되었을 때. 메시지는 화면에 그대로 보여 줄 수 있는 한국어."""


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    base_url: str
    allow_remote_ollama: bool
    model: str
    small_model_hint: str
    think: bool
    temperature: float
    num_ctx: int
    request_timeout_sec: float
    max_response_chars: int


@dataclass(frozen=True)
class ChatConfig:
    recent_messages: int
    recent_chars_budget: int
    max_input_chars: int
    duplicate_window_sec: float
    display_history: int


@dataclass(frozen=True)
class MemoryConfig:
    summarize_every_turns: int
    max_chars: int
    summary_temperature: float
    max_messages_per_summary: int


@dataclass(frozen=True)
class StorageConfig:
    data_dir: Path
    lock_timeout_sec: float


@dataclass(frozen=True)
class AuthConfig:
    pbkdf2_iterations: int
    min_password_len: int
    max_failed_attempts: int
    lockout_sec: float
    google_login: bool = False  # 구글 로그인 버튼 표시(D-29). 실제 연결 정보는 .streamlit/secrets.toml


@dataclass(frozen=True)
class AvatarConfig:
    assets_dir: Path
    max_upload_mb: float
    max_size_px: int
    overlay_eye_pct: int  # 업로드 이미지 오버레이 기본 위치(이미지 높이 %, 기획서 13.2)
    overlay_mouth_pct: int


# 업로드 이미지 오버레이 위치로 허용하는 범위(이미지 높이 %). 설정 화면 슬라이더 범위와 같다.
ANCHOR_EYE_RANGE = (15, 70)
ANCHOR_MOUTH_RANGE = (35, 90)
# 오버레이 가로 위치·눈 간격·크기(D-30). 이미지 너비 % / 기본 크기 대비 %
ANCHOR_CENTER_RANGE = (25, 75)
ANCHOR_GAP_RANGE = (8, 50)
ANCHOR_SIZE_RANGE = (40, 200)
# 값이 3개뿐인 옛 avatar_anchor("38|68|on")의 가로 배치. 5단계 CSS의 고정 위치와 같다.
ANCHOR_LEGACY_LAYOUT = (50, 30, 100)


@dataclass(frozen=True)
class AppConfig:
    llm: LLMConfig
    chat: ChatConfig
    memory: MemoryConfig
    storage: StorageConfig
    auth: AuthConfig
    avatar: AvatarConfig


def _section(raw: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"config.toml에 [{name}] 구역이 없습니다.")
    return value


def _get(sec: Mapping[str, Any], sec_name: str, key: str, typ: type | tuple[type, ...]) -> Any:
    if key not in sec:
        raise ConfigError(f"[{sec_name}] {key} 값이 없습니다.")
    value = sec[key]
    # bool은 int의 하위 클래스이므로 숫자 항목에 true/false가 들어오는 것을 막는다.
    if isinstance(value, bool) and bool not in (typ if isinstance(typ, tuple) else (typ,)):
        raise ConfigError(f"[{sec_name}] {key} 값의 형식이 잘못되었습니다: {value!r}")
    if not isinstance(value, typ):
        raise ConfigError(f"[{sec_name}] {key} 값의 형식이 잘못되었습니다: {value!r}")
    return value


def _positive(value: float, sec_name: str, key: str) -> None:
    if value <= 0:
        raise ConfigError(f"[{sec_name}] {key} 값은 0보다 커야 합니다: {value!r}")


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path)


def validate_model_name(model: str) -> None:
    name = model.strip()
    if not name:
        raise ConfigError("[llm] model 값이 비어 있습니다.")
    lowered = name.lower()
    if lowered.endswith("-cloud") or lowered.endswith(":cloud"):
        raise ConfigError(
            f"[llm] model '{model}'은 Ollama 클라우드 모델이라 쓸 수 없습니다. "
            "로컬 모델(예: qwen3.5:4b)을 지정해 주세요."
        )


def validate_base_url(base_url: str, allow_remote: bool) -> None:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigError(f"[llm] base_url 형식이 잘못되었습니다: {base_url!r} (예: http://localhost:11434)")
    if not allow_remote and parsed.hostname not in LOCAL_HOSTS:
        raise ConfigError(
            f"[llm] base_url 호스트 '{parsed.hostname}'는 허용되지 않습니다. "
            "localhost, 127.0.0.1, ::1만 쓸 수 있습니다. 다른 PC의 Ollama를 쓰려면 "
            "allow_remote_ollama = true로 바꿔 주세요."
        )


def parse_config(raw: Mapping[str, Any], base_dir: Path, env: Mapping[str, str]) -> AppConfig:
    """TOML에서 읽은 딕셔너리를 검증해 AppConfig로 만든다."""
    s = _section(raw, "llm")
    provider = _get(s, "llm", "provider", str)
    if provider not in ALLOWED_PROVIDERS:
        raise ConfigError(f"[llm] provider '{provider}'는 허용되지 않습니다. 허용값: ollama, fake")
    base_url = env.get(ENV_BASE_URL) or _get(s, "llm", "base_url", str)
    model = env.get(ENV_MODEL) or _get(s, "llm", "model", str)
    allow_remote = _get(s, "llm", "allow_remote_ollama", bool)
    validate_model_name(model)
    validate_base_url(base_url, allow_remote)
    llm = LLMConfig(
        provider=provider,
        base_url=base_url.rstrip("/"),
        allow_remote_ollama=allow_remote,
        model=model.strip(),
        small_model_hint=_get(s, "llm", "small_model_hint", str),
        think=_get(s, "llm", "think", bool),
        temperature=float(_get(s, "llm", "temperature", (int, float))),
        num_ctx=_get(s, "llm", "num_ctx", int),
        request_timeout_sec=float(_get(s, "llm", "request_timeout_sec", (int, float))),
        max_response_chars=_get(s, "llm", "max_response_chars", int),
    )
    if not 0 <= llm.temperature <= 2:
        raise ConfigError(f"[llm] temperature는 0~2 사이여야 합니다: {llm.temperature}")
    for key in ("num_ctx", "request_timeout_sec", "max_response_chars"):
        _positive(getattr(llm, key), "llm", key)

    s = _section(raw, "chat")
    chat = ChatConfig(
        recent_messages=_get(s, "chat", "recent_messages", int),
        recent_chars_budget=_get(s, "chat", "recent_chars_budget", int),
        max_input_chars=_get(s, "chat", "max_input_chars", int),
        duplicate_window_sec=float(_get(s, "chat", "duplicate_window_sec", (int, float))),
        display_history=_get(s, "chat", "display_history", int),
    )
    for key in ("recent_messages", "recent_chars_budget", "max_input_chars", "display_history"):
        _positive(getattr(chat, key), "chat", key)
    if chat.duplicate_window_sec < 0:
        raise ConfigError("[chat] duplicate_window_sec 값은 0 이상이어야 합니다.")

    s = _section(raw, "memory")
    memory = MemoryConfig(
        summarize_every_turns=_get(s, "memory", "summarize_every_turns", int),
        max_chars=_get(s, "memory", "max_chars", int),
        summary_temperature=float(_get(s, "memory", "summary_temperature", (int, float))),
        max_messages_per_summary=_get(s, "memory", "max_messages_per_summary", int),
    )
    for key in ("summarize_every_turns", "max_chars", "max_messages_per_summary"):
        _positive(getattr(memory, key), "memory", key)

    s = _section(raw, "storage")
    storage = StorageConfig(
        data_dir=_resolve_path(_get(s, "storage", "data_dir", str), base_dir),
        lock_timeout_sec=float(_get(s, "storage", "lock_timeout_sec", (int, float))),
    )
    _positive(storage.lock_timeout_sec, "storage", "lock_timeout_sec")

    s = _section(raw, "auth")
    auth = AuthConfig(
        pbkdf2_iterations=_get(s, "auth", "pbkdf2_iterations", int),
        min_password_len=_get(s, "auth", "min_password_len", int),
        max_failed_attempts=_get(s, "auth", "max_failed_attempts", int),
        lockout_sec=float(_get(s, "auth", "lockout_sec", (int, float))),
        # 구글 로그인(D-29)에 추가된 항목: 옛 config.toml에 없으면 꺼진 것으로 본다.
        google_login=_get(s, "auth", "google_login", bool) if "google_login" in s else False,
    )
    if not MIN_PBKDF2_ITERATIONS <= auth.pbkdf2_iterations <= MAX_PBKDF2_ITERATIONS:
        raise ConfigError(
            f"[auth] pbkdf2_iterations는 {MIN_PBKDF2_ITERATIONS:,} 이상 {MAX_PBKDF2_ITERATIONS:,} 이하여야 합니다."
        )
    if auth.min_password_len < 8:
        raise ConfigError("[auth] min_password_len은 8 이상이어야 합니다.")
    _positive(auth.max_failed_attempts, "auth", "max_failed_attempts")
    _positive(auth.lockout_sec, "auth", "lockout_sec")

    s = _section(raw, "avatar")
    avatar = AvatarConfig(
        assets_dir=_resolve_path(_get(s, "avatar", "assets_dir", str), base_dir),
        max_upload_mb=float(_get(s, "avatar", "max_upload_mb", (int, float))),
        max_size_px=_get(s, "avatar", "max_size_px", int),
        overlay_eye_pct=_get(s, "avatar", "overlay_eye_pct", int),
        overlay_mouth_pct=_get(s, "avatar", "overlay_mouth_pct", int),
    )
    _positive(avatar.max_upload_mb, "avatar", "max_upload_mb")
    _positive(avatar.max_size_px, "avatar", "max_size_px")
    for key, value, (low, high) in (
        ("overlay_eye_pct", avatar.overlay_eye_pct, ANCHOR_EYE_RANGE),
        ("overlay_mouth_pct", avatar.overlay_mouth_pct, ANCHOR_MOUTH_RANGE),
    ):
        if not low <= value <= high:
            raise ConfigError(f"[avatar] {key} 값은 {low}~{high} 사이여야 합니다: {value!r}")

    return AppConfig(llm=llm, chat=chat, memory=memory, storage=storage, auth=auth, avatar=avatar)


def load_config(path: Path | str | None = None, env: Mapping[str, str] | None = None) -> AppConfig:
    """config.toml을 읽고 환경변수(PERSONA_LLM_MODEL, PERSONA_LLM_BASE_URL)로 덮어쓴다."""
    env = os.environ if env is None else env
    if path is None:
        path = env.get(ENV_CONFIG) or DEFAULT_CONFIG_PATH
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"설정 파일을 찾을 수 없습니다: {config_path}")
    try:
        with config_path.open("rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"config.toml 문법 오류: {exc}") from exc
    return parse_config(raw, config_path.resolve().parent, env)
