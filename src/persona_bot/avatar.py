"""아바타 선택·SVG 읽기·업로드 검증·저장·HTML 생성 (기획서 13.1, 13.2, 12장, 6.1).

- 기본 아바타: assets/avatars/avatar_<성별 표현>.svg. 개발자가 파일을 바꿔도 되도록 매번 읽는다.
  화면에는 unsafe_allow_html로 넣으므로, SVG를 그대로 붙이지 않고 허용 목록(태그·속성)으로 다시 만든다.
  스크립트·이벤트 속성·외부 참조(href, url(http…))·<style>은 버린다.
- 업로드: 확장자 → 크기 → Pillow로 열기·검증 → 512px 이하로 축소 → 메타데이터 없는 PNG로 다시 저장.
  파일은 data/users/<user_id>/avatar.png 하나뿐이며, 업로드한 파일 이름은 경로에 쓰지 않는다.
- 이 모듈의 HTML에는 사용자·모델 텍스트(챗봇 이름 등)를 넣지 않는다. 이름은 화면에서 st.text로 따로 표시한다.
"""
from __future__ import annotations

import base64
import io
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .config import AvatarConfig
from .paths import Paths, validate_user_id
from .persona import Persona, PersonaStore
from .storage import StorageLockTimeout, atomic_write_bytes, locked

log = logging.getLogger(__name__)

REQUIRED_IDS = ("eye-left", "eye-right", "mouth-closed", "mouth-open")
SVG_FILES = {"female": "avatar_female.svg", "male": "avatar_male.svg", "neutral": "avatar_neutral.svg"}
FALLBACK_GENDER = "neutral"

ALLOWED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
ALLOWED_FORMATS = ("PNG", "JPEG", "MPO", "WEBP")  # MPO: 일부 스마트폰 JPEG(첫 프레임만 사용)
MAX_SOURCE_PIXELS = 16_000_000  # 축소 전 원본 픽셀 수 상한(약 4000x4000). 작은 파일로 큰 메모리를 쓰는 압축 폭탄 방지
MAX_SVG_BYTES = 256 * 1024

_SVG_NS = "{http://www.w3.org/2000/svg}"
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_ALLOWED_TAGS = frozenset({
    "svg", "g", "path", "circle", "ellipse", "rect", "line", "polyline", "polygon",
    "defs", "linearGradient", "radialGradient", "stop", "clipPath", "mask", "use", "title", "desc",
})
_ALLOWED_ATTRS = frozenset({
    "id", "class", "viewBox", "preserveAspectRatio", "width", "height", "role", "aria-label",
    "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "rx", "ry", "fx", "fy", "d", "points",
    "transform", "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width", "stroke-linecap",
    "stroke-linejoin", "stroke-opacity", "stroke-dasharray", "stroke-miterlimit", "opacity", "display",
    "visibility", "offset", "stop-color", "stop-opacity", "gradientUnits", "gradientTransform",
    "clip-path", "clip-rule", "mask", "href",
})
# style 속성은 받지 않는다(CSS 이스케이프·image-set·position:fixed 등으로 정리를 우회할 수 있음).
# url(…)은 문서 안 참조 url(#id) 한 가지만 값 전체가 일치할 때 허용한다.
_LOCAL_URL = re.compile(r"^url\(\s*(['\"]?)#[\w.-]+\1\s*\)$")
_UNSAFE_CHARS = re.compile(r"[\\(){};]|javascript:|@", re.IGNORECASE)
_UNSAFE_GEOMETRY = re.compile(r"[\\{};<>@]|javascript:", re.IGNORECASE)  # transform은 rotate(…) 괄호가 필요

# 설정된 파일이 모두 없거나 읽을 수 없을 때 쓰는 최소 얼굴(필수 id 포함)
FALLBACK_SVG = (
    '<svg viewBox="0 0 240 240" role="img" aria-label="기본 아바타">'
    '<rect width="240" height="240" rx="28" fill="#E8ECF2"/>'
    '<circle cx="120" cy="116" r="62" fill="#FAD9BA"/>'
    '<g id="eye-left"><circle cx="98" cy="108" r="7" fill="#3A2E2A"/></g>'
    '<g id="eye-right"><circle cx="142" cy="108" r="7" fill="#3A2E2A"/></g>'
    '<path id="mouth-closed" d="M104 142 Q120 154 136 142" fill="none" stroke="#B5524F" stroke-width="4" stroke-linecap="round"/>'
    '<g id="mouth-open" display="none"><path d="M104 140 Q120 162 136 140 Z" fill="#9E3F3C"/></g>'
    "</svg>"
)

AVATAR_CSS = (
    ".pb-avatar{width:100%;max-width:260px;aspect-ratio:1/1;margin:0 auto 0.5rem auto;"
    "border-radius:24px;overflow:hidden;background:#F1F3F6;}"
    ".pb-avatar svg,.pb-avatar img{display:block;width:100%;height:100%;}"
    ".pb-avatar img{object-fit:cover;}"
    # 4단계는 정지 상태: 열린 입과 생각 중 점은 숨긴다(교체한 SVG가 숨기지 않았어도 숨김).
    ".pb-avatar #mouth-open,.pb-avatar #thinking-dots{display:none;}"
)


class AvatarError(ValueError):
    """업로드 이미지가 형식·크기·내용 검증을 통과하지 못했을 때. str(exc)는 화면 안내 문구."""


@dataclass(frozen=True)
class AvatarView:
    """화면에 그릴 아바타. kind는 'svg' 또는 'image'."""

    kind: str
    markup: str  # 정리된 SVG 또는 <img> 태그
    missing_ids: tuple[str, ...] = ()


# ── 기본 SVG ─────────────────────────────────────────────────────────


def svg_path(assets_dir: Path, gender_expression: str) -> Path:
    """성별 표현에 맞는 기본 SVG 경로. 모르는 값이면 중성."""
    return Path(assets_dir) / SVG_FILES.get(gender_expression, SVG_FILES[FALLBACK_GENDER])


def _local_name(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _safe_attr(name: str, value: str) -> bool:
    if name not in _ALLOWED_ATTRS or name.lower().startswith("on"):
        return False
    if name == "href":
        return bool(re.fullmatch(r"#[\w.-]+", value))  # 문서 안 참조만 허용(외부 이미지·파일 금지)
    if "url(" in value.lower():
        return bool(_LOCAL_URL.fullmatch(value.strip()))
    if name in ("d", "points", "transform", "gradientTransform", "viewBox"):
        return not _UNSAFE_GEOMETRY.search(value)
    return not _UNSAFE_CHARS.search(value)


def _escape_attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_text(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _serialize(elem: ET.Element) -> str:
    """허용된 태그·속성만 남겨 다시 쓴다. 허용되지 않은 태그는 하위 요소까지 통째로 버린다."""
    tag = _local_name(elem.tag)
    if tag not in _ALLOWED_TAGS:
        return ""
    attrs: dict[str, str] = {}
    for raw_name, value in elem.attrib.items():
        name = "href" if raw_name == _XLINK_HREF else _local_name(raw_name)
        if name not in attrs and _safe_attr(name, value):  # href·xlink:href가 함께 있으면 처음 것만
            attrs[name] = value
    attr_text = "".join(f' {k}="{_escape_attr(v)}"' for k, v in attrs.items())
    text = _escape_text(elem.text.strip()) if tag in ("title", "desc") and elem.text else ""
    children = "".join(_serialize(child) for child in elem)
    return f"<{tag}{attr_text}>{text}{children}</{tag}>"


def sanitize_svg(source: str) -> str | None:
    """SVG 문자열을 허용 목록으로 정리한다. SVG가 아니거나 파싱할 수 없으면 None."""
    if len(source.encode("utf-8")) > MAX_SVG_BYTES or re.search(r"<!(DOCTYPE|ENTITY)", source, re.IGNORECASE):
        return None  # DTD·엔티티는 쓰지 않는다(엔티티 확장·외부 엔티티를 파서 버전에 맡기지 않음)
    try:
        root = ET.fromstring(source)
    except ET.ParseError:
        return None
    if _local_name(root.tag) != "svg":
        return None
    return _serialize(root)


def find_missing_ids(svg_markup: str) -> tuple[str, ...]:
    present = set(re.findall(r'\bid="([^"]+)"', svg_markup))
    return tuple(i for i in REQUIRED_IDS if i not in present)


def _read_svg_file(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        log.warning("아바타 SVG를 읽지 못했습니다 (%s): %s", path.name, type(exc).__name__)
        return None
    markup = sanitize_svg(text)
    if markup is None:
        log.warning("아바타 SVG 형식이 올바르지 않습니다: %s", path.name)
    return markup


def load_default_svg(assets_dir: Path, gender_expression: str) -> AvatarView:
    """성별 표현에 맞는 SVG → (없으면) 중성 SVG → (그것도 없으면) 내장 최소 얼굴.

    필수 id가 빠져 있으면 경고 로그만 남기고 그대로 표시한다(기획서 4단계).
    """
    candidates = [svg_path(assets_dir, gender_expression), svg_path(assets_dir, FALLBACK_GENDER)]
    for path in dict.fromkeys(candidates):
        markup = _read_svg_file(path) if path.is_file() else None
        if markup is None:
            continue
        missing = find_missing_ids(markup)
        if missing:
            log.warning("아바타 SVG에 애니메이션용 id가 없습니다 (%s): %s", path.name, ", ".join(missing))
        return AvatarView(kind="svg", markup=markup, missing_ids=missing)
    log.warning("기본 아바타 SVG를 찾지 못해 내장 아바타를 씁니다: %s", assets_dir)
    return AvatarView(kind="svg", markup=FALLBACK_SVG)


# ── 업로드 검증 ─────────────────────────────────────────────────────


def upload_error_message(cfg: AvatarConfig) -> str:
    return f"PNG, JPG, WEBP 형식의 {cfg.max_upload_mb:g}MB 이하 이미지만 쓸 수 있어요."


def max_upload_bytes(cfg: AvatarConfig) -> int:
    return int(cfg.max_upload_mb * 1024 * 1024)


def _strip_to_png(img: Image.Image, max_px: int) -> bytes:
    """방향을 바로잡고 축소한 뒤, 메타데이터(EXIF·ICC·텍스트) 없는 새 이미지로 PNG 저장."""
    img = ImageOps.exif_transpose(img)
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    img = img.convert("RGBA" if has_alpha else "RGB")
    img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
    clean = Image.new(img.mode, img.size)
    clean.paste(img)
    out = io.BytesIO()
    clean.save(out, format="PNG", optimize=True)
    return out.getvalue()


def validate_upload(filename: str, data: bytes, cfg: AvatarConfig) -> bytes:
    """업로드 파일을 검증하고 저장할 PNG 바이트를 돌려준다. 통과하지 못하면 AvatarError."""
    message = upload_error_message(cfg)
    if Path(filename or "").suffix.lower() not in ALLOWED_EXTENSIONS:
        raise AvatarError(message)
    if not data or len(data) > max_upload_bytes(cfg):
        raise AvatarError(message)
    try:
        with Image.open(io.BytesIO(data)) as probe:
            if probe.format not in ALLOWED_FORMATS:
                raise AvatarError(message)
            width, height = probe.size
            if width <= 0 or height <= 0 or width * height > MAX_SOURCE_PIXELS:
                raise AvatarError(message)
            probe.verify()  # 잘린 파일·구조 손상 확인
        with Image.open(io.BytesIO(data)) as img:  # verify() 뒤에는 다시 열어야 한다
            if img.format in ("JPEG", "MPO"):
                img.draft("RGB", (cfg.max_size_px * 2, cfg.max_size_px * 2))  # JPEG는 줄여서 디코딩
            img.load()
            factor = max(1, min(img.size) // (cfg.max_size_px * 2))
            if factor > 1 and img.mode not in ("P", "1"):
                img = img.reduce(factor)  # 변환 전에 먼저 줄여 메모리 사용을 낮춘다
            return _strip_to_png(img, cfg.max_size_px)
    except AvatarError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError, EOFError) as exc:
        log.info("아바타 업로드 거부: %s", type(exc).__name__)
        raise AvatarError(message) from exc


# ── 저장·조회 ───────────────────────────────────────────────────────


class AvatarStore:
    """data/users/<user_id>/avatar.png. 쓰기·삭제는 사용자별 avatar 잠금 안에서, 쓰기는 원자적으로."""

    def __init__(self, paths: Paths, lock_timeout_sec: float) -> None:
        self._paths = paths
        self._timeout = lock_timeout_sec

    def _lock(self, user_id: str):  # type: ignore[no-untyped-def]
        return locked(self._paths.user_lock("avatar", user_id), self._timeout)

    def save(self, user_id: str, png: bytes) -> None:
        self._paths.ensure_user_dir(user_id)
        with self._lock(user_id):
            atomic_write_bytes(self._paths.avatar_png(user_id), png)

    def remove(self, user_id: str) -> None:
        path = self._paths.avatar_png(user_id)
        with self._lock(user_id):
            path.unlink(missing_ok=True)

    def read(self, user_id: str) -> bytes | None:
        path = self._paths.avatar_png(user_id)
        with self._lock(user_id):
            try:
                return path.read_bytes()
            except FileNotFoundError:
                return None


class AvatarService:
    """설정 화면의 업로드·되돌리기와 화면 표시용 아바타 선택."""

    def __init__(self, cfg: AvatarConfig, store: AvatarStore, personas: PersonaStore) -> None:
        self._cfg = cfg
        self._store = store
        self._personas = personas

    def upload(self, user_id: str, filename: str, data: bytes) -> bool:
        """검증 → avatar.png 저장 → personas.csv avatar=custom. 페르소나가 아직 없으면 False(저장 때 반영)."""
        png = validate_upload(filename, data, self._cfg)
        self._store.save(user_id, png)
        return self._personas.set_avatar(user_id, "custom")

    def reset(self, user_id: str) -> None:
        """기본 아바타로 되돌린다. 표시 기준(avatar 열)을 먼저 바꾸고 파일을 지운다."""
        self._personas.set_avatar(user_id, "default")
        self._store.remove(user_id)

    def has_custom_file(self, user_id: str) -> bool:
        return self._store.read(user_id) is not None

    def view(self, user_id: str, persona: Persona, *, use_custom: bool | None = None) -> AvatarView:
        """표시할 아바타. avatar=custom인데 파일이 없으면 기본 SVG로 대신한다."""
        validate_user_id(user_id)
        if use_custom is None:
            use_custom = persona.avatar == "custom"
        if use_custom:
            try:
                png = self._store.read(user_id)
            except StorageLockTimeout:
                log.warning("아바타 잠금 대기 초과로 기본 아바타를 잠시 표시합니다 (user=%s…)", user_id[:6])
                png = None
            if png is not None:
                return AvatarView(kind="image", markup=image_tag(png))
            log.warning("업로드 아바타 파일이 없어 기본 아바타를 씁니다 (user=%s…)", user_id[:6])
        return load_default_svg(self._cfg.assets_dir, persona.gender_expression)


# ── HTML ────────────────────────────────────────────────────────────


def image_tag(png: bytes) -> str:
    """앱이 다시 저장한 PNG만 data URI로 넣는다(외부 주소 요청 없음)."""
    encoded = base64.b64encode(png).decode("ascii")
    return f'<img src="data:image/png;base64,{encoded}" alt="챗봇 아바타">'


def render_html(view: AvatarView, state: str = "idle") -> str:
    """st.markdown(unsafe_allow_html=True)에 넣을 HTML. 마크다운으로 해석되지 않게 줄바꿈 없이 만든다."""
    if state not in ("idle",):
        raise ValueError(f"알 수 없는 아바타 상태: {state}")
    body = (
        f"<style>{AVATAR_CSS}</style>"
        f'<div class="pb-avatar state-{state}" role="img" aria-label="챗봇 아바타">{view.markup}</div>'
    )
    return re.sub(r">\s+<", "><", body).replace("\n", " ")


def make_service(cfg_avatar: AvatarConfig, paths: Paths, lock_timeout_sec: float) -> AvatarService:
    return AvatarService(cfg_avatar, AvatarStore(paths, lock_timeout_sec), PersonaStore(paths, lock_timeout_sec))
