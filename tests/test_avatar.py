"""4단계 아바타 테스트 (기획서 13.1, 13.2, 12장, 14장 4단계, 0.1 D-19·D-20).

FakeLLM과 tmp_path만 쓴다. 실제 data/와 Ollama에 의존하지 않는다.
"""
from __future__ import annotations

import base64
import dataclasses
import io
import logging
import re
import shutil
import struct
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin
from streamlit.testing.v1 import AppTest

import check_data
from persona_bot import avatar as av
from persona_bot.avatar import (
    AVATAR_CSS,
    FALLBACK_SVG,
    MAX_SOURCE_PIXELS,
    REQUIRED_IDS,
    AvatarError,
    AvatarService,
    find_missing_ids,
    image_tag,
    load_default_svg,
    make_service,
    render_html,
    sanitize_svg,
    validate_upload,
)
from persona_bot.config import AppConfig, load_config
from persona_bot.paths import InvalidUserId, Paths
from persona_bot.persona import PersonaError, PersonaStore, make_persona

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
ASSETS = ROOT / "assets" / "avatars"
GENDERS = ("female", "male", "neutral")
MESSAGE = "PNG, JPG, WEBP 형식의 2MB 이하 이미지만 쓸 수 있어요."
TWO_MB = 2 * 1024 * 1024


# ── 이미지 만들기 도우미 ──────────────────────────────────────────────


def _png(size: tuple[int, int] = (64, 64), mode: str = "RGB", color: object = (200, 100, 50), **kw: object) -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, color).save(out, format="PNG", **kw)
    return out.getvalue()


def _noise_png(size: tuple[int, int]) -> bytes:
    img = Image.frombytes("RGB", size, bytes(__import__("os").urandom(size[0] * size[1] * 3)))
    out = io.BytesIO()
    img.save(out, format="PNG", compress_level=0)
    return out.getvalue()


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _pad_png_to(data: bytes, total: int) -> bytes:
    """IEND 앞에 보조 비공개 청크를 넣어 파일 크기를 정확히 total 바이트로 맞춘다(유효한 PNG 유지)."""
    iend = data.rindex(b"IEND") - 4
    pad = total - len(data) - 12
    assert pad >= 0
    out = data[:iend] + _chunk(b"prVt", b"\0" * pad) + data[iend:]
    assert len(out) == total
    return out


def _png_header_only(width: int, height: int) -> bytes:
    """IHDR만 큰 값으로 적은 작은 PNG(픽셀 폭탄)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\0" * 64)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _open(png: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(png))
    img.load()
    return img


def _assert_clean_png(png: bytes, max_px: int = 512) -> Image.Image:
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    img = _open(png)
    assert img.format == "PNG"
    assert max(img.size) <= max_px
    for key in ("exif", "icc_profile", "dpi", "Comment", "Author", "XML:com.adobe.xmp"):
        assert key not in img.info, key
    for chunk in (b"eXIf", b"iCCP", b"tEXt", b"zTXt", b"iTXt", b"tIME", b"pHYs"):
        assert chunk not in png, chunk
    return img


def _uid() -> str:
    return uuid.uuid4().hex


# ── 1. 업로드 검증 ────────────────────────────────────────────────────


def test_error_message_text(cfg: AppConfig) -> None:
    assert av.upload_error_message(cfg.avatar) == MESSAGE
    assert av.max_upload_bytes(cfg.avatar) == TWO_MB


def test_large_png_is_shrunk_to_512(cfg: AppConfig) -> None:
    out = validate_upload("big.png", _png((2000, 1000)), cfg.avatar)
    img = _assert_clean_png(out)
    assert img.size == (512, 256)  # 비율 유지


def test_small_image_not_upscaled(cfg: AppConfig) -> None:
    img = _assert_clean_png(validate_upload("small.PNG", _png((100, 80)), cfg.avatar))  # 대문자 확장자 허용
    assert img.size == (100, 80)


def test_jpeg_exif_removed_and_orientation_applied(cfg: AppConfig) -> None:
    exif = Image.Exif()
    exif[0x010F] = "SecretCamMaker"  # Make
    exif[0x0112] = 6  # Orientation: 90도 회전
    buf = io.BytesIO()
    Image.new("RGB", (800, 600), (10, 200, 30)).save(buf, format="JPEG", exif=exif.tobytes(), quality=90)
    src = buf.getvalue()
    assert b"SecretCamMaker" in src
    out = validate_upload("photo.jpeg", src, cfg.avatar)
    assert b"SecretCamMaker" not in out
    img = _assert_clean_png(out)
    assert img.mode == "RGB"
    assert img.size == (384, 512)  # 방향을 바로잡은 뒤 축소


def test_png_text_and_icc_metadata_removed(cfg: AppConfig) -> None:
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", "secret-meta-text")
    info.add_text("Author", "secret-author", zip=True)
    src = _png((300, 300), icc_profile=b"\0" * 128, pnginfo=info, dpi=(300, 300))
    assert b"secret-meta-text" in src
    out = validate_upload("meta.png", src, cfg.avatar)
    assert b"secret-meta-text" not in out and b"secret-author" not in out
    _assert_clean_png(out)


def test_rgba_png_transparency_kept(cfg: AppConfig) -> None:
    img = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    img.paste((255, 0, 0, 255), (0, 0, 512, 1024))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    out = _assert_clean_png(validate_upload("alpha.png", buf.getvalue(), cfg.avatar))
    assert out.mode == "RGBA" and out.size == (512, 512)
    assert out.getpixel((500, 256))[3] == 0  # 투명 영역 유지
    assert out.getpixel((10, 256)) == (255, 0, 0, 255)


def test_palette_png_transparency_kept(cfg: AppConfig) -> None:
    img = Image.new("P", (40, 40), 0)
    img.putpalette([0, 0, 0, 255, 255, 255] + [0] * 762)
    img.paste(1, (0, 0, 20, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG", transparency=0)
    out = _assert_clean_png(validate_upload("p.png", buf.getvalue(), cfg.avatar))
    assert out.mode == "RGBA"
    assert out.getpixel((30, 5))[3] == 0
    assert out.getpixel((5, 5))[3] == 255


def test_webp_with_alpha(cfg: AppConfig) -> None:
    img = Image.new("RGBA", (900, 600), (0, 0, 255, 0))
    img.paste((0, 0, 255, 255), (0, 0, 450, 600))
    buf = io.BytesIO()
    img.save(buf, format="WEBP", lossless=True)
    out = _assert_clean_png(validate_upload("pic.webp", buf.getvalue(), cfg.avatar))
    assert out.mode == "RGBA" and out.size == (512, 341)
    assert out.getpixel((500, 100))[3] == 0
    assert out.getpixel((10, 100))[3] == 255


def test_jpg_extension_accepted(cfg: AppConfig) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (50, 50), "white").save(buf, format="JPEG")
    _assert_clean_png(validate_upload("a.jpg", buf.getvalue(), cfg.avatar))


def _rejected(filename: str, data: bytes, cfg: AppConfig) -> None:
    with pytest.raises(AvatarError) as exc_info:
        validate_upload(filename, data, cfg.avatar)
    assert str(exc_info.value) == MESSAGE


@pytest.mark.parametrize("name", ["note.png", "note.jpg", "note.webp"])
def test_text_file_with_image_extension_rejected(cfg: AppConfig, name: str) -> None:
    _rejected(name, "안녕하세요 그냥 텍스트예요\n".encode("utf-8") * 20, cfg)


def test_html_disguised_as_png_rejected(cfg: AppConfig) -> None:
    _rejected("x.png", b"<html><script>alert(1)</script></html>", cfg)


def test_3mb_image_rejected(cfg: AppConfig) -> None:
    data = _noise_png((1024, 1024))
    assert len(data) > 3 * 1024 * 1024
    _rejected("big.png", data, cfg)


def test_exactly_2mb_accepted_one_byte_more_rejected(cfg: AppConfig) -> None:
    base = _png((32, 32))
    exact = _pad_png_to(base, TWO_MB)
    _assert_clean_png(validate_upload("edge.png", exact, cfg.avatar))
    _rejected("edge.png", _pad_png_to(base, TWO_MB + 1), cfg)


@pytest.mark.parametrize("name", ["a.gif", "a.svg", "avatar", "", "a.png.exe", "a.bmp", ".png"])
def test_disallowed_extension_rejected(cfg: AppConfig, name: str) -> None:
    _rejected(name, _png(), cfg)


def test_svg_content_rejected(cfg: AppConfig) -> None:
    _rejected("a.svg", (ASSETS / "avatar_neutral.svg").read_bytes(), cfg)
    _rejected("a.png", (ASSETS / "avatar_neutral.svg").read_bytes(), cfg)


def test_gif_named_png_rejected(cfg: AppConfig) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), "red").save(buf, format="GIF")
    _rejected("real_gif.png", buf.getvalue(), cfg)


@pytest.mark.parametrize("fmt,name", [("BMP", "a.png"), ("TIFF", "a.jpg"), ("ICO", "a.webp")])
def test_other_real_formats_named_as_allowed_rejected(cfg: AppConfig, fmt: str, name: str) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buf, format=fmt)
    _rejected(name, buf.getvalue(), cfg)


def test_truncated_png_rejected(cfg: AppConfig) -> None:
    data = _noise_png((200, 200))
    _rejected("cut.png", data[: len(data) // 2], cfg)
    _rejected("cut.png", data[:40], cfg)  # 헤더만


def test_truncated_jpeg_rejected(cfg: AppConfig) -> None:
    img = Image.frombytes("RGB", (300, 300), bytes(__import__("os").urandom(300 * 300 * 3)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    data = buf.getvalue()
    _rejected("cut.jpg", data[: len(data) // 2], cfg)


def test_zero_bytes_rejected(cfg: AppConfig) -> None:
    _rejected("empty.png", b"", cfg)


def test_pixel_bomb_rejected(cfg: AppConfig) -> None:
    img = Image.new("1", (7000, 7000), 0)  # 4,900만 픽셀 > MAX_SOURCE_PIXELS
    assert 7000 * 7000 > MAX_SOURCE_PIXELS
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    assert len(data) < TWO_MB  # 파일은 작다
    _rejected("bomb.png", data, cfg)


def test_crafted_huge_header_rejected(cfg: AppConfig) -> None:
    data = _png_header_only(30000, 30000)  # Pillow 자체 폭탄 한도도 넘는 크기
    assert len(data) < 200
    _rejected("bomb.png", data, cfg)
    _rejected("bomb2.png", _png_header_only(6400, 6400), cfg)  # 4,096만 픽셀(상한 바로 위)


def test_upload_rejection_logs_no_content(cfg: AppConfig, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="persona_bot.avatar")
    with pytest.raises(AvatarError):
        validate_upload("x.png", b"\x89PNG\r\n\x1a\nSECRET-BODY", cfg.avatar)
    assert "SECRET-BODY" not in caplog.text


# ── 2. 실제 SVG 파일과 render_html ────────────────────────────────────

_EXTERNAL_PATTERNS = [
    re.compile(r"href\s*=", re.I),
    re.compile(r"\bsrc\s*=", re.I),
    re.compile(r"url\(\s*['\"]?(?!#)", re.I),
    re.compile(r"@import", re.I),
    re.compile(r"@font-face", re.I),
    re.compile(r"<image\b", re.I),
    re.compile(r"<script\b", re.I),
    re.compile(r"<foreignObject\b", re.I),
    re.compile(r"\son[a-z]+\s*=", re.I),
]


@pytest.mark.parametrize("gender", GENDERS)
def test_asset_svg_has_required_ids_and_viewbox(gender: str) -> None:
    raw = (ASSETS / f"avatar_{gender}.svg").read_text(encoding="utf-8")
    root = ET.fromstring(raw)
    assert root.tag.endswith("svg")
    assert root.get("viewBox") == "0 0 240 240"
    ids = {el.get("id") for el in root.iter() if el.get("id")}
    assert set(REQUIRED_IDS) <= ids
    mouth_open = next(el for el in root.iter() if el.get("id") == "mouth-open")
    hidden = mouth_open.get("display") == "none" or "display:none" in (mouth_open.get("style") or "").replace(" ", "")
    assert hidden, "mouth-open은 기본으로 숨겨져 있어야 함"
    assert find_missing_ids(sanitize_svg(raw) or "") == ()


@pytest.mark.parametrize("gender", GENDERS)
def test_asset_svg_has_no_external_reference(gender: str) -> None:
    raw = (ASSETS / f"avatar_{gender}.svg").read_text(encoding="utf-8")
    for pattern in _EXTERNAL_PATTERNS:
        assert not pattern.search(raw), pattern.pattern
    urls = re.findall(r"https?://[^\s\"'<>)]+", raw)
    assert set(urls) <= {"http://www.w3.org/2000/svg", "http://www.w3.org/1999/xlink"}, urls


@pytest.mark.parametrize("gender", GENDERS)
def test_render_html_has_no_http_no_newline(gender: str) -> None:
    view = load_default_svg(ASSETS, gender)
    assert view.kind == "svg" and view.missing_ids == ()
    html = render_html(view, "idle")
    assert "http" not in html
    assert "\n" not in html and "\r" not in html
    assert 'class="pb-avatar' in html
    assert html.count("<svg") == 1
    for pattern in _EXTERNAL_PATTERNS:
        assert not pattern.search(html), pattern.pattern


def test_css_hides_mouth_open() -> None:
    assert re.search(r"\.pb-avatar #mouth-open[^{}]*\{display:none;?\}", AVATAR_CSS)
    assert "<" not in AVATAR_CSS and "http" not in AVATAR_CSS


def test_render_html_image_view_and_unknown_state() -> None:
    png = _png((8, 8))
    view = av.AvatarView(kind="image", markup=image_tag(png))
    html = render_html(view)
    assert f'src="data:image/png;base64,{base64.b64encode(png).decode()}"' in html
    assert "http" not in html and "\n" not in html
    with pytest.raises(ValueError):
        render_html(view, "talking")


# ── 3. sanitize_svg ───────────────────────────────────────────────────

SVG_NS = 'xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'


def _sanitized(body: str, root_attrs: str = "") -> str:
    out = sanitize_svg(f"<svg {SVG_NS} viewBox=\"0 0 240 240\" {root_attrs}>{body}</svg>")
    assert out is not None
    return out


def test_sanitize_removes_script() -> None:
    out = _sanitized('<script>alert(1)</script><g id="eye-left"><script type="text/javascript">x()</script></g>')
    assert "script" not in out.lower() and "alert" not in out
    assert '<g id="eye-left"></g>' in out


def test_sanitize_removes_event_attributes() -> None:
    out = _sanitized('<rect onclick="a()" ONMOUSEOVER="b()" width="1"/>', root_attrs='onload="evil()"')
    assert "evil" not in out and "a()" not in out and "b()" not in out
    assert not re.search(r"\son\w+=", out, re.I)
    assert '<rect width="1"></rect>' in out


def test_sanitize_removes_foreign_object_and_style() -> None:
    out = _sanitized(
        '<foreignObject><div xmlns="http://www.w3.org/1999/xhtml"><iframe src="http://e.kr"/></div></foreignObject>'
        "<style>@import url(http://evil.example/a.css); #mouth-open{display:block}</style>"
        '<circle r="3"/>'
    )
    assert "foreignObject" not in out and "iframe" not in out
    assert "<style" not in out and "@import" not in out and "evil" not in out
    assert '<circle r="3"></circle>' in out


def test_sanitize_removes_external_href() -> None:
    out = _sanitized(
        '<use href="http://evil.example/x.svg#a"/>'
        '<use xlink:href="https://evil.example/y.svg#b"/>'
        '<use href="//evil.example/z.svg"/>'
        '<use href="javascript:alert(1)"/>'
        '<use href="data:image/svg+xml;base64,AAAA"/>'
        '<a href="http://evil.example"><rect/></a>'
    )
    assert "evil" not in out and "javascript" not in out and "data:" not in out
    assert "href" not in out


def test_sanitize_removes_url_http_attribute_values() -> None:
    out = _sanitized(
        '<rect fill="url(http://evil.example/p#g)" stroke="URL( \'https://evil.example/s\' )"/>'
        '<rect style="fill:url(//evil.example/q)"/>'
        '<rect mask="url(data:image/png;base64,AAAA)"/>'
        '<rect style="background:expression(alert(1))"/>'
    )
    assert "evil" not in out and "data:" not in out and "expression" not in out
    assert "url(" not in out.lower()


def test_sanitize_removes_image_element() -> None:
    out = _sanitized('<image href="http://evil.example/a.png" width="10"/><image xlink:href="x.png"/>')
    assert "<image" not in out and "evil" not in out and "x.png" not in out


def test_sanitize_keeps_internal_references() -> None:
    out = _sanitized(
        '<defs><linearGradient id="grad"><stop offset="0" stop-color="#fff"/></linearGradient>'
        '<g id="a"><circle r="2"/></g></defs>'
        """<rect fill="url(#grad)" stroke="url('#grad')"/><use href="#a"/><use xlink:href="#a"/>"""
    )
    assert 'fill="url(#grad)"' in out
    assert "stroke=\"url('#grad')\"" in out
    assert out.count('href="#a"') == 2
    assert 'id="grad"' in out and "<linearGradient" in out


def test_sanitize_keeps_transform_but_blocks_url_in_geometry() -> None:
    out = _sanitized(
        '<rect transform="rotate(28 157 73.5)"/>'
        '<path transform="translate(1 2) url(http://evil.example/a)" d="M0 0 url(//evil.example/b)"/>'
        '<rect fill="url(#a)url(http://evil.example/c)" stroke="url(\'#a)"/>'
    )
    assert 'transform="rotate(28 157 73.5)"' in out
    assert "evil" not in out
    assert "rotate(28" in load_default_svg(ASSETS, "female").markup  # 실제 파일의 머리핀 회전 유지


def test_sanitize_drops_namespace_and_comments() -> None:
    out = sanitize_svg((ASSETS / "avatar_female.svg").read_text(encoding="utf-8"))
    assert out is not None
    assert "xmlns" not in out and "<!--" not in out and "http" not in out
    assert out.startswith("<svg") and out.endswith("</svg>")


def test_sanitize_escapes_title_text() -> None:
    out = _sanitized("<title>a &lt;b&gt; &amp; c</title>")
    assert "<title>a &lt;b&gt; &amp; c</title>" in out


@pytest.mark.parametrize(
    "source",
    [
        "",
        "그냥 텍스트",
        "<html><body>x</body></html>",
        '<div xmlns="http://www.w3.org/2000/svg"></div>',
        "<svg><g></svg>",  # 닫히지 않은 태그
        '<?xml version="1.0"?><!DOCTYPE svg [<!ENTITY x SYSTEM "file:///etc/passwd">]><svg>&x;</svg>',
    ],
)
def test_sanitize_returns_none_for_non_svg(source: str) -> None:
    assert sanitize_svg(source) is None


def test_sanitize_blocks_css_escape_and_image_set_bypass() -> None:
    """style 속성과 속성값 안 CSS 이스케이프(u\\72l(…))·image-set("…")로 외부 주소를 부르는 우회를 막는다."""
    out = _sanitized(
        r'<rect style="background:u\72l(http://evil.example/a.png)"/>'
        '<rect style="background-image:image-set(&quot;http://evil.example/b.png&quot; 1x)"/>'
        r'<rect fill="u\72l(//evil.example/c#x)"/>'
        '<rect fill="image-set(&quot;//evil.example/d.png&quot; 1x)"/>',
        root_attrs=r'style="background:u\72 l(//evil.example/e.png)"',
    )
    assert "evil" not in out


# ── 4. load_default_svg ───────────────────────────────────────────────


@pytest.fixture
def assets(tmp_path: Path) -> Path:
    d = tmp_path / "assets"
    shutil.copytree(ASSETS, d)
    return d


def test_missing_ids_warn_but_still_shown(assets: Path, caplog: pytest.LogCaptureFixture) -> None:
    (assets / "avatar_female.svg").write_text(
        f'<svg {SVG_NS} viewBox="0 0 240 240"><circle id="eye-left" r="3"/><rect id="custom-face"/></svg>',
        encoding="utf-8",
    )
    caplog.set_level(logging.WARNING, logger="persona_bot.avatar")
    view = load_default_svg(assets, "female")
    assert view.kind == "svg"
    assert 'id="custom-face"' in view.markup  # 교체한 그림 그대로
    assert view.missing_ids == ("eye-right", "mouth-closed", "mouth-open")
    assert "eye-right" in caplog.text and "mouth-open" in caplog.text
    assert "http" not in render_html(view)


def test_missing_gender_file_falls_back_to_neutral(assets: Path) -> None:
    (assets / "avatar_male.svg").unlink()
    assert load_default_svg(assets, "male").markup == load_default_svg(assets, "neutral").markup


def test_broken_gender_file_falls_back_to_neutral(assets: Path, caplog: pytest.LogCaptureFixture) -> None:
    (assets / "avatar_male.svg").write_text("<svg><g>", encoding="utf-8")
    caplog.set_level(logging.WARNING, logger="persona_bot.avatar")
    assert load_default_svg(assets, "male").markup == load_default_svg(assets, "neutral").markup
    assert "avatar_male.svg" in caplog.text


def test_unknown_gender_uses_neutral(assets: Path) -> None:
    assert load_default_svg(assets, "robot").markup == load_default_svg(assets, "neutral").markup


@pytest.mark.parametrize("damage", ["delete", "broken", "not_utf8", "not_svg"])
def test_neutral_missing_or_broken_uses_fallback(assets: Path, damage: str, caplog: pytest.LogCaptureFixture) -> None:
    for g in ("male", "neutral"):
        p = assets / f"avatar_{g}.svg"
        if damage == "delete":
            p.unlink()
        elif damage == "broken":
            p.write_text("<svg", encoding="utf-8")
        elif damage == "not_utf8":
            p.write_bytes(b"\xff\xfe\x00<svg/>\xc3")
        else:
            p.write_text("<html/>", encoding="utf-8")
    caplog.set_level(logging.WARNING, logger="persona_bot.avatar")
    view = load_default_svg(assets, "male")
    assert view.markup == FALLBACK_SVG and view.kind == "svg"
    assert caplog.records


def test_fallback_svg_itself_is_valid() -> None:
    assert sanitize_svg(FALLBACK_SVG) is not None
    assert find_missing_ids(FALLBACK_SVG) == ()
    assert "http" not in FALLBACK_SVG


def test_missing_assets_dir_uses_fallback(tmp_path: Path) -> None:
    assert load_default_svg(tmp_path / "nope", "female").markup == FALLBACK_SVG


def test_replaced_neutral_svg_via_config(cfg: AppConfig, paths: Paths, assets: Path) -> None:
    (assets / "avatar_neutral.svg").write_text(
        f'<svg {SVG_NS} viewBox="0 0 240 240"><rect id="my-new-face" fill="#123456"/>'
        '<g id="eye-left"/><g id="eye-right"/><path id="mouth-closed" d="M0 0"/>'
        '<g id="mouth-open" display="none"/></svg>',
        encoding="utf-8",
    )
    acfg = dataclasses.replace(cfg.avatar, assets_dir=assets)
    svc = make_service(acfg, paths, cfg.storage.lock_timeout_sec)
    persona = make_persona("하람", "neutral", "20s", [], "haeyo")
    view = svc.view(_uid(), persona)
    assert view.kind == "svg" and 'id="my-new-face"' in view.markup and view.missing_ids == ()
    html = render_html(view)
    assert "my-new-face" in html and "http" not in html


def test_svg_reread_each_time(assets: Path) -> None:
    first = load_default_svg(assets, "neutral").markup
    (assets / "avatar_neutral.svg").write_text(f'<svg {SVG_NS}><rect id="changed"/></svg>', encoding="utf-8")
    assert load_default_svg(assets, "neutral").markup != first


# ── 5. 성별 표현별 선택 ───────────────────────────────────────────────


def test_each_gender_has_distinct_svg() -> None:
    markups = {g: load_default_svg(ASSETS, g).markup for g in GENDERS}
    assert len(set(markups.values())) == 3
    assert all(m != FALLBACK_SVG for m in markups.values())
    assert 'aria-label="여성 아바타"' in markups["female"]


def test_service_view_follows_gender(cfg: AppConfig, paths: Paths) -> None:
    svc = make_service(cfg.avatar, paths, cfg.storage.lock_timeout_sec)
    uid = _uid()
    views = {g: svc.view(uid, make_persona("하람", g, "20s", [], "haeyo")).markup for g in GENDERS}
    assert views == {g: load_default_svg(ROOT / "assets" / "avatars", g).markup for g in GENDERS}


# ── 6. AvatarService ──────────────────────────────────────────────────


@pytest.fixture
def svc(cfg: AppConfig, paths: Paths) -> AvatarService:
    return make_service(cfg.avatar, paths, cfg.storage.lock_timeout_sec)


@pytest.fixture
def store(cfg: AppConfig, paths: Paths) -> PersonaStore:
    return PersonaStore(paths, cfg.storage.lock_timeout_sec)


def _persona(gender: str = "female", avatar: str = "default"):  # type: ignore[no-untyped-def]
    return make_persona("하람", gender, "20s", ["다정한"], "haeyo", avatar=avatar)


def _avatar_col(paths: Paths, uid: str) -> str:
    import csv

    with paths.personas_csv.open(encoding="utf-8", newline="") as f:
        return next(r for r in csv.DictReader(f) if r["user_id"] == uid)["avatar"]


def test_upload_view_persist_and_reset(cfg: AppConfig, paths: Paths, svc: AvatarService, store: PersonaStore) -> None:
    uid = _uid()
    store.save(uid, _persona())
    assert svc.upload(uid, "me.png", _png((1000, 1000))) is True
    png_path = paths.users_root / uid / "avatar.png"
    assert png_path.is_file()
    assert _open(png_path.read_bytes()).size == (512, 512)
    assert _avatar_col(paths, uid) == "custom"
    persona = store.get(uid)
    assert persona is not None and persona.avatar == "custom"
    view = svc.view(uid, persona)
    assert view.kind == "image" and view.markup.startswith('<img src="data:image/png;base64,')
    assert base64.b64decode(view.markup.split("base64,")[1].split('"')[0]) == png_path.read_bytes()
    assert not list(png_path.parent.glob("*.tmp"))  # 임시 파일 남지 않음

    # 재접속: 새 서비스·새 PersonaStore로도 유지
    svc2 = make_service(cfg.avatar, Paths(cfg.storage.data_dir), cfg.storage.lock_timeout_sec)
    p2 = PersonaStore(Paths(cfg.storage.data_dir), cfg.storage.lock_timeout_sec).get(uid)
    assert p2 is not None and svc2.view(uid, p2).kind == "image"
    assert svc2.has_custom_file(uid)

    svc2.reset(uid)
    assert _avatar_col(paths, uid) == "default"
    assert not png_path.exists()
    p3 = store.get(uid)
    assert p3 is not None and p3.avatar == "default"
    v3 = svc.view(uid, p3)
    assert v3.kind == "svg" and v3.markup == load_default_svg(ASSETS, "female").markup
    assert not svc.has_custom_file(uid)
    svc.reset(uid)  # 두 번 되돌려도 오류 없음


def test_upload_uses_fixed_filename(paths: Paths, svc: AvatarService, store: PersonaStore) -> None:
    uid = _uid()
    store.save(uid, _persona())
    svc.upload(uid, "../../evil name.png", _png())
    files = sorted(p.name for p in (paths.users_root / uid).iterdir())
    assert files == ["avatar.png"]
    assert not (paths.data_dir / "evil name.png").exists()


def test_invalid_upload_does_not_change_anything(paths: Paths, svc: AvatarService, store: PersonaStore) -> None:
    uid = _uid()
    store.save(uid, _persona())
    svc.upload(uid, "ok.png", _png((10, 10), color=(1, 2, 3)))
    before = (paths.users_root / uid / "avatar.png").read_bytes()
    with pytest.raises(AvatarError):
        svc.upload(uid, "bad.png", b"not an image")
    assert (paths.users_root / uid / "avatar.png").read_bytes() == before
    assert _avatar_col(paths, uid) == "custom"


def test_custom_without_file_falls_back_to_svg(
    paths: Paths, svc: AvatarService, store: PersonaStore, caplog: pytest.LogCaptureFixture
) -> None:
    uid = _uid()
    store.save(uid, _persona("male", avatar="custom"))
    caplog.set_level(logging.WARNING, logger="persona_bot.avatar")
    view = svc.view(uid, store.get(uid))  # type: ignore[arg-type]
    assert view.kind == "svg" and view.markup == load_default_svg(ASSETS, "male").markup
    assert caplog.records
    assert uid not in caplog.text  # 전체 user_id를 로그에 남기지 않음


def test_upload_before_persona_returns_false(paths: Paths, svc: AvatarService) -> None:
    uid = _uid()
    assert svc.upload(uid, "x.webp", _webp()) is False
    assert (paths.users_root / uid / "avatar.png").is_file()
    assert not paths.personas_csv.exists()
    assert svc.view(uid, _persona(), use_custom=True).kind == "image"


def _webp() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (30, 30), "green").save(buf, format="WEBP")
    return buf.getvalue()


def test_upload_isolated_between_users(paths: Paths, svc: AvatarService, store: PersonaStore) -> None:
    a, b = _uid(), _uid()
    store.save(a, _persona("female"))
    store.save(b, _persona("male"))
    svc.upload(a, "a.png", _png((64, 64), color=(255, 0, 0)))
    assert _avatar_col(paths, a) == "custom"
    assert _avatar_col(paths, b) == "default"
    pb = store.get(b)
    assert pb is not None
    assert svc.view(b, pb).kind == "svg"
    assert svc.view(b, pb, use_custom=True).kind == "svg"  # B 폴더에는 파일이 없음
    assert not svc.has_custom_file(b)
    assert not (paths.users_root / b / "avatar.png").exists()
    # B가 되돌려도 A는 그대로
    svc.reset(b)
    assert (paths.users_root / a / "avatar.png").is_file()
    assert _avatar_col(paths, a) == "custom"
    # B가 다른 이미지를 올려도 A 이미지와 별개
    svc.upload(b, "b.png", _png((64, 64), color=(0, 0, 255)))
    va = svc.view(a, store.get(a)).markup  # type: ignore[arg-type]
    vb = svc.view(b, store.get(b)).markup  # type: ignore[arg-type]
    assert va != vb


@pytest.mark.parametrize("bad", ["../x", "..", "", "A" * 32, "0" * 31, "../" + "0" * 32, "0" * 32 + "/../x"])
def test_invalid_user_id_rejected(svc: AvatarService, paths: Paths, bad: str) -> None:
    with pytest.raises(InvalidUserId):
        svc.upload(bad, "a.png", _png())
    with pytest.raises(InvalidUserId):
        svc.reset(bad)
    with pytest.raises(InvalidUserId):
        svc.has_custom_file(bad)
    with pytest.raises(InvalidUserId):
        svc.view(bad, _persona(avatar="custom"))
    assert not list(paths.data_dir.rglob("avatar.png"))


# ── 7. PersonaStore.save(keep_avatar) / set_avatar ───────────────────


def test_keep_avatar_preserves_value_changed_elsewhere(paths: Paths, store: PersonaStore) -> None:
    uid = _uid()
    stale = store.save(uid, _persona())  # 설정 화면을 그릴 때 읽은 값(default)
    assert store.set_avatar(uid, "custom") is True  # 다른 창에서 업로드
    saved = store.save(uid, dataclasses.replace(stale, bot_name="미소"), keep_avatar=True)
    assert saved.avatar == "custom"
    got = store.get(uid)
    assert got is not None and got.avatar == "custom" and got.bot_name == "미소"

    store.set_avatar(uid, "default")  # 다른 창에서 되돌림
    stale_custom = dataclasses.replace(got, bot_name="하늘")
    assert store.save(uid, stale_custom, keep_avatar=True).avatar == "default"
    assert _avatar_col(paths, uid) == "default"


def test_keep_avatar_false_uses_given_value(paths: Paths, store: PersonaStore) -> None:
    uid = _uid()
    store.save(uid, _persona())
    store.set_avatar(uid, "custom")
    assert store.save(uid, _persona(), keep_avatar=False).avatar == "default"
    assert _avatar_col(paths, uid) == "default"
    assert store.save(uid, _persona(avatar="custom")).avatar == "custom"


def test_keep_avatar_without_existing_row_uses_given(store: PersonaStore) -> None:
    uid = _uid()
    assert store.save(uid, _persona(avatar="custom"), keep_avatar=True).avatar == "custom"


def test_keep_avatar_does_not_touch_other_users(paths: Paths, store: PersonaStore) -> None:
    a, b = _uid(), _uid()
    store.save(a, _persona(avatar="custom"))
    store.save(b, _persona())
    store.save(b, _persona(), keep_avatar=True)
    assert _avatar_col(paths, a) == "custom" and _avatar_col(paths, b) == "default"


@pytest.mark.parametrize("bad", ["", "CUSTOM", "custom ", "none", "http://x"])
def test_set_avatar_rejects_bad_value(store: PersonaStore, bad: str) -> None:
    uid = _uid()
    store.save(uid, _persona())
    with pytest.raises(PersonaError):
        store.set_avatar(uid, bad)
    got = store.get(uid)
    assert got is not None and got.avatar == "default"


def test_set_avatar_missing_persona_and_bad_uid(store: PersonaStore, paths: Paths) -> None:
    assert store.set_avatar(_uid(), "custom") is False
    assert not paths.personas_csv.exists()
    with pytest.raises(InvalidUserId):
        store.set_avatar("../x", "custom")


def test_make_persona_rejects_bad_avatar() -> None:
    with pytest.raises(PersonaError):
        make_persona("하람", "female", "20s", [], "haeyo", avatar="evil")


# ── 8. AppTest 화면 ───────────────────────────────────────────────────


@pytest.fixture
def ui_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """tests/test_ui_flow.py의 app_config와 같되, assets_dir를 실제 아바타 폴더 절대 경로로 둔다.

    config.toml의 상대 경로는 설정 파일이 있는 폴더 기준이라 tmp에 둔 설정에서는 assets/avatars가 없다.
    """
    text = (ROOT / "config.toml").read_text(encoding="utf-8")
    text = text.replace('provider = "ollama"', 'provider = "fake"', 1)
    text = text.replace('data_dir = "data"', f'data_dir = "{(tmp_path / "data").as_posix()}"', 1)
    assert 'assets_dir = "assets/avatars"' in text
    text = text.replace('assets_dir = "assets/avatars"', f'assets_dir = "{ASSETS.as_posix()}"', 1)
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("PERSONA_CONFIG", str(path))
    return path


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def _button(at: AppTest, label: str, *, sidebar: bool = False):  # type: ignore[no-untyped-def]
    buttons = at.sidebar.button if sidebar else at.button
    return next(b for b in buttons if b.label == label)


def _signup(at: AppTest, username: str) -> None:
    at.text_input(key="signup_username").input(username)
    at.text_input(key="signup_password").input("password123")
    at.text_input(key="signup_confirm").input("password123")
    _button(at, "가입하기").click().run()
    assert not at.exception


def _avatar_markdowns(node) -> list:  # type: ignore[no-untyped-def]
    return [m for m in node.markdown if "pb-avatar" in m.value]


def _ui_service(ui_config: Path) -> AvatarService:
    c = load_config(ui_config)
    return make_service(c.avatar, Paths(c.storage.data_dir), c.storage.lock_timeout_sec)


def test_ui_main_screen_avatar_left_column(ui_config: Path) -> None:
    at = _app()
    _signup(at, "avatar01")
    at.text_input(key="pf_name").input("톰&제리").run()
    at.radio(key="pf_gender").set_value("female").run()
    _button(at, "저장").click().run()
    assert not at.exception and len(at.chat_input) == 1

    left = at.columns[0]
    avatars = _avatar_markdowns(left)
    assert len(avatars) == 1
    html = avatars[0].value
    assert avatars[0].proto.allow_html is True
    assert html == render_html(load_default_svg(ASSETS, "female"), "idle")
    assert "http" not in html and "\n" not in html
    assert "톰" not in html and "&amp;제리" not in html  # 이름은 아바타 HTML에 들어가지 않음
    assert [t.value for t in left.text] == ["톰&제리 · 20대"]
    assert "상태: 대기 중" in [c.value for c in left.caption]
    # 채팅 쪽(오른쪽)에는 아바타 HTML이 없다
    assert not _avatar_markdowns(at.columns[1])
    # unsafe_allow_html을 쓰는 markdown은 아바타뿐
    assert [m.value for m in at.markdown if m.proto.allow_html] == [html]


def test_ui_html_name_rejected(ui_config: Path) -> None:
    at = _app()
    _signup(at, "avatar02")
    at.text_input(key="pf_name").set_value("<b>x</b>").run()
    _button(at, "저장").click().run()
    assert any("<, >" in e.value for e in at.error)
    assert all("<b>x</b>" not in m.value for m in at.markdown if m.proto.allow_html)


def test_ui_gender_radio_changes_preview(ui_config: Path) -> None:
    at = _app()
    _signup(at, "avatar03")
    seen = {}
    for g in GENDERS:
        at.radio(key="pf_gender").set_value(g).run()
        assert not at.exception
        avatars = _avatar_markdowns(at)
        assert len(avatars) == 1 and avatars[0].proto.allow_html
        seen[g] = avatars[0].value
        assert load_default_svg(ASSETS, g).markup in seen[g]
    assert len(set(seen.values())) == 3


def test_ui_reset_button_after_service_upload(ui_config: Path) -> None:
    at = _app()
    _signup(at, "avatar04")
    _button(at, "저장").click().run()
    uid = at.session_state["user_id"]
    png_path = ui_config.parent / "data" / "users" / uid / "avatar.png"
    assert not any(b.label == "기본 아바타로 되돌리기" for b in at.button)

    assert _ui_service(ui_config).upload(uid, "me.png", _png((800, 800))) is True  # 다른 창에서 올린 셈
    at.run()
    left_html = _avatar_markdowns(at.columns[0])[0].value
    assert 'src="data:image/png;base64,' in left_html and "<svg" not in left_html

    _button(at, "페르소나 수정", sidebar=True).click().run()
    assert at.title[0].value == "페르소나 설정"
    assert "data:image/png;base64," in _avatar_markdowns(at)[0].value
    _button(at, "기본 아바타로 되돌리기").click().run()
    assert not at.exception
    assert any("기본 아바타로 되돌렸어요" in s.value for s in at.success)
    assert not png_path.exists()
    assert not any(b.label == "기본 아바타로 되돌리기" for b in at.button)
    assert "<svg" in _avatar_markdowns(at)[0].value
    _button(at, "저장").click().run()
    assert not at.exception
    assert "<svg" in _avatar_markdowns(at.columns[0])[0].value
    c = load_config(ui_config)
    p = PersonaStore(Paths(c.storage.data_dir), 5).get(uid)
    assert p is not None and p.avatar == "default"


def test_ui_save_form_keeps_avatar_uploaded_elsewhere(ui_config: Path) -> None:
    at = _app()
    _signup(at, "avatar05")
    _button(at, "저장").click().run()
    uid = at.session_state["user_id"]
    _button(at, "페르소나 수정", sidebar=True).click().run()  # 이 창은 default 상태로 폼을 엶
    _ui_service(ui_config).upload(uid, "me.png", _png())  # 다른 창에서 업로드
    at.text_input(key="pf_name").input("미소").run()
    _button(at, "저장").click().run()
    assert not at.exception
    c = load_config(ui_config)
    p = PersonaStore(Paths(c.storage.data_dir), 5).get(uid)
    assert p is not None and p.avatar == "custom" and p.bot_name == "미소"
    assert "data:image/png;base64," in _avatar_markdowns(at.columns[0])[0].value


def test_ui_file_uploader_flow(ui_config: Path) -> None:
    at = _app()
    _signup(at, "avatar06")
    _button(at, "저장").click().run()
    uid = at.session_state["user_id"]
    png_path = ui_config.parent / "data" / "users" / uid / "avatar.png"
    _button(at, "페르소나 수정", sidebar=True).click().run()
    assert _button(at, "이 이미지로 바꾸기").disabled is True

    # 잘못된 파일: 안내 문구, 저장 안 됨
    at.file_uploader[0].set_value(("fake.png", b"just text", "image/png")).run()
    assert _button(at, "이 이미지로 바꾸기").disabled is False
    _button(at, "이 이미지로 바꾸기").click().run()
    assert not at.exception
    assert MESSAGE in [e.value for e in at.error]
    assert not png_path.exists()

    at.file_uploader[0].set_value(("photo.png", _png((1200, 900)), "image/png")).run()
    _button(at, "이 이미지로 바꾸기").click().run()
    assert not at.exception
    assert any("아바타를 바꿨어요" in s.value for s in at.success)
    assert _open(png_path.read_bytes()).size == (512, 384)
    assert "data:image/png;base64," in _avatar_markdowns(at)[0].value
    assert any(b.label == "기본 아바타로 되돌리기" for b in at.button)


def test_ui_onboarding_upload_then_save(ui_config: Path) -> None:
    """페르소나가 없을 때 올린 이미지는 저장 때 avatar=custom으로 반영된다."""
    at = _app()
    _signup(at, "avatar07")
    at.file_uploader[0].set_value(("p.png", _png((100, 100)), "image/png")).run()
    _button(at, "이 이미지로 바꾸기").click().run()
    assert not at.exception
    assert "data:image/png;base64," in _avatar_markdowns(at)[0].value
    _button(at, "저장").click().run()
    assert not at.exception and len(at.chat_input) == 1
    c = load_config(ui_config)
    p = PersonaStore(Paths(c.storage.data_dir), 5).get(at.session_state["user_id"])
    assert p is not None and p.avatar == "custom"
    assert "data:image/png;base64," in _avatar_markdowns(at.columns[0])[0].value


def test_ui_avatar_isolated_between_sessions(ui_config: Path) -> None:
    a = _app()
    _signup(a, "avatar08")
    _button(a, "저장").click().run()
    _ui_service(ui_config).upload(a.session_state["user_id"], "a.png", _png())
    b = _app()
    _signup(b, "avatar09")
    _button(b, "저장").click().run()
    assert "<svg" in _avatar_markdowns(b.columns[0])[0].value
    assert "data:image" not in _avatar_markdowns(b.columns[0])[0].value


# ── 9. scripts/check_data.py check_avatar ─────────────────────────────


def _user_dir(tmp_path: Path) -> Path:
    d = tmp_path / "users" / _uid()
    d.mkdir(parents=True)
    return d


def test_check_avatar_ok(tmp_path: Path, cfg: AppConfig) -> None:
    d = _user_dir(tmp_path)
    (d / "avatar.png").write_bytes(validate_upload("a.png", _png((2000, 2000)), cfg.avatar))
    problems: list[str] = []
    check_data.check_avatar(d, True, 512, problems)
    assert problems == []
    check_data.check_avatar(_user_dir(tmp_path), False, 512, problems)  # 기본 아바타, 파일 없음
    assert problems == []


def test_check_avatar_custom_without_file(tmp_path: Path) -> None:
    problems: list[str] = []
    check_data.check_avatar(_user_dir(tmp_path), True, 512, problems)
    assert len(problems) == 1 and "avatar.png 없음" in problems[0]


def test_check_avatar_too_large(tmp_path: Path) -> None:
    d = _user_dir(tmp_path)
    (d / "avatar.png").write_bytes(_png((513, 100)))
    problems: list[str] = []
    check_data.check_avatar(d, True, 512, problems)
    assert len(problems) == 1 and "513x100" in problems[0]


@pytest.mark.parametrize("kind", ["jpeg", "text", "empty"])
def test_check_avatar_not_png(tmp_path: Path, kind: str) -> None:
    d = _user_dir(tmp_path)
    if kind == "jpeg":
        buf = io.BytesIO()
        Image.new("RGB", (50, 50)).save(buf, format="JPEG")
        data = buf.getvalue()
    elif kind == "text":
        data = b"hello"
    else:
        data = b""
    (d / "avatar.png").write_bytes(data)
    problems: list[str] = []
    check_data.check_avatar(d, True, 512, problems)
    assert len(problems) == 1


def test_check_data_script_end_to_end(cfg: AppConfig, paths: Paths, auth, svc: AvatarService, store: PersonaStore) -> None:  # type: ignore[no-untyped-def]
    ok = auth.signup("checkok", "password123", "password123").user_id
    bad = auth.signup("checkbad", "password123", "password123").user_id
    store.save(ok, _persona())
    store.save(bad, _persona())
    svc.upload(ok, "a.png", _png((900, 900)))
    script = ROOT / "scripts" / "check_data.py"

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(script), "--data-dir", str(paths.data_dir)],
            capture_output=True, text=True, encoding="utf-8", timeout=120,
        )

    result = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "업로드 아바타 1명" in result.stdout

    store.set_avatar(bad, "custom")  # custom인데 파일 없음
    result = run()
    assert result.returncode == 1
    assert "avatar=custom인데 avatar.png 없음" in result.stdout

    store.set_avatar(bad, "default")
    (paths.users_root / ok / "avatar.png").write_bytes(_png((600, 600)))  # 앱을 거치지 않은 큰 파일
    result = run()
    assert result.returncode == 1 and "600x600" in result.stdout
