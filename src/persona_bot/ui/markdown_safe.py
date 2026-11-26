"""채팅 본문을 st.markdown으로 보이기 전 안전 처리 (기획서 12장).

st.markdown은 HTML을 이스케이프하지만, 마크다운 이미지 문법 `![](http://…)`은 브라우저가
외부 주소로 이미지를 요청하게 만든다. 외부 네트워크 호출은 Ollama 하나뿐이어야 하므로
이미지 문법을 글자 그대로 보이게 바꾼다. 링크는 클릭해야만 열리므로 그대로 둔다.
"""
from __future__ import annotations

import re

_IMAGE_START = re.compile(r"!\[")
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|~>])")


def neutralize_images(text: str) -> str:
    return _IMAGE_START.sub(r"!\\[", text)


def escape_markdown(text: str) -> str:
    """규칙으로 만든 문장(인사·예시)에 들어간 챗봇 이름이 링크·서식으로 해석되지 않게 모두 이스케이프한다."""
    return _MD_SPECIAL.sub(r"\\\1", text)
