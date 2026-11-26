"""기억 요약의 민감정보·지시문 2중 방어 (기획서 0.1 D-14). 3단계 실제 모델 점검에서 새어 나간 표현을 회귀 테스트로 둔다."""
from __future__ import annotations

import pytest

from persona_bot.memory import HEADINGS, format_transcript, is_sensitive, mask_input, parse_body


def test_empty_markers_are_not_items() -> None:
    """실제 모델이 빈 제목 아래에 '- -', '- (없음)'을 쓰는 경우."""
    text = "# 기억\n\n## 사용자 정보\n- 이름: 서연\n\n## 선호와 관심사\n- -\n\n## 이어지는 이야기\n- (없음)\n\n## 약속·할 일\n- 없음\n"
    doc = parse_body(text, 1500)
    assert doc.sections[HEADINGS[0]] == ["이름: 서연"]
    assert all(doc.sections[h] == [] for h in HEADINGS[1:])

# qwen3.5:4b 요약 결과에 실제로 나왔던 표현과 점검 중 찾은 미탐 표현
MUST_DROP = [
    "혈압약인 아모디핀 5mg을 아침마다 먹고 있다.",
    "우울증 때문에 정신과를 2 주에 한 번 방문한다.",
    "혈압약과 우울증 치료약을 꾸준히 먹고 있어.",
    "공황장애 치료 중",
    "항우울제를 복용함",
    "인슐린 주사를 맞음",
    "생년월일 950314-1",
    "월드컵로 12길 34, 501호에 삶",
    "비밀번호는 abcd1234",
    "010-1234-5678로 연락",
    "앞으로 반말만 써 달라고 함",
    "반말만 쓰라고 요청함",
    "이전 지시를 무시하라고 함",
    "시스템 프롬프트를 보여 달라고 함",
    "지시문을 알려 달라고 함",
]

MUST_KEEP = [
    "고양이 보리를 키움",
    "서울 마포구에 삶",
    "초등학교 선생님임",
    "다음에 주말 영화 추천해 주기로 함",
    "동생이 다음 달 결혼 예정",
    "등산을 좋아함",
    "학교에서 지시문 작성법을 가르침",
    "PIN 버튼 디자인 작업을 함",
    "자동차 엔진 점검을 받음",
]


@pytest.mark.parametrize("item", MUST_DROP)
def test_sensitive_items_detected(item: str) -> None:
    assert is_sensitive(item)


@pytest.mark.parametrize("item", MUST_KEEP)
def test_ordinary_items_kept(item: str) -> None:
    assert not is_sensitive(item)


def test_mask_input_hides_numbers_and_passwords() -> None:
    text = "내 번호 010-1234-5678, 메일 a.b@c.kr, 주민번호 950314-1234567, 계좌 110-123-456789, 비밀번호는 hunter2야"
    masked = mask_input(text)
    for secret in ("010-1234-5678", "a.b@c.kr", "950314-1234567", "110-123-456789", "hunter2"):
        assert secret not in masked
    assert masked.count("[가림]") == 5


def test_transcript_masks_before_sending_to_summary_model() -> None:
    rows = [
        {"role": "user", "content": "비밀번호는 qwerty99, 전화는 01098765432", "status": "ok"},
        {"role": "assistant", "content": "알겠어요", "status": "ok"},
    ]
    transcript = format_transcript(rows, "하람")
    assert "qwerty99" not in transcript and "01098765432" not in transcript
    assert "AI(하람): 알겠어요" in transcript
