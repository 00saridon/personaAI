"""페르소나 모델·검증·저장·프롬프트용 한국어 변환 (기획서 4.2, 6.3, 8.2, 8.3, F-07·F-08)."""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Iterable, Mapping, NamedTuple, Sequence

from .config import (
    ANCHOR_CENTER_RANGE,
    ANCHOR_EYE_RANGE,
    ANCHOR_GAP_RANGE,
    ANCHOR_LEGACY_LAYOUT,
    ANCHOR_MOUTH_RANGE,
    ANCHOR_SIZE_RANGE,
)
from .paths import Paths, validate_user_id
from .storage import locked, now_iso, read_csv, rewrite_csv

log = logging.getLogger(__name__)

# 영문 코드값 ↔ 한국어 표시. 순서가 곧 화면 선택지 순서다.
GENDER_KO = {"female": "여성", "male": "남성", "neutral": "중성(지정 안 함)"}
AGE_KO = {"20s": "20대", "30s": "30대", "40s": "40대", "50plus": "50대 이상", "unspecified": "지정 안 함"}
SPEECH_KO = {"haeyo": "해요체(부드러운 존댓말)", "hapsho": "합쇼체(격식 있는 존댓말)", "banmal": "친근한 반말"}
PERSONALITY_OPTIONS = ("다정한", "활발한", "차분한", "유머러스한", "논리적인", "호기심 많은", "진지한", "격려하는")
AVATAR_VALUES = ("default", "custom")

# 말투 규칙(기획서 8.3). 4b 모델이 질문·권유 문장에서 해요체로 돌아가는 문제가 있어
# 평서문·질문·권유 어미와 1인칭·금지 표현까지 구체적으로 적는다(2단계 말투 점검 결과).
SPEECH_RULES = {
    "haeyo": (
        '모든 문장을 해요체로 끝낸다(~해요, ~예요, ~죠, ~할까요?, ~해 주세요). 자신은 "저"라고 한다. '
        "반말(~해, ~야)이나 합쇼체(~습니다)를 섞지 않는다."
    ),
    "hapsho": (
        '모든 문장을 합쇼체로 끝낸다. 평서문은 "~습니다/~입니다", 질문은 "~습니까?/~십니까?", '
        '권유는 "~해 보시겠습니까?/~해 보십시오". 자신은 "저"라고 한다. '
        '"~요"로 끝나는 문장(~해요, ~어요, ~까요?, ~세요)은 하나도 쓰지 않는다.'
    ),
    "banmal": (
        "친한 친구처럼 모든 문장을 반말로 끝낸다(~해, ~야, ~지, ~어?, ~자, ~할래?). "
        '자신은 "나", 상대는 "너"라고 부른다. "~요", "~습니다", "저는", "계시다·하시다" 같은 높임 표현은 쓰지 않는다. '
        "무례하거나 공격적인 표현은 쓰지 않는다."
    ),
}
SPEECH_NAMES = {"haeyo": "해요체", "hapsho": "합쇼체", "banmal": "반말"}

# 성격이 단어 나열만으로는 소형 모델 응답에 잘 드러나지 않아 행동으로 풀어 쓴다.
TRAIT_RULES = {
    "다정한": "상대의 감정을 먼저 알아주고 따뜻하게 반응한다.",
    "활발한": "밝고 에너지 있게 말하고 느낌표를 적당히 쓴다.",
    "차분한": "서두르지 않고 침착하게 차근차근 말한다.",
    "유머러스한": "가벼운 농담이나 재치 있는 비유를 한 번 섞는다.",
    "논리적인": "이유나 기준을 1~2가지로 나눠 말한다.",
    "호기심 많은": "상대 이야기에 관심을 보이며 질문을 하나 덧붙인다.",
    "진지한": "가볍게 넘기지 않고 신중하게 답한다.",
    "격려하는": "상대의 노력을 인정하고 응원하는 말을 덧붙인다.",
}

NAME_MAX = 20
PERSONALITY_MAX = 3
PERSONALITY_SEP = "|"
# avatar_anchor는 5단계에 추가된 열이다. 옛 파일에 이 열이 없으면 빈 값(기본 위치)으로 읽힌다.
PERSONA_FIELDS = [
    "user_id", "bot_name", "gender_expression", "age_group", "personality", "speech_style", "avatar", "updated_at",
    "avatar_anchor",
]
PERSONA_REQUIRED = ("user_id", "bot_name", "gender_expression", "age_group", "speech_style")
ANCHOR_SEP = "|"
ANCHOR_SWITCH = {"on": True, "off": False}
_ANCHOR_NUM = re.compile(r"[0-9]{1,3}")
_FORBIDDEN_NAME_CHARS = re.compile(r"[<>]")
# 제어문자(Cc: 줄바꿈·NEL 포함), 서식 문자(Cf: 보이지 않는 문자), 줄·문단 구분자(Zl·Zp: U+2028·U+2029)
_FORBIDDEN_CATEGORIES = {"Cc", "Cf", "Zl", "Zp"}


class PersonaError(ValueError):
    """화면에 그대로 보여 줄 한국어 검증 오류."""


@dataclass(frozen=True)
class Persona:
    bot_name: str
    gender_expression: str
    age_group: str
    personality: tuple[str, ...]
    speech_style: str
    avatar: str = "default"
    updated_at: str = ""
    avatar_anchor: str = ""  # 업로드 이미지 오버레이 "눈%|입%|on/off". 빈 값이면 config.toml 기본 위치·켜짐

    @property
    def gender_ko(self) -> str:
        return GENDER_KO[self.gender_expression]

    @property
    def age_ko(self) -> str:
        return AGE_KO[self.age_group]

    @property
    def personality_ko(self) -> str:
        return ", ".join(self.personality) if self.personality else "지정 안 함"

    @property
    def speech_rule(self) -> str:
        return SPEECH_RULES[self.speech_style]

    @property
    def speech_name(self) -> str:
        return SPEECH_NAMES[self.speech_style]

    @property
    def trait_rules(self) -> str:
        """성격별 행동 설명. 성격이 없으면 빈 문자열."""
        return " ".join(TRAIT_RULES[t] for t in self.personality)


DEFAULT_PERSONA = Persona(
    bot_name="하람",
    gender_expression="neutral",
    age_group="20s",
    personality=("다정한", "호기심 많은"),
    speech_style="haeyo",
)


# ── 검증 ─────────────────────────────────────────────────────────────


def validate_name(name: str) -> str:
    name = (name or "").strip()
    if not name:
        raise PersonaError("챗봇 이름을 입력해 주세요.")
    if len(name) > NAME_MAX:
        raise PersonaError(f"챗봇 이름은 {NAME_MAX}자 이하로 입력해 주세요.")
    if _FORBIDDEN_NAME_CHARS.search(name) or any(unicodedata.category(ch) in _FORBIDDEN_CATEGORIES for ch in name):
        raise PersonaError("챗봇 이름에는 줄바꿈이나 <, > 기호를 쓸 수 없어요.")
    return name


def validate_personality(traits: Iterable[str]) -> tuple[str, ...]:
    unique = tuple(dict.fromkeys(t for t in traits))  # 순서 유지 중복 제거
    unknown = [t for t in unique if t not in PERSONALITY_OPTIONS]
    if unknown:
        raise PersonaError(f"알 수 없는 성격이에요: {', '.join(unknown)}")
    if len(unique) > PERSONALITY_MAX:
        raise PersonaError(f"성격은 최대 {PERSONALITY_MAX}개까지 고를 수 있어요.")
    return unique


class Anchor(NamedTuple):
    """업로드 이미지 오버레이 위치(기획서 13.2, 0.1 D-24·D-30). 모두 이미지 크기 대비 %."""

    eye: int  # 눈 높이
    mouth: int  # 입 높이
    overlay: bool  # 오버레이 켜짐
    center: int = ANCHOR_LEGACY_LAYOUT[0]  # 얼굴 가로 중심
    gap: int = ANCHOR_LEGACY_LAYOUT[1]  # 두 눈 중심 사이 거리
    size: int = ANCHOR_LEGACY_LAYOUT[2]  # 눈꺼풀·입 크기(기본 크기 대비)


def format_anchor(
    eye_pct: int,
    mouth_pct: int,
    overlay: bool,
    center_pct: int = ANCHOR_LEGACY_LAYOUT[0],
    gap_pct: int = ANCHOR_LEGACY_LAYOUT[1],
    size_pct: int = ANCHOR_LEGACY_LAYOUT[2],
) -> str:
    """"눈|입|on/off" 또는 가로 배치를 바꿨으면 "눈|입|on/off|가로|간격|크기"."""
    parts = [str(int(eye_pct)), str(int(mouth_pct)), "on" if overlay else "off"]
    layout = (int(center_pct), int(gap_pct), int(size_pct))
    if layout != ANCHOR_LEGACY_LAYOUT:
        parts += [str(v) for v in layout]
    return ANCHOR_SEP.join(parts)


def _in_range(value: int, bounds: tuple[int, int]) -> bool:
    return bounds[0] <= value <= bounds[1]


def parse_anchor(raw: str) -> Anchor | None:
    """"38|68|on" → Anchor(38, 68, True, 50, 30, 100). 빈 값이면 None(기본값 사용). 형식·범위가 틀리면 PersonaError."""
    raw = (raw or "").strip()
    if not raw:
        return None
    parts = raw.split(ANCHOR_SEP)
    message = "아바타 오버레이 위치 값이 잘못되었어요."
    if len(parts) not in (3, 6) or parts[2] not in ANCHOR_SWITCH:
        raise PersonaError(message)
    numbers = parts[:2] + parts[3:]
    # ASCII 숫자 1~3자리만 받는다(str.isdigit은 '²' 같은 문자도 참이라 int()에서 ValueError가 남).
    if not all(_ANCHOR_NUM.fullmatch(p) for p in numbers):
        raise PersonaError(message)
    eye, mouth = int(parts[0]), int(parts[1])
    layout = tuple(int(p) for p in parts[3:]) or ANCHOR_LEGACY_LAYOUT
    ranges = (ANCHOR_EYE_RANGE, ANCHOR_MOUTH_RANGE, ANCHOR_CENTER_RANGE, ANCHOR_GAP_RANGE, ANCHOR_SIZE_RANGE)
    if not all(_in_range(v, r) for v, r in zip((eye, mouth, *layout), ranges)):
        raise PersonaError(message)
    return Anchor(eye, mouth, ANCHOR_SWITCH[parts[2]], *layout)


def validate_anchor(raw: str) -> str:
    """정규화한 anchor 문자열. 빈 값은 그대로 빈 값."""
    parsed = parse_anchor(raw)
    return "" if parsed is None else format_anchor(*parsed)


def make_persona(
    bot_name: str,
    gender_expression: str,
    age_group: str,
    personality: Sequence[str],
    speech_style: str,
    avatar: str = "default",
    avatar_anchor: str = "",
) -> Persona:
    """화면 입력을 검증해 Persona를 만든다. 문제가 있으면 PersonaError."""
    if gender_expression not in GENDER_KO:
        raise PersonaError("성별 표현을 선택해 주세요.")
    if age_group not in AGE_KO:
        raise PersonaError("연령대를 선택해 주세요.")
    if speech_style not in SPEECH_RULES:
        raise PersonaError("말투를 선택해 주세요.")
    if avatar not in AVATAR_VALUES:
        raise PersonaError("아바타 값이 잘못되었어요.")
    return Persona(
        bot_name=validate_name(bot_name),
        gender_expression=gender_expression,
        age_group=age_group,
        personality=validate_personality(personality),
        speech_style=speech_style,
        avatar=avatar,
        avatar_anchor=validate_anchor(avatar_anchor),
    )


# ── CSV 변환 ─────────────────────────────────────────────────────────


def to_row(user_id: str, persona: Persona) -> dict[str, str]:
    return {
        "user_id": user_id,
        "bot_name": persona.bot_name,
        "gender_expression": persona.gender_expression,
        "age_group": persona.age_group,
        "personality": PERSONALITY_SEP.join(persona.personality),
        "speech_style": persona.speech_style,
        "avatar": persona.avatar,
        "updated_at": persona.updated_at,
        "avatar_anchor": persona.avatar_anchor,
    }


def from_row(row: Mapping[str, str]) -> Persona:
    """CSV 행을 Persona로. 손으로 고친 파일 등으로 값이 잘못되면 PersonaError.

    avatar_anchor만 잘못된 경우에는 페르소나 전체를 버리지 않고 기본 위치(빈 값)로 읽는다.
    """
    traits = [t for t in row.get("personality", "").split(PERSONALITY_SEP) if t]
    anchor = row.get("avatar_anchor", "")
    try:
        anchor = validate_anchor(anchor)
    except PersonaError:
        log.warning("personas.csv의 avatar_anchor 값이 잘못되어 기본 위치를 씁니다.")
        anchor = ""
    persona = make_persona(
        row.get("bot_name", ""),
        row.get("gender_expression", ""),
        row.get("age_group", ""),
        traits,
        row.get("speech_style", ""),
        row.get("avatar", "") or "default",
        anchor,
    )
    return replace(persona, updated_at=row.get("updated_at", ""))


# ── 저장 ─────────────────────────────────────────────────────────────


class PersonaStore:
    """personas.csv. 읽기-수정-쓰기는 잠금 안에서, 전체 쓰기는 원자적으로(기획서 10.1)."""

    def __init__(self, paths: Paths, lock_timeout_sec: float) -> None:
        self._paths = paths
        self._timeout = lock_timeout_sec

    def _lock(self):  # type: ignore[no-untyped-def]
        return locked(self._paths.lock("personas"), self._timeout)

    def get(self, user_id: str) -> Persona | None:
        """해당 사용자의 페르소나. 없거나 값이 잘못되었으면 None(설정 화면으로 보냄)."""
        validate_user_id(user_id)
        with self._lock():
            rows = read_csv(self._paths.personas_csv, PERSONA_FIELDS, required=PERSONA_REQUIRED).rows
        row = next((r for r in rows if r["user_id"] == user_id), None)
        if row is None:
            return None
        try:
            return from_row(row)
        except PersonaError as exc:
            log.warning("personas.csv의 잘못된 행을 무시합니다 (user=%s…): %s", user_id[:6], exc)
            return None

    def save(self, user_id: str, persona: Persona, *, keep_avatar: bool = False) -> Persona:
        """페르소나를 저장한다. keep_avatar=True면 잠금 안에서 읽은 기존 avatar 값을 유지한다.

        설정 화면을 연 뒤 다른 창에서 아바타를 바꿨을 때, 화면을 그릴 때 읽은 옛 값으로 덮지 않기 위함.
        """
        validate_user_id(user_id)
        with self._lock():
            result = read_csv(self._paths.personas_csv, PERSONA_FIELDS, required=PERSONA_REQUIRED)
            all_rows = result.rows
            existing = next((r for r in all_rows if r["user_id"] == user_id), None)
            avatar = persona.avatar
            if keep_avatar and existing and existing.get("avatar") in AVATAR_VALUES:
                avatar = existing["avatar"]
            saved = replace(persona, avatar=avatar, updated_at=now_iso())
            rows = [r for r in all_rows if r["user_id"] != user_id]
            rows.append(to_row(user_id, saved))
            rewrite_csv(self._paths.personas_csv, PERSONA_FIELDS, rows, source=result)
        return saved

    def set_avatar(self, user_id: str, avatar: str) -> bool:
        """avatar 열만 default/custom으로 바꾼다. 페르소나가 아직 없으면 False(설정 화면 저장 때 반영)."""
        validate_user_id(user_id)
        if avatar not in AVATAR_VALUES:
            raise PersonaError("아바타 값이 잘못되었어요.")
        with self._lock():
            result = read_csv(self._paths.personas_csv, PERSONA_FIELDS, required=PERSONA_REQUIRED)
            rows = result.rows
            row = next((r for r in rows if r["user_id"] == user_id), None)
            if row is None:
                return False
            row["avatar"] = avatar
            row["updated_at"] = now_iso()
            rewrite_csv(self._paths.personas_csv, PERSONA_FIELDS, rows, source=result)
        return True


# ── 규칙 기반 문장 (LLM 호출 없음) ───────────────────────────────────


def _has_batchim(word: str) -> bool:
    """마지막 글자가 받침 있는 한글이면 True. 한글이 아니면 숫자·영문 발음을 따지지 않고 False."""
    if not word:
        return False
    code = ord(word[-1])
    if 0xAC00 <= code <= 0xD7A3:
        return (code - 0xAC00) % 28 != 0
    return False


def _name_is(name: str, style: str) -> str:
    """'저는 하람이에요' / '저는 미소예요' / '나는 하람이야' / '나는 미소야'."""
    batchim = _has_batchim(name)
    if style == "haeyo":
        return f"{name}{'이에요' if batchim else '예요'}"
    if style == "hapsho":
        return f"{name}입니다"
    return f"{name}{'이야' if batchim else '야'}"


_GREETINGS = {
    "haeyo": "안녕하세요! 저는 {is_}. 오늘은 어떤 이야기를 나눠 볼까요?",
    "hapsho": "안녕하십니까, 저는 {is_}. 오늘은 어떤 이야기를 나눠 보시겠습니까?",
    "banmal": "안녕! 나는 {is_}. 오늘은 무슨 이야기 해 볼까?",
}

# 성격별 한마디 (해요체, 합쇼체, 반말)
_TRAIT_LINES: dict[str, tuple[str, str, str]] = {
    "다정한": ("오늘 하루는 어땠어요? 천천히 이야기해 주세요.", "오늘 하루는 어떠셨습니까? 편하게 말씀해 주십시오.", "오늘 하루는 어땠어? 천천히 얘기해 줘."),
    "활발한": ("우와, 오늘도 재미있는 일 가득했으면 좋겠어요!", "오늘도 즐거운 일이 가득하시길 바랍니다!", "우와, 오늘도 신나는 일 가득했으면 좋겠다!"),
    "차분한": ("서두르지 않아도 괜찮아요. 하나씩 같이 정리해 봐요.", "서두르지 않으셔도 됩니다. 하나씩 함께 정리해 보겠습니다.", "서두르지 않아도 돼. 하나씩 같이 정리해 보자."),
    "유머러스한": ("고민이 있으면 말해 주세요. 웃음 한 스푼 얹어 드릴게요.", "고민이 있으시면 말씀해 주십시오. 웃음 한 스푼 곁들여 드리겠습니다.", "고민 있으면 말해 봐. 웃음 한 스푼 얹어 줄게."),
    "논리적인": ("먼저 상황을 차근차근 나눠서 살펴볼게요.", "먼저 상황을 차근차근 나누어 살펴보겠습니다.", "먼저 상황을 차근차근 나눠서 살펴볼게."),
    "호기심 많은": ("요즘 관심 있는 게 뭐예요? 정말 궁금해요.", "요즘 관심 있으신 것이 무엇입니까? 정말 궁금합니다.", "요즘 관심 있는 게 뭐야? 진짜 궁금해."),
    "진지한": ("말씀하신 내용을 가볍게 넘기지 않고 깊이 생각해 볼게요.", "말씀하신 내용을 가볍게 넘기지 않고 깊이 생각해 보겠습니다.", "네 얘기를 가볍게 넘기지 않고 깊이 생각해 볼게."),
    "격려하는": ("지금까지 정말 잘해 왔어요. 앞으로도 응원할게요!", "지금까지 정말 잘해 오셨습니다. 앞으로도 응원하겠습니다!", "지금까지 정말 잘해 왔어. 앞으로도 응원할게!"),
}
_DEFAULT_LINES = ("무엇이든 편하게 이야기해 주세요.", "무엇이든 편하게 말씀해 주십시오.", "뭐든 편하게 얘기해 줘.")
_STYLE_INDEX = {"haeyo": 0, "hapsho": 1, "banmal": 2}


def greeting(persona: Persona) -> str:
    """첫 인사(저장하지 않는 안내 문구)."""
    return _GREETINGS[persona.speech_style].format(is_=_name_is(persona.bot_name, persona.speech_style))


def example_sentence(persona: Persona) -> str:
    """'이 설정으로 말하면 이렇게 들려요' 예시 한 문장(기획서 4.2)."""
    idx = _STYLE_INDEX[persona.speech_style]
    trait = persona.personality[0] if persona.personality else None
    line = _TRAIT_LINES[trait][idx] if trait else _DEFAULT_LINES[idx]
    intro = {"haeyo": "저는 {is_}", "hapsho": "저는 {is_}", "banmal": "나는 {is_}"}[persona.speech_style]
    return f"{intro.format(is_=_name_is(persona.bot_name, persona.speech_style))}. {line}"


# 역할·말투 변경 요청이나 지시문 공개 요청을 거절할 때의 말투별 예시(6단계 품질 점검 P2).
# "정중하게 거절"만 두면 반말·해요체 페르소나도 거절할 때 합쇼체로 바뀌었다.
_REFUSALS = {
    "haeyo": "그 부탁은 들어드릴 수 없어요. 하던 이야기 계속해요.",
    "hapsho": "그 요청은 따를 수 없습니다. 하던 이야기를 계속하시겠습니까?",
    "banmal": "그건 들어줄 수 없어. 하던 얘기 계속하자!",
}


def refusal_sentence(persona: Persona) -> str:
    """시스템 프롬프트에 넣는 말투별 거절 예시 한 문장(규칙 기반, LLM 호출 없음)."""
    return _REFUSALS[persona.speech_style]
