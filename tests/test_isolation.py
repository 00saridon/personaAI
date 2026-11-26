"""사용자 A·B 격리 (기획서 7장 6번, 필수 테스트)."""
from __future__ import annotations

from persona_bot import prompt_builder
from persona_bot.auth import AuthService
from persona_bot.chat_service import ChatService, new_request_id
from persona_bot.llm import FakeLLM

SECRET_A = "알파고유문자열-AAA-7731"
SECRET_B = "브라보고유문자열-BBB-9042"


def test_users_do_not_see_each_other(cfg, paths, auth: AuthService) -> None:  # type: ignore[no-untyped-def]
    a = auth.signup("user_alpha", "password123", "password123")
    b = auth.signup("user_bravo", "password123", "password123")
    llm = FakeLLM(responder=lambda msgs: f"알겠어요: {msgs[-1]['content']}")
    svc = ChatService(cfg, paths, llm)

    # 번갈아 대화
    svc.process(a.user_id, new_request_id(), f"내 비밀 단어는 {SECRET_A}")
    svc.process(b.user_id, new_request_id(), f"내 비밀 단어는 {SECRET_B}")
    svc.process(a.user_id, new_request_id(), "내 비밀 단어 기억해?")
    svc.process(b.user_id, new_request_id(), "내 비밀 단어 기억해?")

    prompt_a = "\n".join(m["content"] for m in prompt_builder.build(a.user_id, "확인", cfg=cfg, paths=paths))
    prompt_b = "\n".join(m["content"] for m in prompt_builder.build(b.user_id, "확인", cfg=cfg, paths=paths))
    assert SECRET_A in prompt_a and SECRET_B not in prompt_a
    assert SECRET_B in prompt_b and SECRET_A not in prompt_b

    # LLM에 실제로 보낸 요청도 섞이지 않음
    for call in llm.calls:
        text = "\n".join(m["content"] for m in call)
        assert not (SECRET_A in text and SECRET_B in text)

    hist_a = "\n".join(r["content"] for r in svc.history(a.user_id).rows)
    hist_b = "\n".join(r["content"] for r in svc.history(b.user_id).rows)
    assert SECRET_B not in hist_a and SECRET_A not in hist_b
    assert svc.history(a.user_id).path != svc.history(b.user_id).path


def test_user_folders_named_by_user_id_not_username(cfg, paths, auth: AuthService) -> None:  # type: ignore[no-untyped-def]
    user = auth.signup("visible_name", "password123", "password123")
    names = [p.name for p in paths.users_root.iterdir()]
    assert names == [user.user_id]
    assert "visible_name" not in names
