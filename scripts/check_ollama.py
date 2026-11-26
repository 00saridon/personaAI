"""Ollama 서버·모델 확인과 짧은 생성 테스트 (ollama-check 스킬).

사용: python scripts/check_ollama.py [--config config.toml]
종료 코드: 0 정상, 1 문제 있음, 2 설정 오류
"""
from __future__ import annotations

import argparse
import sys
import time

import _bootstrap  # noqa: F401

import ollama

from persona_bot.config import LOCAL_HOSTS, ConfigError, load_config
from persona_bot.llm import OllamaClient, clean_response

SLOW_SEC = 30


def main() -> int:
    parser = argparse.ArgumentParser(description="Ollama 연결·모델 점검")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"[설정 오류] {exc}")
        return 2
    llm = cfg.llm
    print(f"base_url: {llm.base_url}  model: {llm.model}  think: {llm.think}")
    host = llm.base_url.split("//", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0].strip("[]")
    if host not in LOCAL_HOSTS:
        print(f"[경고] base_url이 localhost가 아닙니다(allow_remote_ollama={llm.allow_remote_ollama}).")

    health = OllamaClient(llm).health()
    if health.kind == "not_running" or (not health.ok and health.kind == "other"):
        print("[실패] 서버 응답 없음 (/api/tags). `ollama serve`를 실행하거나 Ollama 앱을 켜 주세요.")
        return 1
    print("[통과] 서버 응답 (/api/tags)")
    if health.kind == "model_missing":
        print(f"[실패] 모델이 설치되어 있지 않습니다. `ollama pull {llm.model}`로 내려받아 주세요.")
        return 1
    print(f"[통과] 모델 설치됨: {llm.model}")

    client = ollama.Client(host=llm.base_url, timeout=llm.request_timeout_sec)
    start = time.perf_counter()
    first_token: float | None = None
    parts: list[str] = []
    try:
        stream = client.chat(
            model=llm.model,
            messages=[{"role": "user", "content": "안녕하세요라고만 답해"}],
            stream=True,
            think=llm.think,
            options={"temperature": llm.temperature, "num_ctx": llm.num_ctx},
        )
        for chunk in stream:
            piece = chunk.message.content or ""
            if piece and first_token is None:
                first_token = time.perf_counter() - start
            parts.append(piece)
    except Exception as exc:  # noqa: BLE001
        print(f"[실패] 생성 테스트 오류: {exc}")
        if "memory" in str(exc).lower():
            print(f"  → config.toml의 model을 `{llm.small_model_hint}`로 바꿔 보세요.")
        return 1
    total = time.perf_counter() - start
    answer = clean_response("".join(parts), llm.max_response_chars)
    print(f"[통과] 생성 테스트 응답: {answer!r}")
    print(f"  첫 토큰: {first_token:.2f}초" if first_token is not None else "  첫 토큰: 없음")
    print(f"  전체: {total:.2f}초")
    if total > SLOW_SEC:
        print(f"[주의] 응답이 {SLOW_SEC}초를 넘었습니다. config.toml의 model을 `{llm.small_model_hint}`로 바꿔 보세요.")
    if not answer:
        print("[실패] 응답이 비어 있습니다.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
