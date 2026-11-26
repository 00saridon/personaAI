# 개인 페르소나 챗봇 (학생 실습)

## 프로젝트 개요
Streamlit + 로컬 Ollama(qwen3.5:4b, 저사양 시 qwen3.5:2b)로 동작하는 한국어 1:1 페르소나 챗봇.
상세 요구사항은 docs/기획.md가 기준이다. 충돌하면 docs/기획.md를 따르고, 애매하면 구현 전에 질문한다.

## 실행 명령
- 설치: pip install -r requirements.txt
- 실행: streamlit run app.py
- 테스트: pytest -q
- 모델 점검: python scripts/check_ollama.py
- 데이터 점검: python scripts/check_data.py
- 동시성 점검: python scripts/concurrency_test.py
- 프롬프트 미리보기: python scripts/prompt_preview.py <username>

## 절대 규칙
1. 외부 유료 LLM API, 외부 이미지 생성 API, Ollama 클라우드 모델을 쓰지 않는다. openai, anthropic, google-generativeai 등 SDK를 설치하거나 import하지 않는다.
2. 모델 연결 실패 시 다른 서비스로 자동 전환하지 않는다. 안내 문구만 보여 준다.
3. DB를 쓰지 않는다. 저장은 data/ 아래 CSV와 사용자별 memory.md만 쓴다.
4. user_id는 st.session_state에서만 가져온다. 사용자 데이터를 전역 변수나 st.cache_*에 두지 않는다.
5. 파일 전체 쓰기는 임시 파일 + os.replace, 모든 쓰기는 filelock 잠금 안에서 한다.
6. 비밀번호는 PBKDF2-HMAC-SHA256 + 16바이트 salt + 600,000회로만 저장하고 로그에 남기지 않는다.
7. 사용자·모델 텍스트를 unsafe_allow_html로 출력하지 않는다.

## 코드 규칙
- 비즈니스 로직은 src/persona_bot/, 화면은 src/persona_bot/ui/, app.py는 화면 전환만.
- 타입 힌트 사용, 함수는 한 가지 일만. 화면 문구는 한국어.
- 설정값을 코드에 하드코딩하지 않고 config.toml에서 읽는다.
- 테스트는 FakeLLM과 tmp_path를 사용해 Ollama 없이 실행되어야 한다. 실제 data/를 건드리지 않는다.

## 작업 방식
- 한 번에 요청된 단계 범위만 구현한다. 다음 단계 기능을 미리 만들지 않는다.
- 단계를 마치면 verify-stage 스킬을 실행하고, 결과 표와 "사람이 브라우저에서 확인할 항목"을 보고한다.
- 인증·저장·격리 코드를 바꿨으면 security-isolation-reviewer 서브에이전트로 검토받는다.
- 프롬프트·기억 요약을 바꿨으면 persona-prompt-reviewer 서브에이전트로 검토받는다.
- docs/기획.md와 다르게 구현한 부분이 있으면 보고서에 이유와 함께 적는다.

## 환경 메모
- 가상환경: `.venv` (Windows: `.venv\Scripts\activate`). 명령은 `.venv/Scripts/python -m pytest -q`처럼 가상환경 파이썬으로 실행한다.
- 기획서 0.1의 "구현 착수 시 확정한 사항"(D-1~D-10)이 본문보다 우선한다.
- 설정 파일 경로는 환경변수 `PERSONA_CONFIG`로 바꿀 수 있다(기본: 프로젝트 루트의 config.toml).
