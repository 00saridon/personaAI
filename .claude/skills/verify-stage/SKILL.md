---
name: verify-stage
description: 각 구현 단계를 마친 뒤 자동 검증(테스트, 금지 의존성, 데이터 형식, 동시성)을 실행하고 단계별 완료 기준 대비 결과 표를 만든다. "검증해줘", "단계 마무리" 요청 시 사용.
---
# 단계 검증 절차

1. pytest -q 실행. 실패가 있으면 다음 단계로 넘어가지 말고 원인을 보고한다.
2. 금지 의존성 검사:
   - grep -rniE "import (openai|anthropic)|generativeai|replicate|stability" src app.py → 결과 0건이어야 함
   - requirements.txt에 외부 LLM SDK가 없어야 함
3. python scripts/check_data.py → CSV 헤더, 행 형식, memory.md 제목 4개 확인
4. python scripts/concurrency_test.py → 동시 가입·동시 메시지 저장 후 행 수와 중복 여부 확인
5. Ollama가 켜져 있으면 python scripts/check_ollama.py 실행(꺼져 있으면 "건너뜀"으로 표시, 실패로 보지 않음)
6. docs/기획.md 14장의 현재 단계 "완료 기준" 항목을 하나씩 대조해 표로 정리한다.

## 보고 형식
| 완료 기준 | 결과(통과/실패/수동 확인 필요) | 근거 |
마지막에 "브라우저에서 사람이 확인할 항목"을 3~6개 체크리스트로 적는다.
