---
name: ollama-check
description: Ollama 서버 연결, 설정된 모델 설치 여부, 응답 속도를 점검하고 저사양 PC에서 qwen3.5:2b로 바꾸는 방법을 안내할 때 사용한다.
---
# Ollama 점검

1. python scripts/check_ollama.py 실행. 스크립트는 config.toml의 base_url·model을 읽어
   - 서버 응답 여부(/api/tags)
   - 모델 설치 여부
   - "안녕하세요라고만 답해" 요청의 첫 토큰 시간과 전체 시간
   을 출력한다.
2. 모델이 없으면 `ollama pull <model>` 명령을 안내한다.
3. 전체 응답이 30초를 넘거나 메모리 오류가 나면 config.toml의 model을 qwen3.5:2b로 바꾸는 방법을 안내한다. 직접 설정을 바꾸거나 다른 서비스로 전환하지 않는다.
4. base_url이 localhost가 아니면 allow_remote_ollama 값과 함께 경고한다.
