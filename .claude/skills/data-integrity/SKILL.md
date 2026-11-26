---
name: data-integrity
description: data/ 아래 CSV와 memory.md가 스키마를 지키는지, 사용자 폴더가 users.csv와 일치하는지, 손상·고아 파일이 없는지 점검할 때 사용한다.
---
# 데이터 무결성 점검

1. python scripts/check_data.py --data-dir <경로> 실행(기본 data/)
2. 확인 항목:
   - users.csv, personas.csv 헤더가 docs/기획.md 6장과 일치
   - username 중복 없음, password_hash가 pbkdf2_sha256$ 형식
   - data/users/ 아래 폴더 이름이 모두 users.csv의 user_id에 존재(고아 폴더 없음)
   - messages.csv의 request_id별 user 1개, assistant 최대 1개
   - memory.md 메타 주석과 고정 제목 4개, 1,500자 이하
3. 문제를 고치지 말고 목록으로 보고한다. 사용자가 요청할 때만 백업 후 수정한다.
