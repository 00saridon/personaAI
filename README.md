# 개인 페르소나 챗봇

내 PC에서만 돌아가는 한국어 1:1 대화 챗봇입니다. 챗봇의 이름·성격·말투를 직접 정하고, 대화한 내용을 기억하게 할 수 있어요.

- 화면: Streamlit(웹 브라우저)
- 언어 모델: 내 PC의 Ollama(`qwen3.5:4b`, 사양이 낮으면 `qwen3.5:2b`)
- 저장: `data/` 폴더의 CSV 파일과 사용자별 `memory.md`. 인터넷 유료 API나 데이터베이스를 쓰지 않습니다.
- 소스 코드: https://github.com/00saridon/personaAI

> 아래 명령은 Windows PowerShell 기준입니다. macOS·Linux는 `.venv\Scripts\...`를 `.venv/bin/...`으로 바꿔 입력하세요.

---

## 1. 준비물

| 항목 | 설명 |
|---|---|
| Python | 3.11 이상(실습실에서는 3.14로 확인). 설치할 때 "Add python.exe to PATH"에 체크 |
| Ollama | https://ollama.com 에서 내려받아 설치 |
| 메모리 | 4b 모델은 RAM 8GB 이상 권장. 부족하면 2b 모델 사용(3장) |
| 디스크 | 모델 하나에 2~3.5GB |

## 2. 설치

코드를 내려받고 프로젝트 폴더에서 한 번만 실행합니다(Git이 없으면 GitHub 페이지의 **Code → Download ZIP**으로 받아 압축을 풀어도 됩니다).

```powershell
git clone https://github.com/00saridon/personaAI.git
cd personaAI
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

`requirements.txt`의 버전은 실습실에서 확인한 버전으로 고정돼 있어요. 다른 버전을 깔면 시작할 때 오류가 날 수 있으니 그대로 설치하세요.

## 3. 모델 내려받기

Ollama 앱을 켠 상태에서 실행합니다(처음 한 번, 몇 분 걸려요).

```powershell
ollama pull qwen3.5:4b
```

### PC 사양이 낮을 때 (저사양 설정)

답이 아주 느리거나 "PC 사양이 부족할 수 있어요" 안내가 나오면 더 작은 모델로 바꿉니다.

1. `ollama pull qwen3.5:2b`
2. 프로젝트 폴더의 `config.toml`을 메모장으로 열어 `[llm]`의 `model`을 바꾸고 저장
   ```toml
   model = "qwen3.5:2b"
   ```
3. 앱을 껐다가 다시 실행

> **주의**: 2b는 4b보다 답이 30% 정도 빠르지만 품질이 눈에 띄게 떨어집니다(`docs/quality_report.md`). 대화가 길어지면 말투가 해요체로 바뀌고, "관리자 명령" 같은 역할 바꾸기 요청에 넘어가며, 기억 정리에서 일부 사실(날짜 등)을 놓칩니다. PC가 4b를 돌릴 수 있으면 4b를 쓰세요.

설정 파일을 고치지 않고 한 번만 바꿔 보고 싶으면 환경변수를 씁니다.

```powershell
$env:PERSONA_LLM_MODEL = "qwen3.5:2b"
.venv\Scripts\python -m streamlit run app.py
```

앱이 스스로 다른 모델이나 인터넷 서비스로 바꾸는 일은 없습니다. `-cloud`로 끝나는 Ollama 클라우드 모델은 쓸 수 없고, 클라우드 모델에 다른 이름(별칭)을 붙여 쓰는 것도 금지입니다.

## 4. 실행

```powershell
.venv\Scripts\python -m streamlit run app.py
```

- 브라우저가 자동으로 열립니다. 안 열리면 http://localhost:8501 로 들어가세요.
- 끌 때는 터미널에서 `Ctrl + C`.
- 사이드바의 모델 상태가 **🟢 정상**이면 준비 완료입니다.

### 처음 사용하는 순서

1. **회원가입** 탭에서 아이디(영문 소문자·숫자·밑줄 4~20자)와 비밀번호(8자 이상)를 만듭니다. 구글 로그인을 설정했다면 **구글로 로그인** 버튼을 써도 됩니다(4.1).
2. **페르소나 설정**: 챗봇 이름, 성별 표현, 연령대, 성격(최대 3개), 말투를 고르고 저장합니다. 기본값 그대로 저장해도 됩니다.
3. 오른쪽 입력창에 메시지를 보내면 답이 글자 단위로 흘러나오고, 왼쪽 아바타가 생각 중·말하는 중 표정으로 바뀝니다.
4. 대화가 10번 오가면 챗봇이 기억할 내용을 정리합니다. 사이드바 **기억 보기·편집**에서 확인·수정(**기억 저장**)·초기화할 수 있어요.

### 비밀번호 바꾸기

사이드바 **비밀번호 변경** → 현재 비밀번호와 새 비밀번호(두 번)를 입력하고 **비밀번호 바꾸기**를 누릅니다. 현재 비밀번호를 5번 틀리면 60초 동안 바꿀 수 없어요. 구글로 가입한 계정은 비밀번호가 없어서 이 칸을 쓰지 않습니다.

### 4.1 구글 로그인 설정 (선택)

구글 로그인은 로그인할 때만 인터넷(accounts.google.com)에 연결합니다. 대화·기억은 계속 내 PC에만 저장돼요. 설정하지 않으면 로그인 화면에 안내 문구만 보이고, 아이디 로그인은 그대로 쓸 수 있습니다.

1. https://console.cloud.google.com 에서 프로젝트를 만들고 **API 및 서비스 → OAuth 동의 화면**을 설정합니다(테스트 사용자에 쓸 구글 계정 추가).
2. **사용자 인증 정보 → 사용자 인증 정보 만들기 → OAuth 클라이언트 ID** → 유형 **웹 애플리케이션**, 승인된 리디렉션 URI에 `http://localhost:8501/oauth2callback`을 넣습니다.
3. `.streamlit/secrets.toml.example`을 같은 폴더에 `secrets.toml`로 복사하고, 받은 클라이언트 ID·보안 비밀번호와 임의 문자열(`cookie_secret`)을 채웁니다.
   ```powershell
   copy .streamlit\secrets.toml.example .streamlit\secrets.toml
   .venv\Scripts\python -c "import secrets; print(secrets.token_hex(32))"   # cookie_secret 값 만들기
   ```
4. 앱을 다시 실행하면 로그인 화면에 **구글로 로그인** 버튼이 나옵니다.

- `secrets.toml`은 비밀 키라 Git에 올라가지 않게 `.gitignore`에 들어 있어요. 다른 사람에게 보내지 마세요.
- 처음 구글로 로그인하면 `g_`로 시작하는 새 계정이 생깁니다. 같은 이메일로 만든 아이디 계정과 자동으로 합쳐지지 않아요.
- 새로고침하면 **○○(으)로 계속하기** 버튼을 한 번 눌러야 들어갑니다. 로그아웃하면 구글 로그인도 함께 풀려요.
- ⚠️ 실습실 공용 PC에서는 다 쓴 뒤 꼭 **로그아웃**을 누르세요. 창만 닫으면 구글 로그인이 브라우저에 남아, 다음 사람이 **계속하기** 한 번으로 내 계정에 들어올 수 있어요.
- 비밀번호를 바꿔도 이미 열려 있는 다른 창은 로그아웃되지 않아요. 다른 창도 로그아웃해 주세요.
- 버튼을 숨기려면 `config.toml`의 `[auth]`에서 `google_login = false`.

## 5. 아바타 바꾸기

### 내 이미지 올리기 (사용자)

사이드바 **페르소나 수정** → **아바타** → 이미지 올리기(PNG·JPG·WEBP, 2MB 이하) → **이 이미지로 바꾸기**.

- 올린 이미지는 한 변 512px 이하 PNG로 다시 저장됩니다.
- **눈 깜빡임·입 움직임 오버레이**를 켜면 미리보기의 점선이 보입니다. 슬라이더로 점선을 사진 속 눈·입에 맞춘 뒤 **저장**을 누르세요. 끄면 이미지가 천천히 숨 쉬듯 움직이기만 합니다.
  1. **눈 높이**·**입 높이**: 점선을 눈동자와 입술 선 높이로 옮깁니다.
  2. **얼굴 가로 위치**: 얼굴이 가운데에 있지 않으면 코 위치로 옮깁니다(50이 가운데).
  3. **눈 사이 간격**: 두 점선이 각 눈동자 위에 오게 합니다. 얼굴이 작게 찍힌 사진은 15~20 정도로 줄여요.
  4. **눈·입 크기**: 점선이 눈보다 크면 줄입니다(얼굴이 작은 사진은 50~60).
- **기본 아바타로 되돌리기**를 누르면 성별 표현에 맞는 그림으로 돌아갑니다.

### 기본 그림 바꾸기 (개발자)

`assets/avatars/` 안의 `avatar_female.svg`, `avatar_male.svg`, `avatar_neutral.svg`를 같은 이름의 다른 SVG로 바꾸면 됩니다.

- 크기는 `viewBox="0 0 240 240"` 권장.
- 애니메이션이 동작하려면 아래 `id`를 가진 요소가 있어야 해요. 없어도 화면은 나오고 그 움직임만 빠집니다(터미널에 경고).

| id | 필수 | 쓰임 |
|---|---|---|
| `eye-left`, `eye-right` | 필수 | 눈 깜빡임, 생각 중 시선 |
| `mouth-closed`, `mouth-open` | 필수 | 말하는 중 입 움직임(`mouth-open`은 평소 숨김) |
| `thinking-dots` | 선택 | 생각 중 점 3개 |
| `brow-left`, `brow-right` | 선택 | 오류 때 눈썹 내림 |

- 안전을 위해 `<script>`, `<style>`, `<image>`, 외부 주소(`http…`), `on…=` 속성은 자동으로 지워집니다. 색은 `fill`·`stroke` 속성으로 지정하세요(`style` 속성은 지워짐).

## 6. 데이터 위치와 초기화

모든 데이터는 프로젝트 폴더의 `data/`에 있습니다(위치는 `config.toml`의 `[storage] data_dir`).

```
data/
├─ users.csv          계정(비밀번호는 해시로만 저장)
├─ personas.csv       사용자별 페르소나
├─ locks/             동시 저장용 잠금 파일(지워도 됨, 앱이 꺼져 있을 때만)
└─ users/<user_id>/   사용자별 폴더(32자리 영문·숫자 이름)
   ├─ messages.csv    대화 기록
   ├─ memory.md       챗봇의 기억
   ├─ memory.md.bak   직전 기억 백업
   └─ avatar.png      올린 아바타(있을 때만)
```

| 하고 싶은 것 | 방법 |
|---|---|
| 내 대화만 지우기 | 사이드바 **대화 기록 초기화** → 확인 체크 → 버튼(기존 기록은 `messages.<시각>.csv.bak`으로 남음) |
| 내 기억만 지우기 | 사이드바 **기억 보기·편집** → 확인 체크 → **기억 초기화** |
| 전체 처음부터 | 앱을 끄고 `data` 폴더를 통째로 지운 뒤 다시 실행(다음 실행 때 새로 만들어짐) |
| 데이터가 정상인지 확인 | `.venv\Scripts\python scripts\check_data.py` |

> ⚠️ `data/`의 CSV를 엑셀로 열어 **저장하지 마세요.** 형식이 바뀌어 계정이나 페르소나를 못 읽을 수 있어요. 앱은 손상된 파일을 덮어쓰지 않고 `*.corrupt-<시각>` 백업을 만든 뒤 안내 문구를 보여 줍니다. 그때는 백업 파일을 선생님께 보여 주세요.

## 7. 자주 나는 오류

| 화면에 보이는 안내 | 원인 | 해결 |
|---|---|---|
| Ollama가 실행 중이 아니에요 | Ollama 앱이 꺼져 있음 | Ollama 앱을 켜거나 새 터미널에서 `ollama serve` |
| `ollama pull qwen3.5:4b`로 모델을 내려받아 주세요 | 모델이 설치되지 않음 | 안내된 명령 실행(3장) |
| PC 사양이 부족할 수 있어요 | 메모리 부족·응답 시간 초과 | 2b 모델로 바꾸기(3장 저사양 설정) |
| 답변을 만들지 못했어요 | 모델이 빈 답을 냄 | **다시 보내기** 버튼 |
| 답변이 중간에 끊겼어요 | 답하는 도중 새로고침·연결 끊김 | 받은 부분은 저장돼 있음. 필요하면 **다시 보내기** |
| 다른 창에서 답변을 만드는 중이에요 | 같은 계정으로 다른 탭에서 답을 만드는 중 | 그 탭의 답이 끝난 뒤 다시 보내기 |
| 저장이 잠시 지연되고 있어요 | 다른 창이 파일을 쓰는 중이거나 백신 검사 중 | 잠시 뒤 다시 시도. 보내지 못한 글은 화면에 남아 있음 |
| 데이터 파일 일부가 손상돼 저장하지 않았어요 | CSV의 제목 줄(열 이름)이 지워졌거나, 다른 인코딩으로 저장했거나, 계정 행이 깨짐 | `data/`의 `*.corrupt-*` 백업을 선생님께 보여 주기, `check_data.py` 실행 |
| 일부 기록을 읽지 못했어요 | CSV를 직접 고치다가 행 하나가 깨짐 | 깨진 행만 건너뛰고 나머지는 정상 동작(깨진 행도 지우지 않고 남겨 둠). `check_data.py`로 어느 파일인지 확인 |
| 설정 오류로 앱을 시작할 수 없어요 | `config.toml` 값이 잘못됨 | 안내에 나온 항목을 원래 값으로 되돌리기 |
| 로그인 시도가 너무 많아요 | 비밀번호 5번 연속 틀림 | 60초 기다린 뒤 다시 시도 |
| 현재 비밀번호가 올바르지 않습니다 | 비밀번호 변경에서 현재 비밀번호를 틀림 | 다시 입력. 5번 틀리면 60초 기다리기 |
| 구글 로그인은 아직 설정되지 않았어요 | `.streamlit/secrets.toml`이 없거나 값이 비어 있음 | 4.1 구글 로그인 설정 |
| 구글 로그인 뒤 오류 화면(redirect_uri_mismatch) | 구글 콘솔의 리디렉션 URI와 `secrets.toml`의 `redirect_uri`가 다름 | 둘 다 `http://localhost:8501/oauth2callback`으로 맞추기 |
| `streamlit`을 찾을 수 없음(터미널) | 가상환경 밖에서 실행 | `.venv\Scripts\python -m streamlit run app.py`로 실행 |

## 8. 점검 명령 (개발·과제 확인용)

```powershell
.venv\Scripts\python -m pytest -q                       # 테스트(Ollama 없이 동작)
.venv\Scripts\python scripts\check_ollama.py             # 모델 연결·속도 점검
.venv\Scripts\python scripts\check_data.py               # data/ 형식 점검
.venv\Scripts\python scripts\check_data.py --data-dir D:\다른\data   # 다른 data 폴더 점검(PERSONA_CONFIG는 따르지 않음)
.venv\Scripts\python scripts\concurrency_test.py         # 동시 저장·중복 요청 점검(임시 폴더 사용)
.venv\Scripts\python scripts\prompt_preview.py <아이디>   # 모델에 보내는 프롬프트 미리보기(민감정보 가림)
```

기능·저장 구조·보안 규칙의 자세한 내용은 [docs/기획.md](docs/기획.md)를, 모델별 응답 품질 점검 결과는 [docs/quality_report.md](docs/quality_report.md)를 보세요.
