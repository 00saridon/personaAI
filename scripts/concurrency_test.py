"""동시 저장·중복 요청 시뮬레이션. 임시 폴더에서만 실행한다.

사용: python scripts/concurrency_test.py
종료 코드: 0 통과, 1 실패
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

import _bootstrap  # noqa: F401
from _testenv import make_config

from persona_bot.auth import AuthError, AuthService, LoginAttemptTracker
from persona_bot.chat_service import ChatService, new_request_id
from persona_bot.llm import FakeLLM
from persona_bot.paths import Paths
from persona_bot.storage import MessageStore, now_iso

THREADS = 10


def run_threads(n: int, target) -> None:  # type: ignore[no-untyped-def]
    barrier = threading.Barrier(n)

    def wrapped(i: int) -> None:
        barrier.wait()
        target(i)

    threads = [threading.Thread(target=wrapped, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def scenario_same_username(data_dir: Path) -> tuple[bool, str]:
    cfg = make_config(data_dir)
    auth = AuthService(cfg, Paths(data_dir), LoginAttemptTracker(5, 60))
    ok, dup = [], []

    def signup(_: int) -> None:
        try:
            auth.signup("same_name", "password123", "password123")
            ok.append(1)
        except AuthError:
            dup.append(1)

    run_threads(THREADS, signup)
    rows = (data_dir / "users.csv").read_text(encoding="utf-8").count("same_name")
    passed = len(ok) == 1 and len(dup) == THREADS - 1 and rows == 1
    return passed, f"같은 아이디 동시 가입 {THREADS}건 → 성공 {len(ok)}, 거부 {len(dup)}, users.csv 행 {rows}"


def scenario_many_usernames(data_dir: Path) -> tuple[bool, str]:
    cfg = make_config(data_dir)
    auth = AuthService(cfg, Paths(data_dir), LoginAttemptTracker(5, 60))
    run_threads(THREADS, lambda i: auth.signup(f"user_{i:02d}", "password123", "password123"))
    text = (data_dir / "users.csv").read_text(encoding="utf-8")
    count = sum(1 for i in range(THREADS) if f'"user_{i:02d}"' in text)
    return count == THREADS, f"서로 다른 아이디 동시 가입 {THREADS}건 → users.csv에 {count}명"


def scenario_parallel_append(data_dir: Path) -> tuple[bool, str]:
    cfg = make_config(data_dir)
    paths = Paths(data_dir)
    store = MessageStore(paths, cfg.storage.lock_timeout_sec)
    user_id = "a" * 32
    per_thread = 30

    def write(i: int) -> None:
        for j in range(per_thread):
            store.append(
                user_id,
                {"message_id": f"{i:02d}{j:030d}", "request_id": f"{i:02d}{j:030d}", "created_at": now_iso(),
                 "role": "user", "content": f'스레드{i} "{j}", 줄\n바꿈', "status": "ok", "model": ""},
            )

    run_threads(THREADS, write)
    result = store.load(user_id)
    ids = {r["message_id"] for r in result.rows}
    expected = THREADS * per_thread
    passed = len(result.rows) == expected and len(ids) == expected and result.corrupt_rows == 0
    return passed, f"메시지 동시 이어쓰기 {expected}건 → 읽은 행 {len(result.rows)}, 고유 {len(ids)}, 손상 {result.corrupt_rows}"


def scenario_duplicate_requests(data_dir: Path) -> tuple[bool, str]:
    cfg = make_config(data_dir)
    paths = Paths(data_dir)
    user_id = "b" * 32

    def slow(_messages):  # type: ignore[no-untyped-def]
        time.sleep(0.3)
        return "천천히 만든 답변이에요."

    svc = ChatService(cfg, paths, FakeLLM(responder=slow))
    request_id = new_request_id()
    statuses: list[str] = []
    run_threads(5, lambda _: statuses.append(svc.process(user_id, request_id, "같은 요청").status))
    # 같은 request_id를 순서대로 다시 보내도 저장되지 않아야 한다.
    statuses.append(svc.process(user_id, request_id, "같은 요청").status)
    rows = svc.history(user_id).rows
    users = sum(1 for r in rows if r["role"] == "user")
    assistants = sum(1 for r in rows if r["role"] == "assistant")
    passed = users == 1 and assistants == 1 and statuses.count("ok") == 1
    summary = {s: statuses.count(s) for s in sorted(set(statuses))}
    return passed, f"같은 request_id 동시 5건 + 재전송 1건 → 결과 {summary}, 저장 user {users}·assistant {assistants}"


def scenario_double_click(data_dir: Path) -> tuple[bool, str]:
    cfg = make_config(data_dir)
    svc = ChatService(cfg, Paths(data_dir), FakeLLM())
    user_id = "c" * 32
    first = svc.process(user_id, new_request_id(), "연타한 메시지").status
    second = svc.process(user_id, new_request_id(), "연타한 메시지").status
    users = sum(1 for r in svc.history(user_id).rows if r["role"] == "user")
    return (first == "ok" and second == "duplicate_content" and users == 1,
            f"3초 안 같은 내용 2번(다른 request_id) → {first}, {second}, 저장 user {users}")


def scenario_second_request_while_streaming(data_dir: Path) -> tuple[bool, str]:
    """스트리밍 중 같은 사용자의 두 번째 요청(다른 탭)은 busy로 거부되고 아무것도 저장하지 않는다."""
    cfg = make_config(data_dir)
    user_id = "d" * 32
    svc = ChatService(cfg, Paths(data_dir), FakeLLM(responses=["천천히 흘러나오는 긴 답변이에요. " * 4], chunk_delay=0.02))
    first_chunk = threading.Event()
    result: dict[str, str] = {}

    def streamer() -> None:
        with svc.stream_reply(user_id, new_request_id(), "첫 번째 탭") as turn:
            for _ in turn.chunks():
                first_chunk.set()
        result["first"] = turn.outcome.status

    t = threading.Thread(target=streamer)
    t.start()
    first_chunk.wait(5)
    result["second"] = svc.process(user_id, new_request_id(), "두 번째 탭").status
    t.join()
    rows = svc.history(user_id).rows
    users = [r["content"] for r in rows if r["role"] == "user"]
    assistants = [r["status"] for r in rows if r["role"] == "assistant"]
    after = svc.process(user_id, new_request_id(), "끝난 뒤 다시").status  # 잠금이 풀렸는지
    passed = (result == {"first": "ok", "second": "busy"} and users == ["첫 번째 탭"]
              and assistants == ["ok"] and after == "ok")
    return passed, (f"스트리밍 중 두 번째 요청 → 첫 요청 {result.get('first')}, 두 번째 {result.get('second')}, "
                    f"저장 user {len(users)}·assistant {assistants}, 끝난 뒤 요청 {after}")


def scenario_interrupted_stream(data_dir: Path) -> tuple[bool, str]:
    """스트리밍 도중 화면 쪽에서 중단(새로고침 시 Streamlit이 던지는 BaseException 흉내) → partial 저장 + 잠금 해제."""
    cfg = make_config(data_dir)
    user_id = "e" * 32
    llm = FakeLLM(responses=["중간에 끊길 답변입니다. 아직 더 남았어요."], chunk_size=4)
    svc = ChatService(cfg, Paths(data_dir), llm)

    class FakeStop(BaseException):
        pass

    try:
        with svc.stream_reply(user_id, new_request_id(), "끊어 볼게") as turn:
            for i, _ in enumerate(turn.chunks()):
                if i == 2:
                    raise FakeStop()
    except FakeStop:
        pass
    rows = svc.history(user_id).rows
    assistant = [r for r in rows if r["role"] == "assistant"]
    after = svc.process(user_id, new_request_id(), "다시 보낼게").status
    passed = (len(assistant) == 1 and assistant[0]["status"] == "partial"
              and assistant[0]["content"] == "중간에 끊길 답변입니다" and after == "ok" and llm.closed_early == 1)
    saved = f"{assistant[0]['status']} {assistant[0]['content']!r}" if assistant else "없음"
    return passed, f"스트리밍 중단 → 저장 {saved}, 다음 요청 {after}"


SCENARIOS = [scenario_same_username, scenario_many_usernames, scenario_parallel_append,
             scenario_duplicate_requests, scenario_double_click, scenario_second_request_while_streaming,
             scenario_interrupted_stream]


def main() -> int:
    failed = 0
    for scenario in SCENARIOS:
        with tempfile.TemporaryDirectory() as tmp:
            passed, summary = scenario(Path(tmp) / "data")
        print(f"[{'통과' if passed else '실패'}] {summary}")
        failed += not passed
    print(f"\n{len(SCENARIOS) - failed}/{len(SCENARIOS)} 통과")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
