"""PlanCast를 '앱 창'으로 켜기 (12/16)

실행 위치: 이 폴더(결과물/plancast). 보통은 start_plancast.bat(윈도우)·start_plancast.command(맥)를 더블클릭.
  python desktop.py              → 서버를 켜고 브라우저 대신 앱 창을 띄움. 창을 닫으면 서버도 꺼짐
  python desktop.py --port 8011  → 다른 번호로 (시험용)
필요: pywebview (requirements.txt). 없거나 앱 창을 못 열면 브라우저로 열어요 (server.py --open과 같음).
로그: data/desktop_log.txt (윈도우에서 검은 창 없이 켜면 오류를 여기에 적어요)
"""
from __future__ import annotations

import base64
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)

# pythonw(검은 창 없음)로 켜면 print할 곳이 없어서 로그 파일로 보냄
if sys.stdout is None or sys.stderr is None:
    _log = open(DATA / "desktop_log.txt", "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _log

PORT = 8000
if "--port" in sys.argv:
    PORT = int(sys.argv[sys.argv.index("--port") + 1])
URL = f"http://localhost:{PORT}"
TITLE = "PlanCast"


def port_open() -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def browser_fallback(why: str) -> None:
    """앱 창을 못 열 때: 검은 창(터미널)에서 server.py --open으로 다시 켬"""
    print(f"  [주의] 앱 창을 못 열었어요 ({why}) → 브라우저로 열어요")
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        exe = exe.parent / "python.exe"
    args = [str(exe), str(HERE / "server.py"), "--open", "--port", str(PORT)]
    if sys.platform == "win32":
        subprocess.Popen(args, cwd=str(HERE), creationflags=subprocess.CREATE_NEW_CONSOLE)
    else:
        subprocess.call(args, cwd=str(HERE))


def win_icon_setup() -> None:
    """윈도우: 작업 표시줄에 파이썬 아이콘 대신 PlanCast 아이콘이 뜨게 (앱 ID를 따로 줌). 실패해도 앱은 그대로"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("maldalija.plancast")
    except Exception as e:  # noqa: BLE001
        print(f"  [주의] 앱 ID 설정 실패: {e!r}")


class Api:
    """화면(app.js)에서 부르는 함수: 내보내기 파일을 '다른 이름으로 저장' 창으로 저장"""

    def save_file(self, name: str, b64: str) -> str:
        import webview
        kind = getattr(getattr(webview, "FileDialog", None), "SAVE", None) or webview.SAVE_DIALOG
        start = Path.home() / "Downloads"
        r = webview.windows[0].create_file_dialog(kind, directory=str(start if start.exists() else Path.home()),
                                                  save_filename=name)
        if not r:
            return ""
        path = Path(r if isinstance(r, str) else r[0])
        path.write_bytes(base64.b64decode(b64))
        return str(path)


def main() -> None:
    try:
        import webview
    except ImportError:
        browser_fallback("pywebview가 없어요. python -m pip install -r requirements.txt")
        return

    srv = None
    if port_open():
        print(f"  [주의] {URL} 에 이미 서버가 켜져 있어요. 창만 열어요 (이 창을 닫아도 그 서버는 안 꺼져요)")
    else:
        import uvicorn
        import server
        print(f"\n  PlanCast 앱 창으로 실행 중 (파이썬 {sys.version.split()[0]}) · {URL}")
        print("  · 끄기: 앱 창 닫기")
        srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=PORT, log_level="warning"))
        threading.Thread(target=srv.run, daemon=True).start()
        server.start_background()
        for _ in range(120):
            if port_open():
                break
            time.sleep(0.25)
        else:
            print("  [문제] 서버가 30초 안에 안 켜졌어요")
            return

    try:
        win_icon_setup()
        webview.create_window(TITLE, URL, js_api=Api(), width=1440, height=900, min_size=(1024, 680))
        # private_mode=False: 로그인 유지(쿠키)를 data/webview에 저장
        # icon: 윈도우 창·작업 표시줄 아이콘 (pywebview winforms가 읽음, 맥은 PlanCast.app 아이콘)
        webview.start(private_mode=False, storage_path=str(DATA / "webview"), icon=str(HERE / "static" / "plancast.ico"))
    except Exception as e:  # noqa: BLE001
        if srv:
            srv.should_exit = True
            time.sleep(1)
        browser_fallback(repr(e))
        return
    if srv:
        srv.should_exit = True
        time.sleep(0.5)
    print("  · 앱 창을 닫아서 서버도 껐어요")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001  검은 창 없이 켰을 때 조용히 죽지 않게: 로그에 적고 브라우저 방식으로
        import traceback
        traceback.print_exc()
        browser_fallback("오류, data/desktop_log.txt 참고")
