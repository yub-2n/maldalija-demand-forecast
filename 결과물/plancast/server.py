# -*- coding: utf-8 -*-
"""PlanCast 서버 (말달리자 팀, 시연용)

실행: 이 폴더(결과물/plancast)에서
    python server.py
→ 노트북: http://localhost:8000
→ 폰(같은 와이파이): 터미널에 나오는 http://<노트북 IP>:8000
"""
from __future__ import annotations

import socket
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import auth
import chat
import chat_sql   # 12/21: 생산 숫자는 규칙 기반 Text-to-SQL로 계산 (질문 읽기와 예측 답은 chat.py 그대로)
import core
import floor
import photos
import updater

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="PlanCast", docs_url=None, redoc_url=None)


def current_user(request: Request) -> dict:
    user = auth.read_token(request.cookies.get(auth.SESSION_COOKIE))
    if user is None:
        raise HTTPException(status_code=401, detail="로그인 필요")
    return user


class LoginBody(BaseModel):
    id: str
    password: str
    remember_id: bool = False
    keep: bool = False


@app.post("/api/login")
def login(body: LoginBody):
    uid = body.id.strip()
    if not auth.check_password(uid, body.password):
        raise HTTPException(status_code=401, detail="아이디 또는 비밀번호 불일치")
    days = auth.config()["cookie"]["expiry_days"]
    res = JSONResponse({"ok": True, "user": auth.read_token(auth.make_token(uid, 1))})
    # 로그인 유지: 30일 쿠키 / 아니면 브라우저를 닫으면 사라지는 쿠키
    res.set_cookie(auth.SESSION_COOKIE, auth.make_token(uid, days if body.keep else 1),
                   max_age=days * 86400 if body.keep else None, httponly=True, samesite="lax")
    if body.remember_id:
        res.set_cookie(auth.SAVED_ID_COOKIE, uid, max_age=365 * 86400, samesite="lax")
    else:
        res.delete_cookie(auth.SAVED_ID_COOKIE)
    return res


@app.post("/api/logout")
def logout():
    res = JSONResponse({"ok": True})
    res.delete_cookie(auth.SESSION_COOKIE)
    return res


@app.get("/api/me")
def me(request: Request):
    return {"user": auth.read_token(request.cookies.get(auth.SESSION_COOKIE)),
            "saved_id": request.cookies.get(auth.SAVED_ID_COOKIE, ""), "credits": [],   # 12/16: 사진 뺌
            "base_week": f"{core.next_week():%Y-%m-%d}", "period": core.data_period(), "range": core.range_info()}


@app.get("/api/forecast")
def forecast(level: str = "group", h: int = 4, user=Depends(current_user)):
    if level not in ("group", "item") or not 1 <= h <= 4:
        raise HTTPException(400)
    return core.forecast_payload(level, h)


@app.get("/api/plan")
def plan(user=Depends(current_user)):
    return core.plan_payload()


@app.get("/api/explain")
def explain(user=Depends(current_user)):
    """예측 근거 (모델팀 SHAP 평소 대비). 팀 모델이 붙었을 때만 available=True."""
    return core.explain_payload()


@app.get("/api/weeks")
def floor_weeks(user=Depends(current_user)):
    """현장 화면: 고를 수 있는 주 목록 (기본 = 기록이 있는 가장 최근 주)."""
    return floor.weeks()


@app.get("/api/week_view")
def floor_week(week: str = "", user=Depends(current_user)):
    """주간 현장 (12/4): 수기 입력이라 실시간이 아니라 주 단위. 그 주 지금까지 기록 누적 + 6/1부터 누적."""
    try:
        return floor.week_view(week or floor.weeks().get("last_week", ""))
    except ValueError:
        raise HTTPException(400, "주 형식 오류 (YYYY-MM-DD)")


@app.get("/api/heat_detail")
def heat_detail(group: str = "전체", week: str = "", user=Depends(current_user)):
    """계획 점검 히트맵 칸(분류 × 주)을 눌렀을 때 상세."""
    try:
        return floor.heat_detail(group, week)
    except ValueError:
        raise HTTPException(400, "주 형식 오류 (MM.DD)")


class ChatBody(BaseModel):
    q: str


@app.post("/api/chat")
def chat_api(body: ChatBody, user=Depends(current_user)):
    """규칙 기반 챗봇 (12/4): 바깥 AI 없이 앱 데이터로만 답함. 질문은 저장하지 않음."""
    a = chat_sql.answer(body.q)
    c = a.get("chart") if isinstance(a, dict) else None
    if isinstance(c, dict) and not c.get("name"):   # 12/21: 그래프 색용 분류 (품목 답이면 그 품목의 분류)
        c["name"] = core.chart_group(a.get("text", "")) or core.chart_group(body.q)   # 12/21 Codex: 답에 분류 이름이 없으면 질문에서 찾음
    return a


EXT = {"xlsx": "xlsx", "csv": "csv", "pdf": "pdf"}


def _make(fmt: str, title: str, cols: list, rows: list, note: str):
    """파일 만들기. PDF가 안 되면 이유를 알려 주기."""
    try:
        return core.write_table(fmt, title, cols, rows, note)
    except ImportError as e:
        import sys
        print(f" , PDF 프로그램을 못 불러옴: {e!r}\n    지금 서버를 돌리는 파이썬: {sys.executable}")
        raise HTTPException(500, f"현재 파이썬 환경에 PDF 프로그램(reportlab) 없음. 서버 종료 후 "
                                 f"'{sys.executable} -m pip install reportlab' 실행 뒤 다시 켜기 ({e})")
    except Exception as e:  # noqa: BLE001
        print(f" , 파일 만들기 오류 ({fmt}): {e!r}")
        raise HTTPException(500, f"{fmt.upper()} 파일 생성 중 오류: {e}")


def _file(data: bytes, media: str, name: str) -> Response:
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/trend")
def trend(key: str = "전체", grain: str = "week", user=Depends(current_user)):
    if grain not in ("day", "week", "month"):
        raise HTTPException(400)
    return core.trend_payload(key, grain)


@app.get("/api/bounds")
def bounds(user=Depends(current_user)):
    return core.bounds()


@app.get("/api/export")
def export(fmt: str = "xlsx", level: str = "all", grain: str = "week", start: str = "", end: str = "", user=Depends(current_user)):
    """기간을 골라 내보내기: 지난 기간은 계획/실적, 앞으로는 예상/범위."""
    if fmt not in EXT or level not in ("group", "item", "all") or grain not in ("day", "week", "month"):
        raise HTTPException(400)
    b = core.bounds()
    start, end = start or b["fut_start"], end or b["max"]
    if start > end:
        raise HTTPException(400, "시작 날짜가 끝 날짜보다 늦음")
    cols, rows = core.range_table(level, grain, start, end)
    lv = {"group": "분류", "item": "품목", "all": "분류+품목"}[level]
    title = f"{lv} {core.GRAIN_KO[grain]}별 생산"
    data, media = _make(fmt, title, cols, rows, f"기간 {start} ~ {end}, {lv}, {core.GRAIN_KO[grain]} 단위")
    return _file(data, media, f"plancast_{start.replace('-', '')}_{end.replace('-', '')}_{grain}.{EXT[fmt]}")


class ViewBody(BaseModel):
    title: str
    file: str = "table"
    fmt: str = "xlsx"
    columns: list
    rows: list
    note: str = ""


@app.post("/api/export_view")
def export_view(body: ViewBody, user=Depends(current_user)):
    """화면에서 보고 있는 표(검색/필터/정렬한 그대로)를 엑셀/CSV/PDF로."""
    if body.fmt not in EXT:
        raise HTTPException(400)
    data, media = _make(body.fmt, body.title, body.columns, body.rows, body.note)
    slug = "".join(ch for ch in body.file if ch.isascii() and (ch.isalnum() or ch in "_-")) or "table"
    return _file(data, media, f"plancast_{slug}_{core.next_week():%Y%m%d}.{EXT[body.fmt]}")


class PlanBody(BaseModel):
    values: dict


@app.get("/api/myplan")
def my_plan(user=Depends(current_user)):
    return core.load_my_plan()


@app.put("/api/myplan")
def save_plan(body: PlanBody, user=Depends(current_user)):
    try:
        return core.save_my_plan(body.values)
    except (TypeError, ValueError):
        raise HTTPException(400, "숫자만 입력 가능")


@app.get("/api/plan_history")
def plan_history(user=Depends(current_user)):
    return core.plan_history_payload()


# ---------- 데이터 넣기 (12/16) ----------
DATA_LOCK = __import__("threading").Lock()


class StageBody(BaseModel):
    name: str
    data: str          # base64 (python-multipart 없이 받으려고)


class ApplyBody(BaseModel):
    id: str


@app.get("/api/data/status")
def data_status(user=Depends(current_user)):
    return core.data_status()


@app.post("/api/data/stage")
def data_stage(body: StageBody, user=Depends(current_user)):
    try:
        return updater.stage(body.name, body.data)
    except updater.UploadError as e:
        raise HTTPException(400, str(e))


def _after_data_change() -> None:
    core.use_data_root()
    import threading
    threading.Thread(target=core.warm_cache, daemon=True).start()   # 새 데이터로 예측 미리 계산 (1~2분)


@app.post("/api/data/apply")
def data_apply(body: ApplyBody, user=Depends(current_user)):
    if not DATA_LOCK.acquire(blocking=False):
        raise HTTPException(409, "다른 데이터 반영 중")
    try:
        rec = updater.apply(body.id)
    except updater.UploadError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # noqa: BLE001 - 팀 전처리 코드 오류도 화면에 보여 줌 (지금 데이터는 그대로)
        raise HTTPException(500, f"반영 실패, 지금 데이터는 그대로 ({type(e).__name__}: {str(e)[:150]})")
    finally:
        DATA_LOCK.release()
    _after_data_change()
    return {**rec, "status": core.data_status()}


@app.post("/api/data/reset")
def data_reset(user=Depends(current_user)):
    with DATA_LOCK:
        updater.reset()
    _after_data_change()
    return core.data_status()


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
@app.get("/{path:path}")
def index(path: str = ""):
    if path.startswith("api/"):   # 없는 API 주소는 화면(html) 대신 오류로 알려 주기
        raise HTTPException(404, "서버가 예전 버전임. 서버 종료(Ctrl+C) 후 다시 실행 필요")
    # 12/16: 앱 창(웹뷰)이 예전 index.html을 붙잡고 있어서 새 화면(?v=)이 안 뜨던 것 → 매번 새로 받게
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


def lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "노트북 IP"


def start_background():
    """사진 받기와 팀 모델 예측 미리 계산을 뒤에서 시작 (server.py/desktop.py 같이 씀)"""
    import threading

    def _warm():   # 팀 모델이 있으면 예측 점검용 예측을 뒤에서 미리 계산 (저장해 두면 다음부터 바로 뜸)
        try:
            msg = core.warm_cache()
            if msg:
                print("  " + msg)
        except Exception as e:  # noqa: BLE001
            print(f"  [주의] 팀 모델 예측 미리 계산 실패: {e!r} -> 화면에서 처음 열 때 계산")
    threading.Thread(target=_warm, daemon=True).start()


if __name__ == "__main__":
    import sys
    port = 8000
    if "--port" in sys.argv:               # 다른 번호로 켜기: python server.py --port 8011
        port = int(sys.argv[sys.argv.index("--port") + 1])
    phone = "--phone" in sys.argv          # 폰에서도 보려면: python server.py --phone
    host = "0.0.0.0" if phone else "127.0.0.1"
    url = f"http://localhost:{port}"
    with socket.socket() as s:             # 이미 켜져 있으면 새로 안 켜고 브라우저만 열기
        busy = s.connect_ex(("127.0.0.1", port)) == 0
    if busy:
        print(f"\n  [주의] {url} 에 이미 서버 실행 중. 새로 켜지 않음")
        if "--open" in sys.argv:
            import webbrowser
            webbrowser.open(url)
            print(" , 브라우저로 열기 완료")
        sys.exit(0)
    print(f"\n  PlanCast 실행 중 (파이썬 {sys.version.split()[0]})")
    try:
        import reportlab  # noqa: F401
    except ImportError:
        print(f"  [주의] 현재 파이썬 환경에 PDF 프로그램(reportlab) 없음 → {sys.executable} -m pip install -r requirements.txt")
    print(f" , 이 컴퓨터:  http://localhost:{port}")
    if phone:
        print(f" , 폰(같은 와이파이): http://{lan_ip()}:{port}")
        print("  [주의] 같은 와이파이의 다른 사람도 주소만 알면 접속 가능. 학교/카페 와이파이 말고 '폰 핫스팟'에서만 사용")
    else:
        print(" , 현재 이 컴퓨터에서만 접속 가능. 폰으로 보려면: python server.py --phone (폰 핫스팟에서)")
    print(" , 끄기: Ctrl + C\n")
    start_background()

    def _open():   # 더블클릭 실행(--open): 서버가 뜨면 브라우저 열기
        import time
        import webbrowser
        for _ in range(60):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    webbrowser.open(url)
                    print(f" , 브라우저로 열기 완료: {url}")
                    return
            time.sleep(0.5)
    if "--open" in sys.argv:
        import threading
        threading.Thread(target=_open, daemon=True).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
