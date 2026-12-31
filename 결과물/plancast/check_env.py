# -*- coding: utf-8 -*-
"""내 컴퓨터에서 PlanCast가 돌아가는지 확인 (파이썬 버전·프로그램·PDF).

실행: 이 폴더에서  python check_env.py   (맥은 python3 check_env.py)
문제가 있으면 고치는 명령어를 알려 줘요. 결과를 그대로 팀 채팅에 붙여 넣어도 돼요.
"""
from __future__ import annotations

import importlib
import platform
import sys

OK, BAD = "[통과]", "[문제]"
NEED = ["fastapi", "uvicorn", "pandas", "numpy", "openpyxl", "bcrypt", "yaml", "reportlab", "certifi"]


def main() -> int:
    v = sys.version_info
    print(f"\n  파이썬 {v.major}.{v.minor}.{v.micro} · {platform.system()} · {sys.executable}\n")
    bad = 0
    if (v.major, v.minor) < (3, 9):
        print(f"  {BAD} 파이썬 3.9 이상이 필요해요 (지금 {v.major}.{v.minor}). 아나콘다나 python.org에서 새 버전을 깔아 주세요")
        return 1
    print(f"  {OK} 파이썬 버전 (3.9 ~ 3.14에서 확인함)")
    for name in NEED:
        try:
            m = importlib.import_module(name)
            print(f"  {OK} {name} {getattr(m, '__version__', getattr(m, 'Version', ''))}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"  {BAD} {name} → {str(e).splitlines()[0][:90]}")
    model_py = __import__("pathlib").Path(__file__).resolve().parent.parent.parent / "모델링" / "predict.py"
    if model_py.exists():   # 12/4: 팀 모델이 있으면 lightgbm·statsmodels도 필요
        for name in ("lightgbm", "statsmodels", "sklearn"):
            try:
                m = importlib.import_module(name)
                ver = getattr(m, '__version__', '')
                want = {"lightgbm": "4.6.0", "statsmodels": "0.14.6"}.get(name, ver)   # 12/7 requirements 고정 버전 (sklearn은 버전 안 봄)
                print(f"  {OK} {name} {ver} (팀 모델용)" + ("" if ver == want else f" - 정한 버전은 {want}. 돌아가긴 하지만 맞추려면: python -m pip install -r requirements.txt"))
            except Exception as e:  # noqa: BLE001
                bad += 1
                msg = str(e).splitlines()[0][:90]
                print(f"  {BAD} {name} (팀 모델용) → {msg}")
                if "StringMethods" in msg or "dask" in msg:
                    print(f"         아나콘다의 오래된 dask 때문이에요 → \"{sys.executable}\" -m pip install -U dask")
                if "libomp" in msg:
                    print("         맥이면: conda install -c conda-forge lightgbm  (또는 brew install libomp)")
    try:   # 12/16: 앱 창(더블클릭 실행)용. 없어도 브라우저로 열려서 [주의]만
        import webview  # noqa: F401
        print(f"  {OK} pywebview (앱 창)")
    except Exception as e:  # noqa: BLE001
        print(f"  [주의] pywebview (앱 창) → {str(e).splitlines()[0][:90]}. 없으면 더블클릭 때 브라우저로 열려요")
    if not bad:
        try:
            import core
            c, r = core.range_table("group", "week", "2026-10-05", "2026-10-17")
            for fmt in ("xlsx", "csv", "pdf"):
                core.write_table(fmt, "확인", c, r)
            print(f"  {OK} 데이터 읽기 · 엑셀·CSV·PDF 만들기 (이번 주 예상 합계 {core.forecast_payload('group')['next_total']:,})")
            print(f"  {OK if core.is_team_model() or not model_py.exists() else BAD} 예측 모델: {core.model_source()}")
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"  {BAD} 데이터/파일 만들기 → {e}")
    if bad:
        print(f"\n  고치는 법: 아래 한 줄을 그대로 붙여 넣고, 서버를 다시 켜 주세요\n    \"{sys.executable}\" -m pip install -r requirements.txt\n")
        return 1
    print("\n  전부 통과! python server.py 로 켜면 돼요\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
