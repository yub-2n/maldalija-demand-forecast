# -*- coding: utf-8 -*-
"""
생산계획 + 생산결과 합치기 (날짜 기준, 양쪽 다 살리는 조인 = outer join)

실행: 이 파일이 있는 '전처리' 폴더에서  python join_plan_result.py
입력: ../제공데이터셋/MES_2026-06_10.xlsx   (12/1 새 MES, 작업지시번호 포함)
      ../제공데이터셋/item_info_202612010922.csv (12/1 단위·규격)
출력: plan_result_daily.csv  (같은 폴더, utf-8-sig → 윈도우 엑셀에서 한글 안 깨짐)

적용한 규칙 (팀 문서 '데이터 전처리' 3. 정리 규칙)
 1. item_cd는 문자로 읽기 (앞자리 0 유지)
 2. reg_dtm은 날짜만 사용
 3. 같은 날 같은 품목 여러 행 -> 합계 (추가 지시/추가 계획)
 4. 이상치 2건 수정
    - 품목 코드와 수량은 private_rules.json에 둠 (2건)
 5. 분석 기간 2026-06-01 ~ 2026-10-11
 6. 양쪽 다 살리는 조인: 계획만 있으면 실적 0, 실적만 있으면 계획 0
 7. 생산계획 완전 중복 27쌍은 추가 지시라 그대로 둠 (12/1 회사 확인, DROP_DUP = False 확정)
 8. (12/1 추가) 단위 unit, 규격 standard 칸을 맨 뒤에 붙임. 완제품 BOX, 반제품 KG
    - 단위 글자는 공백 제거 + 대문자 (' BOX' -> 'BOX', 'kg' -> 'KG')
 9. (12/1 추가, 팀 결정) 실적 날짜 = 그 실적의 작업지시번호를 계획한 날짜 (RESULT_DATE_BY_WORKORDER = True)
    - 아침에 마감 등록한 전날 실적, 하루·이틀 늦게 만든 실적이 계획한 날 칸에 들어감
    - 실적은 모두 작업지시번호가 생산계획에 있음 (짝이 없으면 등록 날짜 그대로 두고 [주의] 출력)
    - 이상치 수정(4번)은 날짜를 바꾸기 전에 원래 등록 날짜로 찾음
 ※ 앞의 8칸(date ~ join_type)은 앱이 읽으므로 이름·순서를 바꾸지 않음. 칸 추가만 함
 ※ item_name은 새 MES 품목정보 이름을 씀. 열쇠는 항상 item_cd
 ※ 반제품 기준배수(21/34/44)는 적용하지 않은 원래 수량
 ※ 계절 품목은 생산하지 않는 기간에 작업지시와 실적이 없음 -> 빈 날은 데이터에 안 생김
 ※ 원료(purchase_info) 시트는 임의 데이터라 읽지 않음
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "제공데이터셋"
SRC = DATA_DIR / "MES_2026-06_10.xlsx"
UNIT_SRC = DATA_DIR / "item_info_202612010922.csv"
OUT = HERE / "plan_result_daily.csv"
START, END = "2026-06-01", "2026-10-11"
DROP_DUP = False
RESULT_DATE_BY_WORKORDER = True   # 규칙 9: 실적 날짜를 작업지시의 계획 날짜로

SHEET_PLAN = "생산계획(daily_production_plan)"
SHEET_RESULT = "생산결과(prod_result_order)"
SHEET_INFO = "품목정보(item_info)"

# 이상치 수정 (원본 파일은 그대로) : (품목, 날짜, 원래 값, 고친 값)
# 품목 코드가 들어가는 규칙은 회사 정보라 private_rules.json(공개 안 함)에서 읽음. 형식은 private_rules.example.json
_RULES_FILE = HERE / "private_rules.json"
RULES = json.loads(_RULES_FILE.read_text(encoding="utf-8")) if _RULES_FILE.exists() else {}
FIXES = [tuple(x) for x in RULES.get("fixes", [])]

APP_COLS = ["date", "item_cd", "item_name", "item_gb_name", "type",
            "plan_qty", "result_qty", "join_type"]


def load_mes(path: Path = SRC) -> dict:
    """새 MES를 읽어서 {'plan', 'result', 'info'}로 돌려줌. 이상치 수정까지 적용."""
    sheets = pd.read_excel(path, sheet_name=None,
                           dtype={"item_cd": str, "workorder_cd": str})
    plan = sheets[SHEET_PLAN].copy()
    result = sheets[SHEET_RESULT].copy()
    info = sheets[SHEET_INFO].copy()
    if DROP_DUP:
        plan = plan.drop_duplicates()
    day = pd.to_datetime(result["reg_dtm"]).dt.normalize()
    for cd, d, before, after in FIXES:
        hit = (result["item_cd"] == cd) & (day == d) & (result["actual_qty"] == before)
        if hit.sum() != 1:
            print(f"[주의] 이상치 수정 대상 {cd} {d} {before}: {int(hit.sum())}행")
        result.loc[hit, "actual_qty"] = after
    return {"plan": plan, "result": result, "info": info}


def load_units(path: Path = UNIT_SRC) -> pd.DataFrame:
    """단위·규격 표. 단위 글자 정리 (공백 제거 + 대문자)."""
    u = pd.read_csv(path, dtype={"item_cd": str})
    u["unit"] = u["unit"].astype("string").str.strip().str.upper()
    u["standard"] = u["standard"].astype("string").str.strip()
    return u[["item_cd", "unit", "standard"]]


def daily(df: pd.DataFrame, name: str) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["reg_dtm"]).dt.normalize()
    d = d[(d["date"] >= START) & (d["date"] <= END)]
    return d.groupby(["date", "item_cd"], as_index=False)["actual_qty"].sum().rename(
        columns={"actual_qty": name})


def result_on_plan_date(result: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """규칙 9: 실적의 reg_dtm을 그 작업지시를 계획한 시각으로 바꿔서 돌려줌 (원본은 그대로)."""
    r = result.copy()
    if not RESULT_DATE_BY_WORKORDER:
        return r
    plan_dtm = plan.drop_duplicates("workorder_cd").set_index("workorder_cd")["reg_dtm"]
    mapped = r["workorder_cd"].map(plan_dtm)
    if mapped.isna().any():
        print(f"[주의] 작업지시번호가 생산계획에 없는 실적 {int(mapped.isna().sum())}행 -> 등록 날짜 그대로")
    r["reg_dtm"] = mapped.fillna(r["reg_dtm"])
    return r


def build() -> pd.DataFrame:
    mes = load_mes()
    P = daily(mes["plan"], "plan_qty")
    R = daily(result_on_plan_date(mes["result"], mes["plan"]), "result_qty")

    df = P.merge(R, on=["date", "item_cd"], how="outer", indicator=True)
    df["join_type"] = df["_merge"].map(
        {"both": "both", "left_only": "plan_only", "right_only": "result_only"})
    df = df.drop(columns="_merge").fillna({"plan_qty": 0, "result_qty": 0})

    df = df.merge(mes["info"][["item_cd", "item_name", "item_gb_name", "type"]],
                  on="item_cd", how="left")
    df = df.merge(load_units(), on="item_cd", how="left")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df[APP_COLS + ["unit", "standard"]].sort_values(["date", "item_cd"])


if __name__ == "__main__":
    df = build()
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print("저장:", OUT.name, df.shape)
    print(df["join_type"].value_counts().to_string())
    print("단위(생산 품목):", df.groupby("type")["unit"].unique().to_dict())
