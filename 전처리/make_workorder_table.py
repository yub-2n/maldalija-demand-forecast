# -*- coding: utf-8 -*-
"""
작업지시번호 기준 계획-실적 표 만들기 (팀 문서 6번 표 '계획·실적 잇는 방법' = ③ 둘 다)

실행: 이 파일이 있는 '전처리' 폴더에서  python make_workorder_table.py
입력: join_plan_result.py와 같음 (새 MES + 단위표). 이상치 수정도 같은 규칙을 씀
출력 (같은 폴더, utf-8-sig)
  - plan_result_workorder.csv : 작업지시 1건 = 1줄
  - workorder_join_compare.csv : 날짜 조인 vs 작업지시 조인 비교표

규칙
 - 분석 기간은 '계획 날짜'가 2026-06-01 ~ 2026-10-11 인 작업지시
 - 한 작업지시에 실적이 여러 줄이면 수량은 합계, 날짜는 처음/마지막을 따로 둠 (3건)
 - lag_days = 첫 실적 날짜 - 계획 날짜 (0 = 같은 날, 1 = 다음 날, 2 = 이틀 뒤)
 - 실적이 없는 작업지시는 result_qty = 0, status = no_result (생산 안 함, 회사 확인)
 - plan_result_daily.csv(앱이 읽는 날짜 표)는 건드리지 않음
 - (12/1) 날짜 표도 실적 날짜를 작업지시 계획 날짜로 묶음 (join_plan_result.py 규칙 9). 그래서 비교표의 '날짜 조인'은 작업지시 계획 날짜 기준
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from join_plan_result import END, START, load_mes, load_units

HERE = Path(__file__).resolve().parent
OUT = HERE / "plan_result_workorder.csv"
OUT_CMP = HERE / "workorder_join_compare.csv"
GROUP_MAP = HERE / "group_map.csv"

STATUS = {0: "same_day", 1: "late_1d", 2: "late_2d"}


def build() -> pd.DataFrame:
    mes = load_mes()
    plan, result, info = mes["plan"], mes["result"], mes["info"]

    p = plan.rename(columns={"reg_dtm": "plan_dtm", "actual_qty": "plan_qty"})
    p["plan_date"] = pd.to_datetime(p["plan_dtm"]).dt.normalize()

    r = result.copy()
    r["result_date"] = pd.to_datetime(r["reg_dtm"]).dt.normalize()
    r = r.groupby("workorder_cd").agg(
        result_qty=("actual_qty", "sum"),
        result_date_first=("result_date", "min"),
        result_date_last=("result_date", "max"),
        n_results=("actual_qty", "size"),
    ).reset_index()

    wo = p.merge(r, on="workorder_cd", how="left")
    wo = wo[(wo["plan_date"] >= START) & (wo["plan_date"] <= END)].copy()
    wo["has_result"] = wo["n_results"].notna()
    wo["result_qty"] = wo["result_qty"].fillna(0)
    wo["n_results"] = wo["n_results"].fillna(0).astype(int)
    wo["lag_days"] = (wo["result_date_first"] - wo["plan_date"]).dt.days
    wo["status"] = wo["lag_days"].map(STATUS)
    wo.loc[~wo["has_result"], "status"] = "no_result"
    wo.loc[wo["has_result"] & wo["status"].isna(), "status"] = "late_3d_plus"
    wo["result_after_end"] = wo["result_date_last"] > pd.Timestamp(END)

    gm = pd.read_csv(GROUP_MAP, encoding="utf-8-sig").set_index("item_gb_name")["group"]
    wo = wo.merge(info[["item_cd", "item_name", "item_gb_name", "type"]], on="item_cd", how="left")
    wo["group"] = wo["item_gb_name"].map(gm).fillna("기타")
    wo = wo.merge(load_units(), on="item_cd", how="left")

    for c in ["plan_date", "result_date_first", "result_date_last"]:
        wo[c] = wo[c].dt.strftime("%Y-%m-%d")
    cols = ["workorder_cd", "item_cd", "item_name", "item_gb_name", "group", "type",
            "unit", "standard", "plan_dtm", "plan_date", "plan_qty",
            "result_date_first", "result_date_last", "result_qty", "n_results",
            "lag_days", "status", "result_after_end"]
    return wo[cols].sort_values(["plan_date", "item_cd", "workorder_cd"]).reset_index(drop=True)


def within10(plan_qty: pd.Series, result_qty: pd.Series) -> float:
    """실적이 계획의 ±10% 안에 든 비율 (계획 0인 줄은 실적도 0이어야 맞음)."""
    ok = (result_qty - plan_qty).abs() <= 0.1 * plan_qty
    ok = ok.where(plan_qty > 0, result_qty == 0)
    return float(ok.mean())


def compare(wo: pd.DataFrame) -> pd.DataFrame:
    """날짜 조인(plan_result_daily.csv)과 작업지시 조인 비교."""
    daily = pd.read_csv(HERE / "plan_result_daily.csv", dtype={"item_cd": str}, encoding="utf-8-sig")
    rows = []
    for scope, d, w in [("완제품", daily[daily["type"] == "FERT"], wo[wo["type"] == "FERT"]),
                        ("전체(완제품+반제품)", daily, wo)]:
        if scope == "완제품":
            acc = lambda a, b: round(within10(a, b), 3)  # noqa: E731
        else:  # 반제품은 계획(배치)과 실적(KG) 단위가 달라 ±10% 비교가 의미 없음
            acc = lambda a, b: "해당 없음 (반제품 단위 차이)"  # noqa: E731
        late = w[w["status"].isin(["late_1d", "late_2d", "late_3d_plus"])]
        rows += [
            {"scope": scope, "item": "날짜 조인: 줄 수 (품목x날짜)", "value": len(d)},
            {"scope": scope, "item": "날짜 조인: both / plan_only / result_only",
             "value": "{} / {} / {}".format(*[int((d["join_type"] == k).sum()) for k in ["both", "plan_only", "result_only"]])},
            {"scope": scope, "item": "날짜 조인: 실적이 계획 ±10% 안 비율", "value": acc(d["plan_qty"], d["result_qty"])},
            {"scope": scope, "item": "작업지시 조인: 작업지시 수", "value": len(w)},
            {"scope": scope, "item": "작업지시 조인: 같은 날 / 1일 늦음 / 2일 늦음 / 실적 없음",
             "value": "{} / {} / {} / {}".format(*[int((w["status"] == k).sum()) for k in ["same_day", "late_1d", "late_2d", "no_result"]])},
            {"scope": scope, "item": "작업지시 조인: 늦게 만든 작업지시의 실적 합 (예전 등록 날짜 기준에서는 다른 날로 잡혔음)",
             "value": round(float(late["result_qty"].sum()), 1)},
            {"scope": scope, "item": "작업지시 조인: 실적이 계획 ±10% 안 비율 (실적 없음 포함)",
             "value": acc(w["plan_qty"], w["result_qty"])},
            {"scope": scope, "item": "작업지시 조인: 실적이 계획 ±10% 안 비율 (실적 있는 작업지시만)",
             "value": acc(w.loc[w["n_results"] > 0, "plan_qty"], w.loc[w["n_results"] > 0, "result_qty"])},
        ]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    wo = build()
    wo.to_csv(OUT, index=False, encoding="utf-8-sig")
    print("저장:", OUT.name, wo.shape)
    print(wo["status"].value_counts().to_string())
    multi = wo[wo["n_results"] > 1]
    print("실적이 2줄 이상인 작업지시:", len(multi), multi["workorder_cd"].tolist())
    print("분석 기간 뒤(10/12~)에 실적이 나온 작업지시:", int(wo["result_after_end"].sum()))

    cmp_df = compare(wo)
    cmp_df.to_csv(OUT_CMP, index=False, encoding="utf-8-sig")
    print("\n저장:", OUT_CMP.name)
    print(cmp_df.to_string(index=False))
