# -*- coding: utf-8 -*-
"""현장 화면용 숫자: 주간 현장(요일별 누적/6/1부터 누적), 히트맵 상세, 설비 현황(예시).

- 12/4 팀 결정: 현장은 실적을 **수기로 입력**해서 실시간·시간별 추적이 안 됨 → 현장 화면은 **주 단위**.
  매주 월요일에 지난주까지 기록이 반영되고, 고른 주는 "지금까지 기록된 날"만 누적해서 보여 줌 (주가 덜 찼으면 덜 찬 대로)
- 실제 데이터: ../../전처리/plan_result_workorder.csv (작업지시 1건 = 1줄, 완제품만 씀)
  · 작업지시 계획 날짜 = 그날 (12/1 규칙 9: 실적 날짜 = 작업지시 계획 날짜) → plan_result_daily.csv와 숫자가 같음
- 설비 현황·설비맵: MES에 설비 칸이 없어서 **UI 시연용 예시 데이터** (12/4 팀 결정). 실제 공장의 설비가 아님
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

import core

STATUS_KO = {"same_day": "그날 생산", "late_1d": "하루 늦게", "late_2d": "이틀 늦게", "no_result": "실적 없음"}
WEEKDAYS = "월화수목금토"


def _r(x) -> int:
    return int(round(float(x))) if pd.notna(x) else 0


def _pct(a: float, b: float):
    return None if not b else round(a / b * 100, 1)


@lru_cache
def workorders() -> pd.DataFrame:
    """완제품 작업지시, 분석 기간 안 (계획 날짜 기준)."""
    if not core.WORKORDER.exists():
        return pd.DataFrame()
    w = pd.read_csv(core.WORKORDER, dtype={"item_cd": str, "workorder_cd": str}, encoding="utf-8-sig")
    w = w[w["type"] == "FERT"].copy()
    w["plan_date"] = pd.to_datetime(w["plan_date"])
    w = w[(w["plan_date"] >= core.contract.ANALYSIS_START) & (w["plan_date"] <= core.contract.ANALYSIS_END)]
    w["group"] = w["item_gb_name"].map(core.to_group)
    w["week_start"] = w["plan_date"] - pd.to_timedelta(w["plan_date"].dt.day_of_week, unit="D")
    w["plan_qty"] = w["plan_qty"].fillna(0)
    w["result_qty"] = w["result_qty"].fillna(0)
    return w


def _wo_rows(w: pd.DataFrame) -> list:
    out = []
    for r in w.sort_values(["plan_qty", "result_qty"], ascending=False).itertuples():
        out.append({"key": r.workorder_cd, "workorder": r.workorder_cd, "item": r.item_cd, "name": r.item_name,
                    "group": r.group, "date": f"{r.plan_date:%m.%d}({WEEKDAYS[r.plan_date.day_of_week] if r.plan_date.day_of_week < 6 else '일'})",
                    "plan": _r(r.plan_qty), "result": _r(r.result_qty),
                    "remain": max(_r(r.plan_qty) - _r(r.result_qty), 0), "rate": _pct(r.result_qty, r.plan_qty),
                    "status": r.status, "status_ko": STATUS_KO.get(r.status, r.status), **core.flags(r.item_cd)})
    return out


def _sum(w: pd.DataFrame) -> dict:
    p, a = float(w["plan_qty"].sum()), float(w["result_qty"].sum())
    return {"plan": _r(p), "result": _r(a), "rate": _pct(a, p), "n": int(len(w)),
            "n_late": int(w["status"].isin(["late_1d", "late_2d"]).sum()), "n_none": int((w["status"] == "no_result").sum())}


def _by_group(w: pd.DataFrame) -> list:
    rows = []
    for g in [x for x in core.GROUP_ORDER if x in set(w["group"])]:
        rows.append({"key": g, "name": g, "group": g, **_sum(w[w["group"] == g])})
    return rows


def weeks() -> dict:
    """고를 수 있는 주. 기본 = 기록이 있는 가장 최근 주 (매주 월요일에 새 데이터가 들어오면 바뀜)."""
    w = workorders()
    if w.empty:
        return {"available": False}
    wk = sorted(w["week_start"].dt.strftime("%Y-%m-%d").unique())
    return {"available": True, "weeks": wk, "last_week": wk[-1], "data_end": f"{w['plan_date'].max():%Y-%m-%d}"}


def week_view(week: str) -> dict:
    """주간 현장: 그 주 '지금까지 기록된 날' 누적 + 6/1부터 그 주까지 누적."""
    w = workorders()
    if w.empty:
        return {"available": False}
    s = pd.Timestamp(week)
    x = w[w["week_start"] == s]
    end = s + pd.Timedelta(days=5)
    recorded = x["plan_date"].max() if len(x) else None
    data_end = w["plan_date"].max()
    # 요일별 누적 (월~토). 아직 기록이 없는 날(데이터 끝 뒤)은 None → 그래프에서 선이 끊김
    days, cp, ca = [], 0.0, 0.0
    for i in range(6):
        d = s + pd.Timedelta(days=i)
        y = x[x["plan_date"] == d]
        future = d > data_end
        if not future:
            cp += float(y["plan_qty"].sum())
            ca += float(y["result_qty"].sum())
        days.append({"day": f"{WEEKDAYS[i]}", "date": f"{d:%m.%d}", "plan": None if future else _r(y["plan_qty"].sum()),
                     "result": None if future else _r(y["result_qty"].sum()), "cum_plan": None if future else _r(cp),
                     "cum_result": None if future else _r(ca), "n": int(len(y))})
    upto = w[w["plan_date"] <= end]
    rows = _wo_rows(x)
    return {"available": True, "week": f"{s:%Y-%m-%d}", "label": f"{s:%m.%d}~{end:%m.%d}",
            "complete": bool(end <= data_end),   # 토요일까지 기록이 다 들어온 주인지
            "recorded_until": None if recorded is None else f"{recorded:%m.%d}({WEEKDAYS[recorded.day_of_week] if recorded.day_of_week < 6 else '일'})",
            "next_update": f"{s + pd.Timedelta(days=7):%m.%d}(월)",
            **_sum(x), "days": days, "groups": _by_group(x), "workorders": rows, "top5": rows[:5],
            "issues": [r for r in rows if r["status"] != "same_day"],
            "since": {"from": f"{core.contract.ANALYSIS_START:%m.%d}", "to": f"{min(end, data_end):%m.%d}", **_sum(upto),
                      "n_weeks": int(upto["week_start"].nunique())},
            "equipment": equipment_demo(week)}


def heat_detail(group: str, week_label: str) -> dict:
    """계획 점검 히트맵 칸(분류 × 주)을 눌렀을 때. week_label은 화면의 'MM.DD'."""
    w = workorders()
    if w.empty:
        return {"available": False}
    hit = sorted(x for x in w["week_start"].unique() if f"{pd.Timestamp(x):%m.%d}" == week_label)   # 12/16: 해를 넘겨도 맞게
    s = pd.Timestamp(hit[-1]) if hit else pd.Timestamp(f"{core.next_week().year}-{week_label.replace('.', '-')}")
    x = w[w["week_start"] == s]
    if group != "전체":
        x = x[x["group"] == group]
    items = []
    for k, d in x.groupby("item_cd"):
        items.append({"key": k, "name": str(d["item_name"].iloc[0]), "group": str(d["group"].iloc[0]),
                      "plan": _r(d["plan_qty"].sum()), "result": _r(d["result_qty"].sum()),
                      "rate": _pct(d["result_qty"].sum(), d["plan_qty"].sum()), **core.flags(k)})
    items.sort(key=lambda r: -max(r["plan"], r["result"]))
    return {"available": True, "group": group, "week": f"{s:%Y-%m-%d}", "label": f"{s:%m.%d}~{s + pd.Timedelta(days=5):%m.%d}",
            **_sum(x), "items": items, "issues": _wo_rows(x[x["status"] != "same_day"])}


# ---------- 설비 현황·설비맵: UI 시연용 예시 데이터 (실제 설비 아님) ----------
EQUIP = [   # (코드, 이름, 구역) — 면·떡 공장에 흔한 설비 종류를 빌린 예시. 실제 공장의 설비 목록이 아님
    ("EQ-01", "반죽기 1호", "반죽"), ("EQ-02", "반죽기 2호", "반죽"),
    ("EQ-03", "제면기 1호", "제면/성형"), ("EQ-04", "제면기 2호", "제면/성형"), ("EQ-05", "떡 성형기 1호", "제면/성형"),
    ("EQ-06", "증숙기 1호", "증숙/냉각"), ("EQ-07", "냉각 컨베이어", "증숙/냉각"),
    ("EQ-08", "포장기 1호", "포장"), ("EQ-09", "포장기 2호", "포장"), ("EQ-10", "금속검출기", "검사"),
]
ZONES = ["원재료 창고", "반죽", "제면/성형", "증숙/냉각", "포장", "검사", "완제품 창고"]


def equipment_demo(week: str) -> dict:
    """주 시작일을 시드로 쓰는 예시 값 (같은 주면 늘 같은 값). 상태 = 그 주 마지막 기록 기준, 가동률 = 주 평균이라고 가정한 예시."""
    rng = np.random.default_rng(int(pd.Timestamp(week).strftime("%Y%m%d")))
    rows = []
    for code, name, zone in EQUIP:
        u = rng.random()
        status = "가동" if u < 0.7 else "대기" if u < 0.88 else "점검" if u < 0.96 else "정지"
        util = round(float(rng.uniform(62, 96) if status == "가동" else rng.uniform(10, 55) if status == "대기" else rng.uniform(0, 8)), 1)
        rows.append({"key": code, "code": code, "name": name, "zone": zone, "status": status, "util": util})
    return {"demo": True, "rows": rows, "zones": ZONES, "avg_util": round(float(np.mean([r["util"] for r in rows])), 1),
            "n_run": sum(r["status"] == "가동" for r in rows), "n": len(rows)}
