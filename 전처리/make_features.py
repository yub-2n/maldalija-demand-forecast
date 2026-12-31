"""4단계 features_weekly.csv, 5단계 item_flags.csv 만들기.

실행: python make_features.py   (join_plan_result.py 다음에 실행)

입력
- plan_result_daily.csv (1단계 결과)
- group_map.csv
- ../외부데이터/정리본/ext_merged_weekly.csv
- ../제공데이터셋/MES_2026-06_10.xlsx (원료 시트)
- ../제공데이터셋/완제품_포장재_대응표.csv

출력 (utf-8-sig)
- features_weekly.csv : 주 x (분류 6개 / 완제품 품목) 1줄
- item_flags.csv      : 완제품 품목 1줄

규칙 (CLAUDE.md 2번·4번, 12/1 팀 결정)
- 완제품(FERT)만, 분석 기간 2026-06-01 ~ 2026-10-11, 주는 월요일 시작
- 날씨(기온·강수·습도·평년차이)와 환율은 넣지 않음
- 폭염·호우 특보도 뺌 (12/1 팀 확인, INCLUDE_WARNING = False). 다시 넣게 되면 지난주 값(_lag1)
- 달력(공휴일 수, 공장 쉰 날 수, 추석 주)은 그 주 값
- 검색량은 지난주 값(_lag1), 빈칸은 앞 값으로 채움(ffill)
- 쌀값은 넣지 않음 (팀 결정, 12/1 팀 확인)
- 생산 이력(12/1 추가): result_lag1(지난주 실적), result_lag2(지지난주 실적),
  result_ma4_lag1(지난주까지 최근 4주 실적 평균, 4주가 안 되면 있는 주만 평균). 그 주 실적은 안 씀
- 원료 구매는 purchase_ 칸, 지난주까지 값만 (지난주 _lag1, 지지난주 _lag2 둘 다 유지, 12/1 팀 확인)
  * 원료는 임의 데이터: 실제 투입량을 주별로 합쳐 전 주 발주로 가정해 만든 값
    (구매 합계와 다음 주 필요량 상관 0.96, 포장재 x 주 비율 중앙값 약 1.10배, 615쌍).
    점수가 크게 오를 수 있으니 모델은 purchase_ 칸을 넣은 버전 / 뺀 버전 둘 다 낸다
- plan_qty는 이겨야 할 기준이라 피처로 쓰지 않음 (비교용으로만 남김)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

START = pd.Timestamp("2026-06-01")
END = pd.Timestamp("2026-10-11")
CHUSEOK_WEEK = pd.Timestamp("2026-09-21")

# 품목 코드가 들어가는 규칙은 회사 정보라 private_rules.json(공개 안 함)에서 읽음. 형식은 private_rules.example.json
_RULES_FILE = HERE / "private_rules.json"
RULES = json.loads(_RULES_FILE.read_text(encoding="utf-8")) if _RULES_FILE.exists() else {}
SEASONAL_ITEMS = RULES.get("seasonal_items", [])
PLAN_FIXED_ITEMS = RULES.get("plan_fixed_items", [])
# batch_item 기준 B (12/1 팀 결정): 처음 만든 주 ~ 마지막 만든 주 사이에서
# 만든 주의 비율이 이 값보다 작으면 1
BATCH_RATIO = 0.5

SEARCH_COLS = [
    "search_naengmyeon",
    "search_jjolmyeon",
    "search_tteokbokki",
    "search_sujebi",
    "search_tteokguk",
]
# 분류마다 맞는 검색어 1개 (떡류는 맞는 검색어가 없어서 빈칸)
SEARCH_MATCH = {
    "면류": "search_naengmyeon",
    "냉쫄면류": "search_jjolmyeon",
    "떡볶이": "search_tteokbokki",
    "수제비": "search_sujebi",
    "떡국떡": "search_tteokguk",
}
# 폭염·호우 특보: 12/1 팀 확인 -> 날씨와 같이 뺀다 (False)
INCLUDE_WARNING = False
WARNING_COLS = ["heat_warn_days", "heat_alert_days", "heat_max_level", "rain_warn_days", "rain_max_level"]


def week_of(s: pd.Series) -> pd.Series:
    return s - pd.to_timedelta(s.dt.day_of_week, unit="D")


def load_daily() -> pd.DataFrame:
    d = pd.read_csv(HERE / "plan_result_daily.csv", dtype={"item_cd": str}, parse_dates=["date"])
    d = d[(d["date"] >= START) & (d["date"] <= END) & (d["type"] == "FERT")].copy()
    g = pd.read_csv(HERE / "group_map.csv")
    d = d.merge(g[["item_gb_name", "group"]], on="item_gb_name", how="left")
    d["group"] = d["group"].fillna("기타")
    d["week_start"] = week_of(d["date"])
    return d


def load_purchase_weekly() -> pd.DataFrame:
    x = pd.ExcelFile(ROOT / "제공데이터셋" / "MES_2026-06_10.xlsx")
    p = x.parse("원료(purchase_info)", dtype={"item_cd": str})
    p["date"] = pd.to_datetime(p["reg_dtm"]).dt.normalize()
    p["week_start"] = week_of(p["date"])
    p = p.rename(columns={"item_cd": "material_cd"})
    return p.groupby(["material_cd", "week_start"], as_index=False)["actual_qty"].sum()


def main_material(items: pd.DataFrame) -> pd.DataFrame:
    """품목마다 겉포장지 1개를 고른다 (qty_per_unit이 가장 작은 포장재 = 박스 1개에 들어가는 개수).

    속포장지까지 다 더하면 같은 박스를 두 번 세게 돼서 1개만 쓴다.
    """
    bom = pd.read_csv(
        ROOT / "제공데이터셋" / "완제품_포장재_대응표.csv",
        dtype={"item_cd": str, "material_cd": str},
    )
    b = bom[(bom["material_type"] == "VERP") & bom["item_cd"].isin(items["item_cd"])]
    b = b.sort_values(["item_cd", "qty_per_unit", "material_cd"])
    m = b.groupby("item_cd", as_index=False).first()[["item_cd", "material_cd", "qty_per_unit"]]
    m = m.merge(items[["item_cd", "group"]], on="item_cd", how="left")
    n_share = m.groupby("material_cd")["item_cd"].transform("nunique")
    m["purchase_shared"] = (n_share > 1).astype(int)
    return m


def add_lag(base: pd.DataFrame, src: pd.DataFrame, keys: list[str], cols: list[str], lag: int) -> pd.DataFrame:
    s = src[keys + ["week_start"] + cols].copy()
    s["week_start"] = s["week_start"] + pd.Timedelta(weeks=lag)
    s = s.rename(columns={c: f"{c}_lag{lag}" for c in cols})
    return base.merge(s, on=keys + ["week_start"], how="left")


def build_features(d: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    weeks = pd.date_range(START, END, freq="W-MON")
    weeks = weeks[weeks <= END]

    # 정답(result_qty)과 비교용 계획(plan_qty)
    def target(level: str, key_col: str, keys: pd.DataFrame) -> pd.DataFrame:
        grid = keys.merge(pd.DataFrame({"week_start": weeks}), how="cross")
        agg = d.groupby([key_col, "week_start"], as_index=False)[["result_qty", "plan_qty"]].sum()
        out = grid.merge(agg, on=[key_col, "week_start"], how="left")
        out[["result_qty", "plan_qty"]] = out[["result_qty", "plan_qty"]].fillna(0.0)
        out.insert(0, "level", level)
        return out

    gkeys = pd.DataFrame({"group": sorted(d["group"].unique())})
    gkeys["name"] = gkeys["group"]
    g = target("group", "group", gkeys)
    g["key"] = g["group"]

    ikeys = items[["item_cd", "item_name", "group"]].rename(columns={"item_name": "name"})
    it = target("item", "item_cd", ikeys)
    it["key"] = it["item_cd"]

    # 원료: 겉포장지 구매량 / 박스당 개수 = 박스 몇 개 분량
    pw = load_purchase_weekly()
    mm = main_material(items)
    # 품목 줄: 그 품목의 박스당 개수로 환산 (같이 쓰는 포장재면 합계 그대로, purchase_shared=1)
    ip = mm.merge(pw, on="material_cd", how="inner")
    ip["purchase_box"] = ip["actual_qty"] / ip["qty_per_unit"]
    ip = ip[["item_cd", "week_start", "purchase_box"]]
    # 분류 줄: 포장재 1개는 1번만 센다 (같이 쓰는 품목들의 박스당 개수 평균으로 환산)
    gm = mm.groupby(["group", "material_cd"], as_index=False)["qty_per_unit"].mean()
    gp = gm.merge(pw, on="material_cd", how="inner")
    gp["purchase_box"] = gp["actual_qty"] / gp["qty_per_unit"]
    gp = gp.groupby(["group", "week_start"], as_index=False)["purchase_box"].sum()

    for lag in (1, 2):
        g = add_lag(g, gp, ["group"], ["purchase_box"], lag)
        it = add_lag(it, ip, ["item_cd"], ["purchase_box"], lag)
    # 구매 기록이 시작된 뒤(6/1 주~)에 구매가 없던 주는 0, 그 전은 빈칸
    first_pw = pw["week_start"].min()
    for df in (g, it):
        for lag in (1, 2):
            c = f"purchase_box_lag{lag}"
            known = df["week_start"] - pd.Timedelta(weeks=lag) >= first_pw
            df.loc[known, c] = df.loc[known, c].fillna(0.0)
    g["purchase_shared"] = 0
    it = it.merge(mm[["item_cd", "purchase_shared"]], on="item_cd", how="left")

    out = pd.concat([g, it], ignore_index=True, sort=False)

    # 생산 이력: 같은 분류/품목 안에서 주 순서대로 한 주·두 주 밀기 (그 주 실적은 안 씀)
    out = out.sort_values(["level", "key", "week_start"]).reset_index(drop=True)
    past = out.groupby(["level", "key"])["result_qty"]
    out["result_lag1"] = past.shift(1)
    out["result_lag2"] = past.shift(2)
    out["result_ma4_lag1"] = past.transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean()).round(1)

    # 외부 데이터
    ext = pd.read_csv(ROOT / "외부데이터" / "정리본" / "ext_merged_weekly.csv", parse_dates=["week_start"])
    ext = ext.sort_values("week_start")
    ext[SEARCH_COLS] = ext[SEARCH_COLS].ffill()
    cal = ext[["week_start", "n_holiday", "n_factory_off"]]
    out = out.merge(cal, on="week_start", how="left")
    out["is_chuseok_week"] = (out["week_start"] == CHUSEOK_WEEK).astype(int)
    out["week_of_year"] = out["week_start"].dt.isocalendar().week.astype(int)
    out["month"] = out["week_start"].dt.month

    lag_cols = SEARCH_COLS + (WARNING_COLS if INCLUDE_WARNING else [])
    lagged = ext[["week_start"] + lag_cols].copy()
    lagged["week_start"] = lagged["week_start"] + pd.Timedelta(weeks=1)
    lagged = lagged.rename(columns={c: f"{c}_lag1" for c in lag_cols})
    out = out.merge(lagged, on="week_start", how="left")
    out["search_match_lag1"] = np.nan
    for grp, col in SEARCH_MATCH.items():
        mask = out["group"] == grp
        out.loc[mask, "search_match_lag1"] = out.loc[mask, f"{col}_lag1"]

    cols = (
        ["level", "key", "name", "group", "week_start", "result_qty", "plan_qty",
         "n_holiday", "n_factory_off", "is_chuseok_week", "week_of_year", "month",
         "result_lag1", "result_lag2", "result_ma4_lag1"]
        + [f"{c}_lag1" for c in SEARCH_COLS]
        + ["search_match_lag1"]
        + ([f"{c}_lag1" for c in WARNING_COLS] if INCLUDE_WARNING else [])
        + ["purchase_box_lag1", "purchase_box_lag2", "purchase_shared"]
    )
    out = out[cols].sort_values(["level", "key", "week_start"]).reset_index(drop=True)
    out["week_start"] = out["week_start"].dt.strftime("%Y-%m-%d")
    for c in ["purchase_box_lag1", "purchase_box_lag2"]:
        out[c] = out[c].round(1)
    return out


def build_flags(d: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    made = d[d["result_qty"] > 0]
    s = made.groupby("item_cd").agg(
        n_prod_weeks=("week_start", "nunique"),
        first_prod_week=("week_start", "min"),
        last_prod_week=("week_start", "max"),
    ).reset_index()
    s["span_weeks"] = (s["last_prod_week"] - s["first_prod_week"]).dt.days // 7 + 1
    s["prod_week_ratio"] = (s["n_prod_weeks"] / s["span_weeks"]).round(2)

    f = items[["item_cd", "item_name", "group"]].merge(s, on="item_cd", how="left")
    f["n_prod_weeks"] = f["n_prod_weeks"].fillna(0).astype(int)
    f["span_weeks"] = f["span_weeks"].fillna(0).astype(int)
    f["batch_item"] = (f["prod_week_ratio"] < BATCH_RATIO).astype(int)
    f["seasonal_item"] = f["item_cd"].isin(SEASONAL_ITEMS).astype(int)
    f["plan_fixed_item"] = f["item_cd"].isin(PLAN_FIXED_ITEMS).astype(int)
    for c in ["first_prod_week", "last_prod_week"]:
        f[c] = f[c].dt.strftime("%Y-%m-%d")
    cols = ["item_cd", "item_name", "group", "batch_item", "seasonal_item", "plan_fixed_item",
            "n_prod_weeks", "first_prod_week", "last_prod_week", "span_weeks", "prod_week_ratio"]
    return f[cols].sort_values("item_cd").reset_index(drop=True)


def main() -> None:
    d = load_daily()
    items = (
        d.sort_values("date")
        .groupby("item_cd", as_index=False)
        .last()[["item_cd", "item_name", "group"]]
    )

    feat = build_features(d, items)
    flags = build_flags(d, items)
    feat.to_csv(HERE / "features_weekly.csv", index=False, encoding="utf-8-sig")
    flags.to_csv(HERE / "item_flags.csv", index=False, encoding="utf-8-sig")

    print("features_weekly.csv:", len(feat), "rows,", feat["week_start"].nunique(), "weeks")
    print(feat["level"].value_counts().to_string())
    print("item_flags.csv:", len(flags), "items")
    print("batch_item:", int(flags["batch_item"].sum()),
          "seasonal_item:", int(flags["seasonal_item"].sum()),
          "plan_fixed_item:", int(flags["plan_fixed_item"].sum()))


if __name__ == "__main__":
    main()
