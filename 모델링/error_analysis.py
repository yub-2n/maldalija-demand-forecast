# -*- coding: utf-8 -*-
"""
품목군별 오차 분석 (모델링 A 마지막 항목)

실행: 이 파일이 있는 '모델링' 폴더에서  python error_analysis.py
      (먼저 run_baselines.py, lgbm_base.py, sarimax_croston.py를 돌려 results/preds_*.csv가 있어야 함)
결과 (results/, utf-8-sig)
  - error_by_group.csv     : 분류 6개 x 모델, horizon 1~4별 WAPE·Bias
  - error_by_itemclass.csv : 품목을 묶음(ABC 등급, 몰아서 만드는/계절/계획 고정/보통)으로 나눈 WAPE·Bias (horizon 1)
  - error_by_week.csv      : 주별 분류 합계 WAPE (어느 주에 많이 틀렸나, horizon 1)

ABC 등급: 완제품 품목별 실적 합(6/1~10/5 주)을 큰 순서로 쌓아 누적 80%까지 A, 95%까지 B, 나머지 C
"""
from __future__ import annotations

import warnings

import pandas as pd

from evaluate import ITEM_FLAGS, RESULTS, bias, load_panel, wape

warnings.filterwarnings("ignore")

GROUP_MODELS = {"기존 계획": "plan_-_group", "지난주 실적": "naive_last_-_group",
                "4주 평균": "baseline_ma4_-_group", "lgbm_base": "lgbm_base_A_group",
                "lgbm_purchase(참고)": "lgbm_purchase_B_group", "sarimax": "sarimax_-_group",
                # 모델링 B (12/2): lgbm_base_ach.py, tune_optuna.py
                "lgbm_base_ach1_min8": "lgbm_base_ach1_min8_A_group",
                "lgbm_base_ach1_min8_opt": "lgbm_base_ach1_min8_opt_A_group",
                "ens_opt_sar": "ens_opt_sar_A_group"}
ITEM_MODELS = {"기존 계획": "plan_-_item", "지난주 실적": "naive_last_-_item",
               "lgbm_base": "lgbm_base_A_item", "croston_sba": "croston_sba_-_item",
               "lgbm_base_ach1_min8_opt": "lgbm_base_ach1_min8_opt_A_item"}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"preds_{name}.csv", dtype={"key": str},
                       parse_dates=["week_start", "origin"], encoding="utf-8-sig")


def by_group() -> pd.DataFrame:
    rows = []
    for label, f in GROUP_MODELS.items():
        p = read(f)
        for (k, h), d in p.groupby(["key", "horizon"]):
            rows.append({"model": label, "group": k, "horizon": h, "wape": wape(d["actual"], d["pred"]),
                         "bias": bias(d["actual"], d["pred"]), "actual_sum": d["actual"].sum()})
    return pd.DataFrame(rows)


def item_classes() -> pd.DataFrame:
    item = load_panel("item")
    tot = item.groupby("key")["result_qty"].sum().sort_values(ascending=False)
    cum = tot.cumsum() / tot.sum()
    abc = pd.Series("C", index=tot.index)
    abc[cum <= 0.95] = "B"
    abc[cum <= 0.80] = "A"
    abc.iloc[0] = "A"
    flags = pd.read_csv(ITEM_FLAGS, dtype={"item_cd": str}, encoding="utf-8-sig").set_index("item_cd")
    kind = pd.Series("보통", index=tot.index)
    for col, name in (("plan_fixed_item", "계획 100 고정"), ("seasonal_item", "계절"), ("batch_item", "몰아서 만드는")):
        hit = flags.index[flags[col] == 1]
        kind[kind.index.isin(hit)] = name
    return pd.DataFrame({"abc": abc, "kind": kind})


def by_itemclass() -> pd.DataFrame:
    cls = item_classes()
    rows = []
    for label, f in ITEM_MODELS.items():
        p = read(f)
        p = p[p["horizon"] == 1].join(cls, on="key")
        for col in ("abc", "kind"):
            for v, d in p.groupby(col):
                rows.append({"model": label, "by": col, "class": v, "n_items": d["key"].nunique(),
                             "wape": wape(d["actual"], d["pred"]), "bias": bias(d["actual"], d["pred"]),
                             "actual_share": d["actual"].sum() / p["actual"].sum()})
    return pd.DataFrame(rows)


def by_week() -> pd.DataFrame:
    rows = []
    for label, f in GROUP_MODELS.items():
        p = read(f)
        p = p[p["horizon"] == 1]
        for w, d in p.groupby("week_start"):
            rows.append({"model": label, "week_start": w.strftime("%Y-%m-%d"),
                         "wape": wape(d["actual"], d["pred"]), "actual_sum": d["actual"].sum()})
    return pd.DataFrame(rows)


def main():
    g, c, w = by_group(), by_itemclass(), by_week()
    g.to_csv(RESULTS / "error_by_group.csv", index=False, encoding="utf-8-sig")
    c.to_csv(RESULTS / "error_by_itemclass.csv", index=False, encoding="utf-8-sig")
    w.to_csv(RESULTS / "error_by_week.csv", index=False, encoding="utf-8-sig")

    print("[분류별 WAPE, 1주 앞]")
    print(g[g["horizon"] == 1].pivot(index="group", columns="model", values="wape").round(3).to_string())
    print("\n[분류별 Bias, 1주 앞]")
    print(g[g["horizon"] == 1].pivot(index="group", columns="model", values="bias").round(3).to_string())
    print("\n[분류별 WAPE, 4주 앞]")
    print(g[g["horizon"] == 4].pivot(index="group", columns="model", values="wape").round(3).to_string())
    print("\n[품목 묶음별 WAPE, 1주 앞]")
    print(c.pivot_table(index=["by", "class"], columns="model", values="wape").round(3).to_string())
    print(c[c["model"] == "기존 계획"][["by", "class", "n_items", "actual_share"]].round(3).to_string(index=False))
    print("\n[주별 WAPE, 1주 앞]")
    print(w.pivot(index="week_start", columns="model", values="wape").round(3).to_string())


if __name__ == "__main__":
    main()
