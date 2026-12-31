# -*- coding: utf-8 -*-
"""
LightGBM + 계획 달성률 피처 (모델링 B)

실행: 이 파일이 있는 '모델링' 폴더에서
    python lgbm_base_ach.py            # 분류 단위만
    python lgbm_base_ach.py --item     # 분류 + 품목 단위
    python lgbm_base_ach.py --only=lgbm_base_ach_min8   # 변형 하나만
결과: results/experiments.csv에 줄 추가, results/preds_lgbm_base_ach*.csv

모델 설명
  - lgbm_base.py의 make_lgbm()을 그대로 씀 (h별 직접 예측, log 목표, L1, 잎 4, key 범주형).
    피처만 다르게 해서 lgbm_base(세트 A)와 바로 비교할 수 있게 함
  - 새 피처 (12/2 팀 합의, handoff_modeling_b.md 3번)
      plan_ach_lag1      : 지난주 실적 / 지난주 계획 (계획 0이면 빈 값)
      plan_ach_ma4_lag1  : 지난주까지 4주 실적 합 / 4주 계획 합
      plan_err_lag1      : 지난주 실적 - 지난주 계획
      plan_lag1          : 지난주 계획 자체 (변형 _plan에만 넣음)
    -> 이름에 _lag가 있어서 direct_split()이 2~4주 앞에 맞게 밀어 줌
  - 이번 주 plan_qty는 피처로 쓰지 않음 (12/1 팀 결정). feature_sets()가 plan_qty를 이미 빼 줌
  - 계획 100 고정 품목(item_flags.csv plan_fixed_item == 1)은 품목 줄에서 달성률을 빈 값으로 둠

변형 (모두 세트 A = 원료 뺀 버전)
  - lgbm_base_ach      : 세트 A + plan_ach_lag1, plan_ach_ma4_lag1, plan_err_lag1
  - lgbm_base_ach_plan : 위 + plan_lag1
  - lgbm_base_ach_min8 : lgbm_base_ach와 같되, 학습 주가 8주 미만인 기준 주(6/29~7/20 주)는 달성률 없이 예측
  - lgbm_base_ach1     : 세트 A + plan_ach_ma4_lag1 하나만
  - lgbm_base_ach1_min8: 위 + 학습 8주 미만은 달성률 없이
  - lgbm_purchase_ach1_min8: 세트 B(원료 넣은 버전, 참고 상한)로 lgbm_base_ach1_min8과 같은 방식
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

from evaluate import ITEM_FLAGS, feature_sets, load_panel, record, rolling_forecast, score
from lgbm_base import PARAMS, make_lgbm

warnings.filterwarnings("ignore")

ACH_COLS = ["plan_ach_lag1", "plan_ach_ma4_lag1", "plan_err_lag1"]
PLAN_LAG_COL = "plan_lag1"


def load_fixed_items() -> list:
    """item_flags.csv에서 계획 100 고정 품목 코드 목록."""
    flags = pd.read_csv(ITEM_FLAGS, dtype=str, encoding="utf-8-sig")
    key_col = next((c for c in ("item_cd", "key", "item_code") if c in flags.columns), flags.columns[0])
    return flags.loc[flags["plan_fixed_item"].astype(str) == "1", key_col].astype(str).tolist()


def add_plan_ach(panel: pd.DataFrame, fixed_items=()) -> pd.DataFrame:
    """그 줄(주)에는 '지난주까지'의 계획 달성 정보만 들어가게 만듦 (shift(1)). handoff 3번 코드."""
    p = panel.sort_values(["key", "week_start"]).copy()
    g = p.groupby("key")
    res1, plan1 = g["result_qty"].shift(1), g["plan_qty"].shift(1)
    p["plan_ach_lag1"] = res1 / plan1.replace(0, np.nan)
    r4 = g["result_qty"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    p4 = g["plan_qty"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    p["plan_ach_ma4_lag1"] = r4 / p4.replace(0, np.nan)
    p["plan_err_lag1"] = res1 - plan1
    p[PLAN_LAG_COL] = plan1
    p.loc[p["key"].isin(fixed_items), ["plan_ach_lag1", "plan_ach_ma4_lag1"]] = np.nan
    return p.reset_index(drop=True)


def make_switch(base_cols: list, full_cols: list, min_weeks: int, params: dict | None = None):
    """학습할 주가 min_weeks 미만이면 lgbm_base(달성률 없이), 이상이면 달성률을 넣은 모델로 예측.
    초반 기준 주는 학습 줄이 24~30줄뿐이라 피처를 늘리면 과적합되기 때문 (12/2 lgbm_base_ach 결과).
    평가 규칙은 그대로이고 모델 안에서만 고르는 것 (sarimax가 첫 4개 기준 주를 지난주 실적으로 대신한 것과 같은 방식)."""
    params = params or PARAMS
    base_fn, full_fn = make_lgbm(base_cols, params), make_lgbm(full_cols, params)

    def fn(history: pd.DataFrame, future: pd.DataFrame, origin) -> pd.DataFrame:
        n_weeks = history["week_start"].nunique()
        return (full_fn if n_weeks >= min_weeks else base_fn)(history, future, origin)
    return fn


def main():
    levels = ["group", "item"] if "--item" in sys.argv else ["group"]
    only = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")]
    fixed = load_fixed_items()
    print(f"계획 100 고정 품목: {fixed}")

    # 이름: (추가 칸, 달성률을 켜는 최소 학습 주 수, 메모)
    variants = {
        "lgbm_base_ach": (ACH_COLS, 0, "세트 A + 계획 달성률 3칸(plan_ach_lag1, plan_ach_ma4_lag1, plan_err_lag1). "
                                       "lgbm_base와 같은 파라미터"),
        "lgbm_base_ach_plan": (ACH_COLS + [PLAN_LAG_COL], 0, "위 + plan_lag1(지난주 계획 값)"),
        "lgbm_base_ach_min8": (ACH_COLS, 8, "lgbm_base_ach와 같되 학습 주 8주 미만(기준 주 6/29~7/20)은 "
                                            "달성률 없이 lgbm_base로 예측"),
        "lgbm_base_ach1": (["plan_ach_ma4_lag1"], 0, "세트 A + plan_ach_ma4_lag1 하나만 (4주 합 비율, 가장 안정적)"),
        "lgbm_base_ach1_min8": (["plan_ach_ma4_lag1"], 8, "lgbm_base_ach1과 같되 학습 주 8주 미만(기준 주 6/29~7/20)은 "
                                                          "달성률 없이 lgbm_base로 예측"),
        # 세트 B (원료 넣은 버전, 참고 상한): handoff 2번 "새 모델도 A·B 둘 다 기록"
        "lgbm_purchase_ach1_min8": (["plan_ach_ma4_lag1"], 8, "세트 B(lgbm_purchase) + plan_ach_ma4_lag1, 학습 8주 미만은 "
                                                              "달성률 없이 lgbm_purchase로 예측. 원료는 임의 데이터"),
    }
    feature_set_of = {"lgbm_purchase_ach1_min8": "B"}      # 안 적힌 변형은 세트 A
    if only:
        variants = {k: v for k, v in variants.items() if k in only}
    for level in levels:
        base = load_panel(level)
        panel = add_plan_ach(base, fixed if level == "item" else ())
        sets = feature_sets(base)                          # 원래 세트 A·B (새 칸 없는 패널 기준)
        if level == "group":
            ok = panel["plan_ach_lag1"].dropna()
            print(f"\n[분류] plan_ach_lag1 중앙값 {ok.median():.3f}, "
                  f"plan_ach_ma4_lag1 중앙값 {panel['plan_ach_ma4_lag1'].median():.3f} (handoff: 0.98 / 0.95)")
        for name, (extra, min_weeks, memo) in variants.items():
            fs = feature_set_of.get(name, "A")
            base_cols = sets[fs]
            cols = base_cols + extra
            fn = make_switch(base_cols, cols, min_weeks) if min_weeks else make_lgbm(cols)
            preds = rolling_forecast(panel, fn)
            row = record(preds, model=name, feature_set=fs, level=level, memo=memo)
            print(f"\n[{name} / {level}] WAPE h1 {row['wape_h1']} (추석 뺀 {row['wape_h1_no_chuseok']})  "
                  f"h1~4 평균 {row['wape_h1_4_mean']}  Bias h1 {row['bias_h1']}  계획보다 나음? {row['beats_plan_h1']}")
            print(score(preds).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
