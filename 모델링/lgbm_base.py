# -*- coding: utf-8 -*-
"""
LightGBM 1차 모델 (모델링 A)

실행: 이 파일이 있는 '모델링' 폴더에서  python lgbm_base.py
결과: results/experiments.csv에 4줄 (분류/품목 x 세트 A/B), results/preds_lgbm_*.csv

모델 설명
  - 직접 예측: 몇 주 앞(h = 1~4)인지마다 따로 학습. direct_split()으로 h주 전까지 값만 씀
  - 기준 주마다 그 이전 주로만 다시 학습 (evaluate.py 롤링, predict.py도 같은 방식으로 갈 예정)
  - 분류(또는 품목)를 하나의 모델로 묶고, key를 범주형 피처로 넣음 (데이터가 작아서 따로 학습하지 않음)
  - 목표값은 log(1 + 생산량)로 학습하고 되돌림. 분류마다 크기가 수십 배 달라서 (면류 vs 냉쫄면류)
  - 손실은 L1 (WAPE와 같은 성격, 몰아서 만드는 큰 주에 덜 흔들림)
  - 작은 트리(잎 4개, 잎당 최소 3줄): 학습 줄이 기준 주에 따라 24~96줄(분류)밖에 안 돼서 과적합 방지

피처 세트 (팀 문서 모델링 가이드 2번)
  - A (lgbm_base, 대표): 달력 + 생산 이력 + 검색량
  - B (lgbm_purchase, 참고 상한): A + purchase_ 3칸. 원료는 임의 데이터라, 실제 구매 기록이
    이렇게 쌓인다는 가정에서의 결과
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate import direct_split, feature_sets, load_panel, record, rolling_forecast, score

warnings.filterwarnings("ignore")

PARAMS = dict(objective="regression_l1", n_estimators=200, learning_rate=0.05,
              num_leaves=4, min_child_samples=3, random_state=42, verbose=-1)
HORIZONS = (1, 2, 3, 4)


def make_lgbm(cols: list, params: dict = PARAMS):
    """롤링 평가에 넣을 모델 함수를 만들어 줌."""
    def fn(history: pd.DataFrame, future: pd.DataFrame, origin) -> pd.DataFrame:
        keys = sorted(history["key"].unique())
        out = []
        for h in HORIZONS:
            X_tr, y_tr, X_pred, pred_keys = direct_split(history, future, h, cols + ["key"])
            if len(X_pred) == 0:                       # 맞힐 주가 데이터 끝 뒤
                continue
            X_tr, X_pred = X_tr.copy(), X_pred.copy()
            for X in (X_tr, X_pred):
                X["key"] = pd.Categorical(X["key"], categories=keys)
            model = lgb.LGBMRegressor(**params).fit(X_tr, np.log1p(y_tr))
            o = pred_keys.copy()
            o["pred"] = np.clip(np.expm1(model.predict(X_pred)), 0, None)
            out.append(o)
        return pd.concat(out, ignore_index=True)
    return fn


def main():
    memo = {"A": "LightGBM, h별 직접 예측, log 목표, L1, 잎 4, key 범주형. 세트 A(원료 뺀 버전, 대표)",
            "B": "위와 같음 + purchase_ 3칸. 원료는 임의 데이터라, 실제 구매 기록이 이렇게 쌓인다는 가정에서의 결과"}
    name = {"A": "lgbm_base", "B": "lgbm_purchase"}
    for level in ("group", "item"):
        panel = load_panel(level)
        sets = feature_sets(panel)
        for s in ("A", "B"):
            preds = rolling_forecast(panel, make_lgbm(sets[s]))
            row = record(preds, model=name[s], feature_set=s, level=level, memo=memo[s])
            print(f"\n[{name[s]} / {level}] WAPE h1 {row['wape_h1']} (추석 뺀 {row['wape_h1_no_chuseok']})  "
                  f"h1~4 평균 {row['wape_h1_4_mean']}  Bias h1 {row['bias_h1']}  계획보다 나음? {row['beats_plan_h1']}")
            print(score(preds).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
