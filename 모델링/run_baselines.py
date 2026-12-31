# -*- coding: utf-8 -*-
"""
기준 점수 3개를 내고 실험 기록표에 적기.

실행: 이 파일이 있는 '모델링' 폴더에서  python run_baselines.py
결과: results/experiments.csv (기록표), results/preds_*.csv (예측 원본)

기준 3개
  1. plan        : 기존 생산계획(plan_qty)을 그대로 예측값으로 봄. 이겨야 할 기준. horizon 1만 채점
  2. naive_last  : 지난주 실적을 그대로 (h주 앞이면 기준 주 직전 주 실적)
  3. baseline_ma4: 기준 주 직전 4주 실적 평균 (앱 v0 기준모델과 같은 계산)
"""
from __future__ import annotations

import pandas as pd

from evaluate import load_panel, record, rolling_forecast, score


def make_plan_model(panel: pd.DataFrame):
    """기존 계획은 모델이 아니라 비교 기준이라, 맞힐 주의 plan_qty를 그대로 꺼내 줌."""
    plan = panel.set_index(["key", "week_start"])["plan_qty"]

    def fn(history, future, origin):
        out = future[["key", "week_start"]].copy()
        out["pred"] = [plan.get((k, w)) for k, w in zip(out["key"], out["week_start"])]
        return out
    return fn


def naive_last(history, future, origin):
    """기준 주 직전 주 실적을 모든 horizon에 그대로."""
    last = history.sort_values("week_start").groupby("key")["result_qty"].last()
    out = future[["key", "week_start"]].copy()
    out["pred"] = out["key"].map(last)
    return out


def baseline_ma4(history, future, origin):
    """기준 주 직전 4주 실적 평균 (4주가 안 되면 있는 주만)."""
    recent = history[history["week_start"] >= origin - pd.Timedelta(weeks=4)]
    mean = recent.groupby("key")["result_qty"].mean()
    out = future[["key", "week_start"]].copy()
    out["pred"] = out["key"].map(mean)
    return out


def main():
    for level in ("group", "item"):
        panel = load_panel(level)
        runs = [
            ("plan", make_plan_model(panel), "기존 생산계획, horizon 1만 비교 (계획은 그 주 안에 매일 아침 확정)"),
            ("naive_last", naive_last, "기준 주 직전 주 실적"),
            ("baseline_ma4", baseline_ma4, "기준 주 직전 4주 평균 (앱 v0 기준모델과 같은 계산)"),
        ]
        print(f"\n===== level = {level} (평가 구간 6/29~10/5 주, 추석 포함) =====")
        for name, fn, memo in runs:
            preds = rolling_forecast(panel, fn)
            plan_only = name == "plan"
            if plan_only:
                preds = preds[preds["horizon"] == 1]
            row = record(preds, model=name, feature_set="-", level=level, memo=memo, plan_only=plan_only)
            print(f"\n[{name}] WAPE h1 {row['wape_h1']}  (추석 뺀 {row['wape_h1_no_chuseok']})  "
                  f"Bias h1 {row['bias_h1']}  계획보다 나음? {row['beats_plan_h1'] or '-'}")
            print(score(preds).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
