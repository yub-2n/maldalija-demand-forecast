# -*- coding: utf-8 -*-
"""
SHAP 근거: "왜 그렇게 예측했는지" (모델링 B)

실행: 이 파일이 있는 '모델링' 폴더에서  python shap_explain.py
      (먼저 tune_optuna.py를 돌려 results/optuna_best_params.json이 있어야 해요. 없으면 lgbm_base 기본값)
결과: results/shap_global.csv  : 피처별 평균 |SHAP| (전체 중요도 순위)
      results/shap_by_group.csv: 분류별, 10/5 주 예측을 올린 칸·내린 칸 (SHAP 값과 % 영향)
      results/shap_vs_usual.csv: 분류별, 그 분류의 평소(학습 기간 평균 SHAP)보다 이번 주 예측을 올린·내린 칸
                                 -> 앱 "왜 이렇게 예측했나" 설명에는 이쪽이 맞음 (검색량: 분류에 맞는 것이 규모 구분 역할이라)

규칙 (handoff_modeling_b.md 6번, 12/1 결정)
  - 세트 A(원료 뺀 버전) 모델로만: lgbm_base_ach1_min8_opt (세트 A + plan_ach_ma4_lag1, 튜닝 파라미터)
  - 1주 앞(h=1) 모델, 마지막 기준 주 10/5 주: 9/28 주까지 학습하고 10/5 주를 예측한 모델
    (데이터가 10/5 주에서 끝나서 10/12 주 줄의 검색량 등을 만들 수 없음 -> 정답이 있는 마지막 주로 설명)
  - SHAP은 shap 패키지 대신 LightGBM 내장 TreeSHAP(predict(pred_contrib=True))로 계산 (같은 값, 설치 필요 없음)
  - 모델이 log(1 + 생산량)을 배우므로 SHAP도 log 단위. % 영향 = exp(SHAP) - 1
    (예: +0.10이면 그 칸 때문에 예측이 약 10.5% 올라감. 칸끼리 곱해서 합쳐짐)
"""
from __future__ import annotations

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import evaluate as ev
from evaluate import PLAN, TARGET, direct_split, feature_sets, load_panel
from lgbm_base import PARAMS
from lgbm_base_ach import add_plan_ach

warnings.filterwarnings("ignore")

ORIGIN = pd.Timestamp("2026-10-05")
ACH = ["plan_ach_ma4_lag1"]
LABELS = {
    "result_lag1": "지난주 실적", "result_lag2": "2주 전 실적", "result_ma4_lag1": "최근 4주 평균 실적",
    "plan_ach_ma4_lag1": "최근 4주 계획 달성률", "n_holiday": "공휴일 수", "n_factory_off": "공장 쉰 날 수",
    "is_chuseok_week": "추석 주", "week_of_year": "몇째 주", "month": "월", "key": "분류 자체",
    "search_naengmyeon_lag1": "검색량: 냉면", "search_jjolmyeon_lag1": "검색량: 쫄면",
    "search_tteokbokki_lag1": "검색량: 떡볶이", "search_sujebi_lag1": "검색량: 수제비",
    "search_tteokguk_lag1": "검색량: 떡국", "search_match_lag1": "검색량: 분류에 맞는 것",
}


def load_params() -> dict:
    path = ev.RESULTS / "optuna_best_params.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)["params"]
    print("optuna_best_params.json이 없어서 lgbm_base 기본값으로 설명해요")
    return dict(PARAMS)


def main():
    params = load_params()
    base = load_panel("group")
    panel = add_plan_ach(base)
    cols = feature_sets(base)["A"] + ACH + ["key"]

    history = panel[panel["week_start"] < ORIGIN].copy()
    future = panel[panel["week_start"] == ORIGIN].copy()
    future[[TARGET, PLAN]] = np.nan                       # rolling_forecast와 같게 정답·계획은 지움
    X_tr, y_tr, X_pred, keys = direct_split(history, future, 1, cols)
    cats = sorted(history["key"].unique())
    X_tr, X_pred = X_tr.copy(), X_pred.copy()
    for X in (X_tr, X_pred):
        X["key"] = pd.Categorical(X["key"], categories=cats)
    model = lgb.LGBMRegressor(**params).fit(X_tr, np.log1p(y_tr))

    # ---------------------------------------------------------------- 전체 중요도 (학습 줄 전체)
    c_tr = model.predict(X_tr, pred_contrib=True)[:, :-1]
    glob = (pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(c_tr).mean(axis=0)})
              .assign(label=lambda d: d["feature"].map(LABELS).fillna(d["feature"]))
              .sort_values("mean_abs_shap", ascending=False))
    glob["share"] = glob["mean_abs_shap"] / glob["mean_abs_shap"].sum()
    glob.to_csv(ev.RESULTS / "shap_global.csv", index=False, encoding="utf-8-sig")
    print(f"[전체 중요도] 학습 줄 {len(X_tr)}개, 평균 |SHAP| (log 단위)")
    print(glob[["label", "mean_abs_shap", "share"]].round(3).to_string(index=False))

    # ---------------------------------------------------------------- 분류별 10/5 주 예측 근거
    c_pred = model.predict(X_pred, pred_contrib=True)
    pred = np.expm1(model.predict(X_pred)).clip(0)
    actual = panel.set_index(["key", "week_start"]).loc[list(zip(keys["key"], keys["week_start"])), TARGET].to_numpy()
    rows = []
    print(f"\n[분류별 근거] {ORIGIN.date()} 주 예측 (9/28 주까지 학습, 1주 앞). 위로 올린 칸 3개 / 내린 칸 3개, % 영향")
    for i, k in enumerate(keys["key"]):
        s = pd.Series(c_pred[i, :-1], index=cols)
        base_val = c_pred[i, -1]
        up = s[s > 0].sort_values(ascending=False).head(3)
        down = s[s < 0].sort_values().head(3)
        for kind, part in (("올림", up), ("내림", down)):
            for f, v in part.items():
                rows.append({"group": k, "pred": round(pred[i]), "actual": actual[i], "kind": kind,
                             "feature": f, "label": LABELS.get(f, f), "shap": v, "pct_effect": np.expm1(v),
                             "value": X_pred.iloc[i][f] if f != "key" else k, "base_log": base_val})
        fmt = lambda part: ", ".join(f"{LABELS.get(f, f)} {np.expm1(v):+.0%}" for f, v in part.items()) or "-"
        print(f"  {k:<5} 예측 {pred[i]:>7,.0f} (실제 {actual[i]:>7,.0f})  올림: {fmt(up)}  |  내림: {fmt(down)}")
    pd.DataFrame(rows).to_csv(ev.RESULTS / "shap_by_group.csv", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------------- 평소 대비: "이번 주가 왜 평소와 다른가"
    # 검색량: 분류에 맞는 것(search_match_lag1)은 분류마다 크기가 달라서 '어느 분류인지(규모)'를 알려 주는 역할을 함
    # (분류 자체 key의 SHAP이 0인 이유). 그래서 그 분류의 학습 줄 평균 SHAP을 빼서, 평소보다 올리고 내린 칸을 봄
    tr_keys = X_tr["key"].astype(str).to_numpy()
    drows = []
    print(f"\n[평소 대비 근거] 그 분류의 학습 기간 평균 SHAP과 비교. 이번 주 예측을 평소보다 올린 칸 / 내린 칸")
    for i, k in enumerate(keys["key"]):
        mean_k = c_tr[tr_keys == k].mean(axis=0)
        d = pd.Series(c_pred[i, :-1] - mean_k, index=cols)
        usual = np.expm1(np.log1p(y_tr[tr_keys == k]).mean())
        up = d[d > 0.01].sort_values(ascending=False).head(3)
        down = d[d < -0.01].sort_values().head(3)
        for kind, part in (("평소보다 올림", up), ("평소보다 내림", down)):
            for f, v in part.items():
                drows.append({"group": k, "pred": round(pred[i]), "actual": actual[i], "usual_level": round(usual),
                              "kind": kind, "feature": f, "label": LABELS.get(f, f), "shap_vs_usual": v,
                              "pct_effect_vs_usual": np.expm1(v)})
        fmt = lambda part: ", ".join(f"{LABELS.get(f, f)} {np.expm1(v):+.0%}" for f, v in part.items()) or "-"
        print(f"  {k:<5} 예측 {pred[i]:>7,.0f} (실제 {actual[i]:>7,.0f}, 학습 기간 보통 {usual:>7,.0f})  "
              f"올림: {fmt(up)}  |  내림: {fmt(down)}")
    pd.DataFrame(drows).to_csv(ev.RESULTS / "shap_vs_usual.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
