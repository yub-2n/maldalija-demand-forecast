# -*- coding: utf-8 -*-
"""
앱 '예측 근거' 파일 다시 만들기: 다음 주(데이터 다음 주, 지금은 10/12 주) 예측의 "평소 대비" SHAP

실행: 이 파일이 있는 '모델링' 폴더에서
    python shap_next_week.py                 # 10/12 주 근거 -> results/shap_vs_usual.csv 덮어쓰기
    python shap_next_week.py --check         # 10/5 주로 돌려서 shap_explain.py 결과와 같은지만 확인 (파일 안 씀)
결과: results/shap_vs_usual.csv  (앱 core.explain_payload()가 읽음, 계획 점검 표시 옆 근거 1~2줄도 이 파일)

무엇을 설명하나
  - 대표 모델 ens_opt_sar = 튜닝 LightGBM(lgbm_base_ach1_min8_opt) + SARIMAX 1:1 평균
  - SARIMAX 쪽은 SHAP으로 설명이 안 돼서, LightGBM 쪽 근거만 보여 줌 (model 칸에 적음)
  - 1주 앞(h=1) 모델, start_week 이전 데이터로만 학습 (predict.py와 같은 학습·같은 10/12 주 줄)
  - "평소 대비" = 이번 주 SHAP - 그 분류의 학습 줄 평균 SHAP (shap_explain.py 7-2와 같은 계산)
    % 영향 = exp(SHAP 차이) - 1. 차이가 0.01(약 1%)보다 작은 칸은 빼고, 올림·내림 각각 3개까지

shap_explain.py(모델 담당)와의 관계
  - shap_explain.py는 정답이 있는 10/5 주를 설명 (보고서용, shap_global.csv·shap_by_group.csv도 그대로)
  - 이 파일은 앱이 보여 주는 다음 주(10/12 주)를 설명. predict.py가 10/12 주 줄을 만들 수 있게 돼서 가능해짐
  - shap_explain.py를 다시 돌리면 shap_vs_usual.csv가 10/5 주로 돌아가요 -> 그 뒤에 이 파일을 다시 돌리기
"""
from __future__ import annotations

import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import evaluate as ev
import predict as pr
from shap_explain import LABELS

warnings.filterwarnings("ignore")

MODEL_LABEL = "lgbm_base_ach1_min8_opt (ens_opt_sar의 LightGBM 쪽)"
MIN_DIFF = 0.01
TOP = 3
OUT_COLS = ["week_start", "model", "group", "pred", "actual", "usual_level", "kind", "feature", "label",
            "shap_vs_usual", "pct_effect_vs_usual"]


def explain(week: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """week 주 1주 앞 예측의 '평소 대비' SHAP 표, 그리고 분류별 LightGBM 예측."""
    panel, cols = pr._panel("group")
    cols = list(cols) + pr.ACH + ["key"]
    history, future = pr._split(panel, week)
    X_tr, y_tr, X_pred, keys = ev.direct_split(history, future, 1, cols)
    cats = sorted(history["key"].unique())
    X_tr, X_pred = X_tr.copy(), X_pred.copy()
    for X in (X_tr, X_pred):
        X["key"] = pd.Categorical(X["key"], categories=cats)
    # predict.py와 같게: 학습 주가 MIN_WEEKS(8) 미만이면 달성률 없이 (10/12·10/5 주는 해당 없음)
    if history["week_start"].nunique() < pr.MIN_WEEKS:
        raise ValueError("학습 주가 8주보다 적어요. 근거는 10/5 주 같은 뒤쪽 주로 만들어 주세요")
    model = lgb.LGBMRegressor(**pr.OPT_PARAMS).fit(X_tr, np.log1p(y_tr))
    c_tr = model.predict(X_tr, pred_contrib=True)[:, :-1]
    c_pred = model.predict(X_pred, pred_contrib=True)
    pred = np.expm1(model.predict(X_pred)).clip(0)
    truth = panel.set_index(["key", "week_start"])[ev.TARGET]
    tr_keys = X_tr["key"].astype(str).to_numpy()

    rows = []
    for i, k in enumerate(keys["key"]):
        mean_k = c_tr[tr_keys == k].mean(axis=0)
        d = pd.Series(c_pred[i, :-1] - mean_k, index=cols)
        usual = np.expm1(np.log1p(y_tr[tr_keys == k]).mean())
        actual = truth.get((k, week), np.nan)
        up = d[d > MIN_DIFF].sort_values(ascending=False).head(TOP)
        down = d[d < -MIN_DIFF].sort_values().head(TOP)
        for kind, part in (("평소보다 올림", up), ("평소보다 내림", down)):
            for f, v in part.items():
                rows.append({"week_start": f"{week:%Y-%m-%d}", "model": MODEL_LABEL, "group": k,
                             "pred": round(pred[i]), "actual": actual, "usual_level": round(usual),
                             "kind": kind, "feature": f, "label": LABELS.get(f, f),
                             "shap_vs_usual": v, "pct_effect_vs_usual": np.expm1(v)})
    return pd.DataFrame(rows, columns=OUT_COLS), pd.Series(pred, index=keys["key"].to_numpy())


def check() -> bool:
    """10/5 주로 돌려서 shap_explain.py가 만든 결과(같은 모델·같은 주)와 같은지."""
    week = pd.Timestamp("2026-10-05")
    mine, _ = explain(week)
    ref_path = ev.RESULTS / "shap_vs_usual.csv"
    ref = pd.read_csv(ref_path, encoding="utf-8-sig")
    if "week_start" in ref.columns:
        print("  shap_vs_usual.csv가 이미 이 파일로 만든 것이라 비교할 원본이 없어요. shap_explain.py를 먼저 돌려 주세요")
        return False
    a = mine[["group", "kind", "feature", "shap_vs_usual"]].reset_index(drop=True)
    b = ref[["group", "kind", "feature", "shap_vs_usual"]].reset_index(drop=True)
    same = len(a) == len(b) and (a[["group", "kind", "feature"]].values == b[["group", "kind", "feature"]].values).all() \
        and np.allclose(a["shap_vs_usual"], b["shap_vs_usual"], atol=1e-9)
    print(f"  10/5 주 근거 {len(a)}줄 vs shap_explain.py {len(b)}줄 -> {'같음' if same else '다름'}")
    return bool(same)


def main() -> int:
    if "--check" in sys.argv:
        return 0 if check() else 1
    _, week = pr.week_limits()                                   # 데이터 다음 주 (10/12)
    table, pred = explain(week)
    # predict.py의 LightGBM 쪽 예측과 같은지 (같은 학습이어야 근거가 화면 숫자와 맞음)
    opt = pr._origin_preds("group", week)
    opt = opt[opt["horizon"] == 1].set_index("key")["opt"]
    same = np.allclose(opt.loc[pred.index].to_numpy(), pred.to_numpy(), rtol=1e-9)
    table.to_csv(ev.RESULTS / "shap_vs_usual.csv", index=False, encoding="utf-8-sig")
    print(f"[{'통과' if same else '문제'}] {week:%Y-%m-%d} 주 근거 {len(table)}줄 -> results/shap_vs_usual.csv "
          f"(LightGBM 예측이 predict.py와 {'같음' if same else '다름'})")
    for g, d in table.groupby("group", sort=False):
        fmt = lambda kind: ", ".join(f"{r.label} {r.pct_effect_vs_usual:+.0%}" for r in d[d["kind"] == kind].itertuples()) or "-"
        print(f"  {g:<5} LightGBM 예측 {d['pred'].iloc[0]:>6,} (평소 {d['usual_level'].iloc[0]:>6,})  "
              f"올림: {fmt('평소보다 올림')}  |  내림: {fmt('평소보다 내림')}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
