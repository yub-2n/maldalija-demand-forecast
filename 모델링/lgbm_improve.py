# -*- coding: utf-8 -*-
"""
튜닝 LightGBM 개선 2가지: 최근 주 가중치 + 작업일 수 정규화 (모델링 B)

실행: 이 파일이 있는 '모델링' 폴더에서  python lgbm_improve.py
      (먼저 tune_optuna.py, sarimax_croston.py를 돌려 results/optuna_best_params.json, preds_sarimax_-_group.csv가 있어야 해요)
결과: results/experiments.csv에 lgbm_opt_* / ens_*_sar 줄, results/preds_*.csv, results/improve_compare.csv

출발점 = lgbm_base_ach1_min8_opt (세트 A + plan_ach_ma4_lag1, 학습 8주 미만은 달성률 끔, Optuna 파라미터 그대로)
피처 세트·파라미터·평가 규칙은 안 바꾸고 아래 두 가지만 더해서 비교해요

1) 최근 주 가중치 (_rw)
   - 학습 줄마다 가중치 = 0.5 ** (가장 최근 학습 주와의 거리(주) / 반감기). 반감기 주 전 줄은 절반 무게
   - 여름 -> 가을처럼 수요 흐름이 바뀔 때 오래된 주에 덜 끌려가게
   - 반감기 4·8·16주를 다 돌리되, '고르기'는 Optuna와 같은 앞쪽 구간(맞힐 주 8/24 이하)으로만 함
     -> 8/31~10/5 주는 고를 때 안 본 구간이라 그 점수로 진짜 나아졌는지 확인

2) 작업일 수 정규화 (_wd)
   - 공장은 월~토 6일 생산 (plan_result_daily.csv에서 실적 있는 요일 확인). 작업일 = 6 - n_factory_off
     (실적 있는 날 수와 19주 모두 같음: 6/1 주 4일, 9/14 주 5일, 9/21 추석 주 3일)
   - 목표를 '하루당 생산량' = 주 생산량 / 작업일 로 바꿔 학습하고, 예측에 맞힐 주 작업일을 곱해 되돌림
   - 지난주 실적 칸도 하루당으로 바꿈: result_lag1, result_lag2, result_ma4_lag1 대신
     result_pd_lag1, result_pd_lag2, result_pd_ma4_lag1 (이름에 _lag가 있어 direct_split이 h에 맞게 밀어 줌)
   - n_factory_off는 미리 정해지는 달력 값이라 맞힐 주 것을 써도 누수가 아님 (CALENDAR 칸, 미래 줄에도 남아 있음)

이번 주 plan_qty는 여전히 안 씀 (12/1 팀 결정). evaluate.py는 안 고침
"""
from __future__ import annotations

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate import RESULTS, direct_split, feature_sets, load_panel, record, rolling_forecast, score, wape, bias
from lgbm_base import HORIZONS, PARAMS
from lgbm_base_ach import add_plan_ach

warnings.filterwarnings("ignore")

WD_BASE = 6                                     # 월~토
ACH = ["plan_ach_ma4_lag1"]
MIN_WEEKS = 8
HALF_LIVES = (4, 8, 16)
TUNE_LAST = pd.Timestamp("2026-08-24")
HOLDOUT_FIRST = pd.Timestamp("2026-08-31")
RAW_LAGS = ["result_lag1", "result_lag2", "result_ma4_lag1"]
PD_LAGS = ["result_pd_lag1", "result_pd_lag2", "result_pd_ma4_lag1"]


def load_best_params() -> dict:
    with open(RESULTS / "optuna_best_params.json", encoding="utf-8") as f:
        p = dict(PARAMS)
        p.update(json.load(f)["params"])
    return p


def workdays(df: pd.DataFrame) -> pd.Series:
    return WD_BASE - df["n_factory_off"].fillna(0)


def add_per_day(panel: pd.DataFrame) -> pd.DataFrame:
    """지난주 실적을 그 주 작업일로 나눈 '하루당' 칸. 그 줄에는 지난주까지 값만 들어감 (shift(1))."""
    p = panel.sort_values(["key", "week_start"]).copy()
    p["_wd"] = workdays(p)
    g = p.groupby("key")
    res = g["result_qty"]
    p["result_pd_lag1"] = res.shift(1) / g["_wd"].shift(1)
    p["result_pd_lag2"] = res.shift(2) / g["_wd"].shift(2)
    r4 = res.transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    w4 = g["_wd"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).sum())
    p["result_pd_ma4_lag1"] = r4 / w4
    return p.drop(columns="_wd").reset_index(drop=True)


def make_lgbm_x(cols: list, params: dict, half_life: float | None = None, per_day: bool = False):
    """lgbm_base.make_lgbm과 같고, 최근 주 가중치·하루당 목표만 선택으로 더함."""
    extra = [c for c in ("week_start", "n_factory_off") if c not in cols]

    def fn(history: pd.DataFrame, future: pd.DataFrame, origin) -> pd.DataFrame:
        keys = sorted(history["key"].unique())
        out = []
        for h in HORIZONS:
            X_tr, y_tr, X_pred, pred_keys = direct_split(history, future, h, cols + ["key"] + extra)
            if len(X_pred) == 0:
                continue
            y = y_tr.to_numpy(float)
            if per_day:
                y = y / workdays(X_tr).to_numpy(float)
            w = None
            if half_life:
                age = (X_tr["week_start"].max() - X_tr["week_start"]).dt.days.to_numpy() / 7
                w = 0.5 ** (age / half_life)
            wd_pred = workdays(X_pred).to_numpy(float)
            X_tr, X_pred = X_tr[cols + ["key"]].copy(), X_pred[cols + ["key"]].copy()
            for X in (X_tr, X_pred):
                X["key"] = pd.Categorical(X["key"], categories=keys)
            model = lgb.LGBMRegressor(**params).fit(X_tr, np.log1p(y), sample_weight=w)
            pred = np.clip(np.expm1(model.predict(X_pred)), 0, None)
            o = pred_keys.copy()
            o["pred"] = pred * wd_pred if per_day else pred
            out.append(o)
        return pd.concat(out, ignore_index=True)
    return fn


def make_switch_x(base_cols: list, full_cols: list, params: dict, **kw):
    """lgbm_base_ach.make_switch와 같음: 학습 주 MIN_WEEKS 미만이면 달성률 없이."""
    base_fn, full_fn = make_lgbm_x(base_cols, params, **kw), make_lgbm_x(full_cols, params, **kw)

    def fn(history, future, origin):
        return (full_fn if history["week_start"].nunique() >= MIN_WEEKS else base_fn)(history, future, origin)
    return fn


def window_h1(preds: pd.DataFrame, first=None, last=None) -> tuple[float, float]:
    d = preds[preds["horizon"] == 1]
    if first is not None:
        d = d[d["week_start"] >= first]
    if last is not None:
        d = d[d["week_start"] <= last]
    return wape(d["actual"], d["pred"]), bias(d["actual"], d["pred"])


def summarize(name: str, preds: pd.DataFrame) -> dict:
    s = score(preds).set_index("horizon")
    tune, _ = window_h1(preds, last=TUNE_LAST)
    hold, _ = window_h1(preds, first=HOLDOUT_FIRST)
    return {"model": name, "wape_h1": s.loc[1, "wape"], "wape_h1_no_chuseok": s.loc[1, "wape_no_chuseok"],
            "wape_h1_tune": tune, "wape_h1_holdout": hold,
            "wape_h2": s.loc[2, "wape"], "wape_h3": s.loc[3, "wape"], "wape_h4": s.loc[4, "wape"],
            "wape_h1_4_mean": s["wape"].mean(), "bias_h1": s.loc[1, "bias"]}


def ensemble_with_sarimax(preds: pd.DataFrame) -> pd.DataFrame:
    sar = pd.read_csv(RESULTS / "preds_sarimax_-_group.csv", dtype={"key": str},
                      parse_dates=["origin", "week_start"], encoding="utf-8-sig")
    on = ["key", "origin", "week_start", "horizon"]
    d = preds.merge(sar[on + ["pred"]].rename(columns={"pred": "sar"}), on=on, how="inner")
    d["pred"] = ((d["pred"] + d["sar"]) / 2).clip(lower=0)
    d["lower"] = np.nan
    d["upper"] = np.nan
    return d[["key", "origin", "week_start", "horizon", "pred", "lower", "upper", "actual", "plan"]]


def main():
    params = load_best_params()
    base = load_panel("group")
    panel = add_per_day(add_plan_ach(base))
    set_a = feature_sets(base)["A"]
    set_a_pd = [c for c in set_a if c not in RAW_LAGS] + PD_LAGS
    print(f"파라미터(Optuna): 잎 {params['num_leaves']}, 최소 줄 {params['min_child_samples']}, "
          f"학습률 {params['learning_rate']:.3f}, 트리 {params['n_estimators']}")
    print("작업일(6 - n_factory_off)이 6이 아닌 주:",
          panel.drop_duplicates("week_start").loc[lambda d: d["n_factory_off"] > 0, ["week_start", "n_factory_off"]]
          .assign(workdays=lambda d: WD_BASE - d["n_factory_off"]).to_string(index=False))

    def run(cols_base, hl=None, pd_=False):
        fn = make_switch_x(cols_base, cols_base + ACH, params, half_life=hl, per_day=pd_)
        return rolling_forecast(panel, fn)

    rows, all_preds = [], {}

    # 0) 출발점 다시 돌리기 (lgbm_base_ach1_min8_opt와 같아야 함)
    p0 = run(set_a)
    all_preds["opt (출발점 재현)"] = p0
    rows.append(summarize("opt (출발점 재현)", p0))

    # 1) 최근 주 가중치: 반감기 3개
    for hl in HALF_LIVES:
        p = run(set_a, hl=hl)
        all_preds[f"lgbm_opt_rw{hl}"] = p
        rows.append(summarize(f"lgbm_opt_rw{hl}", p))
    tune_scores = {hl: next(r["wape_h1_tune"] for r in rows if r["model"] == f"lgbm_opt_rw{hl}") for hl in HALF_LIVES}
    best_hl = min(tune_scores, key=tune_scores.get)
    print(f"\n반감기 고르기 (앞쪽 구간 맞힐 주 8/24 이하, h1): "
          + ", ".join(f"{hl}주 {v:.4f}" for hl, v in tune_scores.items()) + f" -> {best_hl}주")

    # 2) 작업일 정규화
    p = run(set_a_pd, pd_=True)
    all_preds["lgbm_opt_wd"] = p
    rows.append(summarize("lgbm_opt_wd", p))

    # 3) 둘 다
    p = run(set_a_pd, hl=best_hl, pd_=True)
    all_preds[f"lgbm_opt_rw{best_hl}_wd"] = p
    rows.append(summarize(f"lgbm_opt_rw{best_hl}_wd", p))

    # 4) 앙상블 (sarimax 1:1)
    for name in ["opt (출발점 재현)", f"lgbm_opt_rw{best_hl}", "lgbm_opt_wd", f"lgbm_opt_rw{best_hl}_wd"]:
        short = "opt" if name.startswith("opt") else name.replace("lgbm_", "")
        ens = ensemble_with_sarimax(all_preds[name])
        all_preds[f"ens_{short}_sar"] = ens
        rows.append(summarize(f"ens_{short}_sar", ens))

    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "improve_compare.csv", index=False, encoding="utf-8-sig")
    show = tab.copy()
    for c in show.columns[1:]:
        show[c] = (show[c] * 100).round(1)
    print("\n[분류, %] tune = 맞힐 주 8/24 이하, holdout = 8/31~10/5 주 (반감기 고를 때 안 본 구간)")
    print(show.to_string(index=False))

    # 기록 (출발점 재현은 이미 lgbm_base_ach1_min8_opt로 있으니 기록 안 함)
    memo_p = (f"출발점 lgbm_base_ach1_min8_opt(세트 A + plan_ach_ma4_lag1, 학습 8주 미만은 끔, Optuna 파라미터 그대로)")
    memos = {f"lgbm_opt_rw{hl}": f"{memo_p} + 최근 주 가중치 반감기 {hl}주"
             + (" (앞쪽 구간으로 고른 값)" if hl == best_hl else " (비교용)") for hl in HALF_LIVES}
    memos["lgbm_opt_wd"] = (f"{memo_p} + 작업일 정규화: 목표 = 주 생산량 / (6 - n_factory_off), "
                            f"지난주 실적 3칸도 하루당(result_pd_*)으로 바꿈")
    memos[f"lgbm_opt_rw{best_hl}_wd"] = f"{memo_p} + 최근 주 가중치(반감기 {best_hl}주) + 작업일 정규화"
    for k in ["rw" + str(best_hl), "wd", f"rw{best_hl}_wd"]:
        memos[f"ens_opt_{k}_sar"] = f"lgbm_opt_{k} + sarimax 단순 평균 (1:1). ens_opt_sar와 같은 방식"
    for name, memo in memos.items():
        record(all_preds[name], model=name, feature_set="A", level="group", memo=memo)
    print("\n기록:", ", ".join(memos))


if __name__ == "__main__":
    main()
