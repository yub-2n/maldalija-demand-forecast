# -*- coding: utf-8 -*-
"""
면류 오차 줄이기 (모델링 B)

실행: 이 파일이 있는 '모델링' 폴더에서  python improve_noodle.py
      (먼저 tune_optuna.py, sarimax_croston.py, ensemble.py를 돌려 두세요)
결과: results/experiments.csv에 lgbm_opt_gr*, sarimax_srch, ens_* 줄, results/preds_*.csv,
      results/noodle_compare.csv (전체·면류·앞쪽/안 본 구간 비교)

왜: 면류는 실적의 48%라 앙상블 ens_opt_sar 1주 앞 오차의 가장 큰 몫(5.3%p). 면류 오차는 두 군데서 남
  (a) 8/17~9/14 주 급감에서 SARIMAX가 한 주씩 늦음: 8/17 주를 실제보다 크게 예측.
      SARIMAX는 검색량을 안 봄. 냉면 검색량은 생산보다 한 주 먼저 떨어짐(66 -> 29.6)
  (b) LightGBM은 처음 보는 낮은 값(9월 472)을 못 내려감 (트리는 학습 때 본 범위 안에서만 예측).
      학습 주가 적은 6/29·7/6 주에도 적게 예측

방법 (피처·파라미터·평가 규칙은 그대로, 이번 주 plan_qty는 안 씀)
  1) LightGBM 변화율 목표 (_gr): 목표 = log(1+이번 주) - log(1+기준값). 예측 = 기준값 x exp(예측 변화)
     -> 트리가 '지난번보다 몇 % 오르내리나'를 배워서 본 적 없는 낮은 수준도 따라갈 수 있음
     기준값 2가지: result_lag1(마지막으로 아는 주, _gr1) / result_ma4_lag1(마지막 4주 평균, _gr4)
     h주 앞이면 direct_split이 기준값도 h주 전 값으로 밀어 줌 (= 기준 주 직전까지 아는 값)
     + 피처 search_chg_lag1 = log(1+지난주 검색량) - log(1+그 전주 검색량) (분류에 맞는 검색어, 이름에 _lag)
     -> 기준값 2개 중 고르기는 앞쪽 구간(맞힐 주 8/24 이하)으로만
  2) SARIMAX + 검색량 (sarimax_srch): 외생 변수에 log(1+search_match_lag1) 추가 (지난주 검색량이라 1주 앞은 아는 값).
     2~4주 앞은 아직 모르는 주의 검색량이라 기준 주에 아는 마지막 값을 그대로 씀 (누수 없음).
     검색어가 없는 떡류는 원래 sarimax와 같음 (n_factory_off만)
  3) 앙상블: 위 모델들을 1:1로 섞어 ens_opt_sar와 비교
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate import (RESULTS, direct_split, feature_sets, load_panel, record, rolling_forecast, score,
                      score_by_key, wape, bias)
from lgbm_base import HORIZONS
from lgbm_base_ach import add_plan_ach
from lgbm_improve import load_best_params
from sarimax_croston import fit_best

warnings.filterwarnings("ignore")

ACH = ["plan_ach_ma4_lag1"]
MIN_WEEKS = 8
TUNE_LAST = pd.Timestamp("2026-08-24")
HOLDOUT_FIRST = pd.Timestamp("2026-08-31")
NOODLE = "면류"
BASES = {"gr1": "result_lag1", "gr4": "result_ma4_lag1"}
MIN_ROWS = 6                                    # 변화율 학습 줄이 이보다 적으면 기준값 그대로 예측
FALLBACK = {"n": 0}


# --------------------------------------------------------------------------- 피처
def add_search_chg(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["key", "week_start"]).copy()
    s = np.log1p(p["search_match_lag1"])
    p["search_chg_lag1"] = s - s.groupby(p["key"]).shift(1)
    return p.reset_index(drop=True)


# --------------------------------------------------------------------------- 1) LightGBM 변화율 목표
def make_lgbm_gr(cols: list, params: dict, base_col: str):
    def fn(history: pd.DataFrame, future: pd.DataFrame, origin) -> pd.DataFrame:
        keys = sorted(history["key"].unique())
        out = []
        for h in HORIZONS:
            X_tr, y_tr, X_pred, pred_keys = direct_split(history, future, h, cols + ["key"])
            if len(X_pred) == 0:
                continue
            b_tr = np.log1p(X_tr[base_col].to_numpy(float))
            ok = ~np.isnan(b_tr)
            b_pr = np.log1p(X_pred[base_col].to_numpy(float))
            o = pred_keys.copy()
            if ok.sum() < MIN_ROWS:                    # 맨 앞 기준 주의 3~4주 앞: 기준값 있는 학습 줄이 거의 없음
                FALLBACK["n"] += 1
                o["pred"] = np.clip(np.expm1(b_pr), 0, None)   # 변화 없음(= 기준값)으로 예측
                out.append(o)
                continue
            target = np.log1p(y_tr.to_numpy(float))[ok] - b_tr[ok]
            X_tr, X_pred = X_tr[ok].copy(), X_pred.copy()
            for X in (X_tr, X_pred):
                X["key"] = pd.Categorical(X["key"], categories=keys)
            model = lgb.LGBMRegressor(**params).fit(X_tr, target)
            o["pred"] = np.clip(np.expm1(b_pr + model.predict(X_pred)), 0, None)
            out.append(o)
        return pd.concat(out, ignore_index=True)
    return fn


def make_switch_gr(base_cols: list, full_cols: list, params: dict, base_col: str):
    base_fn, full_fn = make_lgbm_gr(base_cols, params, base_col), make_lgbm_gr(full_cols, params, base_col)

    def fn(history, future, origin):
        return (full_fn if history["week_start"].nunique() >= MIN_WEEKS else base_fn)(history, future, origin)
    return fn


# --------------------------------------------------------------------------- 2) SARIMAX + 검색량
SAR_FALLBACK = {"n": 0}


def exog_of(df: pd.DataFrame, use_search: bool) -> np.ndarray:
    cols = [df["n_factory_off"].fillna(0).to_numpy(float)]
    if use_search:
        cols.append(np.log1p(df["search_match_lag1"].to_numpy(float)))
    return np.column_stack(cols)


def sarimax_srch(history: pd.DataFrame, future: pd.DataFrame, origin) -> pd.DataFrame:
    """sarimax_croston.sarimax_model과 같고 외생 변수에 지난주 검색량만 더함."""
    out = []
    for k, g in history.sort_values("week_start").groupby("key"):
        fut = future[future["key"] == k].sort_values("week_start").copy()
        if len(fut) == 0:
            continue
        use_search = g["search_match_lag1"].notna().all()
        fut["search_match_lag1"] = fut["search_match_lag1"].ffill()   # 2~4주 앞: 기준 주에 아는 마지막 값 유지
        y = np.log1p(g["result_qty"].to_numpy(float))
        best = fit_best(y, exog_of(g, use_search)) if len(g) >= MIN_WEEKS else None
        if best is None:
            SAR_FALLBACK["n"] += 1
            pred = np.repeat(g["result_qty"].iloc[-1], len(fut))
        else:
            fc = np.asarray(best[2].forecast(steps=len(fut), exog=exog_of(fut, use_search)))
            fc = np.clip(fc, 0, y.max() + np.log(2))
            pred = np.expm1(fc)
        o = fut[["key", "week_start"]].copy()
        o["pred"] = np.clip(pred, 0, None)
        out.append(o)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- 비교
def load_preds(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"preds_{name}.csv", dtype={"key": str}, parse_dates=["origin", "week_start"],
                       encoding="utf-8-sig")


def avg(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    on = ["key", "origin", "week_start", "horizon"]
    d = a.merge(b[on + ["pred"]].rename(columns={"pred": "p2"}), on=on, how="inner")
    d["pred"] = ((d["pred"] + d["p2"]) / 2).clip(lower=0)
    d["lower"], d["upper"] = np.nan, np.nan
    return d[["key", "origin", "week_start", "horizon", "pred", "lower", "upper", "actual", "plan"]]


def h1(preds, first=None, last=None, key=None):
    d = preds[preds["horizon"] == 1]
    if key is not None:
        d = d[d["key"] == key]
    if first is not None:
        d = d[d["week_start"] >= first]
    if last is not None:
        d = d[d["week_start"] <= last]
    return wape(d["actual"], d["pred"])


def summarize(name: str, preds: pd.DataFrame) -> dict:
    s = score(preds).set_index("horizon")
    return {"model": name, "wape_h1": s.loc[1, "wape"], "wape_h1_no_chuseok": s.loc[1, "wape_no_chuseok"],
            "wape_h1_tune": h1(preds, last=TUNE_LAST), "wape_h1_holdout": h1(preds, first=HOLDOUT_FIRST),
            "noodle_h1": h1(preds, key=NOODLE), "noodle_h1_tune": h1(preds, key=NOODLE, last=TUNE_LAST),
            "noodle_h1_holdout": h1(preds, key=NOODLE, first=HOLDOUT_FIRST),
            "wape_h1_4_mean": s["wape"].mean(), "bias_h1": s.loc[1, "bias"]}


def main():
    params = load_best_params()
    base = load_panel("group")
    panel = add_search_chg(add_plan_ach(base))
    set_a = feature_sets(base)["A"]
    set_a_chg = set_a + ["search_chg_lag1"]

    runs: dict[str, pd.DataFrame] = {
        "lgbm_base_ach1_min8_opt": load_preds("lgbm_base_ach1_min8_opt_A_group"),
        "sarimax": load_preds("sarimax_-_group"),
        "ens_opt_sar": load_preds("ens_opt_sar_A_group"),
    }
    for tag, base_col in BASES.items():
        runs[f"lgbm_opt_{tag}"] = rolling_forecast(panel, make_switch_gr(set_a_chg, set_a_chg + ACH, params, base_col))
    tune = {tag: h1(runs[f"lgbm_opt_{tag}"], last=TUNE_LAST) for tag in BASES}
    best = min(tune, key=tune.get)
    print("변화율 기준값 고르기 (앞쪽 구간 h1): " + ", ".join(f"{t} {v:.4f}" for t, v in tune.items()) + f" -> {best}")
    gr = f"lgbm_opt_{best}"

    runs["sarimax_srch"] = rolling_forecast(panel, sarimax_srch)
    runs[f"ens_opt_{best}_sar"] = avg(runs[gr], runs["sarimax"])
    runs["ens_opt_sarsrch"] = avg(runs["lgbm_base_ach1_min8_opt"], runs["sarimax_srch"])
    runs[f"ens_opt_{best}_sarsrch"] = avg(runs[gr], runs["sarimax_srch"])

    tab = pd.DataFrame([summarize(n, p) for n, p in runs.items()])
    tab.to_csv(RESULTS / "noodle_compare.csv", index=False, encoding="utf-8-sig")
    show = tab.copy()
    for c in show.columns[1:]:
        show[c] = (show[c] * 100).round(1)
    print("\n[분류, %] tune = 맞힐 주 8/24 이하, holdout = 8/31~10/5 주, noodle = 면류만")
    print(show.to_string(index=False))

    print("\n[면류 1주 앞 주별 예측]")
    wk = runs["ens_opt_sar"].query("horizon == 1 and key == @NOODLE")[["week_start", "actual", "pred"]]
    wk = wk.rename(columns={"pred": "ens_opt_sar"})
    for n in (gr, "sarimax", "sarimax_srch", f"ens_opt_{best}_sarsrch"):
        q = runs[n].query("horizon == 1 and key == @NOODLE")[["week_start", "pred"]].rename(columns={"pred": n})
        wk = wk.merge(q, on="week_start")
    print(wk.round(0).to_string(index=False))

    print("\n[분류별 WAPE h1] ens_opt_sar vs 새 앙상블")
    a = score_by_key(runs["ens_opt_sar"])[["wape"]].rename(columns={"wape": "ens_opt_sar"})
    b = score_by_key(runs[f"ens_opt_{best}_sarsrch"])[["wape"]].rename(columns={"wape": f"ens_opt_{best}_sarsrch"})
    c = score_by_key(runs["ens_opt_sarsrch"])[["wape"]].rename(columns={"wape": "ens_opt_sarsrch"})
    print((a.join(b).join(c) * 100).round(1).to_string())

    memo_gr = {"gr1": "result_lag1(마지막으로 아는 주)", "gr4": "result_ma4_lag1(마지막 4주 평균)"}
    memos = {}
    for tag in BASES:
        memos[f"lgbm_opt_{tag}"] = (f"튜닝 LightGBM(lgbm_base_ach1_min8_opt) + 변화율 목표: log(1+y) - log(1+{memo_gr[tag]}), "
                                    f"+ search_chg_lag1" + (" (앞쪽 구간으로 고른 기준값)" if tag == best else " (비교용)"))
    memos["sarimax_srch"] = (f"sarimax + 외생 변수 log(1+search_match_lag1). 2~4주 앞은 기준 주의 마지막 검색량 유지. "
                             f"떡류는 검색어 없어 sarimax와 같음. 학습 8주 미만은 지난주 실적 ({SAR_FALLBACK['n']}번)")
    memos[f"ens_opt_{best}_sar"] = f"{gr} + sarimax 1:1 평균"
    memos["ens_opt_sarsrch"] = "lgbm_base_ach1_min8_opt + sarimax_srch 1:1 평균"
    memos[f"ens_opt_{best}_sarsrch"] = f"{gr} + sarimax_srch 1:1 평균"
    for name, memo in memos.items():
        fs = "-" if name == "sarimax_srch" else "A"
        record(runs[name], model=name, feature_set=fs, level="group", memo=memo)
    print("\n기록:", ", ".join(memos))


if __name__ == "__main__":
    main()
