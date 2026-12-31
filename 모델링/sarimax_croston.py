# -*- coding: utf-8 -*-
"""
SARIMAX (분류별)와 Croston·SBA (몰아서 만드는 품목) (모델링 A)

실행: 이 파일이 있는 '모델링' 폴더에서  python sarimax_croston.py
필요: pip install statsmodels
결과: results/experiments.csv에 줄 추가, results/preds_*.csv,
      results/sarimax_ljungbox.csv (마지막 기준 주 모델의 잔차 검정)

1) SARIMAX (분류 6개 각각)
   - log(1 + 주간 생산량)에 ARIMA(p,d,q), p·d·q는 0 또는 1 중 AIC가 가장 작은 것 (기준 주마다 다시 고름)
   - 외생 변수: n_factory_off (그 주 공장 쉰 날 수, 미리 알 수 있는 달력 값)
   - 계절 차수는 넣지 않음: 데이터가 19주뿐이라 1년 계절을 잡을 수 없음
   - 정상성·가역성 제약을 켜고, 예측은 학습 기간 최댓값의 2배까지로 자름 (표본이 작아 예측이 폭주하는 것 방지)
   - 학습 주가 8주보다 적으면 (6/29~7/20 기준 주) 지난주 실적으로 대신함 (memo에 적음)
   - Ljung-Box: 마지막 기준 주(10/5 주) 모델의 잔차에 자기상관이 남았는지 (lag 4, p > 0.05면 OK)

2) Croston·SBA (품목)
   - 생산한 주의 양과 생산 간격을 따로 지수평활해서 "주당 평균 생산량"을 예측 (SBA는 편향 보정판)
   - 몰아서 만드는 품목(batch_item 10개)을 위한 방법이라, 그 10개만 따로 비교한 줄도 기록 (level = item_batch)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

from evaluate import ITEM_FLAGS, load_panel, record, rolling_forecast, score, wape, bias

warnings.filterwarnings("ignore")

ORDERS = [(p, d, q) for p in (0, 1) for d in (0, 1) for q in (0, 1)]
MIN_WEEKS = 8
EXOG = ["n_factory_off"]


# --------------------------------------------------------------------------- SARIMAX
def fit_best(y: np.ndarray, x: np.ndarray):
    best = None
    for order in ORDERS:
        try:
            m = SARIMAX(y, exog=x, order=order, trend="c" if order[1] == 0 else "n",
                        enforce_stationarity=True, enforce_invertibility=True).fit(disp=False)
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(m.aic) and (best is None or m.aic < best[0]):
            best = (m.aic, order, m)
    return best


FALLBACKS = {"n": 0}


def sarimax_model(history: pd.DataFrame, future: pd.DataFrame, origin) -> pd.DataFrame:
    out = []
    for k, g in history.sort_values("week_start").groupby("key"):
        fut = future[future["key"] == k].sort_values("week_start")
        if len(fut) == 0:
            continue
        y = np.log1p(g["result_qty"].to_numpy(float))
        best = fit_best(y, g[EXOG].to_numpy(float)) if len(g) >= MIN_WEEKS else None
        if best is None:
            FALLBACKS["n"] += 1
            pred = np.repeat(g["result_qty"].iloc[-1], len(fut))
        else:
            fc = np.asarray(best[2].forecast(steps=len(fut), exog=fut[EXOG].to_numpy(float)))
            fc = np.clip(fc, 0, y.max() + np.log(2))       # 학습 기간 최댓값의 2배를 넘지 않게 (작은 표본 폭주 방지)
            pred = np.expm1(fc)
        o = fut[["key", "week_start"]].copy()
        o["pred"] = np.clip(pred, 0, None)
        out.append(o)
    return pd.concat(out, ignore_index=True)


def ljung_box_last(panel: pd.DataFrame) -> pd.DataFrame:
    """10/5 주까지 전부로 학습한 모델의 잔차 검정 (분류별)."""
    rows = []
    for k, g in panel.sort_values("week_start").groupby("key"):
        y = np.log1p(g["result_qty"].to_numpy(float))
        best = fit_best(y, g[EXOG].to_numpy(float))
        lb = acorr_ljungbox(best[2].resid[1:], lags=[4], return_df=True)
        rows.append({"key": k, "order": str(best[1]), "aic": round(best[0], 2),
                     "lb_stat": round(float(lb["lb_stat"].iloc[0]), 3),
                     "lb_pvalue": round(float(lb["lb_pvalue"].iloc[0]), 3),
                     "ok_p_gt_0.05": bool(lb["lb_pvalue"].iloc[0] > 0.05)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Croston·SBA
def croston(y: np.ndarray, alpha: float = 0.2, sba: bool = True) -> float:
    """주당 평균 생산량 예측. 생산한 주가 없으면 0."""
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0:
        return 0.0
    z, p, last = y[nz[0]], nz[0] + 1.0, nz[0]
    for i in nz[1:]:
        z = z + alpha * (y[i] - z)
        p = p + alpha * ((i - last) - p)
        last = i
    f = z / p
    return float(f * (1 - alpha / 2)) if sba else float(f)


def make_croston(alpha: float = 0.2, sba: bool = True):
    def fn(history, future, origin):
        level = {k: croston(g.sort_values("week_start")["result_qty"].to_numpy(float), alpha, sba)
                 for k, g in history.groupby("key")}
        o = future[["key", "week_start"]].copy()
        o["pred"] = o["key"].map(level).fillna(0.0)
        return o
    return fn


def subset_scores(path_pattern: str, keys: set) -> dict:
    """저장된 예측 파일에서 일부 품목만 골라 horizon 1 점수."""
    p = pd.read_csv(path_pattern, dtype={"key": str}, parse_dates=["week_start"], encoding="utf-8-sig")
    d = p[(p["key"].isin(keys)) & (p["horizon"] == 1)]
    return {"wape_h1": wape(d["actual"], d["pred"]), "bias_h1": bias(d["actual"], d["pred"]),
            "plan_wape_h1": wape(d["actual"], d["plan"])}


def main():
    # ---- SARIMAX (분류)
    panel = load_panel("group")
    preds = rolling_forecast(panel, sarimax_model)
    n_fb = FALLBACKS["n"]
    row = record(preds, model="sarimax", feature_set="-", level="group",
                 memo=f"분류별 ARIMA(p,d,q in 0/1, AIC) on log1p + 외생 n_factory_off, 정상성 제약, 최댓값 2배 자름. "
                      f"학습 8주 미만은 지난주 실적으로 대신 ({n_fb}번)")
    print(f"[sarimax / group] WAPE h1 {row['wape_h1']} (추석 뺀 {row['wape_h1_no_chuseok']}) "
          f"h1~4 {row['wape_h1_4_mean']} Bias h1 {row['bias_h1']} (대신한 횟수 {n_fb})")
    print(score(preds).round(3).to_string(index=False))
    lb = ljung_box_last(panel)
    lb.to_csv("results/sarimax_ljungbox.csv", index=False, encoding="utf-8-sig")
    print("\nLjung-Box (10/5 주까지 학습, lag 4):")
    print(lb.to_string(index=False))

    # ---- Croston·SBA (품목)
    flags = pd.read_csv(ITEM_FLAGS, dtype={"item_cd": str}, encoding="utf-8-sig")
    batch = set(flags.loc[flags["batch_item"] == 1, "item_cd"])
    item = load_panel("item")
    for name, sba in (("croston_sba", True), ("croston", False)):
        preds = rolling_forecast(item, make_croston(0.2, sba))
        record(preds, model=name, feature_set="-", level="item", memo=f"alpha 0.2, {'SBA 보정' if sba else '보정 없음'}")
        b = preds[preds["key"].isin(batch)]
        row = record(b, model=name, feature_set="-", level="item_batch",
                     memo=f"몰아서 만드는 품목 10개만. alpha 0.2, {'SBA 보정' if sba else '보정 없음'}")
        print(f"\n[{name} / item_batch] WAPE h1 {row['wape_h1']} Bias h1 {row['bias_h1']} 계획보다 나음? {row['beats_plan_h1']}")

    print("\n몰아서 만드는 품목 10개, horizon 1 비교:")
    for f in ("plan_-_item", "naive_last_-_item", "baseline_ma4_-_item", "lgbm_base_A_item",
              "croston_sba_-_item", "croston_-_item"):
        s = subset_scores(f"results/preds_{f}.csv", batch)
        print(f"  {f:22s} WAPE {s['wape_h1']:.3f}  Bias {s['bias_h1']:+.3f}  (같은 줄 계획 WAPE {s['plan_wape_h1']:.3f})")


if __name__ == "__main__":
    main()
