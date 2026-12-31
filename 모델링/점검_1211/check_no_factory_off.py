"""n_factory_off(맞힐 주의 공장 쉰 날 수)를 빼면 점수가 얼마나 바뀌는지 확인 (12/11, 보고서 한계용).
모델링 폴더의 코드를 그대로 불러 쓰고, 결과는 이 스크래치 폴더에만 저장 (results/는 건드리지 않음)."""
import json
import sys
import warnings
from pathlib import Path

MODEL_DIR = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(MODEL_DIR))
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sarimax_croston as sc
from evaluate import feature_sets, load_panel, rolling_forecast
from lgbm_base_ach import add_plan_ach, load_fixed_items, make_switch
from statsmodels.tsa.statespace.sarimax import SARIMAX

params = json.load(open(MODEL_DIR / "results" / "optuna_best_params.json", encoding="utf-8"))["params"]
ACH = ["plan_ach_ma4_lag1"]

base = load_panel("group")
panel = add_plan_ach(base, load_fixed_items())
set_a = feature_sets(base)["A"]
set_a_nofo = [c for c in set_a if c != "n_factory_off"]
print("세트 A 칸 수", len(set_a), "→", len(set_a_nofo))


def lgbm(cols):
    return rolling_forecast(panel, make_switch(cols, cols + ACH, 8, params))


def fit_best_noexog(y):
    best = None
    for order in sc.ORDERS:
        try:
            m = SARIMAX(y, order=order, trend="c" if order[1] == 0 else "n",
                        enforce_stationarity=True, enforce_invertibility=True).fit(disp=False)
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(m.aic) and (best is None or m.aic < best[0]):
            best = (m.aic, order, m)
    return best


def sarimax_noexog(history, future, origin):
    out = []
    for k, g in history.sort_values("week_start").groupby("key"):
        fut = future[future["key"] == k].sort_values("week_start")
        if len(fut) == 0:
            continue
        y = np.log1p(g["result_qty"].to_numpy(float))
        best = fit_best_noexog(y) if len(g) >= sc.MIN_WEEKS else None
        if best is None:
            pred = np.repeat(g["result_qty"].iloc[-1], len(fut))
        else:
            fc = np.clip(np.asarray(best[2].forecast(steps=len(fut))), 0, y.max() + np.log(2))
            pred = np.expm1(fc)
        o = fut[["key", "week_start"]].copy()
        o["pred"] = np.clip(pred, 0, None)
        out.append(o)
    return pd.concat(out, ignore_index=True)


runs = {
    "lgbm_opt": lambda: lgbm(set_a),
    "lgbm_opt_nofo": lambda: lgbm(set_a_nofo),
    "sarimax_nofo": lambda: rolling_forecast(base, sarimax_noexog),
}
for name, f in runs.items():
    p = f()
    p.to_csv(OUT / f"preds_{name}.csv", index=False, encoding="utf-8-sig")
    print("saved", name, len(p))
