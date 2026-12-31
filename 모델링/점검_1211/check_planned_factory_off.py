"""n_factory_off를 '미리 알 수 있는 쉰 날'(선거일·추석)만 센 값으로 바꿔 다시 돌림. 6/1 주 2→1(6/4 뺌), 9/14 주 1→0(9/19 뺌)."""
import json, sys, warnings
from pathlib import Path
MODEL_DIR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(MODEL_DIR)); sys.stdout.reconfigure(encoding="utf-8"); warnings.filterwarnings("ignore")
import pandas as pd
import sarimax_croston as sc
from evaluate import feature_sets, load_panel, rolling_forecast
from lgbm_base_ach import add_plan_ach, load_fixed_items, make_switch
params = json.load(open(MODEL_DIR / "results" / "optuna_best_params.json", encoding="utf-8"))["params"]
base = load_panel("group")
fix = {pd.Timestamp("2026-06-01"): 1.0, pd.Timestamp("2026-09-14"): 0.0}
for wk, v in fix.items():
    base.loc[base.week_start == wk, "n_factory_off"] = v
print(base.groupby("week_start")["n_factory_off"].first().loc[lambda s: s > 0])
panel = add_plan_ach(base, load_fixed_items())
set_a = feature_sets(base)["A"]
rolling_forecast(panel, make_switch(set_a, set_a + ["plan_ach_ma4_lag1"], 8, params)).to_csv(OUT / "preds_lgbm_opt_planned.csv", index=False, encoding="utf-8-sig")
rolling_forecast(base, sc.sarimax_model).to_csv(OUT / "preds_sarimax_planned.csv", index=False, encoding="utf-8-sig")
print("done")
