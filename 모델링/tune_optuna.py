# -*- coding: utf-8 -*-
"""
LightGBM Optuna 튜닝 (모델링 B)

실행: 이 파일이 있는 '모델링' 폴더에서  python tune_optuna.py            (기본 40번 시도)
                                         python tune_optuna.py --trials=60
필요: pip install optuna lightgbm
결과: results/optuna_trials.csv, results/optuna_best_params.json,
      results/experiments.csv에 *_opt 줄 (분류·품목, 세트 A·B)

과적합 막는 규칙 (handoff_modeling_b.md 5번)
  - 튜닝은 앞쪽 기준 주(6/29~8/24 주)로만 하고, 점수도 맞힐 주가 8/24 주 이하인 예측만 봄
    -> 8/31~10/5 주는 튜닝 때 한 번도 안 본 구간. 보고는 전체 구간(6/29~10/5 주) 점수로 하고,
       '튜닝 때 안 본 구간(8/31~10/5 주)' 점수도 따로 비교
  - 탐색 범위를 좁게: 잎 2~8, 잎당 최소 줄 3~10, 학습률 0.03~0.1, 트리 100~400
  - 손실(L1), log 목표, h별 직접 예측, key 범주형은 lgbm_base와 같게 고정
  - 튜닝 대상: lgbm_base_ach1_min8 (세트 A 대표 후보), 목표 = 분류 WAPE h1
  - 1번째 시도는 지금 기본값(lgbm_base.PARAMS)으로 해서 기본값보다 나은지 바로 보이게 함
evaluate.py는 고치지 않고, 튜닝하는 동안만 evaluate.origins()를 앞쪽 기준 주로 바꿔 씀 (끝나면 되돌림)
"""
from __future__ import annotations

import json
import sys
import warnings

import optuna
import pandas as pd

import evaluate as ev
from evaluate import feature_sets, load_panel, record, rolling_forecast, score, wape, bias
from lgbm_base import PARAMS, make_lgbm
from lgbm_base_ach import add_plan_ach, load_fixed_items, make_switch

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

TUNE_LAST = pd.Timestamp("2026-08-24")          # 튜닝에 쓰는 마지막 기준 주 = 마지막 채점 주
HOLDOUT_FIRST = pd.Timestamp("2026-08-31")      # 튜닝 때 안 본 구간 시작
ACH = ["plan_ach_ma4_lag1"]
MIN_WEEKS = 8


ALL_ORIGINS = ev.origins()                      # 바꾸기 전에 원래 기준 주 목록을 받아 둠


def tune_origins() -> list:
    return [t for t in ALL_ORIGINS if t <= TUNE_LAST]


def run_window(panel, fn, origins_fn=None):
    """origins_fn이 있으면 그 기준 주로만 롤링 (evaluate.origins를 잠깐 바꿨다가 되돌림)."""
    if origins_fn is None:
        return rolling_forecast(panel, fn)
    keep = ev.origins
    ev.origins = origins_fn
    try:
        return rolling_forecast(panel, fn)
    finally:
        ev.origins = keep


def params_from(trial_params: dict) -> dict:
    p = dict(PARAMS)
    p.update(trial_params)
    return p


def window_scores(preds: pd.DataFrame, first=None, last=None) -> dict:
    d = preds[preds["horizon"] == 1]
    if first is not None:
        d = d[d["week_start"] >= first]
    if last is not None:
        d = d[d["week_start"] <= last]
    return {"wape_h1": wape(d["actual"], d["pred"]), "bias_h1": bias(d["actual"], d["pred"]), "n": len(d)}


def main():
    n_trials = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--trials=")), 40)
    fixed = load_fixed_items()

    g_base = load_panel("group")
    g_panel = add_plan_ach(g_base)
    g_sets = feature_sets(g_base)

    def objective(trial: optuna.Trial) -> float:
        tp = {"num_leaves": trial.suggest_int("num_leaves", 2, 8),
              "min_child_samples": trial.suggest_int("min_child_samples", 3, 10),
              "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.1, log=True),
              "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50)}
        params = params_from(tp)
        fn = make_switch(g_sets["A"], g_sets["A"] + ACH, MIN_WEEKS, params)
        preds = run_window(g_panel, fn, tune_origins)
        s = window_scores(preds, last=TUNE_LAST)
        trial.set_user_attr("bias_h1", s["bias_h1"])
        return s["wape_h1"]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial({k: PARAMS[k] for k in ("num_leaves", "min_child_samples", "learning_rate", "n_estimators")})
    study.optimize(objective, n_trials=n_trials)

    trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs"))
    trials.to_csv(ev.RESULTS / "optuna_trials.csv", index=False, encoding="utf-8-sig")
    best = params_from(study.best_params)
    default_tune = study.trials[0].value
    print(f"튜닝 구간(기준 주 6/29~8/24, 맞힐 주 8/24 이하) 분류 WAPE h1: 기본값 {default_tune:.4f} -> 최고 {study.best_value:.4f} "
          f"(시도 {n_trials}번, 최고는 {study.best_trial.number}번째)")
    print("최고 파라미터:", study.best_params)
    with open(ev.RESULTS / "optuna_best_params.json", "w", encoding="utf-8") as f:
        json.dump({"params": best, "tune_window": "기준 주 6/29~8/24, 맞힐 주 8/24 이하, 분류 WAPE h1",
                   "n_trials": n_trials, "tune_wape_default": default_tune, "tune_wape_best": study.best_value},
                  f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------ 전체 구간으로 다시 평가·기록
    memo_p = (f"Optuna {n_trials}번, 앞쪽 기준 주(6/29~8/24)로만 튜닝. 잎 {best['num_leaves']}, "
              f"최소 줄 {best['min_child_samples']}, 학습률 {best['learning_rate']:.3f}, 트리 {best['n_estimators']}")
    runs = [  # (이름, 세트, 달성률 넣기)
        ("lgbm_base_opt", "A", False),
        ("lgbm_base_ach1_min8_opt", "A", True),
        ("lgbm_purchase_ach1_min8_opt", "B", True),
    ]
    compare = []
    for level in ("group", "item"):
        base = g_base if level == "group" else load_panel("item")
        panel = g_panel if level == "group" else add_plan_ach(base, fixed)
        sets = feature_sets(base)
        for name, fs, use_ach in runs:
            if name == "lgbm_base_opt" and level == "item":
                continue
            fn = (make_switch(sets[fs], sets[fs] + ACH, MIN_WEEKS, best) if use_ach else make_lgbm(sets[fs], best))
            preds = rolling_forecast(panel, fn)
            what = "세트 B + 달성률 1칸, 학습 8주 미만은 끔. 원료는 임의 데이터. " if fs == "B" else (
                "세트 A + 달성률 1칸, 학습 8주 미만은 끔. " if use_ach else "세트 A(lgbm_base) 피처 그대로. ")
            row = record(preds, model=name, feature_set=fs, level=level, memo=what + memo_p)
            print(f"\n[{name} / {level}] WAPE h1 {row['wape_h1']} (추석 뺀 {row['wape_h1_no_chuseok']})  "
                  f"h1~4 평균 {row['wape_h1_4_mean']}  Bias h1 {row['bias_h1']}  계획보다 나음? {row['beats_plan_h1']}")
            print(score(preds).round(3).to_string(index=False))
            if level == "group":
                compare.append((name, preds))

    # ------------------------------------------------------------------ 튜닝 때 안 본 구간 비교 (분류, h1)
    print("\n[튜닝 때 안 본 구간 8/31~10/5 주, 분류 WAPE h1] 기본값 vs 튜닝")
    ref = {"lgbm_base_opt": "lgbm_base_A_group", "lgbm_base_ach1_min8_opt": "lgbm_base_ach1_min8_A_group",
           "lgbm_purchase_ach1_min8_opt": "lgbm_purchase_ach1_min8_B_group"}
    for name, preds in compare:
        old = pd.read_csv(ev.RESULTS / f"preds_{ref[name]}.csv", dtype={"key": str}, parse_dates=["week_start"],
                          encoding="utf-8-sig")
        a = window_scores(old, first=HOLDOUT_FIRST)
        b = window_scores(preds, first=HOLDOUT_FIRST)
        print(f"  {ref[name]:<32} {a['wape_h1']:.4f}  ->  {name:<28} {b['wape_h1']:.4f}   (줄 {b['n']})")


if __name__ == "__main__":
    main()
