# -*- coding: utf-8 -*-
"""
범위 예측 P10·P50·P90 - 롤링 오차의 분위수 (모델링 B)

실행: 이 파일이 있는 '모델링' 폴더에서  python pi_rolling.py
      (먼저 lgbm_base.py, lgbm_base_ach.py, sarimax_croston.py, tune_optuna.py, ensemble.py를 돌려 results/preds_*.csv가 있어야 해요)
결과: results/experiments.csv에 줄 추가 (모델이름_pi, 모델이름_pi50), results/pi_compare.csv

방법 (handoff_modeling_b.md 4번 추천안)
  - 모델은 다시 학습하지 않고, 이미 있는 롤링 예측 원본(preds_*.csv)에 범위만 붙임 -> 어떤 모델에도 붙음
  - 기준 주 t, h주 앞 예측의 범위는 '맞힐 주가 t보다 앞이라 정답이 이미 나온' 같은 h의 과거 예측 오차로만 만듦
    (t 이후 오차를 쓰면 누수)
  - 오차는 로그 비율 log(1+실제) - log(1+예측). 분류마다 크기가 수십 배 달라서 비율로 봄
  - 같은 분류(품목)의 과거 오차가 5개 이상이면 그 분류 것으로, 아니면 모든 분류를 합친 오차로 분위수 계산
    (합친 오차도 6개 미만이면 범위 없음 = 빈 값, 첫 기준 주 6/29 주 등)
  - lower = 예측 x exp(P10 오차), upper = 예측 x exp(P90 오차)  (1을 더하고 빼는 로그 변환 기준)
  - 마지막에 P10 <= P50 <= P90 정렬, 음수는 0 (test_predict.py 검사 항목)

버전 (기록표에 넣는 것)
  - 모델이름_pi    : 예측(pred)은 그대로, lower·upper만 붙임 -> WAPE·Bias는 원래 모델과 같음
  - 모델이름_pi50  : 예측도 과거 오차의 중앙값(P50)만큼 옮김 -> 계속 적게 예측하는 치우침(Bias)을 과거 오차로 고침
  - 모델이름_pi_cf : _pi와 같되 분위수를 표본 수 보정(split conformal)으로 -> 표본이 적을 때 범위가 좁아지는 문제 보완
  - 모델이름_pi_cf2: _pi_cf와 같되 합친 오차(초반 주)에는 보정 안 함 -> 작은 분류 극단 오차로 범위가 튀는 문제 보완
    + (12/4) 상한을 '그 분류(품목)의 기준 주 이전 실적 최댓값의 2배'로 자름. 예측이 0에 가까운 작은 분류(냉쫄면류·떡국떡)는
      로그 오차가 커서 상한이 실제의 수백 배까지 튐.
      sarimax_croston.py가 예측을 학습 최댓값의 2배로 자르는 것과 같은 규칙. 기준 주 이전 실적만 써서 누수 없음.
      앱 predict.py(모델 연결 담당)도 같은 규칙 -> 앱 점검 점수 = 보고서 점수
  (비교용 _pi_pooled, _pi_cf_pooled, _pi_cf2_nocap(12/2까지의 pi_cf2)는 results/pi_compare.csv에만)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluate import RESULTS, TARGET, coverage, load_panel, record, score, wape, bias

Q_LO, Q_MID, Q_HI = 0.1, 0.5, 0.9
MIN_KEY = 5            # 분류(품목)별 과거 오차가 이만큼 있으면 그 분류 것만 씀
MIN_POOL = 6           # 합친 오차가 이만큼도 없으면 범위를 만들지 않음
CAP_MULT = 2.0         # 상한 <= 기준 주 이전 실적 최댓값 x 2 (pi_cf2)

# (모델 이름, 피처 세트, 단위)
MODELS = [
    ("lgbm_base", "A", "group"),
    ("lgbm_base_ach1_min8", "A", "group"),
    ("lgbm_base_ach1_min8_opt", "A", "group"),          # tune_optuna.py 결과 (먼저 돌려야 함)
    ("sarimax", "-", "group"),
    ("ens_opt_sar", "A", "group"),                      # ensemble.py 결과 (먼저 돌려야 함)
    ("lgbm_base", "A", "item"),
    ("lgbm_base_ach1_min8", "A", "item"),
]


def load_preds(model: str, fs: str, level: str) -> pd.DataFrame:
    p = pd.read_csv(RESULTS / f"preds_{model}_{fs}_{level}.csv", dtype={"key": str},
                    parse_dates=["origin", "week_start"], encoding="utf-8-sig")
    return p


def err_quantiles(lr: pd.Series, conformal: bool = False) -> np.ndarray:
    """과거 오차의 (P10, P50, P90).

    conformal=True면 표본 수 보정(split conformal): 오차를 작은 순으로 r(1)..r(n) 세우고
      아래 = r(floor((n+1) x 0.1)), 위 = r(ceil((n+1) x 0.9))  (1~n 밖이면 가장 작은/큰 값)
    -> 표본이 적을수록 바깥쪽 값을 써서 범위가 넓어짐. n이 19 미만이면 사실상 과거 최솟값~최댓값.
       결과를 보고 고른 숫자가 아니라 정해진 공식이라 평가 구간에 맞춘 것이 아님
    """
    if not conformal:
        return lr.quantile([Q_LO, Q_MID, Q_HI]).to_numpy()
    r = np.sort(lr.to_numpy(dtype=float))
    n = len(r)
    k_lo = int(np.floor((n + 1) * Q_LO))
    k_hi = int(np.ceil((n + 1) * Q_HI))
    lo = r[min(max(k_lo, 1), n) - 1]
    hi = r[min(max(k_hi, 1), n) - 1]
    return np.array([lo, float(np.median(r)), hi])


def history_cap(preds: pd.DataFrame, level: str) -> np.ndarray:
    """줄마다 '그 key의 기준 주(origin) 이전 실적 최댓값 x CAP_MULT'. 이전 실적이 없으면 inf (자르지 않음)."""
    panel = load_panel(level)[["key", "week_start", TARGET]].dropna(subset=[TARGET])
    panel = panel.sort_values(["key", "week_start"])
    panel["prev_max"] = panel.groupby("key")[TARGET].cummax()
    panel["origin"] = panel["week_start"] + pd.Timedelta(weeks=1)      # 이 주까지의 최댓값 = 다음 주 기준 주의 '이전 최댓값'
    # 기준 주 t 이전 최댓값 = t 바로 전 주까지 cummax (merge_asof로 t보다 앞인 마지막 주를 찾음)
    left = preds[["key", "origin"]].reset_index().sort_values("origin")
    right = panel[["key", "origin", "prev_max"]].sort_values("origin")
    m = pd.merge_asof(left, right, on="origin", by="key", direction="backward")
    m = m.set_index("index").loc[preds.index]
    return (m["prev_max"] * CAP_MULT).fillna(np.inf).to_numpy(float)


def add_intervals(preds: pd.DataFrame, per_key: bool = True, shift_p50: bool = False,
                  conformal: bool = False, pool_conformal: bool | None = None,
                  cap: np.ndarray | None = None) -> pd.DataFrame:
    """과거(정답이 나온) 같은 horizon 예측 오차의 분위수로 lower·upper(+ P50 보정)를 붙임.
    pool_conformal: 합친 오차(분류별 표본이 모자랄 때)에도 표본 수 보정을 할지. None이면 conformal과 같음.
      합친 오차에는 크기가 다른 분류(냉쫄면류·떡국떡)의 극단 오차가 섞여 있어서, 보정(=거의 최솟값~최댓값)을 하면
      큰 분류 범위가 수십 배로 튐 (12/2 확인: 면류 7/20 주 상한 88만) -> pi_cf2는 합친 오차엔 보정 안 함"""
    if pool_conformal is None:
        pool_conformal = conformal
    p = preds.copy().reset_index(drop=True)
    p["lr"] = np.log1p(p["actual"].clip(lower=0)) - np.log1p(p["pred"].clip(lower=0))
    base = np.log1p(p["pred"].clip(lower=0).to_numpy())
    lo = np.full(len(p), np.nan)
    mid = p["pred"].to_numpy(dtype=float).copy()
    hi = np.full(len(p), np.nan)

    for (t, h), idx in p.groupby(["origin", "horizon"]).groups.items():
        past = p[(p["horizon"] == h) & (p["week_start"] < t)]       # 정답이 이미 나온 과거 예측만
        if len(past) < MIN_POOL:
            continue
        pool_q = err_quantiles(past["lr"], pool_conformal)
        key_q = {}
        if per_key:
            for k, g in past.groupby("key"):
                if len(g) >= MIN_KEY:
                    key_q[k] = err_quantiles(g["lr"], conformal)
        for i in idx:
            q = key_q.get(p.at[i, "key"], pool_q)
            lo[i] = np.expm1(base[i] + q[0])
            hi[i] = np.expm1(base[i] + q[2])
            if shift_p50:
                mid[i] = np.expm1(base[i] + q[1])

    mid = np.clip(mid, 0, None)
    has = ~np.isnan(lo)
    if cap is not None:                                                  # 상한 자르기 (pi_cf2)
        hi[has] = np.minimum(hi[has], cap[has])
    lo[has] = np.clip(np.minimum(lo[has], mid[has]), 0, None)          # P10 <= P50
    hi[has] = np.clip(np.maximum(hi[has], mid[has]), 0, None)          # P50 <= P90
    p["pred"], p["lower"], p["upper"] = mid, lo, hi
    return p.drop(columns="lr")


def summary(p: pd.DataFrame) -> dict:
    h1 = p[p["horizon"] == 1]
    ok = h1.dropna(subset=["lower", "upper"])
    ok_all = p.dropna(subset=["lower", "upper"])
    width = (ok["upper"] - ok["lower"]).sum() / ok["actual"].sum() if ok["actual"].sum() > 0 else np.nan
    pos = ok[ok["pred"] > 0]
    width_med = float(((pos["upper"] - pos["lower"]) / pos["pred"]).median()) if len(pos) else np.nan
    return {"wape_h1": wape(h1["actual"], h1["pred"]), "bias_h1": bias(h1["actual"], h1["pred"]),
            "cover_h1": coverage(h1["actual"], h1["lower"], h1["upper"]),
            "cover_h1_4": coverage(ok_all["actual"], ok_all["lower"], ok_all["upper"]),
            "width_h1": width,                                   # 범위 폭 합 / 실제 합 (좁을수록 좋음, 튀는 값에 약함)
            "width_med_h1": width_med,                           # 줄마다 범위 폭 / 예측의 중앙값 (보통 줄의 폭)
            "n_h1_with_pi": len(ok), "n_h1": len(h1)}


def main():
    rows = []
    for model, fs, level in MODELS:
        raw = load_preds(model, fs, level).reset_index(drop=True)
        cap = history_cap(raw, level)
        # (이름, 분류별, P50 보정, 분류별 표본 보정, 합친 오차 표본 보정, 상한 자르기)
        versions = [("pi", True, False, False, False, False), ("pi50", True, True, False, False, False),
                    ("pi_pooled", False, False, False, False, False),
                    ("pi_cf", True, False, True, True, False), ("pi_cf_pooled", False, False, True, True, False),
                    ("pi_cf2_nocap", True, False, True, False, False),
                    ("pi_cf2", True, False, True, False, True)]
        for name, per_key, shift, conf, pool_conf, use_cap in versions:
            p = add_intervals(raw, per_key=per_key, shift_p50=shift, conformal=conf, pool_conformal=pool_conf,
                              cap=cap if use_cap else None)
            s = summary(p)
            rows.append({"model": model, "level": level, "version": name, **s})
            if name in ("pi", "pi50", "pi_cf", "pi_cf2"):      # pooled는 비교용으로만 (기록표에 안 넣음)
                how = {"pi_cf": "표본 수 보정(conformal) 분위수",
                       "pi_cf2": "분위수(분류별은 표본 수 보정, 합친 오차는 보정 없이, 상한 <= 기준 주 이전 실적 최댓값 x 2)"
                       }.get(name, "분위수")
                memo = (f"{model} 롤링 예측 + 과거 롤링 오차 {how}(P10·P90, 로그 비율, 분류별 5개 이상이면 분류별, "
                        f"아니면 합침). " + ("P50도 과거 오차 중앙값만큼 보정" if shift else "예측은 그대로"))
                record(p, model=f"{model}_{name}", feature_set=fs, level=level, memo=memo)
            if name == "pi_cf2" and level == "group":
                print(f"\n[{model}_{name} / {level}] horizon별")
                print(score(p).round(3).to_string(index=False))

    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "pi_compare.csv", index=False, encoding="utf-8-sig")
    print("\n[요약] cover = P10~P90 적중률(목표 약 0.8), width_h1 = 범위 폭 합 / 실제 합")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
