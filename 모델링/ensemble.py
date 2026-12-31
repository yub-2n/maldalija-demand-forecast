# -*- coding: utf-8 -*-
"""
앙상블: 서로 다른 모델 예측의 평균 (모델링 B)

실행: 이 파일이 있는 '모델링' 폴더에서  python ensemble.py
      (먼저 sarimax_croston.py, lgbm_base_ach.py, tune_optuna.py를 돌려 results/preds_*.csv가 있어야 해요)
결과: results/experiments.csv에 ens_* 줄, results/preds_ens_*_A_group.csv

왜 섞나
  - LightGBM(lgbm_base_ach1_min8_opt)은 면류·수제비·떡류와 1주 앞에서, SARIMAX는 떡볶이·떡국떡과 2~4주 앞에서 나음.
    둘의 오차가 완전히 같이 움직이지 않아서(1주 앞 log 오차 상관 0.77) 평균을 내면 한쪽의 큰 실수가 줄어요
  - 기존 계획(plan_qty)은 섞지 않음: 그 주 아침에야 나오는 값이고 이겨야 할 기준이라서 (12/1 팀 결정)

규칙 (점수가 부풀지 않게)
  - 모델을 다시 학습하지 않고, 같은 롤링(기준 주·맞힐 주)에서 나온 예측끼리 평균
  - 단순 평균: 고르는 숫자가 없음 -> 평가 구간에 맞출 여지가 없음 (대표로 추천)
  - 가중 평균(_w): 기준 주 t의 가중치는 '맞힐 주가 t보다 앞이라 정답이 이미 나온' 같은 horizon 예측의 WAPE로만 정함
    (가중치 = 1/WAPE를 합이 1이 되게). 과거 줄이 MIN_PAST개 미만이면 단순 평균
  - 분류 단위만 (SARIMAX가 분류만 있음)

앙상블 (모두 원료 뺀 버전이라 세트 A로 기록)
  - ens_opt_sar   : lgbm_base_ach1_min8_opt + sarimax 단순 평균 (추천)
  - ens_opt_sar_w : 위 둘을 과거 오차로 가중 평균
  - ens_3         : 위 둘 + lgbm_base_ach1_min8 (튜닝 전) 단순 평균
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluate import RESULTS, record, score, wape

MIN_PAST = 6
MEMBERS = {
    "opt": "lgbm_base_ach1_min8_opt_A_group",
    "sar": "sarimax_-_group",
    "ach": "lgbm_base_ach1_min8_A_group",
}
NAMES = {"opt": "lgbm_base_ach1_min8_opt", "sar": "sarimax", "ach": "lgbm_base_ach1_min8"}


def load_members() -> pd.DataFrame:
    """같은 (분류, 기준 주, 맞힐 주, horizon) 줄끼리 모델 예측을 옆으로 붙임."""
    out = None
    for k, f in MEMBERS.items():
        p = pd.read_csv(RESULTS / f"preds_{f}.csv", dtype={"key": str}, parse_dates=["origin", "week_start"],
                        encoding="utf-8-sig")
        p = p[["key", "origin", "week_start", "horizon", "actual", "plan", "pred"]].rename(columns={"pred": k})
        out = p if out is None else out.merge(p, on=["key", "origin", "week_start", "horizon", "actual", "plan"],
                                              how="inner")
    return out.reset_index(drop=True)


def simple_avg(d: pd.DataFrame, members: list) -> pd.Series:
    return d[members].mean(axis=1)


def weighted_avg(d: pd.DataFrame, members: list) -> tuple[pd.Series, pd.DataFrame]:
    """기준 주·horizon마다 과거(정답 나온) 예측의 WAPE로 가중치를 정해서 평균."""
    pred = simple_avg(d, members).copy()
    wrows = []
    for (t, h), idx in d.groupby(["origin", "horizon"]).groups.items():
        past = d[(d["horizon"] == h) & (d["week_start"] < t)]
        if len(past) < MIN_PAST:
            w = np.full(len(members), 1 / len(members))
        else:
            inv = np.array([1 / max(wape(past["actual"], past[m]), 1e-6) for m in members])
            w = inv / inv.sum()
        pred.loc[idx] = d.loc[idx, members].to_numpy() @ w
        wrows.append({"origin": t, "horizon": h, **{f"w_{m}": round(x, 3) for m, x in zip(members, w)}})
    return pred, pd.DataFrame(wrows)


def to_preds(d: pd.DataFrame, pred: pd.Series) -> pd.DataFrame:
    p = d[["key", "origin", "week_start", "horizon", "actual", "plan"]].copy()
    p["pred"] = pred.clip(lower=0).to_numpy()
    p["lower"] = np.nan
    p["upper"] = np.nan
    return p[["key", "origin", "week_start", "horizon", "pred", "lower", "upper", "actual", "plan"]]


def main():
    d = load_members()
    print(f"맞춘 줄 {len(d)}개 (분류 6개 x 기준 주 15개 x horizon, 채점 줄만)")

    runs = []
    p = to_preds(d, simple_avg(d, ["opt", "sar"]))
    runs.append(("ens_opt_sar", p, "lgbm_base_ach1_min8_opt + sarimax 단순 평균 (1:1). 다시 학습 안 함, 고른 숫자 없음"))
    pw, weights = weighted_avg(d, ["opt", "sar"])
    runs.append(("ens_opt_sar_w", to_preds(d, pw),
                 f"lgbm_base_ach1_min8_opt + sarimax 가중 평균. 가중치는 기준 주 이전에 정답 나온 같은 horizon 예측의 "
                 f"1/WAPE (과거 {MIN_PAST}줄 미만이면 1:1)"))
    runs.append(("ens_3", to_preds(d, simple_avg(d, ["opt", "sar", "ach"])),
                 "lgbm_base_ach1_min8_opt + sarimax + lgbm_base_ach1_min8 단순 평균 (1:1:1)"))
    weights.to_csv(RESULTS / "ensemble_weights.csv", index=False, encoding="utf-8-sig")

    for name, preds, memo in runs:
        row = record(preds, model=name, feature_set="A", level="group", memo=memo)
        print(f"\n[{name} / group] WAPE h1 {row['wape_h1']} (추석 뺀 {row['wape_h1_no_chuseok']})  "
              f"h1~4 평균 {row['wape_h1_4_mean']}  Bias h1 {row['bias_h1']}  계획보다 나음? {row['beats_plan_h1']}")
        print(score(preds).round(3).to_string(index=False))

    w = weights.groupby("horizon")[["w_opt", "w_sar"]].mean().round(2)
    print("\n[가중 평균 가중치, 기준 주 평균] horizon별 (opt = LightGBM, sar = SARIMAX)")
    print(w.to_string())


if __name__ == "__main__":
    main()
