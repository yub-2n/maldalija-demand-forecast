# -*- coding: utf-8 -*-
"""
PlanCast 앱용 predict() (모델-앱 약속 버전, 12/4 작성 · 대표 모델 확정)

실행: 이 파일이 있는 '모델링' 폴더에서
    python predict.py              # 2026-10-12 주부터 4주, 분류 예측을 화면에 보여 줌
    python predict.py --item       # 품목 예측
    python predict.py --check      # 롤링 결과(results/preds_*.csv)와 똑같이 나오는지 확인
    python predict.py --save       # results/model.pkl 저장 (파라미터·피처 목록·마지막 학습 모델)
앱 확인: 결과물/plancast/contract 폴더에서  python test_predict.py  (6/6 통과해야 함)

어떤 모델인가 (팀 대표 모델로 확정. 모델링 B 추천안 그대로)
  - 분류(level="group"): ens_opt_sar = 튜닝 LightGBM(lgbm_base_ach1_min8_opt) + SARIMAX 1:1 평균
  - 품목(level="item")  : 튜닝 LightGBM(lgbm_base_ach1_min8_opt) 하나 (SARIMAX는 분류만 있음)
  - 범위(lower = P10, upper = P90): _pi_cf2 = 과거 롤링 오차의 분위수 (분류별 표본 5개 이상이면 그 분류 것 +
    표본 수 보정, 아니면 모든 분류를 합친 오차의 분위수). pi_rolling.py와 같은 계산
  - 범위 상한(upper)은 그 분류(품목)의 학습 기간(start_week 이전) 실적 최댓값의 2배까지로 자름 (12/4 모델 담당 피드백 1번).
    작은 분류(냉쫄면류·떡국떡)는 예측이 0에 가까워 로그 오차 분위수로 만든 상한이 수백 배로 튀기 때문.
    sarimax_croston.py가 예측을 학습 최댓값의 2배로 자르는 것과 같은 규칙. 자른 뒤에도 lower <= pred <= upper
  - 품목 범위는 폭이 매우 넓어서(보통 예측의 수십 배) 앱에서는 분류 범위만 쓰는 것을 추천 (summary_modeling_b.md 6-2)
  - 품목 결과에는 실적 0인 품목(evaluate.EXCLUDE_ITEMS)도 pred = lower = upper = 0으로 붙임
    (채점용 load_panel("item")에서는 빠져 있음, handoff_modeling_b.md 8번)

약속 규칙 (결과물/plancast/contract/predict_baseline.py와 같음)
  1. 결과 칸: level, key, name, week_start, horizon, pred, lower, upper, model. key는 글자
  2. start_week 이전 데이터만 씀. 과거 주를 넣으면 그대로 백테스트가 됨
  3. start_week는 '데이터 마지막 주의 다음 주'(지금은 2026-10-12)까지만. 그 뒤는 ValueError
  4. 모델은 predict()를 부를 때마다 start_week 이전 주로 다시 학습 (12/2 팀 합의)

계산 방법 (evaluate.py 롤링과 같은 구조)
  - 기준 주 t의 예측 = evaluate.rolling_forecast()가 기준 주 t에서 하는 것과 똑같이 history/future를 잘라서 예측
    -> start_week가 6/29~10/5 주면 롤링 예측과 같은 숫자가 나옴 (--check로 확인)
  - 범위: 6/29 주부터 start_week 전 주까지 모든 기준 주를 롤링으로 다시 돌려, 맞힐 주가 start_week보다 앞인
    (정답이 나온) 예측의 오차만 씀. 한 번 계산한 기준 주는 기억해 둬서 두 번째 부르는 것부터는 빠름
  - 데이터 다음 주(10/12 주) 줄은 features_weekly.csv에 없어서 여기서 만듦:
      지난주 실적 칸 = 10/5 주까지 실적, 검색량 칸 = 외부데이터 10/5 주 값, 달력 칸 = 아래 FUTURE_CALENDAR
    (make_features.py와 같은 규칙. --check에서 10/5 주 줄을 같은 방법으로 만들어 원본과 같은지 확인)
  - 원료(purchase_) 칸은 쓰지 않음 (세트 A). 이번 주 계획(plan_qty)도 쓰지 않음 (12/1 팀 결정)

데이터가 늘어날 때 (12~1월 데이터)
  - 먼저 전처리/make_features.py를 다시 돌려 features_weekly.csv를 갱신할 것. predict()는 plan_result_daily.csv가
    아니라 features_weekly.csv를 읽어서, 갱신하지 않으면 앱 데이터와 모델 데이터의 마지막 주가 어긋남
  - 데이터 마지막 주 뒤 달력(공휴일·공장 쉰 날)은 아래 FUTURE_CALENDAR에 적기 (안 적으면 0으로 가정)

이 파일은 evaluate.py·lgbm_base_ach.py·sarimax_croston.py의 함수를 가져다 쓰기만 하고 고치지 않음
"""
from __future__ import annotations

import pickle
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:                      # 앱(core.py)이 다른 폴더에서 이 파일을 불러도 import 되게
    sys.path.insert(0, str(HERE))

import evaluate as ev  # noqa: E402
from lgbm_base_ach import add_plan_ach, load_fixed_items, make_switch  # noqa: E402
from sarimax_croston import sarimax_model  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = HERE.parent
EXT_WEEKLY = ROOT / "외부데이터" / "정리본" / "ext_merged_weekly.csv"

COLS = ["level", "key", "name", "week_start", "horizon", "pred", "lower", "upper", "model"]
MODEL_NAME = {"group": "ens_opt_sar_pi_cf2", "item": "lgbm_base_ach1_min8_opt_pi_cf2"}

# tune_optuna.py 결과 (results/optuna_best_params.json, 12/2). 파일이 없어도 돌게 숫자를 그대로 적어 둠
OPT_PARAMS = dict(objective="regression_l1", n_estimators=250, learning_rate=0.03500383907533024,
                  num_leaves=8, min_child_samples=3, random_state=42, verbose=-1)
ACH = ["plan_ach_ma4_lag1"]
MIN_WEEKS = 8                                      # 학습 주가 8주 미만이면 달성률 없이 (lgbm_base_ach1_min8)
HORIZONS = (1, 2, 3, 4)

# 범위 (pi_rolling.py와 같은 값)
Q_LO, Q_MID, Q_HI = 0.1, 0.5, 0.9
MIN_KEY = 5
MIN_POOL = 6

FIRST_START = ev.EVAL_START                        # 가장 이른 start_week = 6/29 주 (학습 4주)
# 데이터 마지막 주 뒤 달력 (week_start: (n_holiday, n_factory_off)). 적지 않은 주는 (0, 0)
# 2026-10-12 ~ 11-02 주는 공휴일이 없음. 12~1월 데이터가 오면 외부데이터에 달력이 들어가니 여기는 비워도 됨
FUTURE_CALENDAR: dict = {}


# --------------------------------------------------------------------------- 데이터
def _last_week() -> pd.Timestamp:
    return _base_panel("group")["week_start"].max()


def week_limits() -> tuple[pd.Timestamp, pd.Timestamp]:
    """넣을 수 있는 start_week: (가장 이른 주, 가장 늦은 주 = 데이터 마지막 주의 다음 주)."""
    return FIRST_START, _last_week() + pd.Timedelta(weeks=1)


@lru_cache(maxsize=None)
def _base_panel(level: str) -> pd.DataFrame:
    return ev.load_panel(level)


@lru_cache(maxsize=None)
def _all_item_names() -> dict:
    """채점에서 빠진 품목(EXCLUDE_ITEMS)까지 포함한 품목 코드 -> 이름."""
    p = ev.load_panel("item", exclude_items=False)
    return p.drop_duplicates("key").set_index("key")["name"].astype(str).to_dict()


@lru_cache(maxsize=None)
def _ext_search() -> pd.DataFrame:
    """외부데이터 주간 검색량 (빈칸은 앞 값으로, make_features.py와 같게)."""
    ext = pd.read_csv(EXT_WEEKLY, parse_dates=["week_start"]).sort_values("week_start")
    cols = [c for c in ext.columns if c.startswith("search_")]
    ext[cols] = ext[cols].ffill()
    return ext[["week_start"] + cols].reset_index(drop=True)


def _match_col(base: pd.DataFrame) -> dict:
    """분류 -> search_match_lag1에 들어가는 검색량 칸 (기존 줄에서 값이 같은 칸을 찾음, 떡류처럼 없으면 None)."""
    search_cols = [c for c in base.columns if c.startswith("search_") and c != "search_match_lag1"]
    out = {}
    for grp, g in base.groupby("group"):
        g = g.dropna(subset=["search_match_lag1"])
        out[grp] = next((c for c in search_cols if len(g) and np.allclose(g[c], g["search_match_lag1"])), None)
    return out


def make_week_rows(base: pd.DataFrame, week: pd.Timestamp, with_lags: bool) -> pd.DataFrame:
    """features_weekly.csv에 없는 주(week)의 줄을 만듦. base에는 week 이전 주만 있어야 함.
    with_lags=True면 '_lag' 칸을 week 이전 값으로 채움 (기준 주 줄), False면 달력 칸만."""
    hist = base[base["week_start"] < week].sort_values(["key", "week_start"])
    info = hist.groupby("key").tail(1)[["level", "key", "name", "group"]]
    rows = info.copy()
    rows["week_start"] = week
    rows[ev.TARGET] = np.nan
    rows[ev.PLAN] = np.nan
    n_hol, n_off = FUTURE_CALENDAR.get(f"{week:%Y-%m-%d}", (0, 0))
    rows["n_holiday"] = float(n_hol)
    rows["n_factory_off"] = float(n_off)
    rows["is_chuseok_week"] = int(week == ev.CHUSEOK_WEEK)
    rows["week_of_year"] = int(week.isocalendar()[1])
    rows["month"] = week.month
    if with_lags:
        res = hist.groupby("key")[ev.TARGET]
        rows["result_lag1"] = rows["key"].map(res.apply(lambda s: s.iloc[-1]))
        rows["result_lag2"] = rows["key"].map(res.apply(lambda s: s.iloc[-2] if len(s) > 1 else np.nan))
        rows["result_ma4_lag1"] = rows["key"].map(res.apply(lambda s: round(s.iloc[-4:].mean(), 1)))
        ext = _ext_search()
        prev = ext[ext["week_start"] < week].tail(1)              # 지난주 검색량 (없으면 그 전 값)
        for c in [c for c in ext.columns if c.startswith("search_")]:
            rows[f"{c}_lag1"] = float(prev[c].iloc[0]) if len(prev) else np.nan
        match = _match_col(base)
        rows["search_match_lag1"] = [rows.at[i, match[g]] if match.get(g) else np.nan
                                     for i, g in zip(rows.index, rows["group"])]
    return rows.reindex(columns=base.columns)


@lru_cache(maxsize=None)
def _panel(level: str) -> tuple[pd.DataFrame, tuple]:
    """features_weekly + 데이터 다음 4주 줄 + 계획 달성률 칸. (패널, 세트 A 칸)."""
    base = _base_panel(level)
    cols = tuple(ev.feature_sets(base)["A"])
    last = base["week_start"].max()
    extra = [make_week_rows(base, last + pd.Timedelta(weeks=i), with_lags=(i == 1)) for i in range(1, 5)]
    panel = pd.concat([base] + extra, ignore_index=True)
    panel = add_plan_ach(panel, load_fixed_items() if level == "item" else ())
    return panel, cols


# --------------------------------------------------------------------------- 기준 주 하나 예측
def _split(panel: pd.DataFrame, t: pd.Timestamp):
    """evaluate.rolling_forecast()가 기준 주 t에서 하는 것과 똑같이 자름."""
    lag_cols = [c for c in panel.columns if "_lag" in c]
    history = panel[panel["week_start"] < t].copy()
    targets = [t + pd.Timedelta(weeks=h - 1) for h in HORIZONS]
    future = panel[panel["week_start"].isin(targets)].copy()
    future[[ev.TARGET, ev.PLAN]] = np.nan
    later = future["week_start"] > t
    future.loc[later, lag_cols] = np.nan
    return history, future


@lru_cache(maxsize=None)
def _origin_preds(level: str, t: pd.Timestamp) -> pd.DataFrame:
    """기준 주 t에서 1~4주 앞 예측 (key, week_start, horizon, pred). 한 번 계산하면 기억해 둠."""
    panel, cols = _panel(level)
    history, future = _split(panel, t)
    cols = list(cols)
    lgbm = make_switch(cols, cols + ACH, MIN_WEEKS, OPT_PARAMS)(history, future, t)
    lgbm = lgbm.rename(columns={"pred": "opt"})
    if level == "group":
        sar = sarimax_model(history, future, t).rename(columns={"pred": "sar"})
        out = lgbm.merge(sar, on=["key", "week_start"], how="inner")
        out["pred"] = out[["opt", "sar"]].mean(axis=1).clip(lower=0)
    else:
        out = lgbm.copy()
        out["pred"] = out["opt"]
    out["key"] = out["key"].astype(str)
    out["week_start"] = pd.to_datetime(out["week_start"])
    out["horizon"] = ((out["week_start"] - t).dt.days // 7 + 1).astype(int)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- 범위 (_pi_cf2)
def _quantiles(lr: np.ndarray, conformal: bool) -> np.ndarray:
    """pi_rolling.err_quantiles()와 같은 계산."""
    if not conformal:
        return pd.Series(lr).quantile([Q_LO, Q_MID, Q_HI]).to_numpy()
    r = np.sort(np.asarray(lr, dtype=float))
    n = len(r)
    k_lo = int(np.floor((n + 1) * Q_LO))
    k_hi = int(np.ceil((n + 1) * Q_HI))
    return np.array([r[min(max(k_lo, 1), n) - 1], float(np.median(r)), r[min(max(k_hi, 1), n) - 1]])


def past_errors(level: str, start: pd.Timestamp) -> pd.DataFrame:
    """start 이전 기준 주들의 롤링 예측 중, 맞힐 주가 start보다 앞인(정답이 나온) 줄의 로그 오차."""
    panel, _ = _panel(level)
    rows = [_origin_preds(level, t) for t in pd.date_range(FIRST_START, start - pd.Timedelta(weeks=1), freq="7D")]
    if not rows:
        return pd.DataFrame(columns=["key", "week_start", "horizon", "pred", "actual", "lr"])
    p = pd.concat(rows, ignore_index=True)
    p = p[(p["week_start"] < start) & (p["week_start"] >= ev.EVAL_START)]
    truth = panel[["key", "week_start", ev.TARGET]].rename(columns={ev.TARGET: "actual"})
    p = p.merge(truth, on=["key", "week_start"], how="left").dropna(subset=["actual"])
    p["lr"] = np.log1p(p["actual"].clip(lower=0)) - np.log1p(p["pred"].clip(lower=0))
    return p


def upper_cap(level: str, start: pd.Timestamp) -> dict:
    """분류(품목)별 상한 = start 이전 실적 최댓값의 2배 (12/4 모델 담당 피드백 1번, sarimax 예측 자르기와 같은 규칙).
    start 이전 실적만 써서 누수 없음."""
    panel, _ = _panel(level)
    hist = panel[(panel["week_start"] < start) & panel[ev.TARGET].notna()]
    return (hist.groupby("key")[ev.TARGET].max() * 2).to_dict()


def add_range(out: pd.DataFrame, errors: pd.DataFrame, cap: dict | None = None) -> pd.DataFrame:
    """lower(P10)·upper(P90)를 붙임. 과거 오차가 모자라면(6/29 주 등) lower = upper = pred (폭 0).
    cap이 있으면 upper를 그 값까지로 자름 (자른 뒤에도 pred보다 작으면 upper = pred)."""
    out = out.copy()
    base = np.log1p(out["pred"].clip(lower=0).to_numpy(float))
    lo, hi = out["pred"].to_numpy(float).copy(), out["pred"].to_numpy(float).copy()
    for i, (k, h) in enumerate(zip(out["key"], out["horizon"])):
        past = errors[errors["horizon"] == h]
        if len(past) < MIN_POOL:
            continue
        mine = past[past["key"] == k]
        q = _quantiles(mine["lr"].to_numpy(), True) if len(mine) >= MIN_KEY else _quantiles(past["lr"].to_numpy(), False)
        lo[i], hi[i] = np.expm1(base[i] + q[0]), np.expm1(base[i] + q[2])
    pred = out["pred"].to_numpy(float)
    if cap:                                                     # 학습 기간 최댓값의 2배까지 (sarimax 예측과 같은 규칙)
        hi = np.minimum(hi, out["key"].map(cap).fillna(np.inf).to_numpy(float))
    out["lower"] = np.clip(np.minimum(lo, pred), 0, None)       # P10 <= P50
    out["upper"] = np.clip(np.maximum(hi, pred), 0, None)       # P50 <= P90
    return out


# --------------------------------------------------------------------------- 앱이 부르는 함수
def check_args(start_week: str, horizon: int, level: str) -> pd.Timestamp:
    start = pd.Timestamp(start_week)
    if start.dayofweek != 0:
        raise ValueError(f"start_week는 월요일이어야 해요: {start_week}")
    if not 1 <= int(horizon) <= 4:
        raise ValueError(f"horizon은 1~4예요: {horizon}")
    if level not in ("group", "item"):
        raise ValueError(f"level은 'group' 또는 'item'이에요: {level}")
    lo, hi = week_limits()
    if start > hi:
        raise ValueError(f"데이터가 {hi - pd.Timedelta(weeks=1):%Y-%m-%d} 주에서 끝나서 {hi:%Y-%m-%d} 주까지만 "
                         f"예측해요 (받은 값: {start_week})")
    if start < lo:
        raise ValueError(f"학습할 주가 4주 이상 필요해서 {lo:%Y-%m-%d} 주부터 예측해요 (받은 값: {start_week})")
    return start


def predict(start_week: str, horizon: int = 4, level: str = "group") -> pd.DataFrame:
    """start_week부터 horizon주 예측. 결과 칸: level, key, name, week_start, horizon, pred, lower, upper, model."""
    start = check_args(start_week, horizon, level)
    out = _origin_preds(level, start)
    out = out[out["horizon"] <= int(horizon)][["key", "week_start", "horizon", "pred"]]
    out = add_range(out, past_errors(level, start), upper_cap(level, start))
    if level == "item":                                         # 실적 0인 품목도 0으로 붙임 (handoff 8번)
        weeks = out[["week_start", "horizon"]].drop_duplicates().itertuples(index=False)
        weeks = list(weeks)
        zero = [(k, w, h) for k in ev.EXCLUDE_ITEMS if k in _all_item_names() for w, h in weeks]
        if zero:
            z = pd.DataFrame(zero, columns=["key", "week_start", "horizon"])
            z[["pred", "lower", "upper"]] = 0.0
            out = pd.concat([out, z], ignore_index=True)
    panel, _ = _panel(level)
    names = panel.drop_duplicates("key").set_index("key")["name"].astype(str).to_dict()
    if level == "item":
        names = {**_all_item_names(), **names}
    out["level"] = level
    out["name"] = out["key"].map(names).fillna(out["key"])
    out["week_start"] = out["week_start"].dt.strftime("%Y-%m-%d")
    out["model"] = MODEL_NAME[level]
    out = out.sort_values(["key", "horizon"]).reset_index(drop=True)
    return out[COLS]


# --------------------------------------------------------------------------- 확인·저장
def check() -> bool:
    """1) 10/5 주 줄을 만드는 방법이 원본과 같은지  2) 롤링 결과 파일과 같은 숫자가 나오는지."""
    ok = True
    for level in ("group", "item"):
        base = _base_panel(level)
        last = base["week_start"].max()
        made = make_week_rows(base[base["week_start"] < last], last, with_lags=True).set_index("key")
        real = base[base["week_start"] == last].set_index("key").loc[made.index]
        lag_cols = [c for c in base.columns if c.endswith("_lag1") or c.endswith("_lag2") or c == "result_ma4_lag1"]
        lag_cols = [c for c in lag_cols if not c.startswith("purchase_")] + ev.CALENDAR[2:]
        diff = (made[lag_cols].astype(float) - real[lag_cols].astype(float)).abs().max().max()
        same = bool(np.nan_to_num(diff) < 1e-6)
        ok &= same
        print(f"[{level}] {last:%m/%d} 주 줄 다시 만들기 (지난주 실적·검색량·달력 칸): {'같음' if same else f'다름 {diff}'}")

    files = {"group": "preds_ens_opt_sar_pi_cf2_A_group.csv", "item": "preds_lgbm_base_ach1_min8_opt_A_item.csv"}
    for level, f in files.items():
        path = ev.RESULTS / f
        if not path.exists():
            print(f"[{level}] {f} 없음 -> 건너뜀")
            continue
        ref = pd.read_csv(path, dtype={"key": str}, parse_dates=["origin", "week_start"], encoding="utf-8-sig")
        mine = []
        for t in ev.origins():
            p = predict(f"{t:%Y-%m-%d}", 4, level)
            p["origin"] = t
            mine.append(p)
        mine = pd.concat(mine, ignore_index=True)
        mine["week_start"] = pd.to_datetime(mine["week_start"])
        m = ref.merge(mine, on=["key", "origin", "week_start"], suffixes=("_ref", ""))
        if level == "group":
            # 상한 자르기(1번)를 결과 파일에도 같은 규칙으로 적용해서 비교. 모델 담당이 pi_rolling.py에 같은 규칙을 넣어
            # 다시 기록한 파일이면 이미 잘려 있어서 결과가 그대로임 (같은 값을 두 번 잘라도 같음)
            caps = {t: upper_cap(level, t) for t in m["origin"].unique()}
            cap = np.array([caps[t].get(k, np.inf) for t, k in zip(m["origin"], m["key"])])
            m["upper_ref"] = np.maximum(np.minimum(m["upper_ref"], cap), m["pred_ref"])
        cols = ["pred", "lower", "upper"] if level == "group" else ["pred"]
        # SARIMAX를 다시 학습할 때 생기는 아주 작은 계산 오차(박스 0.x개)는 같다고 봄 (12/4 모델 담당 피드백 2번)
        # 결과 파일에서 범위가 빈 줄(6/29 기준 주, 과거 오차 없음)은 predict()가 lower = upper = pred로 채우므로 범위 비교에서 뺌
        has = m["lower_ref"].notna() if level == "group" else pd.Series(True, index=m.index)
        close = all(np.allclose(m.loc[has if c != "pred" else m.index, f"{c}_ref"],
                                m.loc[has if c != "pred" else m.index, c], rtol=1e-3, atol=0.5) for c in cols)
        worst = max(float((m.loc[has, f"{c}_ref"] - m.loc[has, c]).abs().max()) for c in cols)
        same = len(m) == len(ref) and close
        ok &= same
        h1 = m[m["horizon"] == 1]
        print(f"[{level}] {f}: 맞춘 줄 {len(m)}/{len(ref)}, 가장 큰 차이 {worst:.2e} -> {'같음' if same else '다름'}"
              f"  |  WAPE h1 결과 파일 {ev.wape(h1['actual'], h1['pred_ref']):.4f} / predict() {ev.wape(h1['actual'], h1['pred']):.4f}")
        if level == "group":
            h1 = h1[h1["lower_ref"].notna()]
            cov_ref = ev.coverage(h1["actual"], h1["lower_ref"], h1["upper_ref"])
            cov = ev.coverage(h1["actual"], h1["lower"], h1["upper"])
            print(f"        P10~P90 적중률 h1 (상한 자른 뒤) 결과 파일 {cov_ref:.4f} / predict() {cov:.4f}")
    return ok


def save_model(path: Path = ev.RESULTS / "model.pkl") -> Path:
    """마지막 start_week(데이터 다음 주) 기준으로 학습한 모델을 저장 (12/2 합의: 파라미터·피처 목록·모델).
    predict()는 이 파일 없이도 돌아요 (부를 때마다 다시 학습). 기록·설명용."""
    import lightgbm as lgb
    from sarimax_croston import EXOG, fit_best

    _, hi = week_limits()
    bundle = {"start_week": f"{hi:%Y-%m-%d}", "params": OPT_PARAMS, "min_weeks_for_ach": MIN_WEEKS,
              "model_name": MODEL_NAME, "lgbm": {}, "sarimax": {}}
    for level in ("group", "item"):
        panel, cols = _panel(level)
        cols = list(cols) + ACH
        history, future = _split(panel, hi)
        keys = sorted(history["key"].unique())
        bundle[f"features_{level}"] = cols + ["key"]
        for h in HORIZONS:
            X_tr, y_tr, _, _ = ev.direct_split(history, future, h, cols + ["key"])
            X_tr = X_tr.copy()
            X_tr["key"] = pd.Categorical(X_tr["key"], categories=keys)
            bundle["lgbm"][(level, h)] = lgb.LGBMRegressor(**OPT_PARAMS).fit(X_tr, np.log1p(y_tr))
        if level == "group":
            # sarimax_model()의 '학습 8주 미만이면 지난주 실적으로 대신' 규칙은 여기 없음.
            # 데이터 다음 주(10/12) 기준이라 19주가 다 있어서 지금은 문제없음
            for k, g in history.sort_values("week_start").groupby("key"):
                best = fit_best(np.log1p(g[ev.TARGET].to_numpy(float)), g[EXOG].to_numpy(float))
                bundle["sarimax"][k] = {"order": best[1], "aic": best[0], "params": best[2].params.tolist()}
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    return path


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if check() else 1)
    if "--save" in sys.argv:
        print("저장:", save_model())
        sys.exit(0)
    lvl = "item" if "--item" in sys.argv else "group"
    _, last_start = week_limits()
    res = predict(f"{last_start:%Y-%m-%d}", 4, lvl)
    with pd.option_context("display.width", 160, "display.max_rows", 60):
        print(res.round(1).to_string(index=False))
