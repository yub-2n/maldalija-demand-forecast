# -*- coding: utf-8 -*-
"""
말달리자 모델링 공통 평가 코드 (롤링 평가)

모든 모델은 이 파일로만 점수를 냅니다. 각자 따로 계산한 숫자는 비교가 안 되기 때문이에요.

[사용법]
    from evaluate import load_panel, rolling_forecast, score, record

    panel = load_panel("group")                       # 분류 줄 (또는 "item")
    preds = rolling_forecast(panel, my_model_fn)      # 롤링으로 예측 모으기
    table = score(preds)                              # horizon별 WAPE·Bias·MAE
    record(preds, model="lgbm_base", feature_set="A", level="group", memo="...")

[모델 함수 모양]  my_model_fn(history, future, origin) -> DataFrame
    - history : 기준 주(origin) '이전' 주의 모든 줄 (정답 result_qty 포함)
    - future  : 맞힐 주(origin ~ origin+3주)의 줄. 정답·계획 칸은 모두 지워져 있음.
                '_lag' 칸은 기준 주 줄에만 남아 있고(기준 주 직전까지의 값), 그 뒤 주 줄은 지워져 있음.
                달력 칸(n_holiday 등)은 미리 알 수 있어서 모든 줄에 남아 있음
    - origin  : 기준 주 월요일 (Timestamp)
    - 반환    : key, week_start, pred 칸 (+ 있으면 lower, upper)
    -> 평가 코드가 history/future를 잘라서 주기 때문에, 모델은 미래 정답을 볼 수 없어요.

[평가 규칙] (팀 문서 '모델링 시작 가이드' 4번, 12/1 팀 결정)
    1. 기준 주 origin = 6/29 주 ~ 10/5 주, 한 주씩 밀기. 기준 주마다 그 이전 주로만 학습
    2. origin ~ origin+3주 (horizon 1~4) 예측
    3. 채점은 '맞힐 주'가 6/29 주 ~ 10/5 주 안에 있는 예측만 (10/12 주 이후는 정답이 없음)
       -> horizon별 채점 주 수: h1 15주, h2 14주, h3 13주, h4 12주
    4. 추석 주(9/21 주) 넣은 점수 / 뺀 점수 둘 다
    5. 기존 계획(plan_qty)과는 horizon 1끼리만 비교 (계획은 그 주 안에 매일 아침 확정되는 값)

[horizon별 피처 주의]
    features_weekly.csv의 result_lag1, search_*_lag1, purchase_box_lag1 같은 칸은 '바로 지난주' 값이라
    2~4주 앞을 예측할 때는 아직 모르는 값이에요. 모델 함수 안에서 direct_split(history, future, h, cols)로
    h주 앞용 학습·예측 표를 만들어 쓰세요 (안에서 direct_features로 '_lag' 칸을 h-1주 더 미뤄 줌).
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FEATURES = ROOT / "전처리" / "features_weekly.csv"
ITEM_FLAGS = ROOT / "전처리" / "item_flags.csv"
RESULTS = HERE / "results"

EVAL_START = pd.Timestamp("2026-06-29")      # 첫 기준 주 = 첫 채점 주
EVAL_END = pd.Timestamp("2026-10-05")        # 마지막 채점 주 (데이터 마지막 주)
CHUSEOK_WEEK = pd.Timestamp("2026-09-21")
HORIZONS = (1, 2, 3, 4)
EVAL_WINDOW = "6/29~10/5 주"

# 품목 줄에서 빼는 품목: 계획만 있고 실적이 0인 완제품 (팀 문서 가이드 2번)
# 품목 코드가 들어가는 규칙은 회사 정보라 private_rules.json(공개 안 함)에서 읽음. 형식은 private_rules.example.json
_RULES_FILE = (ROOT / "전처리") / "private_rules.json"
RULES = json.loads(_RULES_FILE.read_text(encoding="utf-8")) if _RULES_FILE.exists() else {}
EXCLUDE_ITEMS = tuple(RULES.get("exclude_items", []))

KEY_COLS = ["level", "key", "name", "group", "week_start"]
TARGET = "result_qty"
PLAN = "plan_qty"
CALENDAR = ["n_holiday", "n_factory_off", "is_chuseok_week", "week_of_year", "month"]

RECORD_COLS = ["date", "model", "feature_set", "level", "eval_window",
               "wape_h1", "wape_h1_no_chuseok", "wape_h1_4_mean", "bias_h1", "mae_h1",
               "beats_plan_h1", "pi_coverage", "n_h1", "memo"]


# --------------------------------------------------------------------------- 데이터
def load_panel(level: str = "group", exclude_items: bool = True) -> pd.DataFrame:
    """features_weekly.csv를 읽어서 한 level(group/item)만 돌려줌. key는 문자, 주 순서로 정렬."""
    if level not in ("group", "item"):
        raise ValueError("level은 'group' 또는 'item'이에요")
    f = pd.read_csv(FEATURES, dtype={"key": str}, parse_dates=["week_start"], encoding="utf-8-sig")
    f = f[f["level"] == level].copy()
    if level == "item" and exclude_items:
        f = f[~f["key"].isin(EXCLUDE_ITEMS)]
    return f.sort_values(["key", "week_start"]).reset_index(drop=True)


def feature_sets(panel: pd.DataFrame) -> dict:
    """팀 문서 가이드의 피처 세트 A(원료 뺀 버전, 대표) / B(원료 넣은 버전, 참고 상한)."""
    not_feature = KEY_COLS + [TARGET, PLAN]
    set_b = [c for c in panel.columns if c not in not_feature]
    set_a = [c for c in set_b if not c.startswith("purchase_")]
    return {"A": set_a, "B": set_b}


def direct_features(panel: pd.DataFrame, h: int) -> pd.DataFrame:
    """h주 앞 예측용 피처 표.

    맞힐 주 w의 줄에 'w-h주까지 알 수 있는 값'만 남깁니다.
    - 지난주 값 칸(_lag1, _lag2, result_ma4_lag1, purchase_shared 제외)은 품목·분류별로 (h-1)주 더 미룸
      예) h=3이면 result_lag1 자리에 3주 전 실적이 들어감
    - 달력 칸은 미리 알 수 있으니 그대로
    - 정답(result_qty)과 계획(plan_qty)은 그대로 두지만 피처로 쓰면 안 됨
    """
    if h < 1:
        raise ValueError("h는 1 이상이에요")
    out = panel.sort_values(["key", "week_start"]).copy()
    lag_cols = [c for c in out.columns if ("_lag" in c) and c != "purchase_shared"]
    if h > 1:
        out[lag_cols] = out.groupby("key")[lag_cols].shift(h - 1)
    out["horizon"] = h
    return out


# --------------------------------------------------------------------------- 롤링
def direct_split(history: pd.DataFrame, future: pd.DataFrame, h: int, cols: list):
    """h주 앞 직접 예측용 학습·예측 표를 한 번에 만듦 (모델 함수 안에서 쓰기).

    - 학습: history 안에서 direct_features(·, h)로 만든 줄 (정답 result_qty가 있는 줄만)
    - 예측: 맞힐 주(기준 주 + h-1)의 줄. '_lag' 칸에는 기준 주 직전까지의 값만 들어감
    반환: X_train, y_train, X_pred, pred_keys(key, week_start)
    """
    origin = future["week_start"].min()
    target_week = origin + pd.Timedelta(weeks=h - 1)
    train = direct_features(history, h).dropna(subset=[TARGET])
    both = direct_features(pd.concat([history, future], ignore_index=True), h)
    test = both[both["week_start"] == target_week]
    return train[cols], train[TARGET], test[cols], test[["key", "week_start"]]


def origins() -> list:
    """기준 주 목록: 6/29 주 ~ 10/5 주."""
    return list(pd.date_range(EVAL_START, EVAL_END, freq="7D"))


def rolling_forecast(panel: pd.DataFrame, model_fn, horizons=HORIZONS) -> pd.DataFrame:
    """기준 주마다 model_fn을 불러 예측을 모음. 반환: key, origin, week_start, horizon, pred, lower, upper, actual, plan."""
    lag_cols = [c for c in panel.columns if "_lag" in c]
    rows = []
    for t in origins():
        history = panel[panel["week_start"] < t].copy()
        targets = [t + pd.Timedelta(weeks=h - 1) for h in horizons]
        future = panel[panel["week_start"].isin(targets)].copy()
        future[[TARGET, PLAN]] = np.nan                         # 정답·계획은 모든 미래 줄에서 지움
        later = future["week_start"] > t                        # 기준 주(t) 줄의 '_lag' 칸은 t 이전 값이라 남기고,
        future.loc[later, lag_cols] = np.nan                    # 그 뒤 주 줄의 '_lag' 칸은 아직 모르는 값이라 지움
        out = model_fn(history, future, t)
        if out is None or len(out) == 0:
            continue
        out = out.copy()
        out["key"] = out["key"].astype(str)
        out["week_start"] = pd.to_datetime(out["week_start"])
        out["origin"] = t
        rows.append(out)
    if not rows:
        raise ValueError("예측이 하나도 없어요")
    p = pd.concat(rows, ignore_index=True)
    for c in ("lower", "upper"):
        if c not in p:
            p[c] = np.nan
    p["horizon"] = ((p["week_start"] - p["origin"]).dt.days // 7 + 1).astype(int)
    truth = panel[["key", "week_start", TARGET, PLAN]].rename(columns={TARGET: "actual", PLAN: "plan"})
    p = p.merge(truth, on=["key", "week_start"], how="left")
    p = p[(p["week_start"] >= EVAL_START) & (p["week_start"] <= EVAL_END)]     # 정답 있는 주만 채점
    p = p[p["horizon"].isin(horizons)]
    cols = ["key", "origin", "week_start", "horizon", "pred", "lower", "upper", "actual", "plan"]
    return p[cols].sort_values(["horizon", "key", "week_start"]).reset_index(drop=True)


# --------------------------------------------------------------------------- 지표
def wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).sum() / y.sum()) if y.sum() > 0 else np.nan


def bias(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float((yhat - y).sum() / y.sum()) if y.sum() > 0 else np.nan


def mae(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.abs(y - yhat).mean())


def coverage(y, lo, hi) -> float:
    """P10~P90 안에 실제가 들어간 비율 (범위가 없으면 NaN)."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    ok = ~np.isnan(lo) & ~np.isnan(hi)
    return float(((y >= lo) & (y <= hi))[ok].mean()) if ok.any() else np.nan


def score(preds: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    """horizon별 점수표 (추석 포함 / 뺀)."""
    out = []
    for h, d in preds.groupby("horizon"):
        d2 = d[d["week_start"] != CHUSEOK_WEEK]
        out.append({"horizon": h, "n_weeks": d["week_start"].nunique(),
                    "wape": wape(d["actual"], d[pred_col]),
                    "wape_no_chuseok": wape(d2["actual"], d2[pred_col]),
                    "bias": bias(d["actual"], d[pred_col]),
                    "mae": mae(d["actual"], d[pred_col]),
                    "pi_coverage": coverage(d["actual"], d["lower"], d["upper"])})
    return pd.DataFrame(out)


def score_by_key(preds: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """분류(또는 품목)별 WAPE·Bias. 어디서 많이 틀리는지 볼 때."""
    d = preds[preds["horizon"] == horizon]
    return (d.groupby("key")
              .apply(lambda g: pd.Series({"wape": wape(g["actual"], g["pred"]),
                                          "bias": bias(g["actual"], g["pred"]),
                                          "actual_sum": g["actual"].sum()}))
              .sort_values("actual_sum", ascending=False))


def plan_score(preds: pd.DataFrame) -> dict:
    """같은 채점 줄(horizon 1)에서 기존 계획의 점수."""
    d = preds[preds["horizon"] == 1]
    d2 = d[d["week_start"] != CHUSEOK_WEEK]
    return {"wape": wape(d["actual"], d["plan"]), "wape_no_chuseok": wape(d2["actual"], d2["plan"]),
            "bias": bias(d["actual"], d["plan"])}


# --------------------------------------------------------------------------- 기록
def record(preds: pd.DataFrame, model: str, feature_set: str, level: str, memo: str = "",
           plan_only: bool = False) -> dict:
    """실험 기록표(results/experiments.csv)에 한 줄 추가하고, 예측 원본도 저장.
    같은 (model, feature_set, level)이 이미 있으면 새 줄로 바꿔 씀."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    s = score(preds).set_index("horizon")
    ps = plan_score(preds)
    h1 = s.loc[1]
    row = {"date": date.today().isoformat(), "model": model, "feature_set": feature_set,
           "level": level, "eval_window": EVAL_WINDOW,
           "wape_h1": round(h1["wape"], 4), "wape_h1_no_chuseok": round(h1["wape_no_chuseok"], 4),
           "wape_h1_4_mean": np.nan if plan_only else round(s["wape"].mean(), 4),
           "bias_h1": round(h1["bias"], 4), "mae_h1": round(h1["mae"], 2),
           "beats_plan_h1": "" if plan_only else ("yes" if h1["wape"] < ps["wape"] else "no"),
           "pi_coverage": "" if np.isnan(h1["pi_coverage"]) else round(h1["pi_coverage"], 3),
           "n_h1": int((preds["horizon"] == 1).sum()), "memo": memo}
    path = RESULTS / "experiments.csv"
    old = pd.read_csv(path, dtype=str, encoding="utf-8-sig") if path.exists() else pd.DataFrame(columns=RECORD_COLS)
    same = (old["model"] == model) & (old["feature_set"] == feature_set) & (old["level"] == level)
    new = pd.concat([old[~same], pd.DataFrame([row]).astype(str)], ignore_index=True)[RECORD_COLS]
    new.to_csv(path, index=False, encoding="utf-8-sig")
    out = preds.copy()
    out["origin"] = out["origin"].dt.strftime("%Y-%m-%d")
    out["week_start"] = out["week_start"].dt.strftime("%Y-%m-%d")
    out.to_csv(RESULTS / f"preds_{model}_{feature_set}_{level}.csv", index=False, encoding="utf-8-sig")
    return row
