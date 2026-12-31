# -*- coding: utf-8 -*-
"""데이터 읽기, 예측 함수 연결, 화면에 보낼 숫자 만들기.

- 공통 데이터: ../../전처리/plan_result_daily.csv
- 예측 함수: ../../모델링/predict.py 에 predict()가 있으면 그걸 쓰고, 없으면 임시 기준모델(최근 4주 평균)
- 함수 모양/결과 칸은 팀 문서 '모델-앱 약속' 페이지를 따름
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

import photos
import updater
from contract import predict_baseline as contract   # 모델-앱 약속의 기준 구현 (분류표·분석 기간·검사 규칙)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # 말달리자 폴더
MODEL_PY = ROOT / "모델링" / "predict.py"
ORIG_END = contract.ANALYSIS_END                 # 원래 데이터의 분석 끝 (2026-10-11)

# 12/16 데이터 넣기: 화면에서 새 MES·검색량·공휴일을 넣으면 updater가 data/live/에 표를 다시 만들고,
# 앱·모델은 그쪽을 읽음 (원래 말달리자 폴더 파일은 그대로). data_root()가 둘 중 어디를 읽을지 정함
DATA = FLAGS = FEATURES = EXT_WEEKLY = WORKORDER = None


def use_data_root() -> None:
    """읽을 위치를 다시 정하고 계산해 둔 값을 모두 비움 (서버 켤 때/데이터 넣은 뒤)."""
    global DATA, FLAGS, FEATURES, EXT_WEEKLY, WORKORDER
    r = updater.data_root()
    DATA = r / "전처리" / "plan_result_daily.csv"
    FLAGS = r / "전처리" / "item_flags.csv"
    FEATURES = r / "전처리" / "features_weekly.csv"
    WORKORDER = r / "전처리" / "plan_result_workorder.csv"
    EXT_WEEKLY = r / "외부데이터" / "정리본" / "ext_merged_weekly.csv"
    contract.DATA = DATA
    m = updater.meta()
    contract.ANALYSIS_END = pd.Timestamp(m["analysis_end"]) if m.get("analysis_end") else ORIG_END
    import sys
    for mod in [sys.modules[__name__]] + [sys.modules[n] for n in ("chat", "floor") if n in sys.modules]:
        for v in list(vars(mod).values()):
            if callable(v) and hasattr(v, "cache_clear"):
                v.cache_clear()

GROUP_ORDER = ["면류", "냉쫄면류", "떡볶이", "수제비", "떡류", "떡국떡", "기타"]
RESULT_COLS = contract.COLS                    # level, key, name, week_start, horizon, pred, lower, upper, model
STOP_WEEKS = 4                                 # 최근 4주 동안 생산이 없으면 '4주째 생산 없음' 표시 (계절 품목 제외)


@lru_cache
def _group_map() -> dict:
    return contract.load_group_map()           # 전처리/group_map.csv (모델팀과 같은 표), 없으면 같은 규칙


def to_group(gb: str) -> str:
    """item_gb_name → 분류 (전처리/group_map.csv)."""
    return _group_map().get(gb, "기타")


@lru_cache
def daily() -> pd.DataFrame:
    df = pd.read_csv(DATA, dtype={"item_cd": str}, parse_dates=["date"], encoding="utf-8-sig")
    df = df[(df["date"] >= contract.ANALYSIS_START) & (df["date"] <= contract.ANALYSIS_END)].copy()   # 덜 찬 주 섞이지 않게
    df["group"] = df["item_gb_name"].map(to_group)
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.day_of_week, unit="D")
    return df


def fert() -> pd.DataFrame:
    return daily().query("type == 'FERT'")


def chart_group(text: str) -> str:
    """챗봇 답 그래프 색을 정할 분류 (12/21). 답 문장에 품목 이름이 있으면 그 품목의 분류, 없으면 분류 이름(긴 것 먼저), 없으면 ""."""
    text = text or ""
    f = fert().drop_duplicates("item_cd")
    hits = [(len(n), g) for n, g in zip(f["item_name"], f["group"]) if isinstance(n, str) and n and n in text]
    if hits:
        return max(hits)[1]
    gs = [g for g in GROUP_ORDER if g != "기타" and g in text]
    return max(gs, key=len) if gs else ""


@lru_cache
def item_names() -> dict:
    d = fert()[["item_cd", "item_name"]].drop_duplicates("item_cd")
    return dict(zip(d["item_cd"], d["item_name"]))


@lru_cache
def weekly(level: str, value: str = "result_qty") -> pd.DataFrame:
    key = "group" if level == "group" else "item_cd"
    return fert().pivot_table(index=key, columns="week_start", values=value, aggfunc="sum", fill_value=0)


@lru_cache
def item_flags() -> dict:
    """전처리/item_flags.csv: 품목코드 → {seasonal, batch, fixed} (12/1 팀 결정). 파일이 없으면 빈 표."""
    if not FLAGS.exists():
        return {}
    f = pd.read_csv(FLAGS, dtype={"item_cd": str}, encoding="utf-8-sig")
    return {r.item_cd: {"seasonal": int(r.seasonal_item) == 1, "batch": int(r.batch_item) == 1, "fixed": int(r.plan_fixed_item) == 1}
            for r in f.itertuples()}


def flags(k) -> dict:
    """화면용 품목 표시: 계절 품목이면 '4주째 생산 없음' 대신 '계절 품목'."""
    f = item_flags().get(str(k), {})
    seasonal = bool(f.get("seasonal"))
    return {"seasonal": seasonal, "batch": bool(f.get("batch")), "fixed": bool(f.get("fixed")),
            "stopped": str(k) in stopped_items() and not seasonal}


@lru_cache
def stopped_items() -> frozenset:
    """최근 STOP_WEEKS주 동안 생산이 없지만 전에는 만들던 품목. 계절 품목은 화면에서 '계절 품목'으로 따로 표시."""
    w = weekly("item")
    recent = w.iloc[:, -STOP_WEEKS:].sum(axis=1)
    return frozenset(k for k in w.index if recent[k] == 0 and w.loc[k].sum() > 0)


def data_period() -> str:
    d = daily()["date"]
    return f"{d.min():%Y.%m.%d} – {d.max():%m.%d}"


def next_week() -> pd.Timestamp:
    return daily()["week_start"].max() + pd.Timedelta(weeks=1)


# ---------- 예측 ----------
def baseline_predict(start_week: str, horizon: int = 4, level: str = "group") -> pd.DataFrame:
    """임시 기준모델 = contract/predict_baseline.py (최근 4주 평균, 범위는 ±표준편차)."""
    return contract.predict(start_week, horizon, level)


def _point_model(mod) -> None:
    """팀 모델이 읽는 파일을 지금 데이터 위치로 (12/16 데이터 넣기). 팀 코드는 고치지 않고 모듈 값만 바꿈.
    predict.py → evaluate.FEATURES·ITEM_FLAGS, lgbm_base_ach·sarimax_croston의 ITEM_FLAGS, predict.EXT_WEEKLY.
    데이터 다음 주들의 공휴일 수는 predict.FUTURE_CALENDAR에 (주: (공휴일 수, 공장 쉰 날 0))"""
    import sys
    for name in ("evaluate", "lgbm_base_ach", "sarimax_croston"):
        m = sys.modules.get(name)
        if m is not None:
            if hasattr(m, "FEATURES"):
                m.FEATURES = FEATURES
            if hasattr(m, "ITEM_FLAGS"):
                m.ITEM_FLAGS = FLAGS
    mod.EXT_WEEKLY = EXT_WEEKLY
    h = updater.holidays()
    start = contract.ANALYSIS_END + pd.Timedelta(days=1)
    fut = {}
    for i in range(8):
        w0 = start + pd.Timedelta(weeks=i)
        d = h[(h["date"] >= w0) & (h["date"] < w0 + pd.Timedelta(days=7))]
        if len(d):
            fut[f"{w0:%Y-%m-%d}"] = (len(d), 0)   # 공장 쉰 날은 미리 알 수 없음 → 0 (팀 기본값과 같음. 이 공장은 공휴일에도 돌린 날이 많음: 10/3/10/5/10/9)
    mod.FUTURE_CALENDAR = {**getattr(mod, "FUTURE_CALENDAR", {}), **fut}


TEAM_ERR: list = []   # 팀 모델을 못 불러온 이유 (check_env·서버 시작 때 보여 줌)


@lru_cache
def _team_predict():
    """모델링/predict.py의 predict(). 없거나 못 불러오면 None → 기준모델로 (앱은 계속 돌아감, 12/4)."""
    if not MODEL_PY.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("team_predict", MODEL_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _point_model(mod)
        return getattr(mod, "predict", None)
    except Exception as e:  # noqa: BLE001 - lightgbm·statsmodels가 없는 컴퓨터에서도 앱은 떠야 함
        TEAM_ERR.append(f"{type(e).__name__}: {str(e).splitlines()[0][:120]}")
        print(f"  [주의] 팀 모델(모델링/predict.py)을 못 불러와서 기준모델로 표시 → {TEAM_ERR[-1]}")
        print("         고치는 법: 이 폴더에서  python -m pip install -r requirements.txt  (자세히: python check_env.py)")
        return None


MODEL_LABEL = {   # predict() 결과의 model 값 → 화면 이름 (모델링 README·summary_modeling_b.md 기준)
    "baseline_ma4": "기준모델 (최근 4주 평균)",
    "ens_opt_sar": "LightGBM + SARIMAX",
    "ens_opt_sar_pi_cf2": "LightGBM + SARIMAX",
    "sarimax": "sarimax (통계 모델)",
    "lgbm_base": "lgbm_base (LightGBM, 원료 칸 뺌)",
    "lgbm_purchase": "lgbm_purchase (참고 상한, 원료 칸 넣음)",
}


def model_label(m: str) -> str:
    """model 값 → 화면 이름. 표에 없으면 이름 앞부분으로 계열을 알려 줌. 원료 넣은 버전(purchase)은 [주의]."""
    m = str(m)
    if m in MODEL_LABEL:
        label = MODEL_LABEL[m]
    elif m.startswith("ens_"):
        label = f"{m} (앙상블)"
    elif m.startswith("lgbm_base"):
        label = f"{m} (LightGBM, 원료 칸 뺌)"
    elif m.startswith("lgbm_purchase"):
        label = f"{m} (참고 상한, 원료 칸 넣음)"
    else:
        label = m
    if "purchase" in m:   # 12/1 팀 결정: 원료 넣은 버전은 참고 상한, 앱 기본이 되면 안 됨
        label += " [주의: 대표 모델 아님]"
    return label


def is_team_model() -> bool:
    """팀 모델(모델링/predict.py)이 붙어 있고, 결과가 기준모델이 아닐 때."""
    # 12/16: 예측을 돌리지 않고 판단 (데이터를 넣은 직후 예측 계산 1~2분 동안 /api/me·데이터 넣기 화면이 멈추지 않게)
    return _team_predict() is not None


@lru_cache
def range_info() -> dict:
    """화면에 쓸 범위 이름. 팀 모델 = P10~P90 백분위(분류 단위만, 12/2 모델링 B 추천), 기준모델 = 참고 범위."""
    if is_team_model():
        return {"label": "예측 범위", "short": "예측 범위",   # 12/22 팀 결정: 예상 → 예측값/예측 범위
                "note": "예측 범위 = 1주 앞은 10번 중 약 7번, 2~4주 앞은 약 6~7번 범위 안 (분류 단위). 멀수록 띠가 넓어짐. 품목 단위는 범위가 너무 넓어 표시하지 않음",
                "item": False}
    return {"label": "참고 범위", "short": "참고 범위", "note": "참고 범위 = 최근 4주 흔들림(통계적 신뢰구간 아님)", "item": True}


@lru_cache
def model_source() -> str:
    """화면에 보여 줄 모델 이름: 실제 predict() 결과의 model 값 기준."""
    try:
        m = str(predict(next_week().strftime("%Y-%m-%d"), 1, "group")["model"].iloc[0])
    except Exception:  # noqa: BLE001 - 결과가 비어도 화면은 떠야 함
        m = "baseline_ma4" if not _team_predict() else "팀 모델"
    label = model_label(m)
    if "purchase" in m:
        print("  [주의] 앱 기본 모델이 원료 넣은 버전(참고 상한)임. 원료 칸 뺀 버전 사용 필요")
    return label


# ---------- 팀 모델 결과 저장 (속도) ----------
# 팀 predict()는 부를 때마다 start_week 이전 데이터로 다시 학습해요 (12/2 합의, 약속 규칙 2).
# 예측 점검은 15주 × 분류·품목 = 30번을 부르니까, 한 번 계산한 결과를 data/pred_cache/에 저장해 두고 다시 써요.
# 모델 파일이나 데이터 파일이 바뀌면 이름(서명)이 달라져서 자동으로 다시 계산해요. data/는 zip에 넣지 않아요.
PRED_CACHE = HERE / "data" / "pred_cache"


def _signature() -> str:
    import hashlib
    # 12/7: model.pkl은 predict.py --save가 모델링/results/에 저장해서 경로를 맞춤. predict.py가 불러 쓰는 코드·외부 데이터도 넣음
    m = ROOT / "모델링"
    files = [MODEL_PY, m / "evaluate.py", m / "lgbm_base_ach.py", m / "lgbm_base.py", m / "sarimax_croston.py",
             m / "results" / "model.pkl", DATA, FEATURES, FLAGS, EXT_WEEKLY,
             updater.SOURCE / "holidays.csv"]   # 12/16: 넣은 공휴일이 바뀌면 앞 주 달력이 바뀌어 다시 계산
    # 12/16 모델 담당 제안: 수정 시각 대신 파일 내용 해시 → 폴더를 복사·압축 풀기 해도 저장한 예측을 그대로 씀.
    # 같은 파일을 매번 다시 읽지 않게 (경로, 크기, 수정 시각)이 같으면 전에 구한 해시를 씀
    parts = [f"{f.name}:{_file_hash(f)}" for f in files if f.exists()]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


_HASH_MEMO: dict = {}


def _file_hash(f: Path) -> str:
    import hashlib
    st = f.stat()
    key = (str(f), st.st_size, st.st_mtime_ns)
    h = _HASH_MEMO.get(key)
    if h is None:
        d = hashlib.sha1()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                d.update(chunk)
        h = _HASH_MEMO[key] = d.hexdigest()[:12]
    return h


def _cached_team(team, start_week: str, horizon: int, level: str) -> pd.DataFrame:
    f = PRED_CACHE / f"{_signature()}_{level}_{start_week}_h{horizon}.csv"
    if f.exists():
        try:
            return pd.read_csv(f, dtype={"key": str}, encoding="utf-8-sig")
        except Exception:  # noqa: BLE001 - 깨진 파일이면 다시 계산
            pass
    out = team(start_week, horizon, level)
    if out is not None and len(out.columns):
        PRED_CACHE.mkdir(parents=True, exist_ok=True)
        out.to_csv(f, index=False, encoding="utf-8-sig")
    return out


def warm_cache() -> str:
    """서버를 켤 때 뒤에서 미리 계산 (팀 모델일 때만). 첫 화면이 느리지 않게."""
    import time
    if _team_predict() is None:
        return ""
    t = time.time()
    forecast_payload("group"); forecast_payload("item"); backtest_payload()
    return f"[통과] 팀 모델 예측 미리 계산 끝 ({time.time() - t:.0f}초, 저장 위치 data/pred_cache)"


@lru_cache
def predict(start_week: str, horizon: int, level: str) -> pd.DataFrame:
    lo, hi = contract.week_limits(contract.load_data())
    if pd.Timestamp(start_week) > hi:
        raise ValueError(f"데이터가 끝난 뒤라 {hi:%Y-%m-%d} 주까지만 예측 가능")
    team = _team_predict()
    out = _cached_team(team, start_week, horizon, level) if team else baseline_predict(start_week, horizon, level)
    if out is None or len(out.columns) == 0:
        out = pd.DataFrame(columns=RESULT_COLS)
    if "horizon" not in out.columns and "week_start" in out.columns:     # 예전 모양이면 앱이 채움
        out["horizon"] = ((pd.to_datetime(out["week_start"]) - pd.Timestamp(start_week)).dt.days // 7 + 1).astype(int)
    missing = [c for c in RESULT_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"predict() 결과에 없는 칸: {missing} (팀 문서 '모델-앱 약속' 4번 확인)")
    out = out[RESULT_COLS].copy()
    out["key"] = out["key"].astype(str)
    out["week_start"] = pd.to_datetime(out["week_start"])
    return out


def _r(x) -> int:
    return int(round(float(x))) if pd.notna(x) else 0


def forecast_payload(level: str, horizon: int = 4) -> dict:
    start = next_week()
    p = predict(start.strftime("%Y-%m-%d"), horizon, level)
    w = weekly(level)
    recent = w.loc[:, w.columns < start].iloc[:, -4:].mean(axis=1)
    last = w.loc[:, w.columns < start].iloc[:, -1]
    hist = w.loc[:, w.columns < start].iloc[:, -8:]
    wp = weekly(level, "plan_qty").reindex(index=w.index, columns=w.columns, fill_value=0)
    last_plan = wp.loc[:, w.columns < start].iloc[:, -1]
    max_week = np.maximum(w.loc[:, w.columns < start], wp.loc[:, w.columns < start]).max(axis=1)   # 계획 입력 실수 알림 기준
    keys = [g for g in GROUP_ORDER if g in w.index] if level == "group" else \
        list(w.sum(axis=1).sort_values(ascending=False).index[w.sum(axis=1).sort_values(ascending=False) > 0])
    rows = []
    for k in keys:
        pk = p[p["key"] == str(k)].sort_values("week_start")
        if pk.empty:
            continue
        first = pk.iloc[0]
        grp = k if level == "group" else to_group(fert().loc[fert()["item_cd"] == k, "item_gb_name"].iloc[0])
        rec = float(recent.get(k, 0))
        lw = float(last.get(k, 0))
        rows.append({
            "key": str(k), "name": str(first["name"]),
            "group": grp, "photo": photos.group_photo(k) if level == "group" else photos.item_photo(k, grp),
            "next": _r(first["pred"]), "lower": _r(first["lower"]), "upper": _r(first["upper"]),
            "range_ok": level == "group" or range_info()["item"],
            "total": _r(pk["pred"].sum()), "recent": _r(rec), "last": _r(lw),
            **(flags(k) if level == "item" else {}), "last_plan": _r(last_plan.get(k, 0)), "max_week": _r(max_week.get(k, 0)),
            "change": None if lw == 0 else round((first["pred"] / lw - 1) * 100, 1),
            "weeks": [{"week": d.strftime("%m.%d"), "pred": _r(v), "lower": _r(lo), "upper": _r(hi)}
                      for d, v, lo, hi in zip(pk["week_start"], pk["pred"], pk["lower"], pk["upper"])],
            "history": [{"week": c.strftime("%m.%d"), "value": _r(hist.loc[k, c]), "plan": _r(wp.loc[k, c])} for c in hist.columns],
            "model": str(first["model"]),
        })
    return {"level": level, "start": start.strftime("%Y.%m.%d"), "start_iso": start.strftime("%Y-%m-%d"),
            "last_start": (start - pd.Timedelta(weeks=1)).strftime("%m.%d"), "week_end": (start + pd.Timedelta(days=5)).strftime("%m.%d"), "end": (start + pd.Timedelta(weeks=horizon, days=-1)).strftime("%m.%d"),
            "horizon": horizon, "model": model_source(),
            "next_total": sum(r["next"] for r in rows) if level == "group" else None,
            "last_total": sum(r["last"] for r in rows) if level == "group" else None,
            "rows": rows}


def _summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    hit = (df["result_qty"] - df["plan_qty"]).abs() <= 0.1 * df["plan_qty"]
    g = df.assign(hit=hit).groupby(by)
    out = pd.DataFrame({"plan": g["plan_qty"].sum(), "result": g["result_qty"].sum(),
                        "days": g.size(), "hit": g["hit"].mean() * 100, "n_hit": g["hit"].sum()})
    out["diff"] = np.where(out["plan"] > 0, (out["result"] / out["plan"] - 1) * 100, np.nan)
    return out


def _weekly_pair(df: pd.DataFrame, n: int = 8) -> list:
    wk = df.groupby("week_start")[["plan_qty", "result_qty"]].sum().tail(n)
    return [{"week": d.strftime("%m.%d"), "plan": _r(r["plan_qty"]), "result": _r(r["result_qty"])} for d, r in wk.iterrows()]


def plan_payload() -> dict:
    df = fert()
    hit = ((df["result_qty"] - df["plan_qty"]).abs() <= 0.1 * df["plan_qty"]).mean() * 100
    groups = [g for g in GROUP_ORDER if g in df["group"].unique()]
    gs = _summary(df, "group").reindex(groups)
    names = item_names()
    its = _summary(df, "item_cd")
    its = its[its["days"] >= 10].sort_values("hit")

    def row(k, r, sub):
        grp = k if sub is None else df.loc[df["item_cd"] == k, "group"].iloc[0]
        return {"key": str(k), "name": k if sub is None else names.get(k, k), "group": grp,
                **(flags(k) if sub is not None else {}),
                "photo": photos.group_photo(k) if sub is None else photos.item_photo(k, grp), "plan": _r(r["plan"]),
                "result": _r(r["result"]), "days": int(r["days"]), "hit": round(float(r["hit"]), 1), "n_hit": int(r["n_hit"]),
                "diff": None if pd.isna(r["diff"]) else round(float(r["diff"]), 1),
                "weeks": _weekly_pair(df[df["group"] == k] if sub is None else df[df["item_cd"] == k])}

    return {
        "period": data_period(), "n": int(len(df)), "hit": round(hit, 1),
        "n_hit": int(((df["result_qty"] - df["plan_qty"]).abs() <= 0.1 * df["plan_qty"]).sum()),   # 12/17: % 대신 건수로
        "plan_sum": _r(df["plan_qty"].sum()), "result_sum": _r(df["result_qty"].sum()),
        "diff": round((df["result_qty"].sum() / df["plan_qty"].sum() - 1) * 100, 1),
        "plan_only": int((df["join_type"] == "plan_only").sum()),
        "result_only": int((df["join_type"] == "result_only").sum()),
        "weeks": _weekly_pair(df, 19),
        "groups": [row(k, r, None) for k, r in gs.sort_values("hit").iterrows()],
        "items": [row(k, r, "item") for k, r in its.iterrows()],
    }


# ---------- 예측 되돌아보기 (백테스트) ----------
def _hit_err(actual: pd.Series, x: pd.Series) -> tuple:
    """맞은 비율: 계획 점검과 같은 규칙(|실적 − 숫자| ≤ 숫자의 10%) / 빗나간 양: Σ|실적 − 숫자| ÷ Σ실적."""
    keep = (actual > 0) | (x > 0)
    a, v = actual[keep], x[keep]
    if a.empty:
        return None, None
    hit = float(((a - v).abs() <= 0.1 * v).mean() * 100)
    err = float((a - v).abs().sum() / a.sum() * 100) if a.sum() > 0 else None
    return round(hit, 1), None if err is None else round(err, 1)


@lru_cache
def _backtest_frame(level: str) -> pd.DataFrame:
    """지난 주마다 '그 주 직전까지 데이터만' 넣고 1주 앞을 예측 → 실제 실적/기존 계획과 나란히."""
    lo, hi = contract.week_limits(contract.load_data())
    act = weekly(level)
    plan = weekly(level, "plan_qty").reindex(index=act.index, columns=act.columns, fill_value=0)
    rows = []
    for w in pd.date_range(lo, hi - pd.Timedelta(weeks=1), freq="7D"):
        p = predict(w.strftime("%Y-%m-%d"), 1, level).set_index("key")["pred"]
        keys = sorted(set(p.index) | set(act.index[act[w] > 0]) | set(plan.index[plan[w] > 0]))
        for k in keys:
            rows.append({"key": str(k), "week": w, "actual": float(act[w].get(k, 0)),
                         "plan": float(plan[w].get(k, 0)), "pred": float(p.get(str(k), 0))})
    return pd.DataFrame(rows, columns=["key", "week", "actual", "plan", "pred"])


def _bt_stats(d: pd.DataFrame) -> dict:
    ph, pe = _hit_err(d["actual"], d["plan"])
    mh, me = _hit_err(d["actual"], d["pred"])
    return {"plan_hit": ph, "plan_err": pe, "pred_hit": mh, "pred_err": me, "n": int(((d["actual"] > 0) | (d["plan"] > 0) | (d["pred"] > 0)).sum())}


def _bt_weeks(d: pd.DataFrame) -> list:
    t = d.groupby("week")[["actual", "plan", "pred"]].sum().sort_index()
    return [{"week": w.strftime("%m.%d"), "tip": f"{w:%m.%d}~{w + pd.Timedelta(days=5):%m.%d}",
             "actual": _r(r["actual"]), "plan": _r(r["plan"]), "pred": _r(r["pred"])} for w, r in t.iterrows()]


@lru_cache
def backtest_payload() -> dict:
    """챗봇 "예측 얼마나 맞아?" 답에 씀 (12/22 예측 점검 화면과 /api/backtest는 지움)."""
    g, it = _backtest_frame("group"), _backtest_frame("item")
    weeks = sorted(g["week"].unique())
    names = item_names()
    grp_of = fert().drop_duplicates("item_cd").set_index("item_cd")["group"].to_dict()
    groups = []
    for k in [x for x in GROUP_ORDER if x in set(g["key"])]:
        d = g[g["key"] == k]
        groups.append({"key": k, "name": k, "group": k, "photo": photos.group_photo(k), **_bt_stats(d), "weeks": _bt_weeks(d)})
    items = []
    for k, d in it.groupby("key"):
        if (d["actual"] > 0).sum() < 5:          # 5주 넘게 만든 품목만 (가끔 만드는 품목은 %가 크게 흔들림)
            continue
        grp = grp_of.get(k, "기타")
        items.append({"key": k, "name": names.get(k, k), "group": grp, "photo": photos.item_photo(k, grp),
                      **flags(k), **_bt_stats(d), "weeks": _bt_weeks(d)})
    total = _bt_stats(g)
    return {"model": model_source(), "n_weeks": len(weeks),
            "first": f"{pd.Timestamp(weeks[0]):%m.%d}", "last": f"{pd.Timestamp(weeks[-1]) + pd.Timedelta(days=5):%m.%d}",
            "group": total, "item": _bt_stats(it), "weeks": _bt_weeks(g), "groups": groups, "items": items,
            "horizons": horizon_payload()}


# ---------- 몇 주 앞별 결과 (사전 전망, 12/7 팀 결정) ----------
RESULTS = ROOT / "모델링" / "results"
HZ_FILES = {"model": ("preds_ens_opt_sar_pi_cf2_A_group.csv", "preds_lgbm_base_ach1_min8_opt_A_item.csv"),
            "ma4": ("preds_baseline_ma4_-_group.csv", "preds_baseline_ma4_-_item.csv"),
            "naive": ("preds_naive_last_-_group.csv", "preds_naive_last_-_item.csv")}


@lru_cache
def horizon_payload() -> dict:
    """1~4주 앞 WAPE (분류/품목) + 분류 범위 적중률. 평가 주 6/29~10/5 (주 시작일 기준), 팀 결과 파일 그대로.
    "쓸 만함" = 기준모델 두 개(최근 4주 평균, 지난주 실적 그대로)보다 오차가 작을 때 (모델 연결 담당 제안 #2)"""
    if not is_team_model():
        return {"available": False}
    try:
        out = {}
        for name, files in HZ_FILES.items():
            for lv, f in zip(("group", "item"), files):
                d = pd.read_csv(RESULTS / f, encoding="utf-8-sig", dtype={"key": str})
                d = d[(d["week_start"] >= "2026-06-29") & (d["week_start"] <= "2026-10-05")].dropna(subset=["pred", "actual"])
                for h, x in d.groupby("horizon"):
                    row = out.setdefault((lv, int(h)), {"level": lv, "h": int(h)})
                    row[name] = round(float((x["actual"] - x["pred"]).abs().sum() / x["actual"].sum()) * 100, 1)
                    if name == "model" and lv == "group" and {"lower", "upper"} <= set(x.columns):
                        y = x.dropna(subset=["lower", "upper"])
                        row["cover"] = round(float(((y["actual"] >= y["lower"]) & (y["actual"] <= y["upper"])).mean()) * 100, 1)
        rows = [r for _, r in sorted(out.items(), key=lambda kv: (kv[0][0] != "group", kv[0][1]))]
        for r in rows:
            best = min(r.get("ma4", 1e9), r.get("naive", 1e9))
            r["ok"] = bool(r.get("model", 1e9) < best)
        return {"available": True, "first": "06.29", "last": "10.05", "rows": rows}
    except Exception:  # noqa: BLE001 - 파일이 없거나 깨져도 화면은 떠야 함
        return {"available": False}


# ---------- 예측 근거 (모델팀 SHAP "평소 대비", 모델링/results/shap_vs_usual.csv) ----------
EXPLAIN = ROOT / "모델링" / "results" / "shap_vs_usual.csv"


def explain_payload() -> dict:
    """분류별로 예측을 평소보다 올린/내린 칸 (회사 담당자 요청 '예측 근거', 12/2 모델링 B 7-2).
    팀 모델이 붙었을 때만 보여 줌: 기준모델(4주 평균)에 다른 모델의 근거를 붙이면 안 되기 때문.
    칸: group, pred, actual, usual_level, kind(평소보다 올림/내림), feature, label, shap_vs_usual, pct_effect_vs_usual
    (선택 칸 week_start, model이 있으면 화면에 그대로 적음)"""
    if not EXPLAIN.exists():
        return {"available": False, "reason": "no_file"}
    if not is_team_model():
        return {"available": False, "reason": "baseline"}
    try:
        d = pd.read_csv(EXPLAIN, encoding="utf-8-sig")
        need = {"group", "kind", "label", "pct_effect_vs_usual"}
        if not need <= set(d.columns):
            return {"available": False, "reason": "columns", "missing": sorted(need - set(d.columns))}
    except Exception:  # noqa: BLE001 - 파일이 깨져도 화면은 떠야 함
        return {"available": False, "reason": "read_error"}
    week = str(d["week_start"].iloc[0])[:10] if "week_start" in d.columns and len(d) else ""
    model = str(d["model"].iloc[0]) if "model" in d.columns and len(d) else ""
    groups = {}
    for g, x in d.groupby("group", sort=False):
        def top(kind, asc):
            y = x[x["kind"] == kind].sort_values("pct_effect_vs_usual", ascending=asc).head(3)
            return [{"label": str(r.label), "pct": round(float(r.pct_effect_vs_usual) * 100)} for r in y.itertuples()]
        groups[str(g)] = {"up": top("평소보다 올림", False), "down": top("평소보다 내림", True)}
    return {"available": True, "week": week, "model": model, "groups": groups}


# 12/21: 품질(비전 AI 불량 검사, 수량 검사)은 앱에서 빼고 보고서로만 씀.


# ---------- 화면 표 그대로 엑셀 ----------
COL_DESC = {
    "품목": "품목 이름", "품목코드": "회사 품목코드", "분류": "면류, 냉쫄면류, 떡볶이, 수제비, 떡류, 떡국떡",
    "지난주 생산량": "지난주(월~토) 실제 생산 수량 합계",
    "이번 주 예상": "이번 주에 만들 양의 예측값 (앱의 예상 생산량)",
    "증감": "이번 주 예측값 − 지난주 생산량 (수량)",
    "일평균(참고)": "주간 수량 ÷ 6일(월~토). 몰아서 만드는 품목이 많아 실제 하루 생산과 다를 수 있는 참고값",
    "참고 범위 최소": "참고용 아래쪽 값: 최근 4주 흔들림(표준편차)만큼 예상에서 뺀 값. 통계적 신뢰구간은 아님",
    "참고 범위 최대": "참고용 위쪽 값: 최근 4주 흔들림(표준편차)만큼 예상에 더한 값. 통계적 신뢰구간은 아님",
    "4주 합계": "앞으로 4주 예측값 합계",
    "지난주 계획": "지난주 기존 생산계획 수량 합계",
    "지난주 실적": "지난주 실제 생산 수량 합계",
    "달성률": "지난주 실적 ÷ 지난주 계획 (100%면 계획대로)",
    "이번 주 계획": "관리자가 앱에 입력한 이번 주 생산계획",
    "계획-예측 차이": "이번 주 계획 − 이번 주 예측값 (+면 예측값보다 많이 계획)",
    "차이 %": "(이번 주 계획 ÷ 이번 주 예측값 − 1) × 100",
    "맞은 날": "실적이 계획의 ±10% 안에 든 비율 (|실적 − 계획| ≤ 계획의 10%)",
    "±10% 안에 든 건": "실적이 계획의 ±10% 안에 든 건수 / 계획이나 실적이 있었던 건수 (품목, 날짜별)",
    "계획 합계": "전체 기간 기존 생산계획 합계", "실적 합계": "전체 기간 실제 생산 합계",
    "합계 차이": "(실적 합계 ÷ 계획 합계 − 1) × 100", "기록 일수": "계획이나 실적이 있었던 날 수",
    # 12/22 팀 결정: 화면 이름을 예측값, WAPE로 통일 (옛 이름은 위에 그대로 둠)
    "이번 주 예측값": "이번 주에 만들 양의 예측값",
    "계획-예측값 차이": "이번 주 계획 − 이번 주 예측값 (+면 예측값보다 많이 계획)",
    "계획 WAPE": "Σ|실적 − 계획| ÷ Σ실적 (작을수록 잘 맞음)",
}


GRAIN_KO = {"day": "일", "week": "주", "month": "월"}
WEEKDAY_KO = "월화수목금토일"


# ---------- 일·주·월 단위 묶기 ----------
def _daily_frame(level: str, horizon: int = 4) -> pd.DataFrame:
    """날짜 × (분류/품목) 한 줄씩: 계획/실적(과거) + 예상/범위(앞으로, 주 예상 ÷ 6일)."""
    key = "group" if level == "group" else "item_cd"
    act = fert().groupby([key, "date"], as_index=False)[["plan_qty", "result_qty"]].sum()
    act = act.rename(columns={key: "key", "plan_qty": "plan", "result_qty": "actual"})
    start = next_week()
    p = predict(start.strftime("%Y-%m-%d"), horizon, level)
    rows = []
    for r in p.itertuples():
        for d in range(DAYS_PER_WEEK):
            rows.append({"key": str(r.key), "date": r.week_start + pd.Timedelta(days=d),
                         "pred": r.pred / DAYS_PER_WEEK, "lower": r.lower / DAYS_PER_WEEK, "upper": r.upper / DAYS_PER_WEEK})
    fut = pd.DataFrame(rows, columns=["key", "date", "pred", "lower", "upper"])
    act["key"] = act["key"].astype(str)
    return pd.concat([act, fut], ignore_index=True)


DAYS_PER_WEEK = 6


def _period(dates: pd.Series, grain: str) -> pd.Series:
    if grain == "day":
        return dates.dt.normalize()
    if grain == "week":
        return dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")
    return dates.dt.to_period("M").dt.to_timestamp()


def _label(t: pd.Timestamp, grain: str) -> str:
    if grain == "day":
        return f"{t:%m.%d}({WEEKDAY_KO[t.day_of_week]})"
    if grain == "week":
        return f"{t:%m.%d}~{t + pd.Timedelta(days=5):%m.%d}"
    return f"{t:%Y-%m}"


def grouped(level: str, grain: str) -> pd.DataFrame:
    d = _daily_frame(level)
    d["period"] = _period(d["date"], grain)
    g = d.groupby(["key", "period"], as_index=False).agg(
        plan=("plan", "sum"), actual=("actual", "sum"), pred=("pred", "sum"), lower=("lower", "sum"), upper=("upper", "sum"),
        n_act=("actual", "count"), n_fut=("pred", "count"))
    return g


def _short(t: pd.Timestamp, grain: str) -> str:
    return f"{t.month}월" if grain == "month" else f"{t:%m.%d}"


def trend_payload(key: str, grain: str) -> dict:
    """그래프용: 과거 실적 + 앞으로 예상. key='전체' 또는 분류 이름. week=축 이름, tip=툴팁 이름."""
    g = grouped("group", grain)
    if key != "전체":
        g = g[g["key"] == key]
    elif grain == "week":   # 12/16: 분류별로 반올림한 뒤 더해서 카드/분류별 표 합계와 같게 (그냥 더하면 1쯤 다를 수 있음)
        g = g.copy()
        for c in ("pred", "lower", "upper"):
            g[c] = g[c].map(lambda v: _r(v) if pd.notna(v) else v)
    t = g.groupby("period", as_index=False)[["actual", "pred", "lower", "upper", "n_act", "n_fut"]].sum().sort_values("period")
    start = next_week()
    last_data = daily()["date"].max()
    P = lambda r, v: {"week": _short(r.period, grain), "tip": _label(r.period, grain), "value": _r(v)}  # noqa: E731
    F = lambda r, v, lo, hi: {"week": _short(r.period, grain), "tip": _label(r.period, grain),  # noqa: E731
                              "pred": _r(v), "lower": _r(lo), "upper": _r(hi)}
    if grain == "month":
        past = t[t["n_fut"] == 0]
        mix = t[(t["n_act"] > 0) & (t["n_fut"] > 0)]       # 실적 + 남은 날 예상이 섞인 달
        fut = []
        for r in mix.itertuples():
            f = F(r, r.actual + r.pred, r.actual + r.lower, r.actual + r.upper)
            f["week"] += " 예측값"
            f["note"] = f"{last_data:%m/%d}까지 실적 {_r(r.actual):,} + {start:%m/%d}부터 예측 {_r(r.pred):,}"
            f["actual"] = _r(r.actual)
            fut.append(f)
        return {"grain": grain, "hist": [P(r, r.actual) for r in past.itertuples()][-8:], "weeks": fut,
                "fut_title": "이번 달 예측값", "note": f"이번 달 예측값 = 진한 막대({last_data:%m/%d}까지 실적) + 연한 막대(남은 날 예측, 주 예상 ÷ 6일)"}
    past = t[t["period"] < start].set_index("period")
    if grain == "day":       # 최근 4주 월~토, 생산 없는 날(휴무)은 0
        days = pd.date_range(last_data - pd.Timedelta(days=27), last_data, freq="D")
        days = days[days.day_of_week < 6]
        past = past.reindex(days, fill_value=0).rename_axis("period").reset_index()
    else:
        past = past.tail(8).reset_index()
    futr = t[t["period"] >= start]
    return {"grain": grain, "hist": [P(r, r.actual) for r in past.itertuples()],
            "weeks": [F(r, r.pred, r.lower, r.upper) for r in futr.itertuples()],
            "fut_title": "앞으로 4주", "note": ", ".join(x for x in [
                "일 예상은 주 예상 ÷ 6일(월~토)로 나눈 참고값. 몰아서 만드는 품목이 많아 실제 하루 생산과 다름, 생산 없는 날은 0" if grain == "day" else "",
                "앞으로 4주는 사전 전망: 2~3주 앞까지 활용 가능, 4주 앞은 참고 (예측 점검 탭 '몇 주 앞까지 믿을 만한가')" if is_team_model() else ""] if x)}


def bounds() -> dict:
    """달력에서 고를 수 있는 날짜 범위."""
    start = next_week()
    return {"min": f"{daily()['date'].min():%Y-%m-%d}", "data_end": f"{daily()['date'].max():%Y-%m-%d}",
            "fut_start": f"{start:%Y-%m-%d}", "max": f"{start + pd.Timedelta(weeks=4, days=-2):%Y-%m-%d}"}


def range_table(level: str, grain: str, start: str, end: str) -> tuple[list, list]:
    """기간 내보내기: (칸 이름, 줄들)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    names = item_names()
    ri = range_info()
    cols = ["기간", "구분", "분류", "품목코드", "품목", "계획", "실적", "예측값", f"{ri['short']} 최소", f"{ri['short']} 최대"]
    out = []
    for lv in (["group", "item"] if level == "all" else [level]):
        d = _daily_frame(lv)
        d = d[(d["date"] >= s) & (d["date"] <= e)]
        d["period"] = _period(d["date"], grain)
        g = d.groupby(["key", "period"], as_index=False).agg(
            plan=("plan", "sum"), actual=("actual", "sum"), pred=("pred", "sum"), lower=("lower", "sum"), upper=("upper", "sum"),
            n_act=("actual", "count"), n_fut=("pred", "count"))
        if lv == "item":
            grp = fert().drop_duplicates("item_cd").set_index("item_cd")["group"].to_dict()
            g = g[(g[["plan", "actual", "pred"]].sum(axis=1) > 0)]
        for r in g.sort_values(["period", "key"]).itertuples():
            kind = "실적+예측값" if r.n_act and r.n_fut else "예측값" if r.n_fut else "실적"
            out.append([_label(r.period, grain), kind,
                        r.key if lv == "group" else grp.get(r.key, "기타"), "" if lv == "group" else r.key,
                        "(분류 합계)" if lv == "group" else names.get(r.key, r.key),
                        _r(r.plan) if r.n_act else "", _r(r.actual) if r.n_act else "",
                        _r(r.pred) if r.n_fut else "",
                        _r(r.lower) if r.n_fut and (lv == "group" or ri["item"]) else "",
                        _r(r.upper) if r.n_fut and (lv == "group" or ri["item"]) else ""])
    return cols, out


COL_DESC.update({
    "예측 범위 최소": "P10: 10번 중 1번쯤은 이보다 적게 나올 수 있는 값 (분류 단위, 범위 안에 든 비율 1주 앞 73.8%/2~4주 앞 61~72%). 품목 줄은 빈칸",
    "예측 범위 최대": "P90: 10번 중 1번쯤은 이보다 많게 나올 수 있는 값 (분류 단위). 품목 줄은 빈칸",
    "예상 범위 최소": "P10: 10번 중 1번쯤은 이보다 적게 나올 수 있는 값 (분류 단위, 범위 안에 든 비율 1주 앞 73.8%/2~4주 앞 61~72%, 제공 데이터 기준). 품목 줄은 빈칸",
    "예상 범위 최대": "P90: 10번 중 1번쯤은 이보다 많게 나올 수 있는 값 (분류 단위). 품목 줄은 빈칸",
    "기간": "일 = 날짜, 주 = 월~토, 월 = 그 달", "구분": "실적은 지난 기간, 예측값은 앞으로의 기간. 한 기간에 둘이 같이 들어 있으면 실적+예측값",
    "계획": "기존 생산계획 수량 (지난 기간만)", "실적": "실제 생산 수량 (지난 기간만)",
    "예상": "예측값. 일 단위는 주 예상 ÷ 6일(월~토)",
    "예측값": "일 단위는 주 예측값 ÷ 6일(월~토)",   # 12/22 이름 통일 (옛 키 예상은 위에 남김)
})


def _font() -> str:
    """PDF 한글 글꼴: 윈도우 맑은 고딕 → 맥 애플고딕 → 나눔고딕 → 기본 한글(CID)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    paths = ["C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
             "/Library/Fonts/AppleGothic.ttf", "/Library/Fonts/NanumGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]
    try:   # 나눔고딕이 든 패키지가 깔려 있으면 그것도 후보 (없어도 됨)
        import koreanize_matplotlib
        paths.append(str(Path(koreanize_matplotlib.__file__).parent / "fonts" / "NanumGothic.ttf"))
    except ImportError:
        pass
    for path in paths:
        if Path(path).exists():
            try:
                pdfmetrics.registerFont(TTFont("KR", path))
                return "KR"
            except Exception:  # noqa: BLE001 - 글꼴이 안 맞으면 다음 후보
                continue
    return _cid_font()


def _cid_font() -> str:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    pdfmetrics.registerFont(UnicodeCIDFont("HYGothic-Medium"))
    return "HYGothic-Medium"


def _pdf(title: str, columns: list, rows: list, info: list, descs: list, f: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=12 * mm, rightMargin=12 * mm, topMargin=12 * mm, bottomMargin=12 * mm,
                            title=title, author="PlanCast")
    h = ParagraphStyle("h", fontName=f, fontSize=15, leading=20)
    sm = ParagraphStyle("s", fontName=f, fontSize=8.5, leading=12, textColor=colors.HexColor("#4E5968"))
    story = [Paragraph(f"PlanCast  {title}", h), Spacer(1, 3 * mm),
             Paragraph(", ".join(f"{k}: {v}" for k, v in info[2:]), sm), Spacer(1, 4 * mm)]
    fmtv = lambda v: f"{v:,}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)  # noqa: E731
    t = Table([columns] + [[fmtv(v) for v in r] for r in rows], repeatRows=1)
    num_cols = [i for i in range(len(columns)) if rows and all(isinstance(r[i], (int, float)) or r[i] == "" for r in rows)]
    style = [("FONTNAME", (0, 0), (-1, -1), f), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#B4DA13")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#191F28")),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#E5E8EB")),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F8FA")]),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    style += [("ALIGN", (i, 0), (i, -1), "RIGHT") for i in num_cols]
    t.setStyle(TableStyle(style))
    story.append(t)
    if descs:
        story += [Spacer(1, 5 * mm), Paragraph("칸 설명", ParagraphStyle("b", fontName=f, fontSize=10, leading=14))]
        story += [Paragraph(f"- {c}: {d}", sm) for c, d in descs]
    doc.build(story)
    return buf.getvalue()


def write_table(fmt: str, title: str, columns: list, rows: list, note: str = "") -> tuple[bytes, str]:
    """표 하나를 엑셀/CSV/PDF로. (내용, 미디어 타입)"""
    info = [("앱", "PlanCast"), ("표", title), ("만든 시각", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")),
            ("데이터", f"제공 데이터 기준 ({data_period()})"), ("예측 모델", model_source())]   # 12/7: 단위(BOX) 줄은 뺌
    if note:
        info.append(("조건", note))
    descs = [(c, COL_DESC.get(str(c)) or COL_DESC.get(str(c).split(" (")[0])) for c in columns]
    descs = [(c, d) for c, d in descs if d]

    if fmt == "csv":
        buf = BytesIO()
        pd.DataFrame(rows, columns=columns).to_csv(buf, index=False, encoding="utf-8-sig")
        return buf.getvalue(), "text/csv; charset=utf-8"

    if fmt == "pdf":
        try:
            return _pdf(title, columns, rows, info, descs, _font()), "application/pdf"
        except ImportError:
            raise
        except Exception:  # noqa: BLE001 - 글꼴이 안 맞으면 기본 한글 글꼴로 한 번 더
            return _pdf(title, columns, rows, info, descs, _cid_font()), "application/pdf"

    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = (title or "표")[:30]
    ws.append(columns)
    for r in rows:
        ws.append(r)
    head = PatternFill("solid", fgColor="B4DA13")
    dmap = dict(descs)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = head
        c.alignment = Alignment(horizontal="center")
        if c.value in dmap:
            c.comment = Comment(dmap[c.value], "PlanCast", width=260, height=90)
    for col in ws.columns:
        width = max(len(str(c.value if c.value is not None else "")) for c in col) + 4
        ws.column_dimensions[col[0].column_letter].width = min(max(width * 1.3, 10), 40)
        for c in col[1:]:
            if isinstance(c.value, (int, float)):
                c.number_format = "#,##0"
    ws.freeze_panes = "B2"
    sh = wb.create_sheet("설명", 0)
    for r in [("항목", "내용"), *info, ("", ""), ("칸 설명", ""), *descs]:
        sh.append(r)
    for c in sh[1]:
        c.font = Font(bold=True)
        c.fill = head
    sh.column_dimensions["A"].width = 18
    sh.column_dimensions["B"].width = 90
    for r in sh.iter_rows(min_row=2):
        r[1].alignment = Alignment(wrap_text=True, vertical="top")
        if r[0].value and not r[1].value:
            r[0].font = Font(bold=True)
    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# ---------- 관리자가 입력한 이번 주 계획 ----------
MY_PLAN = HERE / "data" / "my_plan.json"


def load_my_plan() -> dict:
    import json
    week = next_week().strftime("%Y-%m-%d")
    try:
        allp = json.loads(MY_PLAN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        allp = {}
    cur = allp.get(week, {})
    return {"week": week, "values": cur.get("values", {}), "updated": cur.get("updated", "")}


def save_my_plan(values: dict) -> dict:
    import json
    week = next_week().strftime("%Y-%m-%d")
    try:
        allp = json.loads(MY_PLAN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        allp = {}
    clean = {str(k): int(v) for k, v in values.items() if v is not None and str(v).strip() != "" and int(v) >= 0}
    allp[week] = {"values": clean, "updated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), **_model_snapshot(week)}
    MY_PLAN.parent.mkdir(exist_ok=True)
    MY_PLAN.write_text(json.dumps(allp, ensure_ascii=False, indent=1), encoding="utf-8")
    return load_my_plan()


# ---------- 계획 기록 (12/16): 주마다 넣은 계획 · 그때 모델 예상 · 나중에 들어온 실적 ----------
BIG4 = ["면류", "떡볶이", "수제비", "떡류"]     # 계획 점검 표시 대상 (12/7 안건 ⑧)


def _model_snapshot(week: str) -> dict:
    """계획을 저장할 때 그 주 모델 예상(1주 앞)을 같이 저장 → 나중에 데이터가 늘어도 '그때 본 숫자'로 비교."""
    try:
        g = predict(week, 1, "group")
        i = predict(week, 1, "item")
        return {"model": {r.key: round(float(r.pred), 1) for r in g.itertuples()},
                "model_items": {r.key: round(float(r.pred), 1) for r in i.itertuples() if r.pred > 0},
                "model_name": model_source()}
    except Exception:  # noqa: BLE001 - 예측이 안 돼도 계획은 저장
        return {}


def _all_plans() -> dict:
    import json
    try:
        return json.loads(MY_PLAN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _err(x, a):
    return None if x is None or a is None or a <= 0 else round(abs(x - a) / a * 100, 1)


def plan_history_payload() -> dict:
    """생산 계획 화면 '계획 기록': 지난 주마다 넣은 계획(분류 합) vs 그때 모델 예상 vs 실적.
    분류 비교는 그 분류에서 모델 예상 > 0인 품목 계획을 다 넣었을 때만 (생산 계획 화면 점검과 같은 규칙).
    표시 = 큰 4개 분류에서 |계획 − 모델| ÷ 둘 중 큰 값 > 30%."""
    allp = _all_plans()
    end = contract.ANALYSIS_END
    f = fert()
    grp_of = dict(zip(f["item_cd"], f["group"]))
    wg = weekly("group")
    out = []
    for week in sorted(allp, reverse=True):
        rec = allp[week]
        vals = {k: v for k, v in rec.get("values", {}).items()}
        if not vals:
            continue
        wk = pd.Timestamp(week)
        model, mitems = rec.get("model"), rec.get("model_items")
        if model is None and wk <= next_week():          # 예전에 저장한 기록: 그 주 직전 데이터로 다시 계산 (같은 규칙)
            snap = _model_snapshot(week)
            model, mitems = snap.get("model"), snap.get("model_items")
        done = wk + pd.Timedelta(days=6) <= end
        groups = []
        for g in [x for x in GROUP_ORDER if x != "기타"]:
            need = [k for k, v in (mitems or {}).items() if grp_of.get(k) == g and v > 0]
            mine = [k for k in vals if grp_of.get(k) == g]
            if not mine:
                continue
            complete = all(k in vals for k in need)
            plan = float(sum(vals[k] for k in mine))
            m = None if model is None or g not in model else float(model[g])
            a = float(wg.loc[g, wk]) if done and g in wg.index and wk in wg.columns else (0.0 if done else None)
            gap = None if m is None or max(plan, m) <= 0 else abs(plan - m) / max(plan, m) * 100
            groups.append({"group": g, "plan": _r(plan), "model": None if m is None else _r(m), "actual": None if a is None else _r(a),
                           "complete": complete, "n_in": len(mine), "n_need": len(need),
                           "gap": None if gap is None else round(gap, 1), "flag": bool(g in BIG4 and complete and gap is not None and gap > 30),
                           "plan_err": _err(plan, a) if complete else None, "model_err": _err(m, a),
                           "closer": None if a is None or m is None or not complete else ("계획" if abs(plan - a) < abs(m - a) else "예측값" if abs(m - a) < abs(plan - a) else "같음")})
        out.append({"week": week, "label": f"{wk:%m.%d}", "updated": rec.get("updated", ""), "done": done,
                    "model_name": rec.get("model_name", ""), "groups": groups})
    # 표시된 분류 vs 나머지의 계획 오차 (실적이 들어온 주만, Σ|계획−실적| ÷ Σ실적)
    rows = [g for w in out if w["done"] for g in w["groups"] if g["complete"] and g["group"] in BIG4 and g["actual"]]

    def wape(rs):
        a = sum(r["actual"] for r in rs)
        return None if not rs or a <= 0 else round(sum(abs(r["plan"] - r["actual"]) for r in rs) / a * 100, 1)
    fl = [r for r in rows if r["flag"]]
    rest = [r for r in rows if not r["flag"]]
    return {"weeks": out, "summary": {"n": len(rows), "n_flag": len(fl), "flag_err": wape(fl), "rest_err": wape(rest)},
            "base_week": f"{next_week():%Y-%m-%d}"}


def data_status() -> dict:
    """데이터 넣기 화면: 지금 데이터 기간/기준 주/넣은 기록/앞으로 공휴일."""
    m = updater.meta()
    h = updater.holidays()
    nw = next_week()
    fut = h[(h["date"] >= nw) & (h["date"] < nw + pd.Timedelta(weeks=8))]
    return {"live": updater.is_live(), "period": data_period(), "base_week": f"{nw:%Y-%m-%d}",
            "analysis_end": f"{contract.ANALYSIS_END:%Y-%m-%d}", "data_end": m.get("data_end", ""), "built_at": m.get("built_at", ""),
            "history": updater.history()[:20],
            "holidays_ahead": [{"date": f"{d:%m.%d}", "name": n} for d, n in zip(fut["date"], fut["holiday_name"])],
            "holiday_last": f"{h['date'].max():%Y.%m.%d}" if len(h) else ""}


use_data_root()
