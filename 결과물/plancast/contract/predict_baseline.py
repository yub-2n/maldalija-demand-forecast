# -*- coding: utf-8 -*-
"""기준모델 predict() — 모델-앱 약속(팀 문서)을 지키는 기본 버전.

모델팀은 이 파일을 `말달리자/모델링/predict.py`로 복사해서 안쪽 계산만 바꾸면 돼요.
함수 모양·결과 칸·규칙은 그대로 둬야 앱과 test_predict.py가 돌아가요.

약속 규칙
  1. 분류는 전처리/group_map.csv 하나로 정해요 (모델·앱이 같은 표를 씀)
  2. start_week 이전 데이터만 써요 (외부 데이터 포함). 그래야 과거 주를 넣으면 그대로 백테스트가 돼요
  3. start_week는 '데이터 마지막 주의 다음 주'까지만 받아요. 그 뒤는 ValueError
  4. 분석 기간(ANALYSIS_START ~ ANALYSIS_END) 밖의 행은 버려요 (덜 찬 주가 섞이지 않게)
  5. 결과에 horizon(1~4, 몇 주 앞 예측인지) 칸이 있어요
  6. 결과가 없어도 칸 이름은 있는 빈 표를 돌려줘요
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]          # 말달리자 폴더 (모델링/predict.py로 옮기면 parents[1])
if not (ROOT / "전처리").exists():
    ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "전처리" / "plan_result_daily.csv"
GROUP_MAP = ROOT / "전처리" / "group_map.csv"

ANALYSIS_START = pd.Timestamp("2026-06-01")
ANALYSIS_END = pd.Timestamp("2026-10-11")           # 12~1월 데이터가 오면 여기만 늘리기
HISTORY_WEEKS = 4                                   # 기준모델: 최근 4주 평균
COLS = ["level", "key", "name", "week_start", "horizon", "pred", "lower", "upper", "model"]
MODEL_NAME = "baseline_ma4"


# group_map.csv가 아직 없을 때 쓰는 같은 규칙 (표가 있으면 표가 우선)
DEFAULT_GROUP_MAP = {"면류": "면류", "냉쫄면류": "냉쫄면류", "떡볶이": "떡볶이", "떡볶이류": "떡볶이",
                     "수제비": "수제비", "수제비류": "수제비", "떡류": "떡류", "떡국떡": "떡국떡", "떡국류": "떡국떡"}


def load_group_map() -> dict:
    """item_gb_name → 분류 (전처리/group_map.csv). 표에 없는 이름은 '기타'."""
    if not GROUP_MAP.exists():
        return dict(DEFAULT_GROUP_MAP)
    m = pd.read_csv(GROUP_MAP, dtype=str, encoding="utf-8-sig")
    return dict(zip(m["item_gb_name"], m["group"]))


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, dtype={"item_cd": str}, parse_dates=["date"])
    df = df[(df["date"] >= ANALYSIS_START) & (df["date"] <= ANALYSIS_END)]          # 규칙 4
    df = df[df["type"] == "FERT"].copy()
    df["group"] = df["item_gb_name"].map(load_group_map()).fillna("기타")            # 규칙 1
    df["week_start"] = df["date"] - pd.to_timedelta(df["date"].dt.day_of_week, unit="D")
    return df


def week_limits(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """넣을 수 있는 start_week: (가장 이른 주, 가장 늦은 주 = 마지막 주의 다음 주)."""
    weeks = sorted(df["week_start"].unique())
    return pd.Timestamp(weeks[0]) + pd.Timedelta(weeks=HISTORY_WEEKS), pd.Timestamp(weeks[-1]) + pd.Timedelta(weeks=1)


def check_args(start_week: str, horizon: int, level: str, df: pd.DataFrame) -> pd.Timestamp:
    start = pd.Timestamp(start_week)
    if start.day_of_week != 0:
        raise ValueError(f"start_week는 월요일이어야 해요: {start_week}")
    if not 1 <= int(horizon) <= 4:
        raise ValueError(f"horizon은 1~4예요: {horizon}")
    if level not in ("group", "item"):
        raise ValueError(f"level은 'group' 또는 'item'이에요: {level}")
    lo, hi = week_limits(df)
    if start > hi:                                                                      # 규칙 3
        raise ValueError(f"데이터가 {ANALYSIS_END:%Y-%m-%d}에서 끝나서 {hi:%Y-%m-%d} 주까지만 예측해요 (받은 값: {start_week})")
    if start < lo:
        raise ValueError(f"최근 {HISTORY_WEEKS}주가 필요해서 {lo:%Y-%m-%d} 주부터 예측해요 (받은 값: {start_week})")
    return start


def predict(start_week: str, horizon: int = 4, level: str = "group") -> pd.DataFrame:
    df = load_data()
    start = check_args(start_week, horizon, level, df)
    df = df[df["date"] < start]                                                         # 규칙 2
    key = "group" if level == "group" else "item_cd"
    weekly = df.pivot_table(index=key, columns="week_start", values="result_qty", aggfunc="sum", fill_value=0)
    last = weekly.iloc[:, -HISTORY_WEEKS:]
    mean, std = last.mean(axis=1), last.std(axis=1).fillna(0)
    names = df.drop_duplicates("item_cd").set_index("item_cd")["item_name"].to_dict()
    rows = [{"level": level, "key": str(k), "name": k if level == "group" else names.get(k, k),
             "week_start": (start + pd.Timedelta(weeks=h)).strftime("%Y-%m-%d"), "horizon": h + 1,
             "pred": float(mean[k]), "lower": float(max(mean[k] - std[k], 0)), "upper": float(mean[k] + std[k]),
             "model": MODEL_NAME}
            for k in weekly.index for h in range(int(horizon))]
    return pd.DataFrame(rows, columns=COLS)                                             # 규칙 5·6 (빈 표도 칸 유지)


if __name__ == "__main__":
    print(predict("2026-10-12", 4, "group").head(8).to_string(index=False))
