# -*- coding: utf-8 -*-
"""predict()가 모델-앱 약속을 지키는지 확인하는 테스트.

실행: 이 폴더에서  python test_predict.py
  - 말달리자/모델링/predict.py 가 있으면 그걸 검사하고, 없으면 기준모델(predict_baseline.py)을 검사해요
  - 모델을 바꿀 때마다 돌려 보세요. 전부 통과하면 앱에 그대로 끼워도 돼요
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEAM = ROOT / "모델링" / "predict.py"
sys.path.insert(0, str(HERE))
import predict_baseline as base  # noqa: E402

COLS = base.COLS


def load_predict():
    if TEAM.exists():
        spec = importlib.util.spec_from_file_location("team_predict", TEAM)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.predict, "모델링/predict.py"
    return base.predict, "기준모델(predict_baseline.py)"


def run():
    predict, who = load_predict()
    df = base.load_data()
    lo, hi = base.week_limits(df)
    groups = set(base.load_group_map().values())
    results = []

    def check(name, fn):
        try:
            fn()
            results.append(("[통과]", name, ""))
        except Exception as e:  # noqa: BLE001
            results.append(("[실패]", name, f"{type(e).__name__}: {e}"))

    def shape(level, h):
        out = predict(f"{hi:%Y-%m-%d}", h, level)
        assert list(out.columns)[:len(COLS)] == COLS or set(COLS) <= set(out.columns), f"칸이 달라요: {list(out.columns)}"
        assert len(out) > 0, "빈 표예요"
        assert out["key"].map(type).eq(str).all(), "key는 글자여야 해요"
        assert sorted(out["horizon"].unique().tolist()) == list(range(1, h + 1)), "horizon은 1~h여야 해요"
        n_keys = out["key"].nunique()
        assert len(out) == n_keys * h, f"줄 수가 키 {n_keys}개 × {h}주가 아니에요: {len(out)}"
        ws = pd.to_datetime(out["week_start"])
        assert (ws.dt.day_of_week == 0).all(), "week_start는 월요일이어야 해요"
        assert ws.min() == hi, f"첫 주가 start_week가 아니에요: {ws.min()}"
        assert (out["pred"] >= 0).all(), "pred에 음수가 있어요"
        assert (out["lower"] <= out["pred"] + 1e-9).all() and (out["pred"] <= out["upper"] + 1e-9).all(), "lower ≤ pred ≤ upper가 아니에요"
        if level == "group":
            assert set(out["key"]) <= groups | {"기타"}, f"group_map.csv에 없는 분류: {set(out['key']) - groups}"
        else:
            codes = set(df["item_cd"])
            assert set(out["key"]) <= codes, f"데이터에 없는 품목코드(앞자리 0이 빠졌는지 확인): {sorted(set(out['key']) - codes)[:5]}"

    check("분류별 4주 결과 모양", lambda: shape("group", 4))
    check("품목별 2주 결과 모양", lambda: shape("item", 2))

    def too_late():
        late = hi + pd.Timedelta(weeks=8)
        try:
            predict(f"{late:%Y-%m-%d}", 4, "group")
        except ValueError:
            return
        raise AssertionError(f"데이터 끝 이후({late:%Y-%m-%d})를 넣었는데 오류가 안 나요")
    check("데이터 끝 이후 주는 ValueError", too_late)

    def backtest():
        past = hi - pd.Timedelta(weeks=4)
        out = predict(f"{past:%Y-%m-%d}", 1, "group")
        assert len(out) > 0, "과거 주(백테스트) 결과가 비었어요"
    check("과거 주 넣으면 백테스트로 돌아감", backtest)

    def no_peek():
        # 같은 입력을 두 번 넣으면 결과가 같아야 해요 (결정성 검사).
        # 미래 정보를 안 쓰는지는 이 검사로 확인되지 않아요 (predict()가 파일을 직접 읽어서 밖에서 미래 실적을 바꿀 수 없음)
        past = hi - pd.Timedelta(weeks=3)
        a = predict(f"{past:%Y-%m-%d}", 1, "group").sort_values("key")["pred"].round(6).tolist()
        b = predict(f"{past:%Y-%m-%d}", 1, "group").sort_values("key")["pred"].round(6).tolist()
        assert a == b, "같은 입력에 결과가 달라요"
    check("같은 입력이면 같은 결과", no_peek)

    def empty_ok():
        # 예전에는 pd.DataFrame(columns=COLS)만 만들어 봐서 항상 통과했음 (12/1 고침).
        # 밖에서 predict()가 빈 표를 내게 만들 수는 없으니, 실제 결과의 칸 이름·순서가
        # 약속(COLS)과 같은지 보고, 줄을 다 빼도(빈 표) 칸이 남는지 확인한다.
        for level in ("group", "item"):
            out = predict(f"{hi:%Y-%m-%d}", 1, level)
            assert list(out.columns)[:len(COLS)] == COLS, f"{level}: 칸 이름·순서가 약속과 달라요: {list(out.columns)}"
            empty = out.iloc[0:0]
            assert list(empty.columns)[:len(COLS)] == COLS, f"{level}: 빈 표가 되면 칸이 사라져요"
    check("빈 표도 칸 이름 유지 (실제 결과 칸 순서)", empty_ok)

    print(f"\n검사 대상: {who}  ·  예측 가능한 시작 주: {lo:%Y-%m-%d} ~ {hi:%Y-%m-%d}\n")
    for mark, name, why in results:
        print(f"  {mark} {name}" + (f"  → {why}" if why else ""))
    bad = sum(1 for r in results if r[0] == "[실패]")
    print(f"\n  {len(results) - bad}/{len(results)} 통과\n")
    return bad == 0


def test_contract():   # pytest로 돌려도 돼요
    assert run()


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
