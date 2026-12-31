# -*- coding: utf-8 -*-
"""비전 과제 2 · 기준 모델: OpenCV로 사진당 물체 개수 세기 (종류 구분 없음)

방법
  1. 사진을 줄여서(기본 0.5배) HSV로 바꿈
  2. 나무 바닥은 채도·밝기가 높고, 나사·너트는 채도가 낮거나(금속 회색) 어두움
     → (채도 < s_thr) 또는 (밝기 < v_thr) 인 픽셀을 물체로 봄
  3. 열기·닫기로 잡티를 지우고 끊긴 곳을 이음
  4. 덩어리(연결 요소) 중 면적이 min_area 이상인 것만 셈 → 사진당 개수

규칙 (비전 1과 같음)
  - 설정은 학습(train) 사진으로만 고름 (--tune)
  - 성능은 검증(val)에서 잼
  - 테스트(test)는 이 코드로 보지 않음 (마지막 1번은 팀이 정한 뒤)

실행 (이 폴더에서)
  python opencv_baseline.py --data "data/mvtec_screws_v1.1" --tune
  python opencv_baseline.py --data "..."                 # 저장된 설정으로 train·val 결과만
  python opencv_baseline.py --data "..." --test          # 12/18 test 1회 (저장된 설정 그대로, 잠금 파일로 두 번 못 돌림)
결과: results/opencv_counts_{split}.csv, results/opencv_params.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SPLITS = ("train", "val")          # test는 여기서 다루지 않음
DEFAULT = {"scale": 0.5, "s_thr": 80, "v_thr": 120, "open": 3, "close": 5, "min_area": 150}
GRID = {"s_thr": [70, 80, 90], "v_thr": [60, 80, 100, 120], "open": [3, 5],
        "close": [5, 9], "min_area": [300, 400, 500, 600, 800, 1000]}


def truth(data: Path, split: str) -> pd.DataFrame:
    d = json.loads((data / f"mvtec_screws_{split}.json").read_text(encoding="utf-8"))
    n = Counter(a["image_id"] for a in d["annotations"])
    return pd.DataFrame([{"image_id": im["id"], "file_name": im["file_name"], "n_true": n[im["id"]]}
                         for im in d["images"]]).sort_values("file_name", ignore_index=True)


def load_hsv(path: Path, scale: float) -> np.ndarray:
    im = cv2.imread(str(path))
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2HSV)


def object_mask(hsv: np.ndarray, p: dict) -> np.ndarray:
    m = ((hsv[..., 1] < p["s_thr"]) | (hsv[..., 2] < p["v_thr"])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["open"], p["open"])))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["close"], p["close"])))
    return m


def count(hsv: np.ndarray, p: dict) -> int:
    n, _, stats, _ = cv2.connectedComponentsWithStats(object_mask(hsv, p), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= p["min_area"]).sum())


def score(df: pd.DataFrame) -> dict:
    err = df["n_counted"] - df["n_true"]
    return {"images": len(df), "mae": round(float(err.abs().mean()), 3), "exact": round(float((err == 0).mean()), 3),
            "bias": round(float(err.mean()), 3), "under": int((err < 0).sum()), "over": int((err > 0).sum())}


def run(data: Path, split: str, p: dict, cache: dict | None = None) -> pd.DataFrame:
    df = truth(data, split)
    counts = []
    for f in df["file_name"]:
        hsv = cache[f] if cache is not None and f in cache else load_hsv(data / "images" / f, p["scale"])
        counts.append(count(hsv, p))
    df["n_counted"] = counts
    return df


def tune(data: Path) -> dict:
    df = truth(data, "train")
    cache = {f: load_hsv(data / "images" / f, DEFAULT["scale"]) for f in df["file_name"]}
    best = None
    keys = [k for k in GRID if k != "min_area"]
    for vals in itertools.product(*(GRID[k] for k in keys)):
        p = {**DEFAULT, **dict(zip(keys, vals))}
        areas = []                                   # 마스크는 한 번만 만들고 min_area만 바꿔 봄 (속도)
        for f in df["file_name"]:
            _, _, stats, _ = cv2.connectedComponentsWithStats(object_mask(cache[f], p), connectivity=8)
            areas.append(stats[1:, cv2.CC_STAT_AREA])
        for ma in GRID["min_area"]:
            s = score(df.assign(n_counted=[int((ar >= ma).sum()) for ar in areas]))
            if best is None or (s["mae"], -s["exact"]) < (best[1]["mae"], -best[1]["exact"]):
                best = ({**p, "min_area": ma}, s)
    print(f"  설정 탐색 {np.prod([len(v) for v in GRID.values()])}개 (train {len(df)}장) → {best[0]}  train {best[1]}")
    return best[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="MVTec Screws v1.1 폴더 (images/, *.json)")
    ap.add_argument("--tune", action="store_true", help="train으로 설정을 다시 고름")
    ap.add_argument("--test", action="store_true", help="test 1회 (저장된 설정 그대로, 잠금)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    pfile = OUT / "opencv_params.json"
    if a.test:
        lock = OUT / "opencv_test.lock"
        if a.tune or not pfile.exists():
            raise SystemExit("test는 이미 정한 설정(opencv_params.json)으로만 돌려요")
        if lock.exists():
            raise SystemExit(f"이미 test를 돌렸어요: {lock.read_text(encoding='utf-8')}")
        p = json.loads(pfile.read_text(encoding="utf-8"))
        info = {"started": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "params": p}
        lock.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")   # 돌리기 전에 잠금
        df = run(a.data, "test", p)
        df.to_csv(OUT / "opencv_counts_test.csv", index=False, encoding="utf-8-sig")
        info.update(finished=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), score=score(df))
        lock.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        print(f"  test: {score(df)}")
        return
    if a.tune or not pfile.exists():
        p = tune(a.data)
        pfile.write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    p = json.loads(pfile.read_text(encoding="utf-8"))
    for split in SPLITS:
        df = run(a.data, split, p)
        df.to_csv(OUT / f"opencv_counts_{split}.csv", index=False, encoding="utf-8-sig")
        print(f"  {split}: {score(df)}")


if __name__ == "__main__":
    main()
