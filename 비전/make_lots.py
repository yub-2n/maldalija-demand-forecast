# -*- coding: utf-8 -*-
"""비전 ③ 가상 로트 만들기 + 로트별 불량률 집계 (로트 담당, 12/7 초안 · 12/9 실제 점수 형식에 맞춤 · 12/10 문제 로트 고정 · 12/14 meta 문구 수정)

실행 위치: 말달리자/비전 폴더에서
    python make_lots.py --zones eval/val_zones_v3.csv --thresholds eval/thresholds_v3.json --model patchcore_v1   (② 판정 그대로, 추천)
    python make_lots.py --zones final/test_zones_cashew.csv final/test_zones_fryum.csv final/test_zones_macaroni1.csv \
        --thresholds eval/thresholds_v3.json --model patchcore_v1 --split test --start 2026-12-21 --out results_test   (보고서용 테스트 로트, 한 번만. 12/11 팀 결정)
    python make_lots.py --thresholds eval/thresholds_v2.json --model patchcore_v1                                 (점수 파일 + 기준선으로 직접 판정)
    (점수 파일 기본값 = scores/scores_val.csv(cashew) + scores/scores_val_v2.csv(fryum·macaroni1))
    (--out 폴더를 안 주면 results/ 에 씀. 예시 파일 vision_*.csv를 덮어써요)
입력 1: 점수표 (① 모델 담당, CSV utf-8-sig, 여러 파일이면 합쳐 읽음)
    image_id, item, score, gt_label(1 = 불량, 0 = 정상. good/defect도 받음), defect_type(없으면 빈칸), split(val/test)
입력 2: 기준선 (② 데이터·평가 담당, eval/thresholds_*.json의 items.{품목}.t_pass·t_fail, 품목마다 다름)
    - json에 적힌 점수 파일(scores_val_file)과 지금 읽은 점수 파일이 다르면 [주의]를 띄움 (반올림 차이로 경계 이미지 판정이 바뀔 수 있음)
    - json이 없으면 --th-review·--th-fail 한 쌍을 모든 품목에 씀 (시험용)
출력 (팀 문서 비전 AI 6-0 형식, PlanCast 품질 화면이 읽음)
    results/vision_images.csv, results/vision_lots.csv, results/vision_meta.json
확인: 결과물/plancast 폴더에서  python contract/test_vision.py

가상 로트 규칙 (팀 문서 '비전 ③ 가상 로트 규칙' 문서와 같음)
  1. 한 로트 = 같은 품목·같은 split 이미지 50장 (KS Q ISO 2859-1, 로트 281~500개의 표본 수. 12/2 팀 결정)
  2. 로트마다 '불량 섞는 비율'을 정함: 보통 로트 0~4%, 문제 로트 10~14% -> 불량 이미지 k장 + 정상 50-k장
     문제 로트는 확률이 아니라 자리로 고정: 품목마다 3로트 중 두 번째(첫날 B 교대)가 문제 로트 (12/10 팀 결정)
     (검증 정상이 품목당 150장이라 로트가 3개뿐 -> 확률 20%로는 문제 로트가 하나도 안 나올 수 있음)
     (공개 데이터는 불량 비율이 실제 공장보다 훨씬 높아서, 그대로 묶으면 로트 불량률이 의미 없어짐)
  3. 한 이미지는 한 로트에만 들어감 (다시 쓰지 않음). 정상 이미지가 모자라면 로트를 더 만들지 않음
  4. 판정 (② vision_pipeline.assign_zone과 같은 규칙): score < t_pass -> pass, score > t_fail -> fail, 그 사이(경계 포함) -> review
  5. 불량률 = n_fail / n_total, 재검률 = n_review / n_total (재검 결과는 모름 -> 따로 보여 줌)
  6. 로트 번호 LOT-{품목}-{가상 날짜 YYMMDD}-{교대 A/B}, 하루 2교대(A 08시, B 14시), 이미지 1장 3분 간격
  7. 시드 고정 -> 돌릴 때마다 같은 로트
  8. split을 섞지 않음. 테스트(test) 로트는 마지막 평가 때 한 번만 만듦
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LOT_SIZE = 50
NORMAL_RATE = (0.00, 0.04)       # 보통 로트 불량 섞는 비율
PROBLEM_RATE = (0.10, 0.14)      # 문제 로트
PROBLEM_EVERY = 3                # 3로트마다 1개가 문제 로트 (12/10 팀 결정, 확률 대신 고정)
PROBLEM_SLOT = 1                 # 그중 몇 번째인지 (0부터: 1 = 두 번째 = 첫날 B 교대)
IMAGE_COLS = ["image_id", "item", "lot", "timestamp", "score", "decision", "gt_label",
              "defect_type", "split", "model_version", "is_sample"]
LOT_COLS = ["lot", "item", "lot_start", "n_total", "n_pass", "n_review", "n_fail",
            "defect_rate", "review_rate", "model_version", "is_sample"]
NEED = ["image_id", "item", "score", "gt_label", "split"]


DEFAULT_SCORES = [HERE / "scores" / "scores_val.csv", HERE / "scores" / "scores_val_v2.csv"]
LABEL_MAP = {"1": "defect", "0": "good", "1.0": "defect", "0.0": "good", "defect": "defect", "good": "good"}


def decide(score: pd.Series, t_pass: float, t_fail: float) -> pd.Series:
    """② vision_pipeline.assign_zone과 같은 경계: < t_pass 합격, > t_fail 불합격, 나머지(경계 포함) 재검."""
    return pd.Series(np.where(score < t_pass, "pass", np.where(score > t_fail, "fail", "review")), index=score.index)


def read_scores(paths: list) -> pd.DataFrame:
    """점수 파일 여러 개를 합쳐 읽고 gt_label을 good/defect로 맞춤."""
    parts = []
    for p in paths:
        d = pd.read_csv(p, dtype={"image_id": str, "item": str, "gt_label": str}, keep_default_na=False,
                        encoding="utf-8-sig", float_precision="round_trip")   # 12/10 팀 결정: 반올림 없이 읽기
        d["_file"] = Path(p).name
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    if df["image_id"].duplicated().any():
        raise ValueError(f"점수 파일끼리 image_id가 겹쳐요: {df.loc[df['image_id'].duplicated(), 'image_id'].head(3).tolist()}")
    bad = sorted(set(df["gt_label"]) - set(LABEL_MAP))
    if bad:
        raise ValueError(f"gt_label에 모르는 값: {bad[:5]} (1/0 또는 good/defect만)")
    df["gt_label"] = df["gt_label"].map(LABEL_MAP)
    return df


def read_thresholds(paths: list) -> tuple[dict, dict]:
    """② 기준선 json들 -> {품목: (t_pass, t_fail)}, {품목: 기준선을 만든 점수 파일 이름}."""
    th, src = {}, {}
    for p in paths:
        j = json.loads(Path(p).read_text(encoding="utf-8"))
        for item, v in j.get("items", {}).items():
            th[item] = (float(v["t_pass"]), float(v["t_fail"]))
            src[item] = (j.get("scores_val_file", ""), j.get("scores_val_sha256", ""))
    return th, src


def build_lots(df: pd.DataFrame, start: pd.Timestamp, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    """품목별로 정상·불량 이미지를 섞어 50장 로트를 만듦. 반환: 로트가 붙은 이미지 표, 품목별 사용 현황."""
    rows, usage = [], {}
    for item, g in df.groupby("item", sort=True):
        good = g[g["gt_label"] == "good"].sample(frac=1, random_state=int(rng.integers(1 << 30)))
        bad = g[g["gt_label"] == "defect"].sample(frac=1, random_state=int(rng.integers(1 << 30)))
        gi = bi = 0
        n_lot = 0
        while True:
            lo, hi = PROBLEM_RATE if n_lot % PROBLEM_EVERY == PROBLEM_SLOT else NORMAL_RATE
            k = int(round(rng.uniform(lo, hi) * LOT_SIZE))
            k = min(k, len(bad) - bi)                          # 불량이 모자라면 남은 만큼만
            if len(good) - gi < LOT_SIZE - k:                  # 정상이 모자라면 멈춤
                break
            day = start + pd.Timedelta(days=n_lot // 2)
            shift = "A" if n_lot % 2 == 0 else "B"
            lot = f"LOT-{item}-{day:%y%m%d}-{shift}"
            t0 = day + pd.Timedelta(hours=8 if shift == "A" else 14)
            pick = pd.concat([bad.iloc[bi:bi + k], good.iloc[gi:gi + LOT_SIZE - k]])
            pick = pick.sample(frac=1, random_state=int(rng.integers(1 << 30)))   # 불량이 앞에 몰리지 않게
            bi, gi = bi + k, gi + LOT_SIZE - k
            for j, (_, r) in enumerate(pick.iterrows()):
                rr = r.to_dict()
                rr["lot"] = lot
                rr["timestamp"] = (t0 + pd.Timedelta(minutes=3 * j)).strftime("%Y-%m-%d %H:%M:%S")
                rows.append(rr)
            n_lot += 1
        usage[item] = {"lots": n_lot, "good_used": gi, "good_total": len(good),
                       "defect_used": bi, "defect_total": len(bad)}
    return pd.DataFrame(rows), usage


def make_lot_table(img: pd.DataFrame) -> pd.DataFrame:
    g = img.groupby(["lot", "item"], sort=False)
    lots = g.agg(lot_start=("timestamp", "min"), n_total=("image_id", "size"),
                 model_version=("model_version", "first"), is_sample=("is_sample", "max")).reset_index()
    cnt = img.pivot_table(index="lot", columns="decision", values="image_id", aggfunc="count", fill_value=0)
    for d in ("pass", "review", "fail"):
        lots[f"n_{d}"] = lots["lot"].map(cnt[d] if d in cnt.columns else {}).fillna(0).astype(int)
    lots["defect_rate"] = (lots["n_fail"] / lots["n_total"]).round(4)
    lots["review_rate"] = (lots["n_review"] / lots["n_total"]).round(4)
    return lots[LOT_COLS]


def report(img: pd.DataFrame) -> None:
    """보고서용 숫자 (화면에는 안 나감): 불량 놓침·정상 잘못 잡음, 로트 불량률 vs 정답 불량률."""
    d = img[img["gt_label"] == "defect"]
    n = img[img["gt_label"] == "good"]
    miss = (d["decision"] == "pass").mean() if len(d) else float("nan")
    false_fail = (n["decision"] == "fail").mean() if len(n) else float("nan")
    review_good = (n["decision"] == "review").mean() if len(n) else float("nan")
    lot = img.groupby("lot").agg(model=("decision", lambda s: (s == "fail").mean()),
                                 truth=("gt_label", lambda s: (s == "defect").mean()))
    print(f"  불량 놓침(불량인데 통과) {miss:.1%} / 정상을 불량으로 {false_fail:.1%} / 정상을 재검으로 {review_good:.1%}")
    print(f"  로트 불량률: 모델 평균 {lot['model'].mean():.1%} vs 정답 평균 {lot['truth'].mean():.1%}, "
          f"로트별 차이 평균 {(lot['model'] - lot['truth']).abs().mean():.1%}p")


def main() -> int:
    ap = argparse.ArgumentParser(description="비전 ③ 가상 로트 + 불량률 집계")
    ap.add_argument("--scores", nargs="+", default=[str(p) for p in DEFAULT_SCORES],
                    help="점수 파일 (여러 개면 합쳐 읽음)")
    ap.add_argument("--thresholds", nargs="+", default=[], help="② 기준선 json (eval/thresholds_*.json)")
    ap.add_argument("--th-review", type=float, help="json이 없을 때 모든 품목에 쓰는 합격선 (시험용)")
    ap.add_argument("--th-fail", type=float, help="json이 없을 때 모든 품목에 쓰는 불합격선 (시험용)")
    ap.add_argument("--items", nargs="+", default=None, help="이 품목만 (기본: 기준선이 있는 품목 전부)")
    ap.add_argument("--zones", nargs="+", default=None,
                    help="② 판정 파일 (eval/val_zones_v3.csv). 주면 점수·판정을 이 파일에서 읽음 (zone 칸 = 판정)")
    ap.add_argument("--model", required=True, help="예: patchcore_v1")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--start", default="2026-12-14", help="가상 첫 날짜")
    ap.add_argument("--seed", type=int, default=1214)
    ap.add_argument("--dataset", default="VisA")
    ap.add_argument("--license", default="CC BY 4.0 (다운로드 페이지에서 다시 확인)")
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()

    try:
        df = read_scores(a.zones if a.zones else a.scores)
    except (OSError, ValueError) as e:
        print(f"  [문제] 점수 파일: {e}")
        return 1
    lack = [c for c in NEED if c not in df.columns]
    if lack:
        print(f"  [문제] 점수표에 없는 칸: {lack}")
        return 1
    df = df[df["split"] == a.split].copy()
    if df.empty:
        print(f"  [문제] split={a.split} 줄이 없어요")
        return 1
    if "defect_type" not in df.columns:
        df["defect_type"] = ""
    df["score"] = pd.to_numeric(df["score"], errors="raise")

    # 기준선: json(품목별) 우선, 없으면 --th-review·--th-fail 한 쌍
    th, src = read_thresholds(a.thresholds)
    if not th:
        if a.th_review is None or a.th_fail is None:
            print("  [문제] --thresholds json이나 --th-review·--th-fail을 주세요")
            return 1
        th = {it: (a.th_review, a.th_fail) for it in df["item"].unique()}
    items = a.items or sorted(set(th) & set(df["item"]))
    missing = [it for it in items if it not in th]
    if missing:
        print(f"  [문제] 기준선이 없는 품목: {missing}")
        return 1
    skipped = sorted(set(df["item"]) - set(items))
    if skipped:
        print(f"  [안내] 기준선이 아직 없어서 뺀 품목: {skipped}")
    df = df[df["item"].isin(items)].copy()
    for it in items:
        if th[it][0] > th[it][1]:
            print(f"  [문제] {it}: 합격선이 불합격선보다 커요")
            return 1
        name, sha = src.get(it, ("", ""))
        if sha and not a.zones:               # 기준선을 만든 점수 파일과 내용(sha256)이 같은지 (반올림 등으로 다르면 경계 판정이 바뀜)
            used = [p for p in a.scores if Path(p).name in set(df.loc[df["item"] == it, "_file"])]
            if not any(hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p in used):
                print(f"  [주의] {it}: 기준선을 만든 점수 파일({name})과 지금 읽은 점수 파일 내용이 달라요. "
                      "경계 이미지 판정이 바뀔 수 있어요 (②·①과 확인)")
        m = df["item"] == it
        df.loc[m, "decision"] = decide(df.loc[m, "score"], *th[it])
    if a.zones:                                   # ② 판정을 그대로 쓰고, 기준선으로 다시 계산한 것과 같은지 확인
        if "zone" not in df.columns:
            print("  [문제] 판정 파일에 zone 칸이 없어요")
            return 1
        diff = df[df["zone"] != df["decision"]]
        print(f"  [{'통과' if diff.empty else '주의'}] ② 판정(zone)과 기준선으로 다시 계산한 판정이 다른 장수: {len(diff)}"
              + ("" if diff.empty else f" -> {diff['image_id'].head(3).tolist()} (② 판정을 씀)"))
        df["decision"] = df["zone"]
    df["model_version"] = a.model
    df["is_sample"] = 0

    img, usage = build_lots(df, pd.Timestamp(a.start), np.random.default_rng(a.seed))
    if img.empty:
        print("  [문제] 로트를 하나도 못 만들었어요 (정상 이미지가 50장보다 적음)")
        return 1
    # 점수는 반올림하지 않음 (12/10 팀 결정)
    img = img[IMAGE_COLS]
    lots = make_lot_table(img)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    img.to_csv(out / "vision_images.csv", index=False, encoding="utf-8-sig")
    lots.to_csv(out / "vision_lots.csv", index=False, encoding="utf-8-sig")
    # 6-0 형식은 기준선이 한 쌍이라, 품목별 값은 thresholds_by_item에 두고 한 쌍 칸에는 가장 낮은 합격선·가장 높은 불합격선을 씀
    by_item = {it: {"threshold_review": th[it][0], "threshold_fail": th[it][1]} for it in items}
    meta = {"model_version": a.model, "is_sample": 0,
            "threshold_review": min(v[0] for k, v in th.items() if k in items),
            "threshold_fail": max(v[1] for k, v in th.items() if k in items),
            "thresholds_by_item": by_item, "decision_rule": "score < t_pass 합격, score > t_fail 불합격, 나머지 재검",
            "dataset": a.dataset, "license": a.license, "lot_size": LOT_SIZE, "split": a.split,
            "lot_rule": f"같은 품목·split 50장, 품목마다 {'/'.join(str(n) for n in sorted({u['lots'] for u in usage.values()}))}로트 중 두 번째(B)는 문제 로트(불량 10~14%), 나머지는 0~4%, 이미지 중복 없음",
            "threshold_note": "threshold_review·threshold_fail은 형식(6-0)을 맞추려고 넣은 대표값(품목들의 최솟값·최댓값)이에요. 실제 기준선은 thresholds_by_item을 쓰세요",
            "seed": a.seed, "score_files": [Path(x).name for x in a.zones] if a.zones else [Path(x).name for x in a.scores], "usage": usage, "created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            "note": "공개 이미지로 만든 가상 로트. 실제 공장 불량률이 아님"}
    (out / "vision_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"  [통과] 이미지 {len(img)}줄, 로트 {len(lots)}줄 -> {out}")
    for item, u in usage.items():
        print(f"  {item}: 로트 {u['lots']}개, 정상 {u['good_used']}/{u['good_total']}장, 불량 {u['defect_used']}/{u['defect_total']}장 사용")
    report(img)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
