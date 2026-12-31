# -*- coding: utf-8 -*-
"""비전 2 ③ 계획(구성표) 만들기 + 시연용 가상 로트 (로트 담당, 12/17)

실행 위치: 말달리자/비전2 폴더에서
    python make_plans.py                       (기본: labels/ 와 image_kits.csv 를 읽어 plans/ 에 씀)
    python make_plans.py --labels labels --kits image_kits.csv --out plans --seed 1214
입력 (모델 담당 12/17, 공개 데이터 MVTec Screws v1.1, CC BY-NC-SA 4.0)
    labels/mvtec_screws.json                  전체 라벨 (COCO 형식, 기울어진 상자)
    labels/mvtec_screws_{train,val,test}.json 공식 분할. image_id를 1부터 다시 매기므로 file_name으로 맞춤
    image_kits.csv                            사진별 키트 (make_kit_table.py 결과)
출력 (plans/, utf-8-sig)
    plans_eval.csv   평가용: 검증·테스트 사진마다 "맞는 계획" 1개 + "틀린 계획" 1개 (짝 비교)
                     키트와 다른 사진(15장 중 검증 2·테스트 3)은 "키트 계획" 줄을 하나 더 둠 (자연 불일치 후보, ② 확인 필요)
    plans_lots.csv   시연용 로트: 13장 로트, 사진마다 계획 1개 (보통 로트는 대부분 일치, 문제 로트는 가끔 틀림)
    lots_truth.csv   로트별 정답 요약 (몇 장이 계획과 다른지)
    type_similarity.csv  "종류 바뀜"에 쓴 비슷한 종류 짝 (학습 라벨의 상자 크기로만 정함)
    plans_meta.json  규칙·시드·장수·라이선스

계획 규칙 (팀 결정 12/17, 비전2_수량검사_계획_초안 4-1·10)
  1. 사진은 "실제 생산 결과"라 그대로 두고, 계획 숫자를 바꿔 불일치를 만듦 (사진 편집 없음)
  2. 맞는 계획 = 사진의 종류별 정답 개수 (키트 그대로인 사진은 키트 구성표와 같음)
  3. 틀린 계획 = 정답 개수에서 한 군데만 바꿈. 종류 비율 부족 40% / 초과 30% / 종류 바뀜 30% (분할마다 정확히 나눔)
       부족: 사진 속 물체 1개를 고르고, 그 종류의 계획을 +1 (계획보다 1개 적게 생산)
       초과: 사진 속 물체 1개를 고르고, 그 종류의 계획을 -1 (계획보다 1개 더 생산)
       종류 바뀜: 사진 속 물체 1개(종류 b)를 고르고, 계획에서 b를 -1, b와 가장 비슷한 종류 a를 +1
                  (계획은 a였는데 b가 들어감. 전체 개수는 같아서 전체 개수만 세는 모델은 못 잡음)
       "비슷한 종류"는 학습 라벨의 상자 긴 변·짧은 변 중앙값(log)이 가장 가까운 종류. 검증·테스트 라벨은 안 씀
  4. 로트: 13장 (KS Q ISO 2859-1 일반 검사 수준 II, 로트 51~90개의 표본 수). 검증 4로트, 테스트 4로트
       로트에는 키트 그대로인 사진만 넣고, 남는 사진(검증 3장, 테스트 8장)은 사진 단위 평가에만 씀 (결정 5-1)
       문제 로트는 3로트마다 두 번째(B) 자리로 고정 (비전 1 로트 규칙과 같음)
       로트 안 불일치 장수 (가안): 보통 로트 0~1장, 문제 로트 2~3장
  5. 시드 고정: 누가 돌려도 같은 계획·로트
※ 사진은 공개 데이터(나사·너트), 계획은 우리가 만든 시뮬레이션. 실제 공장의 생산 실적·오류율이 아님.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
N_TYPES = 13
TYPES = [f"t{i:02d}" for i in range(1, N_TYPES + 1)]
KINDS = ["short", "over", "swap"]                  # 부족 / 초과 / 종류 바뀜
KIND_SHARE = {"short": 0.4, "over": 0.3, "swap": 0.3}
KIND_KO = {"none": "일치", "short": "부족", "over": "초과", "swap": "종류 바뀜", "natural": "자연 불일치 후보"}
LOT_SIZE = 13
NORMAL_K = (0, 1)                                  # 보통 로트 불일치 장수 (가안)
PROBLEM_K = (2, 3)                                 # 문제 로트 불일치 장수 (가안)
PROBLEM_EVERY, PROBLEM_SLOT = 3, 1                 # 3로트마다 두 번째(B)가 문제 로트 (비전 1과 같음)
LOT_START = {"val": "2026-12-14", "test": "2026-12-21"}
LICENSE = "CC BY-NC-SA 4.0 (MVTec Screws, Ulrich·Follmann·Neudeck 2019, DOI 10.1515/teme-2019-0076). 계획은 이 데이터에서 만든 2차 저작물이라 같은 라이선스"


def read_labels(labels: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """사진별 종류별 정답 개수(file_name 기준)와 물체별 상자 크기."""
    full = json.loads((labels / "mvtec_screws.json").read_text(encoding="utf-8"))
    name = {im["id"]: im["file_name"] for im in full["images"]}
    split = {}
    for s in ("train", "val", "test"):
        j = json.loads((labels / f"mvtec_screws_{s}.json").read_text(encoding="utf-8"))
        for im in j["images"]:                                     # 분할 json은 image_id가 따로라 file_name으로
            if im["file_name"] in split:
                raise ValueError(f"사진이 두 분할에 있어요: {im['file_name']}")
            split[im["file_name"]] = s
    if set(split) != set(name.values()):
        raise ValueError("전체 json과 분할 json의 사진 목록이 달라요")
    rows = []
    for a in full["annotations"]:
        b = a["bbox"]                                              # 기울어진 상자 [row, col, w, h, phi]
        rows.append({"file_name": name[a["image_id"]], "type": TYPES[a["category_id"] - 1],
                     "long": max(b[2], b[3]), "short": min(b[2], b[3])})
    obj = pd.DataFrame(rows)
    obj["split"] = obj["file_name"].map(split)
    cnt = obj.pivot_table(index="file_name", columns="type", values="long", aggfunc="size", fill_value=0)
    cnt = cnt.reindex(columns=TYPES, fill_value=0).reindex(sorted(name.values()), fill_value=0)
    cnt["split"] = cnt.index.map(split)
    return cnt.reset_index(), obj


def similar_types(obj: pd.DataFrame) -> dict:
    """종류마다 상자 크기(긴 변·짧은 변 중앙값, log)가 가장 가까운 다른 종류. 학습 라벨만 씀."""
    tr = obj[obj["split"] == "train"].groupby("type")[["long", "short"]].median()
    lg = np.log(tr.reindex(TYPES))
    out = {}
    for t in TYPES:
        d = ((lg - lg.loc[t]) ** 2).sum(axis=1).drop(t)
        out[t] = d.idxmin()
    return out


def exact_kinds(n: int, rng: np.random.Generator) -> list:
    """n장에 부족·초과·종류 바뀜을 40/30/30에 가장 가깝게 정확히 나눠 섞음 (가장 큰 나머지 방식)."""
    raw = {k: n * KIND_SHARE[k] for k in KINDS}
    base = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(KINDS, key=lambda k: -(raw[k] - base[k]))[: n - sum(base.values())]:
        base[k] += 1
    kinds = [k for k in KINDS for _ in range(base[k])]
    rng.shuffle(kinds)
    return kinds


def make_mismatch(true: np.ndarray, kind: str, sim: dict, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """정답 개수에서 한 군데만 바꾼 틀린 계획과, 무엇을 바꿨는지 설명."""
    items = np.repeat(np.arange(N_TYPES), true)                    # 사진 속 물체 하나하나의 종류
    b = int(rng.choice(items))                                      # 물체 1개를 고름 (많은 종류일수록 잘 뽑힘)
    plan = true.copy()
    if kind == "short":
        plan[b] += 1
        note = f"{TYPES[b]} 계획 +1"
    elif kind == "over":
        plan[b] -= 1
        note = f"{TYPES[b]} 계획 -1"
    else:
        a = TYPES.index(sim[TYPES[b]])
        plan[b] -= 1
        plan[a] += 1
        note = f"계획 {TYPES[a]} 1개 → 실제 {TYPES[b]}"
    if (plan < 0).any() or (plan == true).all():
        raise RuntimeError("틀린 계획을 만들지 못했어요")
    return plan, note


def plan_row(r: pd.Series, variant: str, kind: str, plan: np.ndarray, true: np.ndarray, note: str) -> dict:
    d = {"file_name": r["file_name"], "split": r["split"], "kit": r["kit"], "is_main_kit": bool(r["is_main_kit"]),
         "variant": variant, "mismatch_kind": kind, "mismatch_kind_ko": KIND_KO[kind], "change": note,
         "n_planned": int(plan.sum()), "n_true": int(true.sum()), "is_mismatch": int(not (plan == true).all())}
    d.update({f"plan_{t}": int(v) for t, v in zip(TYPES, plan)})
    d.update({f"true_{t}": int(v) for t, v in zip(TYPES, true)})
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description="비전 2 ③ 계획 만들기 + 가상 로트")
    ap.add_argument("--labels", default=str(HERE / "labels"))
    ap.add_argument("--kits", default=str(HERE / "image_kits.csv"), help="make_kit_table.py 결과 (사진별 키트)")
    ap.add_argument("--kit-table", default=str(HERE / "kits.csv"), help="키트 13종 구성표 (확인용)")
    ap.add_argument("--out", default=str(HERE / "plans"))
    ap.add_argument("--seed", type=int, default=1214)
    a = ap.parse_args()

    cnt, obj = read_labels(Path(a.labels))
    kits = pd.read_csv(a.kits, encoding="utf-8-sig")
    kits["is_main_kit"] = kits["is_main_kit"].astype(str).str.lower().eq("true")
    df = cnt.merge(kits[["file_name", "kit", "is_main_kit", "dist_to_kit"]], on="file_name", how="left")
    if df["kit"].isna().any():
        print(f"  [문제] 키트가 없는 사진: {df.loc[df['kit'].isna(), 'file_name'].head(3).tolist()}")
        return 1
    # 확인 1: image_kits.csv의 개수와 라벨에서 센 개수가 같은지
    k_cnt = kits.set_index("file_name")[TYPES].reindex(df["file_name"]).to_numpy()
    if not (k_cnt == df[TYPES].to_numpy()).all():
        print("  [문제] image_kits.csv의 종류별 개수가 라벨과 달라요")
        return 1
    # 확인 2: 키트 그대로인 사진의 개수가 키트 구성표(kits.csv)와 같은지
    kt = pd.read_csv(a.kit_table, encoding="utf-8-sig").set_index("kit")[TYPES]
    main = df[df["is_main_kit"]]
    if not (main[TYPES].to_numpy() == kt.loc[main["kit"]].to_numpy()).all():
        print("  [문제] 키트 그대로라는 사진의 개수가 kits.csv 구성표와 달라요")
        return 1
    print(f"  [통과] 사진 {len(df)}장, 키트 {kt.shape[0]}종, 키트 그대로 {int(df['is_main_kit'].sum())}장 · 라벨과 키트 표 개수 일치")

    sim = similar_types(obj)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) 평가용 짝 계획 (검증·테스트)
    eval_rows = []
    for s in ("val", "test"):
        g = df[df["split"] == s].sort_values("file_name").reset_index(drop=True)
        kinds = exact_kinds(len(g), rng)
        for (_, r), kind in zip(g.iterrows(), kinds):
            true = r[TYPES].to_numpy(dtype=int)
            eval_rows.append(plan_row(r, "match", "none", true, true, ""))
            plan, note = make_mismatch(true, kind, sim, rng)
            eval_rows.append(plan_row(r, "mismatch", kind, plan, true, note))
            if not r["is_main_kit"]:                               # 키트와 다른 사진: 키트 구성표를 계획으로 쓴 줄 (② 확인 필요)
                kplan = kt.loc[r["kit"]].to_numpy(dtype=int)
                diff = ", ".join(f"{t} {'+' if v - k > 0 else ''}{v - k}" for t, k, v in zip(TYPES, kplan, true) if k != v)
                eval_rows.append(plan_row(r, "kit_plan", "natural", kplan, true, f"실제 - 키트: {diff}"))
    ev = pd.DataFrame(eval_rows)
    ev.to_csv(out / "plans_eval.csv", index=False, encoding="utf-8-sig")

    # 2) 시연용 로트 (키트 그대로인 사진만, 13장씩, 남는 사진은 로트에 안 넣음)
    lot_rows, lot_sum, usage = [], [], {}
    for s in ("val", "test"):
        pool = df[(df["split"] == s) & df["is_main_kit"]].sort_values("file_name")
        pool = pool.sample(frac=1, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
        n_lot = len(pool) // LOT_SIZE
        mis = ev[(ev["split"] == s) & (ev["variant"] == "mismatch")].set_index("file_name")
        start = pd.Timestamp(LOT_START[s])
        for i in range(n_lot):
            g = pool.iloc[i * LOT_SIZE:(i + 1) * LOT_SIZE]
            lo, hi = PROBLEM_K if i % PROBLEM_EVERY == PROBLEM_SLOT else NORMAL_K
            k = int(rng.integers(lo, hi + 1))
            bad = set(rng.choice(g["file_name"].to_numpy(), size=k, replace=False)) if k else set()
            day = start + pd.Timedelta(days=i // 2)
            shift = "A" if i % 2 == 0 else "B"
            lot = f"CNT-{day:%y%m%d}-{shift}"
            t0 = day + pd.Timedelta(hours=8 if shift == "A" else 14)
            for j, (_, r) in enumerate(g.iterrows()):
                true = r[TYPES].to_numpy(dtype=int)
                if r["file_name"] in bad:
                    m = mis.loc[r["file_name"]]
                    plan = m[[f"plan_{t}" for t in TYPES]].to_numpy(dtype=int)
                    row = plan_row(r, "mismatch", m["mismatch_kind"], plan, true, m["change"])
                else:
                    row = plan_row(r, "match", "none", true, true, "")
                row.update({"lot": lot, "timestamp": (t0 + pd.Timedelta(minutes=3 * j)).strftime("%Y-%m-%d %H:%M:%S")})
                lot_rows.append(row)
            kinds_in = pd.Series([mis.loc[f, "mismatch_kind"] for f in bad], dtype=object).value_counts().to_dict()
            lot_sum.append({"lot": lot, "split": s, "lot_start": t0.strftime("%Y-%m-%d %H:%M:%S"),
                            "is_problem_lot": int(i % PROBLEM_EVERY == PROBLEM_SLOT), "n_total": len(g),
                            "n_mismatch_true": k, "mismatch_rate_true": round(k / len(g), 4),
                            "n_short": kinds_in.get("short", 0), "n_over": kinds_in.get("over", 0),
                            "n_swap": kinds_in.get("swap", 0)})
        left = sorted(set(df.loc[df["split"] == s, "file_name"]) - set(pool["file_name"].iloc[: n_lot * LOT_SIZE]))
        usage[s] = {"images": int((df["split"] == s).sum()), "main_kit": len(pool), "lots": n_lot,
                    "in_lots": n_lot * LOT_SIZE, "left_out": len(left), "left_out_files": left}
    lots = pd.DataFrame(lot_rows)
    cols = ["lot", "timestamp"] + [c for c in lots.columns if c not in ("lot", "timestamp")]
    lots[cols].to_csv(out / "plans_lots.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lot_sum).to_csv(out / "lots_truth.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"type": t, "similar_type": sim[t]} for t in TYPES]).to_csv(out / "type_similarity.csv",
                                                                              index=False, encoding="utf-8-sig")

    meta = {"plan_seed": a.seed, "dataset": "MVTec Screws v1.1 (공식 분할 train 269 / val 55 / test 60)", "license": LICENSE,
            "kind_share": KIND_SHARE, "lot_size": LOT_SIZE, "normal_lot_mismatch": list(NORMAL_K),
            "problem_lot_mismatch": list(PROBLEM_K), "problem_lot_rule": "3로트마다 두 번째(B)",
            "similar_type_rule": "학습 라벨 상자 긴 변·짧은 변 중앙값(log) 거리가 가장 가까운 종류", "usage": usage,
            "eval_counts": ev.groupby(["split", "variant", "mismatch_kind"]).size().rename("n").reset_index().to_dict("records"),
            "created": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            "note": "사진은 공개 데이터, 계획은 시뮬레이션. 실제 공장 생산 실적·오류율이 아님. GitHub에 올리지 않음"}
    (out / "plans_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    for s in ("val", "test"):
        e = ev[ev["split"] == s]
        vc = e[e["variant"] == "mismatch"]["mismatch_kind"].value_counts()
        print(f"  {s}: 사진 {usage[s]['images']}장 → 맞는 계획 {int((e['variant'] == 'match').sum())} + 틀린 계획 "
              f"{int((e['variant'] == 'mismatch').sum())} (부족 {vc.get('short', 0)} · 초과 {vc.get('over', 0)} · "
              f"종류 바뀜 {vc.get('swap', 0)}) + 키트 계획 {int((e['variant'] == 'kit_plan').sum())}"
              f" · 로트 {usage[s]['lots']}개, 로트 밖 {usage[s]['left_out']}장")
    print(f"  [통과] → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
