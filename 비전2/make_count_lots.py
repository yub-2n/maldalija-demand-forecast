# -*- coding: utf-8 -*-
"""비전2 ③ 로트 집계 (12/21).

입력 (말달리자/비전2/ 기준, 모두 읽기만 함)
  plans/plans_lots.csv                         로트별 사진·계획 (로트 담당 12/17, seed 1214)
  eval/tri_test_261218_0326/tri_test_decisions.csv   test 3구간 판정 (데이터·평가 담당 12/18, 1회 잠금)
  eval/tri_val_261218_0208/tri_decisions_val.csv     검증 판정 (iou 0.8, subset '전체' 줄만)
  results/count_meta.json                      model_version
출력
  lots/count_lots.csv     로트 1줄 (계획서 7절 칸 + 앱용 보조 칸)
  lots/count_lot_images.csv  로트 × 사진 판정 (앱 '사람 확인 목록'용)
키: file_name + variant. 계획 숫자(plan_t01~t13)가 두 파일에서 같은지도 확인.
사진은 공개 데이터(MVTec Screws, CC BY-NC-SA 4.0), 계획은 시뮬레이션 → 실제 공장 오류율 아님. GitHub 금지.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
OUT = ROOT / "lots"
OUT.mkdir(exist_ok=True)
rd = lambda p: pd.read_csv(ROOT / p, encoding="utf-8-sig")  # noqa: E731

lots = rd("plans/plans_lots.csv")
test = rd("eval/tri_test_261218_0326/tri_test_decisions.csv")
val = rd("eval/tri_val_261218_0208/tri_decisions_val.csv")
val = val[(val["iou"] == 0.8) & (val["subset"] == "전체")]
meta = json.loads((ROOT / "results/count_meta.json").read_text(encoding="utf-8-sig"))
model_version = meta.get("model_version", "")

checks = []
rows = []
for split, dec in (("test", test), ("val", val)):
    l = lots[lots["split"] == split]
    assert not dec.duplicated(["file_name", "variant"]).any(), f"{split}: 판정 파일에 같은 키가 두 번"
    keep = ["file_name", "variant", "decision", "n_certain", "n_uncertain", "is_mismatch"]
    m = l.merge(dec[keep].rename(columns={"is_mismatch": "is_mismatch_dec"}), on=["file_name", "variant"], how="left")
    n_join = int(m["decision"].notna().sum())
    same_truth = bool((m["is_mismatch"] == m["is_mismatch_dec"]).all())
    checks.append(f"{split}: 로트 사진 {len(l)}줄 중 판정 붙음 {n_join}줄, 정답(is_mismatch) 두 파일 같음: {same_truth}")
    assert n_join == len(l) and same_truth
    rows.append(m)

img = pd.concat(rows, ignore_index=True)
# test 판정 파일에는 계획 숫자 칸이 없어서, 데이터·평가 담당이 확인한 계획 일치는 plans_eval 기준으로 다시 확인
ev = rd("plans/plans_eval.csv")
pc = [f"plan_t{i:02d}" for i in range(1, 14)]
chk = img[["file_name", "variant"] + pc].merge(ev[["file_name", "variant"] + pc], on=["file_name", "variant"], suffixes=("", "_ev"))
same_plan = all((chk[c] == chk[c + "_ev"]).all() for c in pc) and len(chk) == len(img)
checks.append(f"로트 계획 숫자 = 평가용 계획 숫자 (plan_t01~t13, {len(chk)}줄): {same_plan}")
assert same_plan

truth = rd("plans/lots_truth.csv")
img = img.merge(truth[["lot", "is_problem_lot"]], on="lot")

img["needs_check"] = img["decision"].isin(["review", "mismatch"]).astype(int)
img["false_alarm"] = ((img["is_mismatch"] == 0) & (img["decision"] == "mismatch")).astype(int)
img["missed"] = ((img["is_mismatch"] == 1) & (img["decision"] == "match")).astype(int)

g = img.groupby("lot", sort=False)
out = pd.DataFrame({
    "lot": g.size().index,
    "split": g["split"].first().values,
    "lot_start": g["timestamp"].min().values,
    "is_problem_lot": g["is_problem_lot"].first().astype(int).values,
    "n_total": g.size().values,
    "n_match": g["decision"].apply(lambda s: (s == "match").sum()).values,
    "n_review": g["decision"].apply(lambda s: (s == "review").sum()).values,
    "n_mismatch": g["decision"].apply(lambda s: (s == "mismatch").sum()).values,
    "n_check": g["needs_check"].sum().values,
    "n_mismatch_true": g["is_mismatch"].sum().values,
    "n_false_alarm": g["false_alarm"].sum().values,
    "n_missed": g["missed"].sum().values,
})
out["mismatch_rate"] = (out["n_mismatch"] / out["n_total"]).round(4)
out["review_rate"] = (out["n_review"] / out["n_total"]).round(4)
out["model_version"] = model_version
out["is_sample"] = 0
out = out.sort_values(["split", "lot"], key=lambda s: s.map({"test": 0, "val": 1}) if s.name == "split" else s).reset_index(drop=True)
out.to_csv(OUT / "count_lots.csv", index=False, encoding="utf-8-sig")

cols = ["lot", "timestamp", "file_name", "split", "kit", "variant", "mismatch_kind", "change", "n_planned", "n_true",
        "n_certain", "n_uncertain", "decision", "needs_check", "is_mismatch", "false_alarm", "missed"]
img[cols].to_csv(OUT / "count_lot_images.csv", index=False, encoding="utf-8-sig")

print("\n".join(checks))
print(out.to_string(index=False))
