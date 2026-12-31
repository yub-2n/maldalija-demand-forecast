"""MVTec Screws v1.1 라벨로 '키트 13종'과 사진별 키트 표를 만든다 (12/17).

키트 정하는 규칙
  1. 사진마다 13종류별 개수(조합)를 센다.
  2. 같은 조합이 MIN_IMAGES장 이상 나오면 '키트'로 본다 → 13개.
  3. 나머지 조합(드문 조합)은 종류별 개수 차이의 합(L1 거리)이 가장 작은 키트에 붙인다.
     거리가 같은 키트가 둘 이상이면 tie_kits 칸에 모두 적는다.
  4. 키트 번호는 사진 수가 많은 순, 같으면 조합(type_001부터 개수) 사전순.

주의: 분할 json(train/val/test)은 image_id와 annotation id를 1부터 다시 매긴다.
      전체 json과 합칠 때는 반드시 file_name으로 맞춘다.

사용: python make_kit_table.py --data data/mvtec_screws_v1.1
결과: results/kits.csv, results/image_kits.csv (이 파일 옆 results/ 폴더)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

MIN_IMAGES = 12
N_TYPES = 13
TYPES = [f"t{i:02d}" for i in range(1, N_TYPES + 1)]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="mvtec_screws.json이 있는 v1.1 폴더")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    full = load(data / "mvtec_screws.json")
    cats = {c["id"]: c["name"] for c in full["categories"]}
    assert sorted(cats) == list(range(1, N_TYPES + 1)), cats

    # 분할: file_name 기준
    split_of = {}
    for s in ("train", "val", "test"):
        for im in load(data / f"mvtec_screws_{s}.json")["images"]:
            assert im["file_name"] not in split_of, im["file_name"]
            split_of[im["file_name"]] = s

    # 사진별 종류별 개수 (전체 json 기준)
    name_of = {im["id"]: im["file_name"] for im in full["images"]}
    cnt = {fn: [0] * N_TYPES for fn in name_of.values()}
    for an in full["annotations"]:
        cnt[name_of[an["image_id"]]][an["category_id"] - 1] += 1
    assert set(cnt) == set(split_of), "전체 json과 분할 json의 사진이 다름"

    combos = Counter(tuple(v) for v in cnt.values())
    main = sorted([c for c, n in combos.items() if n >= MIN_IMAGES],
                  key=lambda c: (-combos[c], c))
    kit_id = {c: f"kit_{i + 1:02d}" for i, c in enumerate(main)}

    def dist(x, y):
        return sum(abs(p - q) for p, q in zip(x, y))

    rows = []
    for fn in sorted(cnt):
        c = tuple(cnt[fn])
        ds = {kit_id[k]: dist(c, k) for k in main}
        best = min(ds.values())
        ties = sorted(k for k, d in ds.items() if d == best)
        rows.append({"file_name": fn, "split": split_of[fn], "n_true": sum(c),
                     **dict(zip(TYPES, c)),
                     "kit": ties[0], "dist_to_kit": best, "is_main_kit": best == 0,
                     "tie_kits": "|".join(ties) if len(ties) > 1 else "",
                     "combo_images": combos[c]})
    img = pd.DataFrame(rows)

    krows = []
    for k in main:
        sub = img[(img.kit == kit_id[k]) & img.is_main_kit]
        sp = sub.split.value_counts()
        krows.append({"kit": kit_id[k], "n_images": len(sub),
                      "n_train": int(sp.get("train", 0)), "n_val": int(sp.get("val", 0)),
                      "n_test": int(sp.get("test", 0)), "n_objects": sum(k),
                      **dict(zip(TYPES, k)),
                      "n_rare_attached": int(((img.kit == kit_id[k]) & ~img.is_main_kit).sum())})
    kits = pd.DataFrame(krows)

    img.to_csv(out / "image_kits.csv", index=False, encoding="utf-8-sig")
    kits.to_csv(out / "kits.csv", index=False, encoding="utf-8-sig")

    rare = img[~img.is_main_kit]
    print(f"사진 {len(img)}장, 물체 {len(full['annotations'])}개, 조합 {len(combos)}가지")
    print(f"키트 {len(main)}종: {kits.n_images.min()}~{kits.n_images.max()}장, 합계 {kits.n_images.sum()}장")
    print(f"드문 조합 {len(combos) - len(main)}가지 {len(rare)}장, "
          f"거리별 사진 수 {rare.dist_to_kit.value_counts().sort_index().to_dict()}, "
          f"동점 {int((rare.tie_kits != '').sum())}장")
    print("분할별 조합 수", {s: img[img.split == s][TYPES].drop_duplicates().shape[0]
                         for s in ("train", "val", "test")})
    print(kits.to_string(index=False))
    print("결과:", out / "kits.csv", out / "image_kits.csv")


if __name__ == "__main__":
    main()
