# -*- coding: utf-8 -*-
"""비전2 도입 판단 기준 표 (12/21). 금액 대신 '사람이 볼 비율'과 '놓침 위험'으로 정리.

입력 (말달리자/비전2/ 기준, 읽기만 함): eval/tri_test_261218_0326/tri_test_decisions.csv (test 1회 판정)
출력: adoption/adoption_review_share.csv, adoption/adoption_pilot_size.csv
- 오판율 = 일치(match) 줄 중 mismatch·review로 간 비율, 놓침률 = 불일치 줄 중 match로 간 비율
- 95% 구간은 Clopper-Pearson (정확 이항 구간). 0건이면 위쪽 한계 = 1 - 0.05^(1/n)
- 사진은 공개 데이터(MVTec Screws, CC BY-NC-SA 4.0), 계획은 시뮬레이션 → 실제 공장 숫자가 아님. GitHub 금지
"""
import math
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import beta

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
OUT = ROOT / "adoption"
OUT.mkdir(exist_ok=True)
d = pd.read_csv(ROOT / "eval/tri_test_261218_0326/tri_test_decisions.csv", encoding="utf-8-sig")
d = d[d["variant"].isin(["match", "mismatch"])]


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def rates(x):
    m, mm = x[x["variant"] == "match"], x[x["variant"] == "mismatch"]
    fa_k, fa_n = int((m["decision"] != "match").sum()), len(m)
    ms_k, ms_n = int((mm["decision"] == "match").sum()), len(mm)
    return fa_k, fa_n, ms_k, ms_n


subsets = {"전체(대표)": d, "라벨의심제외(보조)": d[~d["suspect"].astype(str).eq("True")]}
rows = []
for name, x in subsets.items():
    fa_k, fa_n, ms_k, ms_n = rates(x)
    fa, (fa_lo, fa_hi) = fa_k / fa_n, cp(fa_k, fa_n)
    ms, (_, ms_hi) = ms_k / ms_n, cp(ms_k, ms_n)
    ms_hi1 = 1 - 0.05 ** (1 / ms_n) if ms_k == 0 else ms_hi   # 한쪽 95% 위쪽 한계 (0건일 때, 데이터·평가 담당 요약표와 같은 4.9%)
    print(f"{name}: 오판 {fa_k}/{fa_n} = {fa:.1%} (95% {fa_lo:.1%}~{fa_hi:.1%}), 놓침 {ms_k}/{ms_n} (한쪽 95% 위쪽 {ms_hi1:.1%})")
    for p in (0.005, 0.01, 0.02, 0.05, 0.10):
        share = p * (1 - ms) + (1 - p) * fa
        rows.append({
            "subset": name, "factory_mismatch_rate": p,
            "review_share": round(share, 4),
            "review_share_low": round(p * (1 - ms) + (1 - p) * fa_lo, 4),
            "review_share_high": round(p * (1 - ms) + (1 - p) * fa_hi, 4),
            "auto_pass_share": round(1 - share, 4),
            "false_alarm_share_of_review": round((1 - p) * fa / share, 4) if share else None,
            "missed_per_10000_upper": round(p * ms_hi1 * 10000, 1),
            "false_alarm_rate": round(fa, 4), "miss_upper_95": round(ms_hi1, 4),
        })
pd.DataFrame(rows).to_csv(OUT / "adoption_review_share.csv", index=False, encoding="utf-8-sig")

# 놓침 0건일 때 '놓침률 ≤ 목표'를 95%로 말하려면 필요한 불일치 사진 수: n ≥ ln(0.05) / ln(1 - 목표)
pilot = [{"target_miss_rate": t, "mismatch_images_needed": math.ceil(math.log(0.05) / math.log(1 - t))}
         for t in (0.05, 0.02, 0.01, 0.005)]
pd.DataFrame(pilot).to_csv(OUT / "adoption_pilot_size.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows)[pd.DataFrame(rows)["subset"] == "전체(대표)"].to_string(index=False))
print(pd.DataFrame(pilot).to_string(index=False))

# 종류별 놓침 (참고): 종류마다 장수가 적어 위쪽 한계가 넓음
m = d[d["variant"] == "mismatch"]
for k, g in m.groupby("mismatch_kind"):
    n = len(g); k0 = int((g["decision"] == "match").sum())
    print(f"  {k}: 놓침 {k0}/{n}, 한쪽 95% 위쪽 {1 - 0.05 ** (1 / n):.1%}")
