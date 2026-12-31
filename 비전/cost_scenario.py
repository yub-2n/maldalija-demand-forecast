# -*- coding: utf-8 -*-
"""비전 ③ 비용 시나리오 (로트 담당, 12/11)

질문: 3구간 판정(합격 / 재검 / 불합격)을 쓰면, 사람이 전부 검사할 때보다 비용이 얼마나 드는가?

실행 위치: 말달리자/비전 폴더에서
    python cost_scenario.py                                   (검증 val 판정 기준, 기본값)
    python cost_scenario.py --zones eval/val_zones_v3.csv     (판정 파일을 직접 지정)
    python cost_scenario.py --zones final/test_zones_cashew.csv final/test_zones_fryum.csv final/test_zones_macaroni1.csv --out cost/test
        (1회 최종 테스트 판정으로 계산. 테스트 결과를 '보고만' 함. 기준선·모델은 바꾸지 않음)
    python cost_scenario.py --miss cashew=0.08 --out cost/whatif_test_miss
        (만약 계산: cashew 불량 놓침을 8%로 바꿔 봄 = 테스트에서 놓친 4장 / 불량 50장. 재검으로 가던 불량이 합격으로 옮겨 간다고 봄)
출력: cost/cost_rates.csv (품목별 판정 비율), cost/cost_scenario.csv (단가 3단계 × 불량률 2가지 × 운영 방식 4가지)

계산 방법
  1. 판정 파일에서 품목별로 "정상이 합격·재검·불합격될 비율", "불량이 합격·재검·불합격될 비율"을 구함
     (검증 데이터는 불량이 25%라 실제 공장과 다름 -> 비율만 가져오고, 불량률은 따로 정해서 곱함)
  2. 검사 수량 N개(기본 10,000개), 공장 불량률 p(기본 2%·12% = 가상 로트 규칙의 보통 로트·문제 로트 가운데값)로 장수를 계산
  3. 운영 방식 4가지의 비용을 계산
     - 전수 사람 검사: 모든 제품을 사람이 봄. 사람은 틀리지 않는다고 가정 (사람 쪽에 유리한 가정)
     - AI + 재검 사람 확인 (팀 방식): 재검만 사람이 봄. 사람은 틀리지 않는다고 가정
         비용 = 재검 수 × 재검 단가 + 합격된 불량(놓침) × 놓침 손실 + 불합격된 정상(잘못 폐기) × 폐기 손실
     - AI + 재검·불합격 사람 확인: AI는 '합격'만 자동 통과, 재검·불합격은 사람이 보고 버림 (정상을 잘못 버리지 않음)
         비용 = (재검 + 불합격) 수 × 재검 단가 + 합격된 불량(놓침) × 놓침 손실
     - AI만, 재검은 합격 처리: 재검에 간 불량도 그대로 나감
     - AI만, 재검은 폐기: 재검에 간 정상도 버림
  4. 불량을 불량으로 버리는 비용은 어떤 방식이든 같으니 빼고 비교함

단가 가정 (공개 자료 + 가정, 숫자는 모두 바꿔 볼 수 있음)
  - 재검 1개: 2027년 최저임금 시급 10,700원 × 인건비 배수 ÷ 3,600초 × 1개 검사 시간(초)
      낮음 배수 1.0 · 5초 / 보통 1.3 · 10초 / 높음 1.5 · 20초
  - 놓친 불량 1개 (고객에게 나감): 낮음 1,000원(제품 1개 교환) / 보통 10,000원(교환·배송·응대) / 높음 100,000원(클레임·신뢰 손실)
  - 잘못 폐기한 정상 1개: 낮음 500원 / 보통 1,000원 / 높음 2,000원 (제품 원가 가정)
※ 공개 데이터(VisA)로 만든 시연용 계산. 실제 공장의 비용이 아님.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MIN_WAGE_2027 = 10_700          # 원/시간, 2027년 적용 최저임금 (고용노동부 2026-08-05 고시)
LEVELS = {                       # 단가 3단계
    "낮음": {"labor_mult": 1.0, "sec": 5,  "miss": 1_000,   "scrap": 500},
    "보통": {"labor_mult": 1.3, "sec": 10, "miss": 10_000,  "scrap": 1_000},
    "높음": {"labor_mult": 1.5, "sec": 20, "miss": 100_000, "scrap": 2_000},
}
POLICIES = ["전수 사람 검사", "AI + 재검 사람 확인", "AI + 재검·불합격 사람 확인", "AI만 (재검 합격 처리)", "AI만 (재검 폐기)"]
LABEL_MAP = {"1": "defect", "0": "good", "1.0": "defect", "0.0": "good", "defect": "defect", "good": "good"}


def zone_rates(zones: pd.DataFrame) -> pd.DataFrame:
    """품목별·정답별 판정 비율 (예: 정상 중 재검 비율). 3품목 평균은 품목 비율의 단순 평균."""
    z = zones.copy()
    z["truth"] = z["gt_label"].astype(str).map(LABEL_MAP)
    if z["truth"].isna().any():
        raise ValueError("gt_label에 모르는 값이 있어요 (1/0 또는 good/defect)")
    cnt = z.groupby(["item", "truth", "zone"]).size().unstack("zone", fill_value=0)
    for c in ("pass", "review", "fail"):
        if c not in cnt.columns:
            cnt[c] = 0
    n = cnt[["pass", "review", "fail"]].sum(axis=1)
    rate = cnt[["pass", "review", "fail"]].div(n, axis=0)
    rate["n"] = n
    rate = rate.reset_index()
    avg = rate.groupby("truth")[["pass", "review", "fail"]].mean().reset_index()
    avg["item"] = "3품목 평균"
    avg["n"] = rate.groupby("truth")["n"].sum().values
    return pd.concat([rate, avg], ignore_index=True)[["item", "truth", "n", "pass", "review", "fail"]]


def apply_miss(rates: pd.DataFrame, miss: dict) -> pd.DataFrame:
    """만약 계산: 품목의 '불량이 합격될 비율'을 바꿈. 늘어난 만큼 재검 비율에서 뺌. 3품목 평균도 다시 계산."""
    r = rates[rates["item"] != "3품목 평균"].copy()
    for item, m in miss.items():
        k = (r["item"] == item) & (r["truth"] == "defect")
        if not k.any():
            raise ValueError(f"--miss 품목이 판정 파일에 없어요: {item}")
        add = m - r.loc[k, "pass"].iloc[0]
        if add > r.loc[k, "review"].iloc[0] + 1e-12:
            raise ValueError(f"{item}: 재검 비율보다 많이 옮길 수 없어요")
        r.loc[k, "pass"] = m
        r.loc[k, "review"] = r.loc[k, "review"] - add
    avg = r.groupby("truth")[["pass", "review", "fail"]].mean().reset_index()
    avg["item"] = "3품목 평균"
    avg["n"] = r.groupby("truth")["n"].sum().values
    return pd.concat([r, avg], ignore_index=True)[["item", "truth", "n", "pass", "review", "fail"]]


def unit_costs(level: str) -> dict:
    v = LEVELS[level]
    return {"review": MIN_WAGE_2027 * v["labor_mult"] / 3600 * v["sec"], "miss": v["miss"], "scrap": v["scrap"]}


def scenario(rates: pd.DataFrame, n_units: int, defect_rates: list) -> pd.DataFrame:
    rows = []
    for item, g in rates.groupby("item", sort=False):
        good = g[g["truth"] == "good"].iloc[0]
        bad = g[g["truth"] == "defect"].iloc[0]
        for p in defect_rates:
            ng, nb = n_units * (1 - p), n_units * p
            cnt = {                                    # 장수 (기대값)
                "review": ng * good["review"] + nb * bad["review"],
                "miss": nb * bad["pass"],                              # 불량인데 합격
                "scrap": ng * good["fail"],                            # 정상인데 불합격
                "miss_if_pass": nb * (bad["pass"] + bad["review"]),    # 재검을 합격 처리하면
                "scrap_if_fail": ng * (good["fail"] + good["review"]), # 재검을 폐기하면
                "check_all": ng * (good["review"] + good["fail"]) + nb * (bad["review"] + bad["fail"]),  # 합격 아닌 것 전부 사람 확인
            }
            for level in LEVELS:
                c = unit_costs(level)
                cost = {
                    "전수 사람 검사": n_units * c["review"],
                    "AI + 재검 사람 확인": cnt["review"] * c["review"] + cnt["miss"] * c["miss"] + cnt["scrap"] * c["scrap"],
                    "AI + 재검·불합격 사람 확인": cnt["check_all"] * c["review"] + cnt["miss"] * c["miss"],
                    "AI만 (재검 합격 처리)": cnt["miss_if_pass"] * c["miss"] + cnt["scrap"] * c["scrap"],
                    "AI만 (재검 폐기)": cnt["miss"] * c["miss"] + cnt["scrap_if_fail"] * c["scrap"],
                }
                checks = {"전수 사람 검사": n_units, "AI + 재검 사람 확인": cnt["review"], "AI + 재검·불합격 사람 확인": cnt["check_all"],
                          "AI만 (재검 합격 처리)": 0, "AI만 (재검 폐기)": 0}
                misses = {"전수 사람 검사": 0, "AI + 재검 사람 확인": cnt["miss"], "AI + 재검·불합격 사람 확인": cnt["miss"],
                          "AI만 (재검 합격 처리)": cnt["miss_if_pass"], "AI만 (재검 폐기)": cnt["miss"]}
                scraps = {"전수 사람 검사": 0, "AI + 재검 사람 확인": cnt["scrap"], "AI + 재검·불합격 사람 확인": 0,
                          "AI만 (재검 합격 처리)": cnt["scrap"], "AI만 (재검 폐기)": cnt["scrap_if_fail"]}
                base = cost["전수 사람 검사"]
                for pol in POLICIES:
                    rows.append({
                        "item": item, "defect_rate": p, "n_units": n_units, "cost_level": level,
                        "unit_review_won": round(c["review"], 1), "unit_miss_won": c["miss"], "unit_scrap_won": c["scrap"],
                        "policy": pol,
                        "n_human_check": round(checks[pol]),
                        "human_check_share": round(checks[pol] / n_units, 4),
                        "n_miss": round(misses[pol], 1),
                        "n_scrap": round(scraps[pol], 1),
                        "cost_won": round(cost[pol]),
                        "vs_full_manual": round(cost[pol] / base, 3),
                    })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="비전 ③ 비용 시나리오")
    ap.add_argument("--zones", nargs="+", default=[str(HERE / "eval" / "val_zones_v3.csv")],
                    help="② 판정 파일 (zone 칸 = pass/review/fail). 여러 개면 합쳐 읽음")
    ap.add_argument("--n-units", type=int, default=10_000, help="검사 수량")
    ap.add_argument("--defect-rates", type=float, nargs="+", default=[0.02, 0.12], help="공장 불량률 가정")
    ap.add_argument("--miss", nargs="*", default=[], help="만약 계산: 품목=불량 놓침 비율 (예: cashew=0.08)")
    ap.add_argument("--out", default=str(HERE / "cost"))
    a = ap.parse_args()

    z = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype={"gt_label": str, "item": str}, keep_default_na=False,
                               float_precision="round_trip") for f in a.zones], ignore_index=True)
    lack = {"item", "gt_label", "zone"} - set(z.columns)
    if lack:
        print(f"  [문제] 판정 파일에 없는 칸: {sorted(lack)}")
        return 1
    if "split" in z.columns:
        print(f"  판정 파일 split: {sorted(z['split'].unique())}")
    rates = zone_rates(z)
    if a.miss:
        miss = {k: float(v) for k, v in (x.split("=") for x in a.miss)}
        rates = apply_miss(rates, miss)
        print(f"  [만약 계산] 불량 놓침 비율을 바꿈: {miss}")
    sc = scenario(rates, a.n_units, a.defect_rates)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rates.to_csv(out / "cost_rates.csv", index=False, encoding="utf-8-sig")
    sc.to_csv(out / "cost_scenario.csv", index=False, encoding="utf-8-sig")

    print(f"  [통과] 판정 파일 {', '.join(Path(f).name for f in a.zones)} ({len(z)}장) -> {out}")
    print("  재검 단가(원/개): " + ", ".join(f"{k} {unit_costs(k)['review']:.1f}" for k in LEVELS))
    show = sc[(sc["item"] == "3품목 평균")]
    for p in a.defect_rates:
        print(f"\n  [3품목 평균, 불량률 {p:.0%}, {a.n_units:,}개] 비용(원) / 전수 검사 대비")
        t = show[show["defect_rate"] == p].pivot(index="policy", columns="cost_level", values="cost_won").loc[POLICIES, list(LEVELS)]
        r = show[show["defect_rate"] == p].pivot(index="policy", columns="cost_level", values="vs_full_manual").loc[POLICIES, list(LEVELS)]
        for pol in POLICIES:
            print(f"    {pol:<18} " + "  ".join(f"{k} {t.loc[pol, k]:>11,.0f} ({r.loc[pol, k]:.2f})" for k in LEVELS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
