"""비전 AI 파이프라인: ① 데이터 분리 → ② 모델 학습(기준선) → ③ 검증 → ④ 최종 테스트(1회)

담당: 데이터·평가 담당 / 모델 담당
검증 환경: anomalib 2.9.0, torch 2.15

팀 합의 (12/8)
- VisA만 사용. 분할은 하나로 고정(seed 고정). 최종 테스트는 1/3에 딱 1회.
- 기준선·정규화는 검증 데이터로만 정한다. 결과 범위는 부트스트랩 95% 구간으로 낸다.
- 분할 파일: 비전/splits/*.csv, 칸 item,image,label,split,defect_type, utf-8-sig
- 점수 파일: scores_val.csv / scores_test.csv, 칸 image_id,item,score,gt_label,defect_type,split

변경 (12/10판) — 12/8판과 호환됨. 기존 규칙·함수의 결과는 바뀌지 않음
- compute_thresholds: 불합격선 규칙 "normal_fail_<숫자>pct" 추가 (검증 정상의 <숫자>%까지 불합격 허용).
  12/9 팀 결정(normal_fail_1pct)을 vision_03·03b 노트북 칸이 아니라 이 파일에서 바로 쓸 수 있게 함.
- load_scores: 점수를 글자 그대로 정확히 읽음 (float_precision="round_trip").
  pandas 기본 읽기는 긴 소수의 마지막 자리가 미세하게 달라질 수 있어, 기준선과 같은 점수인 경계 이미지 판정이 뒤집힐 수 있음.
- save_thresholds: zones_name 인자 추가 (기본값 val_zones.csv 그대로). 예: zones_name="val_zones_v3.csv"
- 점수와 기준선은 반올림하지 않은 원값을 쓴다 (12/10 팀 합의). 최종 테스트 기준선: eval/thresholds_v3.json
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
import warnings
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PIPELINE_VERSION = "2026-12-10"

SPLIT_COLUMNS = ["item", "image", "label", "split", "defect_type"]
SCORE_COLUMNS = ["image_id", "item", "score", "gt_label", "defect_type", "split"]
ZONE_KO = {"pass": "합격", "review": "재검", "fail": "불합격"}

# 모델 담당 제안(12/8): 공식 학습 정상 중 일부를 검증·테스트로 옮겨 로트(정상 43~50장/로트)를 만들 수 있게 한다.
# cashew: 450 → 학습 250, 검증 +125, 테스트 +75
DEFAULT_MOVE_PLAN = {"cashew": {"move_total": 200, "move_to_val": 125}}


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# =============================================================================
# ① 데이터 분리
# =============================================================================
def download_visa(root: str | Path) -> Path:
    """VisA 원본(약 1.8GB)을 내려받는다. 이미 있으면 건너뛴다."""
    root = Path(root)
    if (root / "split_csv" / "1cls.csv").exists():
        print("VisA가 이미 있습니다:", root)
        return root
    from anomalib.data.datamodules.image.visa import DOWNLOAD_INFO
    from anomalib.data.utils import download_and_extract

    root.mkdir(parents=True, exist_ok=True)
    download_and_extract(root, DOWNLOAD_INFO)
    return root


def load_catalog(root: str | Path, items: list[str]) -> pd.DataFrame:
    """1cls.csv(공식 분할)와 품목별 image_anno.csv(불량 유형)를 합친 원본 목록."""
    root = Path(root)
    cls = pd.read_csv(root / "split_csv" / "1cls.csv", dtype=str).fillna("")
    cls = cls[cls["object"].isin(items)].copy()
    cls["label"] = cls["label"].map({"normal": "good", "anomaly": "defect"})
    cls = cls.rename(columns={"object": "item", "split": "official_split"})

    types = {}
    for item in items:
        anno_path = root / item / "image_anno.csv"
        if not anno_path.exists():
            continue
        anno = pd.read_csv(anno_path, dtype=str).fillna("")
        for img, lab in zip(anno["image"], anno["label"]):
            key = (item, *Path(img).parts[-2:])  # (품목, Normal/Anomaly 폴더, 파일명)으로 맞춘다
            types[key] = "" if lab.strip().lower() == "normal" else lab.strip()

    cls["defect_type"] = [
        types.get((it, *Path(img).parts[-2:]), "") if lab == "defect" else ""
        for it, img, lab in zip(cls["item"], cls["image"], cls["label"])
    ]
    missing = cls[(cls.label == "defect") & (cls.defect_type == "")]
    if len(missing):
        print(f"[주의] 불량 유형을 찾지 못한 불량 이미지 {len(missing)}장 → 'unknown'으로 표시")
        cls.loc[missing.index, "defect_type"] = "unknown"
    return cls.reset_index(drop=True)


def _rng(seed: int, item: str, step: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(item.encode()), zlib.crc32(step.encode())])


def _move_plan(item: str, n_train: int, plan: dict) -> tuple[int, int, bool]:
    if item in plan:
        p = plan[item]
        return p["move_total"], p["move_to_val"], False
    # 다른 품목은 cashew 비율(200/450, 그중 125/200을 검증)로 가안을 만든다
    total = round(n_train * 200 / 450)
    return total, round(total * 125 / 200), True


def make_split(catalog: pd.DataFrame, seed: int = 42, plan: dict | None = None) -> pd.DataFrame:
    """고정 분할을 만든다.

    1) 공식 테스트 정상 → 검증/테스트 반반
    2) 공식 테스트 불량 → 불량 유형별로 검증/테스트 반반 (유형 비율 유지)
    3) 공식 학습 정상 중 move_total장을 검증(move_to_val)·테스트(나머지)로 이동
    """
    plan = DEFAULT_MOVE_PLAN if plan is None else plan
    parts = []
    for item, g in catalog.groupby("item", sort=True):
        g = g.sort_values("image").copy()
        g["split"] = ""

        # 1) 공식 테스트 정상
        tg = g[(g.official_split == "test") & (g.label == "good")].index.to_numpy()
        tg = tg[_rng(seed, item, "test_good").permutation(len(tg))]
        n_val = math.ceil(len(tg) / 2)
        g.loc[tg[:n_val], "split"], g.loc[tg[n_val:], "split"] = "val", "test"

        # 2) 공식 테스트 불량: 대표 유형(쉼표 앞) 기준으로 번갈아 배정 → 유형 비율과 총량이 모두 반반에 가깝다
        d = g[(g.official_split == "test") & (g.label == "defect")].copy()
        d["primary"] = d["defect_type"].str.split(",").str[0].str.strip()
        counts = {"val": 0, "test": 0}
        for ptype, dg in sorted(d.groupby("primary"), key=lambda x: (-len(x[1]), x[0])):
            idx = dg.index.to_numpy()
            idx = idx[_rng(seed, item, f"defect_{ptype}").permutation(len(idx))]
            for i in idx:
                tgt = "val" if counts["val"] <= counts["test"] else "test"
                g.loc[i, "split"] = tgt
                counts[tgt] += 1

        # 3) 공식 학습 정상 일부 이동
        tr = g[(g.official_split == "train") & (g.label == "good")].index.to_numpy()
        tr = tr[_rng(seed, item, "train_move").permutation(len(tr))]
        move_total, move_to_val, provisional = _move_plan(item, len(tr), plan)
        g.loc[tr[:move_to_val], "split"] = "val"
        g.loc[tr[move_to_val:move_total], "split"] = "test"
        g.loc[tr[move_total:], "split"] = "train"
        if provisional:
            print(f"[가안] {item}: cashew 비율로 학습 정상 {move_total}장 이동 (팀 확인 필요)")

        leftover = g[g.split == ""]
        if len(leftover):
            raise ValueError(f"{item}: 배정되지 않은 이미지 {len(leftover)}장")
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def check_split(split: pd.DataFrame, root: str | Path | None = None) -> pd.DataFrame:
    """분할 규칙 점검. 문제가 있으면 바로 오류를 낸다. 통과하면 장수 표를 돌려준다."""
    problems = []
    if split["image"].duplicated().any():
        problems.append(f"같은 이미지가 여러 분할에 있음: {split[split.image.duplicated()].image.head(3).tolist()}")
    if ((split.split == "train") & (split.label != "good")).any():
        problems.append("학습 분할에 불량 이미지가 있음")
    if not set(split.split) <= {"train", "val", "test"}:
        problems.append(f"알 수 없는 split 값: {set(split.split)}")
    if not set(split.label) <= {"good", "defect"}:
        problems.append(f"알 수 없는 label 값: {set(split.label)}")
    if ((split.label == "good") & (split.defect_type != "")).any():
        problems.append("정상 이미지에 불량 유형이 적혀 있음")
    if root is not None:
        missing = [p for p in split["image"] if not (Path(root) / p).exists()]
        if missing:
            problems.append(f"파일 없음 {len(missing)}장 (예: {missing[:2]})")
    for item, g in split.groupby("item"):
        for s in ("val", "test"):
            for lab in ("good", "defect"):
                if not ((g.split == s) & (g.label == lab)).any():
                    problems.append(f"{item} {s}에 {lab}가 없음")
    if problems:
        raise AssertionError("분할 점검 실패:\n- " + "\n- ".join(problems))

    table = split.pivot_table(index=["item", "split"], columns="label", values="image", aggfunc="count", fill_value=0)
    table = table.reindex(columns=["good", "defect"], fill_value=0)
    order = {"train": 0, "val": 1, "test": 2}
    table = table.sort_index(key=lambda idx: idx.map(lambda v: order.get(v, v)))
    print("분할 점검 통과")
    return table


def defect_type_balance(split: pd.DataFrame) -> pd.DataFrame:
    d = split[split.label == "defect"]
    return d.pivot_table(index=["item", "defect_type"], columns="split", values="image", aggfunc="count", fill_value=0)


def save_split(split: pd.DataFrame, out_dir: str | Path, name: str, meta: dict) -> Path:
    """팀 형식(칸 5개, utf-8-sig)으로 저장하고, 해시가 든 manifest를 함께 남긴다."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    split[SPLIT_COLUMNS].sort_values(["item", "split", "label", "image"]).to_csv(path, index=False, encoding="utf-8-sig")
    counts = split.groupby(["item", "split", "label"]).size()
    manifest = {
        "file": path.name,
        "sha256": sha256(path),
        "created_at": _now(),
        "counts": {f"{i}/{s}/{l}": int(n) for (i, s, l), n in counts.items()},
        **meta,
    }
    (out_dir / f"{name}.manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {path}  (sha256 {manifest['sha256'][:12]}…)")
    return path


def read_split(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    missing = set(SPLIT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"분할 파일에 칸이 없음: {missing}")
    return df


# =============================================================================
# ② 모델 학습 (기준선) — 모델 담당의 점수가 오면 이 단계는 건너뛴다
# =============================================================================
@dataclass
class BaselineConfig:
    backbone: str = "wide_resnet50_2"
    layers: tuple = ("layer2", "layer3")
    pre_trained: bool = True
    coreset_sampling_ratio: float = 0.1
    batch_size: int = 32
    num_workers: int = 2
    accelerator: str = "auto"
    seed: int = 42
    extra: dict = field(default_factory=dict)


def _materialize(split: pd.DataFrame, root: Path, work: Path, item: str, splits: tuple) -> dict[str, str]:
    """분할대로 학습용 폴더를 만든다. 파일 이름에 원래 경로를 담아 점수를 다시 이미지에 붙인다."""
    name_to_id = {}
    for s in splits:
        for lab, sub in (("good", "good"), ("defect", "bad")):
            rows = split[(split.item == item) & (split.split == s) & (split.label == lab)]
            if rows.empty:
                continue
            d = work / item / s / sub
            d.mkdir(parents=True, exist_ok=True)
            for img in rows["image"]:
                fname = img.replace("/", "__")
                dst = d / fname
                if not dst.exists():
                    try:
                        dst.symlink_to((root / img).resolve())
                    except OSError:  # 드라이브처럼 링크가 안 되는 곳은 복사
                        shutil.copyfile(root / img, dst)
                name_to_id[fname] = img
    return name_to_id


def train_baseline(split: pd.DataFrame, root: str | Path, item: str, work_dir: str | Path, cfg: BaselineConfig):
    """학습 분할 정상만으로 PatchCore를 학습한다. 검증 분할은 학습 종료 처리에만 넘기고, 테스트는 건드리지 않는다."""
    from anomalib.data import Folder
    from anomalib.engine import Engine
    from anomalib.models import Patchcore
    from lightning.pytorch import seed_everything

    seed_everything(cfg.seed, workers=True)
    root, work = Path(root), Path(work_dir)
    _materialize(split, root, work, item, ("train", "val"))
    dm = Folder(
        name=item,
        root=work / item,
        normal_dir="train/good",
        normal_test_dir="val/good",
        abnormal_dir="val/bad",
        test_split_mode="from_dir",
        val_split_mode="same_as_test",  # 여기서 test 폴더 = 우리 검증 분할
        train_batch_size=cfg.batch_size,
        eval_batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    # 점수 정규화·임계값은 ③에서 우리가 정하므로 anomalib 후처리는 끄고 원점수를 쓴다
    model = Patchcore(
        backbone=cfg.backbone,
        layers=cfg.layers,
        pre_trained=cfg.pre_trained,
        coreset_sampling_ratio=cfg.coreset_sampling_ratio,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )
    engine = Engine(
        default_root_dir=str(work / "anomalib"),
        accelerator=cfg.accelerator,
        devices=1,
        logger=False,
        enable_progress_bar=False,
    )
    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=dm)
    print(f"[{item}] 학습 {time.perf_counter() - t0:.1f}초, 학습 정상 {len(dm.train_data)}장")
    return engine, model


def score_split(engine, model, split: pd.DataFrame, root: str | Path, item: str, work_dir: str | Path,
                which: str) -> pd.DataFrame:
    """지정한 분할(val 또는 test)의 이미지에 점수를 매겨 팀 점수 형식으로 돌려준다."""
    from anomalib.data import PredictDataset

    if which not in ("val", "test"):
        raise ValueError("which는 val 또는 test")
    name_to_id = _materialize(split, Path(root), Path(work_dir), item, (which,))
    rows, n_img, t0 = [], 0, time.perf_counter()
    for sub in ("good", "bad"):
        folder = Path(work_dir) / item / which / sub
        if not folder.exists():
            continue
        for b in engine.predict(model=model, dataset=PredictDataset(path=folder), return_predictions=True):
            for path, score in zip(b.image_path, b.pred_score):
                rows.append({"fname": Path(path).name, "score": float(score)})
                n_img += 1
    sec = (time.perf_counter() - t0) / max(n_img, 1)
    sc = pd.DataFrame(rows)
    sc["image_id"] = sc["fname"].map(name_to_id)
    meta = split[(split.item == item) & (split.split == which)].set_index("image")
    sc["item"] = item
    sc["gt_label"] = sc["image_id"].map(lambda i: 1 if meta.loc[i, "label"] == "defect" else 0)
    sc["defect_type"] = sc["image_id"].map(lambda i: meta.loc[i, "defect_type"])
    sc["split"] = which
    print(f"[{item}] {which} {n_img}장 채점, 장당 {sec * 1000:.0f}ms (로딩 포함)")
    return sc[SCORE_COLUMNS]


# =============================================================================
# ③ 검증 — 검증 점수만으로 3구간 기준선(합격/재검/불합격)을 정한다
# =============================================================================
def load_scores(path: str | Path, split: pd.DataFrame, expected: str) -> pd.DataFrame:
    """점수 파일 형식과 범위를 점검한다. expected 분할 이외의 이미지가 섞이면 오류."""
    sc = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip",   # 점수를 글자 그대로 정확히 읽음 (12/10)
                     dtype={"image_id": str, "item": str, "defect_type": str, "split": str})
    sc["defect_type"] = sc["defect_type"].fillna("")
    missing = set(SCORE_COLUMNS) - set(sc.columns)
    if missing:
        raise ValueError(f"점수 파일에 칸이 없음: {missing}")
    sc["gt_label"] = sc["gt_label"].astype(str).str.lower().map(
        {"1": 1, "0": 0, "defect": 1, "good": 0, "1.0": 1, "0.0": 0, "true": 1, "false": 0}
    )
    if sc["gt_label"].isna().any():
        raise ValueError("gt_label 값을 읽을 수 없는 행이 있음 (1/0 또는 defect/good)")

    ref = split.set_index("image")
    unknown = sc[~sc.image_id.isin(ref.index)]
    if len(unknown):
        raise ValueError(f"분할 파일에 없는 이미지 {len(unknown)}장 (예: {unknown.image_id.head(2).tolist()})")
    wrong = sc[sc.image_id.map(ref["split"]) != expected]
    if len(wrong):
        raise ValueError(f"{expected}이 아닌 분할의 이미지 {len(wrong)}장이 섞임 → 사용 금지 (예: {wrong.image_id.head(2).tolist()})")
    lab_mismatch = sc[sc.gt_label != (sc.image_id.map(ref["label"]) == "defect").astype(int)]
    if len(lab_mismatch):
        raise ValueError(f"gt_label이 분할 파일과 다른 행 {len(lab_mismatch)}개")
    for item in sc.item.unique():
        need = set(split[(split.item == item) & (split.split == expected)].image)
        got = set(sc[sc.item == item].image_id)
        if need - got:
            raise ValueError(f"{item}: {expected} 이미지 {len(need - got)}장의 점수가 없음")
    if sc.image_id.duplicated().any():
        raise ValueError("같은 이미지 점수가 두 번 이상 있음")
    print(f"점수 파일 점검 통과: {Path(path).name} ({len(sc)}장, 분할 {expected})")
    return sc


def compute_thresholds(val: pd.DataFrame, max_miss: float = 0.05, fail_rule: str = "no_normal_fail",
                       defect_fail_frac: float = 0.5) -> dict:
    """3구간 기준선.

    합격 < t_pass ≤ 재검 ≤ t_fail < 불합격
    - t_pass: 검증 불량 중 합격으로 새는 비율이 max_miss 이하가 되는 가장 높은 점수
    - t_fail
        no_normal_fail: 검증 정상이 하나도 불합격되지 않는 가장 낮은 점수 (= 정상 최고점)
        defect_top: 검증 불량의 상위 defect_fail_frac이 불합격되는 점수
        normal_fail_<숫자>pct: 검증 정상의 <숫자>%(내림한 장수 k)까지 불합격을 허용. 정상 점수 (k+1)위 값.
            예: normal_fail_1pct, 정상 150장 → k=1 → 정상 2위 점수. 이 점수의 정상 이미지는 '>' 규칙이라 재검.
    """
    d = np.sort(val.loc[val.gt_label == 1, "score"].to_numpy())
    n = np.sort(val.loc[val.gt_label == 0, "score"].to_numpy())
    allowed = math.floor(max_miss * len(d))
    t_pass = float(d[allowed])                      # 이보다 낮은 불량은 최대 allowed장
    # 정상 최고점보다 높게 잡을 이유가 없다: 정상·불량이 잘 갈리면 정상 바로 위에서 끊어 불량을 덜 흘린다
    t_pass = min(t_pass, float(np.nextafter(n.max(), np.inf)))
    if fail_rule == "no_normal_fail":
        t_fail = float(n.max())
    elif fail_rule == "defect_top":
        t_fail = float(np.quantile(d, 1 - defect_fail_frac))
    elif fail_rule.startswith("normal_fail_") and fail_rule.endswith("pct"):
        pct = float(fail_rule[len("normal_fail_"):-len("pct")]) / 100
        k = math.floor(pct * len(n) + 1e-9)            # 불합격을 허용하는 정상 장수
        if not 0 <= k < len(n):
            raise ValueError(f"{fail_rule}: 허용 장수 {k}가 정상 {len(n)}장 범위를 벗어남")
        t_fail = float(n[len(n) - 1 - k])               # 정상 k장만 이 점수를 넘음
    else:
        raise ValueError(fail_rule)
    t_fail = max(t_fail, t_pass)
    th = {"t_pass": t_pass, "t_fail": t_fail, "max_miss": max_miss, "fail_rule": fail_rule,
          "defect_fail_frac": defect_fail_frac if fail_rule == "defect_top" else None}
    if fail_rule.startswith("normal_fail_"):
        th["normal_fail_allowed"] = int(k)
    return th


def assign_zone(scores: pd.Series, th: dict) -> pd.Series:
    return pd.Series(np.where(scores < th["t_pass"], "pass", np.where(scores > th["t_fail"], "fail", "review")),
                     index=scores.index)


def zone_metrics(df: pd.DataFrame) -> dict:
    d, n = df[df.gt_label == 1], df[df.gt_label == 0]
    rate = lambda part, whole: (len(part) / len(whole)) if len(whole) else float("nan")
    return {
        "n_defect": len(d), "n_normal": len(n),
        "miss_rate": rate(d[d.zone == "pass"], d),                 # 불량 놓침 (합격으로 통과)
        "defect_fail_rate": rate(d[d.zone == "fail"], d),
        "normal_review_rate": rate(n[n.zone == "review"], n),      # 정상인데 재검
        "normal_fail_rate": rate(n[n.zone == "fail"], n),          # 정상인데 불합격
        "review_rate_all": rate(df[df.zone == "review"], df),      # 전체 중 재검 물량
        "auroc": _auroc(df),
    }


def _auroc(df: pd.DataFrame) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(df.gt_label, df.score)) if df.gt_label.nunique() == 2 else float("nan")


def zone_table(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(df.gt_label.map({0: "정상", 1: "불량"}), df.zone.map(ZONE_KO))
    return t.reindex(index=["정상", "불량"], columns=["합격", "재검", "불합격"], fill_value=0)


def _md_table(t: pd.DataFrame) -> str:
    head = "| 실제 \\ 판정 | " + " | ".join(map(str, t.columns)) + " |"
    sep = "| --- " * (len(t.columns) + 1) + "|"
    body = ["| " + str(i) + " | " + " | ".join(str(v) for v in r) + " |" for i, r in zip(t.index, t.values)]
    return "\n".join([head, sep, *body])


def bootstrap(df: pd.DataFrame, fn, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """정상·불량을 각각 복원추출해 fn(df) 결과의 분포를 만든다."""
    rng = np.random.default_rng(seed)
    g, d = df[df.gt_label == 0], df[df.gt_label == 1]
    out = []
    for _ in range(n_boot):
        s = pd.concat([g.sample(len(g), replace=True, random_state=rng.integers(1 << 31)),
                       d.sample(len(d), replace=True, random_state=rng.integers(1 << 31))])
        out.append(fn(s))
    return pd.DataFrame(out)


def ci(series: pd.Series) -> tuple[float, float]:
    s = series.dropna()
    return float(s.quantile(0.025)), float(s.quantile(0.975))


def validate_item(val: pd.DataFrame, max_miss: float, fail_rule: str, n_boot: int = 1000,
                  conservative: bool = True) -> dict:
    """검증 점수로 기준선을 정한다.

    conservative=True: 부트스트랩으로 본 합격선의 95% 하한을 쓴다. 검증 표본의 우연에 맞춰진 합격선이
    테스트에서 불량을 더 흘리는 것을 막는다 (대신 재검 물량이 늘 수 있다).
    """
    th = compute_thresholds(val, max_miss, fail_rule)
    bt = bootstrap(val, lambda s: compute_thresholds(s, max_miss, fail_rule), n_boot)
    th["t_pass_raw"] = th["t_pass"]
    th["t_pass_95"] = ci(bt.t_pass)
    th["t_fail_95"] = ci(bt.t_fail)
    th["conservative"] = conservative
    if conservative:
        th["t_pass"] = min(th["t_pass"], th["t_pass_95"][0])
        th["t_fail"] = max(th["t_fail"], th["t_pass"])

    v = val.copy()
    v["zone"] = assign_zone(v.score, th)
    return {"thresholds": th, "metrics": zone_metrics(v), "zones": v}


def failure_analysis(v: pd.DataFrame) -> dict:
    d = v[v.gt_label == 1].copy()
    d["primary"] = d.defect_type.str.split(",").str[0].str.strip()
    by_type = d.groupby("primary").agg(
        n=("score", "size"),
        missed=("zone", lambda z: int((z == "pass").sum())),
        review=("zone", lambda z: int((z == "review").sum())),
        fail=("zone", lambda z: int((z == "fail").sum())),
        median_score=("score", "median"),
    ).sort_values(["missed", "median_score"], ascending=[False, True])
    by_type["miss_rate"] = (by_type.missed / by_type.n).round(3)
    missed = v[(v.gt_label == 1) & (v.zone == "pass")].sort_values("score")
    flagged_normals = v[(v.gt_label == 0) & (v.zone != "pass")].sort_values("score", ascending=False)
    return {"by_type": by_type, "missed": missed, "flagged_normals": flagged_normals}


def save_thresholds(results: dict, out_dir: str | Path, scores_path: str | Path, split_path: str | Path,
                    name: str = "thresholds_v1", zones_name: str = "val_zones.csv") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": _now(),
        "scores_val_file": Path(scores_path).name, "scores_val_sha256": sha256(scores_path),
        "split_file": Path(split_path).name, "split_sha256": sha256(split_path),
        "items": {item: {**r["thresholds"], "val_metrics": r["metrics"]} for item, r in results.items()},
        "zone_rule": "score < t_pass → 합격, t_pass ≤ score ≤ t_fail → 재검, score > t_fail → 불합격",
    }
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    zones = pd.concat([r["zones"] for r in results.values()])
    zones.assign(zone_ko=zones.zone.map(ZONE_KO)).to_csv(out_dir / zones_name, index=False, encoding="utf-8-sig")
    print(f"기준선 저장: {path}\n검증 구간 결과(로트용): {out_dir / zones_name}")
    return path


# =============================================================================
# ④ 최종 테스트 — 1/3에 딱 1회. 실행하면 잠금 파일이 생겨 다시 실행할 수 없다.
# =============================================================================
def final_test(scores_test_path: str | Path, thresholds_path: str | Path, split_path: str | Path,
               out_dir: str | Path, n_boot: int = 2000) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / "FINAL_TEST.lock.json"
    if lock.exists():
        prev = json.loads(lock.read_text(encoding="utf-8"))
        raise RuntimeError(f"최종 테스트는 이미 {prev['ran_at']}에 실행됐습니다. 결과: {prev['report']}")

    th_all = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    if th_all["split_sha256"] != sha256(split_path):
        raise RuntimeError("기준선을 정할 때의 분할 파일과 지금 분할 파일이 다릅니다.")

    split = read_split(split_path)
    test = load_scores(scores_test_path, split, expected="test")

    rows, lines = [], [f"# 최종 테스트 결과 (1회)", "", f"- 실행: {_now()}",
                       f"- 기준선: {Path(thresholds_path).name} (검증 데이터로 확정, {th_all['created_at']})",
                       f"- 95% 구간: 부트스트랩 {n_boot}회 (기준선은 고정, 테스트 이미지만 복원추출)", ""]
    for item, g in test.groupby("item"):
        th = th_all["items"][item]
        g = g.copy()
        g["zone"] = assign_zone(g.score, th)
        m = zone_metrics(g)

        def fn(s, th=th):
            s = s.copy()
            s["zone"] = assign_zone(s.score, th)
            return zone_metrics(s)

        bt = bootstrap(g, fn, n_boot)
        row = {"item": item, **{k: m[k] for k in ("n_normal", "n_defect")}}
        for k in ("miss_rate", "normal_review_rate", "normal_fail_rate", "review_rate_all", "auroc"):
            lo, hi = ci(bt[k])
            row[k], row[f"{k}_lo"], row[f"{k}_hi"] = m[k], lo, hi
        rows.append(row)
        g.to_csv(out_dir / f"test_zones_{item}.csv", index=False, encoding="utf-8-sig")

        pct = lambda k: f"{row[k] * 100:.1f}% ({row[k + '_lo'] * 100:.1f}~{row[k + '_hi'] * 100:.1f}%)"
        lines += [f"## {item} (정상 {m['n_normal']}장, 불량 {m['n_defect']}장)", "",
                  "| 지표 | 값 (95% 구간) |", "| --- | --- |",
                  f"| 불량 놓침률 (목표 ≤ {th['max_miss'] * 100:.0f}%) | {pct('miss_rate')} |",
                  f"| 정상 재검률 | {pct('normal_review_rate')} |",
                  f"| 정상 불합격률 | {pct('normal_fail_rate')} |",
                  f"| 전체 재검 물량 | {pct('review_rate_all')} |",
                  f"| AUROC (참고) | {row['auroc']:.3f} ({row['auroc_lo']:.3f}~{row['auroc_hi']:.3f}) |", "",
                  _md_table(zone_table(g)), ""]

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "final_test_summary.csv", index=False, encoding="utf-8-sig")
    report = out_dir / "final_test_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    lock.write_text(json.dumps({"ran_at": _now(), "report": str(report),
                                "scores_test_sha256": sha256(scores_test_path),
                                "thresholds_sha256": sha256(thresholds_path)}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"최종 테스트 완료. 잠금 파일 생성: {lock}")
    return {"summary": summary, "report": report}


# =============================================================================
# 그림
# =============================================================================
def plot_scores(v: pd.DataFrame, th: dict | None, title: str, path: str | Path | None = None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(v.score.min(), v.score.max(), 40)
    ax.hist(v.loc[v.gt_label == 0, "score"], bins=bins, alpha=0.7, label="normal (good)")
    ax.hist(v.loc[v.gt_label == 1, "score"], bins=bins, alpha=0.7, label="defect")
    if th:
        ax.axvline(th["t_pass"], color="green", ls="--", lw=1.2, label=f"t_pass {th['t_pass']:.3f}")
        ax.axvline(th["t_fail"], color="red", ls="--", lw=1.2, label=f"t_fail {th['t_fail']:.3f}")
        ax.axvspan(th["t_pass"], th["t_fail"], color="orange", alpha=0.12, label="review zone")
    ax.set_title(title)
    ax.set_xlabel("anomaly score")
    ax.set_ylabel("images")
    ax.legend(fontsize=8)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def gallery(rows: pd.DataFrame, root: str | Path, title: str, n: int = 8, path: str | Path | None = None):
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = rows.head(n)
    if rows.empty:
        print(f"{title}: 해당 이미지 없음")
        return None
    cols = min(4, len(rows))
    r = math.ceil(len(rows) / cols)
    fig, axes = plt.subplots(r, cols, figsize=(3.2 * cols, 3.4 * r), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, row in zip(axes.ravel(), rows.itertuples()):
        ax.imshow(Image.open(Path(root) / row.image_id).convert("RGB"))
        label = row.defect_type if row.gt_label == 1 else "good"
        ax.set_title(f"{label[:22]}\nscore {row.score:.3f}", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=100)
    return fig
