# -*- coding: utf-8 -*-
"""비전 ① 이상 점수 모델 (모델 담당): Anomalib PatchCore로 VisA 품목별 이상 점수·이상 위치 맵 만들기.

환경: 구글 코랩 GPU, anomalib==2.9.0 고정 (데이터·평가 담당 노트북과 같은 버전·같은 호출 방식)
실행법: COLAB_실행법.md

입력 (수정 금지, 데이터·평가 담당 ②)
  비전/splits/visa_split_v1.csv (cashew), visa_split_v2.csv (fryum·macaroni1, cashew 배정은 v1과 같음)
  (+ .manifest.json의 sha256을 읽을 때 확인)

모드
  train  (기본) 학습 분할 정상만으로 학습 → 검증 분할 채점 → 체크포인트·이상 위치 맵·CPU 처리 시간
         출력: 비전/scores/{--out-name}.csv·.meta.json (기본 scores_val), maps/{item}/, models/{item}/
         분할 v2 품목(fryum·macaroni1)은 --split-csv splits/visa_split_v2.csv --out-name scores_val_v2
         이미 체크포인트가 있는 품목은 다시 학습하지 않음 (--overwrite일 때만)
  rescore 저장한 체크포인트로 val만 다시 채점해 점수를 반올림 없이 다시 저장 (다시 학습 안 함)
  exp    설정 실험: --image-size·--train-n·--coreset을 바꿔 학습 → 검증 AUROC·재검 물량·CPU 시간 비교
         출력: 비전/scores/exp/ 에만 (확정 점수·체크포인트는 안 건드림)
  curve  장수별 곡선: 학습 분할 안에서 N장만 뽑아 학습 → 검증 AUROC (scores_val.csv는 안 건드림)
         출력: 비전/scores/curve/
  test   1/3 최종 평가 때 데이터·평가 담당이 요청하면 딱 1번. 3품목을 scores/scores_test.csv 한 파일로 (다시 학습 안 함)
         --final-eval 없이 돌리면 준비 점검만 (체크포인트·분할 배정 확인, test 이미지는 안 열음)
  verify 저장한 체크포인트를 다시 불러 val 점수가 같은지 확인 + CPU 1장 처리 시간 (노트북 등 다른 PC에서도)
  testmaps 실패 분석용: 테스트에서 놓친 불량(불량인데 합격선 미만)의 이상 위치 맵만 그림 (12/11, 팀 확인)
         점수 파일·잠금 파일은 쓰지 않음. 다시 계산한 점수가 scores_test.csv와 0.001보다 크게 다르면 그림도 저장 안 하고 멈춤
         출력: 비전/scores/maps_test/{item}/*.png + maps_test_list.csv

팀 규칙
  1. 학습 = split train 정상만   2. anomalib에 넘기는 검증 = split val만
  3. test는 1/3 전까지 채점도 보기도 안 함   4. val·test는 같은 체크포인트, 같은 원점수(정규화 없음)
  5. 품목별 체크포인트 저장. 이미지·맵·모델은 GitHub에 안 올림
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
SPLIT_COLUMNS = ["item", "image", "label", "split", "defect_type"]
SCORE_COLUMNS = ["image_id", "item", "score", "gt_label", "defect_type", "split"]
CFG = {"backbone": "wide_resnet50_2", "layers": ["layer2", "layer3"], "pre_trained": True,
       "coreset_sampling_ratio": 0.1, "batch_size": 32}


# ----------------------------------------------------------------------------- 분할 읽기
def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_split_checked(path: Path) -> tuple[pd.DataFrame, str]:
    """분할 파일을 읽고 manifest의 sha256과 맞는지 확인. 문제가 있으면 고치지 않고 멈춤."""
    path = Path(path)
    manifest = path.with_name(path.stem + ".manifest.json")
    if not manifest.exists():
        raise SystemExit(f"[멈춤] manifest가 없음: {manifest}\n→ 데이터·평가 담당에게 분할 파일과 manifest를 같이 요청")
    want = json.loads(manifest.read_text(encoding="utf-8"))["sha256"]
    got = sha256(path)
    if got != want:
        raise SystemExit(f"[멈춤] 분할 파일 해시가 manifest와 다름 ({got[:12]}… ≠ {want[:12]}…)\n"
                         "→ 파일을 고치지 말고 데이터·평가 담당에게 확인·v2 요청")
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    if set(SPLIT_COLUMNS) - set(df.columns):
        raise SystemExit(f"[멈춤] 분할 파일 칸 부족: {set(SPLIT_COLUMNS) - set(df.columns)} → 데이터·평가 담당에게 v2 요청")
    if ((df.split == "train") & (df.label != "good")).any():
        raise SystemExit("[멈춤] 학습 분할에 불량이 있음 → 데이터·평가 담당에게 v2 요청")
    if df.image.duplicated().any():
        raise SystemExit("[멈춤] 같은 이미지가 두 번 있음 → 데이터·평가 담당에게 v2 요청")
    print(f"분할 확인: {path.name} (sha256 {got[:12]}… manifest와 같음)")
    return df, got


def materialize(split: pd.DataFrame, root: Path, work: Path, item: str, which: tuple[str, ...]) -> dict[str, str]:
    """anomalib Folder 형식 폴더(work/item/{split}/{good,bad})를 만들고 {링크 파일명: image} 를 돌려줌.
    파일명 = image의 "/"를 "__"로 바꾼 것 (데이터·평가 담당 코드와 같음, 원래 경로로 정확히 되돌릴 수 있음)."""
    name_to_image = {}
    for s in which:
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
                    except OSError:  # 링크가 안 되는 곳은 복사
                        shutil.copyfile(root / img, dst)
                name_to_image[fname] = img
    return name_to_image


def score_rows(item: str, which: str, split: pd.DataFrame, name_to_image: dict[str, str],
               fnames: list[str], scores: list[float]) -> pd.DataFrame:
    """팀 점수 형식으로 바꿈: image_id = 분할 파일 image 그대로, gt_label 1(불량)/0(정상)."""
    ref = split[(split.item == item) & (split.split == which)].set_index("image")
    ids = [name_to_image[f] for f in fnames]
    bad = [i for i in ids if i not in ref.index]
    if bad:
        raise RuntimeError(f"{which} 분할에 없는 이미지가 채점됨: {bad[:2]}")
    # 반올림하지 않음: 기준선(불합격선 = 정상 최고점)과 점수가 정확히 같은 값이어야 짝이 맞음
    df = pd.DataFrame({"image_id": ids, "item": item, "score": np.asarray(scores, float)})
    df["gt_label"] = df.image_id.map(lambda i: 1 if ref.loc[i, "label"] == "defect" else 0)
    df["defect_type"] = df.image_id.map(lambda i: ref.loc[i, "defect_type"])
    df["split"] = which
    if df.image_id.duplicated().any() or df.score.isna().any():
        raise RuntimeError("중복 또는 빈 점수가 있음")
    if set(ref.index) - set(ids):
        raise RuntimeError(f"{item} {which} 이미지 {len(set(ref.index) - set(ids))}장 점수 없음")
    return df[SCORE_COLUMNS]


def merge_save(df: pd.DataFrame, path: Path) -> None:
    """같은 품목 줄은 새 결과로 바꾸고 다른 품목은 그대로 둠 (여러 품목을 한 파일에)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, dtype={"image_id": str, "item": str, "defect_type": str},
                          encoding="utf-8-sig", keep_default_na=False)
        df = pd.concat([old[~old.item.isin(df.item.unique())], df], ignore_index=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def update_meta(path: Path, item: str, info: dict, common: dict) -> None:
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"items": {}}
    meta.update(common)
    meta["items"][item] = info
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# ----------------------------------------------------------------------------- 모델
def make_pre_processor(size: int):
    """입력 크기를 바꾼 전처리 (기본 256이 아닐 때만 씀). ImageNet 정규화는 기본과 같음."""
    from anomalib.models import Patchcore
    try:
        return Patchcore.configure_pre_processor(image_size=(size, size))
    except TypeError:  # 버전에 따라 인자 이름이 다르면 직접 만듦
        from anomalib.pre_processing import PreProcessor
        from torchvision.transforms.v2 import Compose, Normalize, Resize
        return PreProcessor(transform=Compose([Resize((size, size), antialias=True),
                                               Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]))


def new_model(cfg: dict | None = None):
    from anomalib.models import Patchcore
    cfg = {**CFG, **(cfg or {})}
    extra = {}
    if cfg.get("image_size", 256) != 256:   # 256이면 예전과 똑같이 기본 전처리 (점수 재현)
        extra["pre_processor"] = make_pre_processor(cfg["image_size"])
    # 원점수를 씀: 정규화·임계값은 데이터·평가 담당이 검증 점수로 정함 (데이터·평가 담당 노트북과 같은 설정)
    return Patchcore(backbone=cfg["backbone"], layers=cfg["layers"], pre_trained=cfg["pre_trained"],
                     coreset_sampling_ratio=cfg["coreset_sampling_ratio"],
                     post_processor=False, evaluator=False, visualizer=False, **extra)


def new_engine(work: Path, accelerator: str = "auto"):
    from anomalib.engine import Engine
    return Engine(default_root_dir=str(work / "anomalib"), accelerator=accelerator, devices=1,
                  logger=False, enable_progress_bar=False)


def fit(split: pd.DataFrame, root: Path, work: Path, item: str, cfg: dict | None = None):
    """학습 분할 정상만으로 학습. anomalib의 검증 데이터 = 우리 val 분할만 (test 폴더는 만들지도 않음)."""
    from anomalib.data import Folder
    from lightning.pytorch import seed_everything

    seed_everything(SEED, workers=True)
    shutil.rmtree(work / item, ignore_errors=True)   # 예전 실행의 링크가 남아 학습 장수가 섞이지 않게
    materialize(split, root, work, item, ("train", "val"))
    dm = Folder(name=item, root=work / item, normal_dir="train/good",
                normal_test_dir="val/good", abnormal_dir="val/bad",
                test_split_mode="from_dir", val_split_mode="same_as_test",  # 여기서 test 폴더 = 우리 val
                train_batch_size=CFG["batch_size"], eval_batch_size=CFG["batch_size"], num_workers=2)
    model, engine = new_model(cfg), new_engine(work)
    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=dm)
    return engine, model, time.perf_counter() - t0


def predict(engine, model, split, root: Path, work: Path, item: str, which: str, keep_maps: bool):
    from anomalib.data import PredictDataset

    name_to_image = materialize(split, root, work, item, (which,))
    fnames, scores, maps = [], [], {}
    t0 = time.perf_counter()
    for sub in ("good", "bad"):
        folder = work / item / which / sub
        if not folder.exists():
            continue
        for b in engine.predict(model=model, dataset=PredictDataset(path=folder), return_predictions=True):
            amap = b.anomaly_map.detach().cpu().numpy() if keep_maps else None
            for i, (p, s) in enumerate(zip(b.image_path, b.pred_score)):
                f = Path(p).name
                fnames.append(f)
                scores.append(float(s))
                if keep_maps:
                    maps[name_to_image[f]] = np.squeeze(amap[i])
    sec = time.perf_counter() - t0
    return score_rows(item, which, split, name_to_image, fnames, scores), maps, sec


def save_checkpoint(engine, model, out: Path, cfg: dict | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "model.ckpt"
    engine.trainer.save_checkpoint(str(ckpt))
    (out / "config.json").write_text(json.dumps({**CFG, **(cfg or {})}, indent=2), encoding="utf-8")
    return ckpt


def load_checkpoint(ckpt: Path):
    """저장한 체크포인트를 학습 때와 같은 설정(config.json)의 새 모델에 불러옴. 메모리 뱅크 크기를 먼저 맞춤.
    예전 체크포인트(config.json에 image_size 없음)는 256으로 읽음."""
    import torch
    conf = Path(ckpt).with_name("config.json")
    cfg = json.loads(conf.read_text(encoding="utf-8")) if conf.exists() else {}
    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)["state_dict"]
    model = new_model(cfg)
    for k, v in state.items():
        if k.endswith("memory_bank"):
            model.model.memory_bank = torch.empty_like(v)
    model.load_state_dict(state)
    return model.eval()


def cpu_time(model, image_paths: list[Path], ref_scores: list[float], n: int = 20) -> dict:
    """CPU 1장 처리 시간 (이미지 읽기 제외, 앞 2장 워밍업 제외).

    CPU에서 모델을 부르는 방법이 두 가지라서, 첫 3장 점수가 기록된 점수(ref_scores)와 맞는 방법으로 잰다.
      forward:            model(x)                       (전처리가 forward 안에 있으면 이걸로 충분)
      preprocess+model:   model.model(pre_processor(x))  (전처리를 직접 적용)
    맞는 방법이 없으면 시간은 재지만 'matched': False로 남김 → 숫자를 보고서에 쓰지 않음."""
    import os

    import torch
    from anomalib.data.utils import read_image

    torch.set_num_threads(os.cpu_count() or 1)
    model = model.to("cpu").eval()
    imgs = [read_image(p, as_tensor=True)[None] for p in image_paths[: n + 2]]

    ways = {"forward": lambda x: model(x)}
    pre = getattr(model, "pre_processor", None)
    tf = getattr(pre, "transform", None) or getattr(pre, "export_transform", None)
    if tf is not None:
        ways["preprocess+model"] = lambda x: model.model(tf(x))

    diffs = {}
    with torch.no_grad():
        for name, f in ways.items():
            try:
                got = [float(f(x).pred_score.reshape(-1)[0]) for x in imgs[:3]]
                diffs[name] = round(float(np.max(np.abs(np.array(got) - np.array(ref_scores[:3])))), 6)
            except Exception as e:
                diffs[name] = f"error: {repr(e)[:120]}"
        ok = {k: v for k, v in diffs.items() if isinstance(v, float)}
        best = min(ok, key=ok.get) if ok else "forward"
        f = ways[best]
        ms = []
        for i, x in enumerate(imgs):
            t0 = time.perf_counter()
            f(x)
            if i >= 2:
                ms.append((time.perf_counter() - t0) * 1000)
    return {"cpu_ms_per_img_median": round(float(np.median(ms)), 1),
            "cpu_ms_per_img_mean": round(float(np.mean(ms)), 1), "cpu_n_images": len(ms),
            "cpu_name": cpu_name(), "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "cpu_way": best, "cpu_way_score_diff": diffs,
            "matched": bool(ok) and ok[best] < 1e-3, "input_shape": list(imgs[0].shape)}


def reload_check(ckpt: Path, split, root: Path, work: Path, item: str, ref: pd.DataFrame) -> dict:
    """체크포인트를 새로 불러 val을 1/3 test와 똑같은 경로(engine.predict)로 채점 → 기록 점수와 비교."""
    model = load_checkpoint(ckpt)
    df, _, _ = predict(new_engine(work), model, split, root, work, item, "val", keep_maps=False)
    d = (df.set_index("image_id").score - ref.set_index("image_id").score.reindex(df.image_id)).abs()
    return {"reload_engine_max_abs_diff": round(float(d.max()), 6), "reload_ok": bool(d.max() < 1e-3)}, model


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def save_maps(maps: dict[str, np.ndarray], root: Path, out: Path,
              vrange: tuple[float, float] | None = None) -> None:
    """이상 위치 맵. 파일명 = image_id의 "/"를 "__"로. 색 범위는 품목 안에서 같게 (vrange를 주면 그 범위)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    vmin, vmax = vrange if vrange else map_range(maps)
    for image_id, m in maps.items():
        img = Image.open(root / image_id).convert("RGB").resize(m.shape[::-1])
        fig, ax = plt.subplots(1, 2, figsize=(6, 3))
        ax[0].imshow(img)
        ax[1].imshow(img)
        ax[1].imshow(m, cmap="jet", alpha=0.45, vmin=vmin, vmax=vmax)
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(out / (image_id.replace("/", "__") + ".png"), dpi=72)
        plt.close(fig)


def map_range(maps: dict[str, np.ndarray]) -> tuple[float, float]:
    allv = np.concatenate([m.ravel() for m in maps.values()])
    return float(np.percentile(allv, 1)), float(np.percentile(allv, 99.9))


def auroc(df: pd.DataFrame) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(df.gt_label, df.score))


# ----------------------------------------------------------------------------- 모드
def train_subset(split: pd.DataFrame, item: str, n: int) -> pd.DataFrame:
    """그 품목만 남기고, n > 0이면 학습 분할 정상 중 n장만 뽑음 (seed 고정, 학습 분할 안에서만)."""
    sp = split[split.item == item]
    if not n:
        return sp
    tr = sp[sp.split == "train"]
    return pd.concat([tr.sample(n=min(n, len(tr)), random_state=SEED), sp[sp.split != "train"]])


def run_cfg(a) -> dict:
    return {"image_size": a.image_size, "coreset_sampling_ratio": a.coreset}


def run_train(a, split, split_sha, root, vision, work):
    import anomalib
    import torch

    scores_dir = vision / "scores"
    cfg = run_cfg(a)
    for item in a.items:
        sp = train_subset(split, item, a.train_n)
        n_train = int((sp.split == "train").sum())
        print(f"\n=== {item}: 학습 정상 {n_train}장 / 검증 {int((sp.split == 'val').sum())}장 / 설정 {cfg} ===")
        if (vision / "models" / item / "model.ckpt").exists() and not a.overwrite:
            raise SystemExit(f"[멈춤] {item} 체크포인트가 이미 있음 (확정 점수와 짝인 모델). 정말 다시 학습하려면 --overwrite")
        engine, model, fit_sec = fit(sp, root, work, item, cfg)
        val, maps, pred_sec = predict(engine, model, sp, root, work, item, "val", keep_maps=True)
        ckpt = save_checkpoint(engine, model, vision / "models" / item, cfg)

        # 저장한 체크포인트를 다시 불러 확인 (1/3 test도 이 체크포인트로 채점함) + CPU 1장 처리 시간
        check = {}
        try:
            rc, reloaded = reload_check(ckpt, sp, root, work, item, val)
            ct = cpu_time(reloaded, [root / i for i in val.image_id], val.score.tolist(), a.cpu_n)
            check = {**rc, **ct}
            print(f"[{item}] 체크포인트 다시 불러오기 점수 차이 최대 {rc['reload_engine_max_abs_diff']} "
                  f"/ CPU {ct['cpu_ms_per_img_median']}ms/장 ({ct['cpu_way']}, 점수 일치 {ct['matched']})")
        except Exception as e:  # 확인이 실패해도 점수는 저장. 나중에 --mode verify로 다시
            check = {"verify_error": repr(e)[:300]}
            print(f"[참고] 다시 불러오기·CPU 확인 실패: {e}")

        merge_save(val, scores_dir / f"{a.out_name}.csv")
        save_maps(maps, root, scores_dir / "maps" / item)
        info = {"n_train": n_train, "n_val": len(val), "n_val_defect": int(val.gt_label.sum()),
                "fit_sec": round(fit_sec, 1), "gpu_ms_per_img_incl_loading": round(pred_sec / len(val) * 1000, 1),
                "val_auroc_reference": round(auroc(val), 4), "checkpoint": str(ckpt), **check,
                "created": datetime.now().strftime("%Y-%m-%d %H:%M")}
        info["train_n_used"] = n_train
        info.update(cfg)   # 품목마다 설정이 다를 수 있어서 품목 칸에도 적음
        common = {"model_version": a.model_version, "model": "PatchCore", **CFG,
                  "settings_note": "품목 칸(items)에 image_size·coreset_sampling_ratio가 있으면 그 값이 그 품목 설정 "
                                   "(없으면 위 기본값: 입력 256, 코어셋 0.1, 학습 분할 전부)",
                  "anomalib": anomalib.__version__, "torch": torch.__version__,
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                  "score": "원점수 (anomalib 후처리·정규화 끔, 클수록 이상). 정규화·기준선은 ③에서 검증 데이터로만",
                  "train_data": "split == train 정상만", "anomalib_val_data": "split == val만",
                  "test_scored": False, "split_file": Path(a.split_csv).name, "split_sha256": split_sha,
                  "seed": SEED}
        update_meta(scores_dir / f"{a.out_name}.meta.json", item, info, common)
        print(pd.Series(info).to_string())
    print(f"\n[끝] {scores_dir / (a.out_name + '.csv')} → 자가 점검(vision_pipeline.load_scores) 후 데이터·평가 담당에게 공유")


def run_exp(a, split, split_sha, root, vision, work):
    """설정 실험 (val만 씀): 입력 크기·학습 장수·코어셋을 바꿔 학습 → 검증 채점 → 비교표.
    확정 점수(scores_val*.csv)·체크포인트(models/)는 건드리지 않고 scores/exp/에만 저장."""
    out_dir = vision / "scores" / "exp"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = run_cfg(a)
    rows = []
    for item in a.items:
        sp = train_subset(split, item, a.train_n)
        n_train = int((sp.split == "train").sum())
        tag = a.tag or f"s{a.image_size}_n{n_train}_c{a.coreset:g}"
        print(f"\n=== 실험 {item} {tag}: 학습 정상 {n_train}장, 설정 {cfg} ===")
        w = work / f"exp_{tag}"
        engine, model, fit_sec = fit(sp, root, w, item, cfg)
        val, maps, pred_sec = predict(engine, model, sp, root, w, item, "val", keep_maps=True)
        map_shape = list(next(iter(maps.values())).shape)
        del maps
        val.to_csv(out_dir / f"scores_val_{item}_{tag}.csv", index=False, encoding="utf-8-sig")
        row = {"item": item, "tag": tag, **cfg, "n_train": n_train,
               "memory_bank": int(model.model.memory_bank.shape[0]), "map_shape": map_shape,
               "val_auroc": round(auroc(val), 4), "fit_sec": round(fit_sec, 1),
               "split_sha256": split_sha[:12], "created": datetime.now().strftime("%Y-%m-%d %H:%M")}
        try:  # 데이터·평가 담당 기준선 규칙(가안)으로 미리보기 — 확정은 데이터·평가 담당
            import vision_pipeline as vp
            r = vp.validate_item(val, 0.05, "no_normal_fail", 300, True)
            m = r["metrics"]
            row.update({"miss_rate": round(m["miss_rate"], 3), "normal_review_rate": round(m["normal_review_rate"], 3),
                        "normal_fail_rate": round(m["normal_fail_rate"], 3), "review_rate_all": round(m["review_rate_all"], 3)})
        except Exception as e:
            row["preview_error"] = repr(e)[:120]
        try:
            ct = cpu_time(model, [root / i for i in val.image_id], val.score.tolist(), a.cpu_n)
            row.update({"cpu_ms_per_img": ct["cpu_ms_per_img_median"], "cpu_matched": ct["matched"]})
        except Exception as e:
            row["cpu_error"] = repr(e)[:120]
        rows.append(row)
        print(pd.Series(row).to_string())

    path = out_dir / "exp_summary.csv"
    df = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        key = set(zip(df.item, df.tag))
        df = pd.concat([old[[k not in key for k in zip(old.item, old.tag)]], df], ignore_index=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\n[끝] {path} (확정 점수·체크포인트는 안 바뀜)")


def run_curve(a, split, split_sha, root, vision, work):
    rows = []
    for item in a.items:
        tr = split[(split.item == item) & (split.split == "train")]
        for n in a.n_train:
            pick = tr.sample(n=min(n, len(tr)), random_state=SEED)       # 학습 분할 안에서만 뽑음
            sub = pd.concat([pick, split[(split.item == item) & (split.split != "train")]])
            w = work / f"curve_n{n}"
            engine, model, fit_sec = fit(sub, root, w, item)
            val, _, _ = predict(engine, model, sub, root, w, item, "val", keep_maps=False)
            (vision / "scores" / "curve").mkdir(parents=True, exist_ok=True)
            val.to_csv(vision / "scores" / "curve" / f"scores_val_{item}_n{n}.csv", index=False, encoding="utf-8-sig")
            rows.append({"item": item, "n_train": len(pick), "val_auroc": round(auroc(val), 4),
                         "fit_sec": round(fit_sec, 1), "split_sha256": split_sha})
            print(rows[-1])
    out = vision / "scores" / "curve" / "curve_summary.csv"
    merge_save_curve(pd.DataFrame(rows), out)
    print(f"[끝] {out}")


def merge_save_curve(df: pd.DataFrame, path: Path) -> None:
    if path.exists():
        old = pd.read_csv(path, encoding="utf-8-sig")
        key = set(zip(df.item, df.n_train))
        df = pd.concat([old[[k not in key for k in zip(old.item, old.n_train)]], df], ignore_index=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def find_checkpoints(a, split, vision) -> dict:
    """품목별 체크포인트를 검증 점수 meta(scores_val*.meta.json)에서 찾고, 그 모델을 만들 때 쓴 분할의 그 품목 배정이
    지금 분할(--split-csv)과 한 장도 다르지 않은지 확인 (cashew: v1 = v2 배정). 이미지·점수는 안 봄."""
    found = {}
    for mp in sorted((vision / "scores").glob("scores_val*.meta.json")):
        meta = json.loads(mp.read_text(encoding="utf-8"))
        for item, info in meta.get("items", {}).items():
            if item in a.items:
                found.setdefault(item, []).append((mp.name, meta, info))
    out, cols = {}, ["image", "label", "split"]
    for item in a.items:
        if len(found.get(item, [])) != 1:
            raise SystemExit(f"[멈춤] {item} 체크포인트를 meta에서 정확히 1개 찾지 못함: {[f[0] for f in found.get(item, [])]}")
        name, meta, info = found[item][0]
        sp_path = vision / "splits" / meta["split_file"]
        old, old_sha = read_split_checked(sp_path)
        if old_sha != meta["split_sha256"]:
            raise SystemExit(f"[멈춤] {item}: {meta['split_file']} 해시가 {name}와 다름")
        a_ = old[old.item == item][cols].sort_values("image").reset_index(drop=True)
        b_ = split[split.item == item][cols].sort_values("image").reset_index(drop=True)
        if not a_.equals(b_):
            raise SystemExit(f"[멈춤] {item}: 모델을 만든 분할({meta['split_file']})과 지금 분할의 배정이 다름 → 데이터·평가 담당에게 확인")
        ckpt = Path(info["checkpoint"])
        if not ckpt.exists():
            raise SystemExit(f"[멈춤] {item} 체크포인트 파일이 없음: {ckpt}")
        out[item] = {"checkpoint": str(ckpt), "val_scores": name.replace(".meta.json", ".csv"),
                     "model_split": meta["split_file"], "image_size": info.get("image_size", 256),
                     "coreset_sampling_ratio": info.get("coreset_sampling_ratio", CFG["coreset_sampling_ratio"])}
        print(f"[확인] {item}: {ckpt} (검증 점수 {out[item]['val_scores']}, 분할 {meta['split_file']} 배정 = 지금 분할)")
    return out


def run_test(a, split, split_sha, root, vision, work):
    """1/3 최종 테스트 채점 (팀 약속: 3품목을 scores_test.csv 한 파일에).
    --final-eval 없이 돌리면 준비 점검만 함: 체크포인트·분할 배정 확인 (test 이미지는 열지도 않음)."""
    out = vision / "scores" / "scores_test.csv"
    if out.exists():
        raise SystemExit(f"[멈춤] {out}가 이미 있음. 테스트 점수는 한 번만 만들어요.")
    ckpts = find_checkpoints(a, split, vision)
    if not a.final_eval:
        print(f"\n[준비 점검 통과] {len(ckpts)}품목. 1/3에 데이터·평가 담당이 요청하면 같은 명령에 --final-eval을 붙여 한 번만 실행해요.")
        return
    import anomalib
    parts = []
    for item, c in ckpts.items():
        model = load_checkpoint(Path(c["checkpoint"]))   # 다시 학습하지 않음, config.json 설정 그대로
        df, _, _ = predict(new_engine(work), model, split, root, work, item, "test", keep_maps=False)
        parts.append(df)
    pd.concat(parts, ignore_index=True)[SCORE_COLUMNS].to_csv(out, index=False, encoding="utf-8-sig")
    meta = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "split_file": Path(a.split_csv).name,
            "split_sha256": split_sha, "items": ckpts, "anomalib": anomalib.__version__,
            "score": "원점수, 반올림 없음, 클수록 이상. 검증과 같은 체크포인트·같은 채점 경로(engine.predict)"}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[끝] {out} ({sum(len(x) for x in parts)}장) → 형식 점검(load_scores expected='test')만 하고 데이터·평가 담당에게 전달 (모델 담당은 결과를 보지 않음)")


def run_verify(a, split, split_sha, root, vision, work):
    """저장한 체크포인트 확인 (val만 씀, test는 안 건드림).
    1) 체크포인트를 다시 불러 val을 1/3 test와 같은 경로로 채점 → scores_val.csv와 같아야 함
    2) CPU 1장 처리 시간 (점수가 맞는 호출 방법으로). 다른 PC(노트북)에서도 돌릴 수 있음"""
    meta_path = vision / "scores" / f"{a.out_name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ref_all = pd.read_csv(vision / "scores" / f"{a.out_name}.csv", dtype={"image_id": str}, encoding="utf-8-sig")
    for item in a.items:
        ref = ref_all[ref_all.item == item].reset_index(drop=True)
        rc, model = reload_check(Path(meta["items"][item]["checkpoint"]), split, root, work, item, ref)
        ct = cpu_time(model, [root / i for i in ref.image_id], ref.score.tolist(), a.cpu_n)
        res = {**rc, **ct, "measured": datetime.now().strftime("%Y-%m-%d %H:%M")}
        meta["items"][item].setdefault("verify", []).append(res)
        print(f"\n=== {item} ===")
        print(f"1) 체크포인트 다시 불러오기: 점수 차이 최대 {rc['reload_engine_max_abs_diff']} → "
              f"{'OK (1/3 test 채점에 그대로 써도 됨)' if rc['reload_ok'] else '문제 있음 (Claude에게 출력 붙여넣기)'}")
        print(f"2) CPU {ct['cpu_ms_per_img_median']}ms/장 ({ct['cpu_name']}, {ct['cpu_count']}코어, "
              f"스레드 {ct['torch_threads']}) / 호출 방법 {ct['cpu_way']} / 점수 일치 {ct['matched']}")
        print("   방법별 점수 차이:", ct["cpu_way_score_diff"], "/ 입력 크기:", ct["input_shape"])
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def run_rescore(a, split, split_sha, root, vision, work):
    """저장한 체크포인트로 val만 다시 채점해서 점수를 반올림 없이 다시 저장 (다시 학습 안 함, test 안 건드림).
    예전 파일(소수 6자리 반올림)과 차이가 반올림 크기(5e-7)를 넘으면 저장하지 않고 멈춤."""
    scores_path = vision / "scores" / f"{a.out_name}.csv"
    meta_path = vision / "scores" / f"{a.out_name}.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("split_sha256") != split_sha:
        raise SystemExit(f"[멈춤] {a.out_name}.meta.json의 분할 해시가 --split-csv와 다름. 맞는 분할 파일을 주세요")
    old_all = pd.read_csv(scores_path, dtype={"image_id": str}, encoding="utf-8-sig")
    for item in a.items:
        ckpt = Path(meta["items"][item]["checkpoint"])
        df, _, _ = predict(new_engine(work), load_checkpoint(ckpt), split, root, work, item, "val", keep_maps=False)
        old = old_all[old_all.item == item].set_index("image_id").score
        d = float((df.set_index("image_id").score - old.reindex(df.image_id)).abs().max())
        print(f"[{item}] 예전 파일과 점수 차이 최대 {d:.2e} ({len(df)}장)")
        if not d <= 6e-7:
            raise SystemExit(f"[멈춤] {item} 차이가 반올림보다 큼 → 저장 안 함. 출력을 Claude에게 붙여넣기")
        merge_save(df, scores_path)
        meta["items"][item]["rescored"] = {"when": datetime.now().strftime("%Y-%m-%d %H:%M"),
                                           "max_diff_vs_rounded": d, "note": "같은 체크포인트로 val 다시 채점, 반올림 없이 저장"}
    meta["score_precision"] = "반올림 없음 (모델 float32 원값 그대로)"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[끝] {scores_path} 반올림 없이 다시 저장 → 자가 점검(load_scores) 후 공유")


def run_testmaps(a, split, split_sha, root, vision, work):
    """실패 분석용 테스트 맵 (12/11 팀 확인, 데이터·평가 담당 복귀 후 확인).
    - 고르는 이미지: scores_test.csv에서 불량(gt_label 1)인데 점수 < t_pass (놓친 불량). --image-ids로 직접 줄 수도 있음
    - 동결된 체크포인트로 그 이미지만 다시 계산해 맵을 그림. scores_test.csv·잠금 파일·검증 점수 파일은 쓰지 않음
    - 다시 계산한 점수가 scores_test.csv와 0.001보다 크게 다르면 그림도 저장하지 않고 멈춤 (그 이하는 저장, 차이는 목록에 적음)
    - 색 범위는 같은 품목 검증 맵과 같게 (검증 이미지로 범위만 계산)
    - 이 그림을 보고 모델·기준선을 고치지 않음 (실패 분석·보고서 전용)"""
    test_path = vision / "scores" / "scores_test.csv"
    if not test_path.exists():
        raise SystemExit(f"[멈춤] {test_path}가 없음")
    th = json.loads((vision / "eval" / a.thresholds).read_text(encoding="utf-8"))["items"]
    ts = pd.read_csv(test_path, encoding="utf-8-sig", float_precision="round_trip", dtype={"image_id": str})
    ckpts = find_checkpoints(a, split, vision)
    out_root = vision / "scores" / "maps_test"
    w = work / "testmaps"
    found = []
    for item, c in ckpts.items():
        t = ts[ts.item == item]
        pick = t[t.image_id.isin(a.image_ids)] if a.image_ids else t[(t.gt_label == 1) & (t.score < th[item]["t_pass"])]
        print(f"[{item}] 맵을 그릴 테스트 이미지 {len(pick)}장 ({'직접 지정' if a.image_ids else '놓친 불량 = 불량인데 합격선 미만'}, 기준선 {a.thresholds})")
        if pick.empty:
            continue
        model = load_checkpoint(Path(c["checkpoint"]))   # 다시 학습하지 않음
        shutil.rmtree(w / item, ignore_errors=True)
        val_sp = split[(split.item == item) & (split.split == "val")]
        _, vmaps, _ = predict(new_engine(w), model, val_sp, root, w, item, "val", keep_maps=True)
        vrange = map_range(vmaps)
        del vmaps
        sub = split[(split.item == item) & (split.split == "test") & split.image.isin(pick.image_id)]
        df, maps, _ = predict(new_engine(w), model, sub, root, w, item, "test", keep_maps=True)
        m = df.merge(pick[["image_id", "score"]], on="image_id", suffixes=("_now", "_file"))
        m["diff"] = (m.score_now - m.score_file).abs()
        d = float(m["diff"].max())
        print(f"[{item}] scores_test.csv와 점수 차이 최대 {d:.2e} ({len(m)}/{len(pick)}장)")
        if len(m) != len(pick) or not d <= 1e-3:   # GPU 계산 차이는 허용, 0.001 넘으면 멈춤 (12/11 팀 제안)
            raise SystemExit(f"[멈춤] {item} 점수가 scores_test.csv와 다름 → 그림 저장 안 함 (scores_test.csv는 그대로). 출력을 Claude에게 붙여넣기")
        save_maps(maps, root, out_root / item, vrange)
        found.append(m[["image_id", "item", "defect_type", "score_file", "score_now", "diff"]])
    if found:
        lst = pd.concat(found, ignore_index=True)
        out_root.mkdir(parents=True, exist_ok=True)
        lst.to_csv(out_root / "maps_test_list.csv", index=False, encoding="utf-8-sig")
        print(f"\n[끝] 맵 {len(lst)}장 → {out_root} (점수 파일·잠금 파일은 그대로)")


def main() -> int:
    ap = argparse.ArgumentParser(description="비전 ① PatchCore (VisA)")
    ap.add_argument("--mode", choices=["train", "exp", "curve", "test", "verify", "rescore", "testmaps"], default="train")
    ap.add_argument("--base", default="/content/drive/MyDrive/PlanCast", help="팀 드라이브 폴더 (비전/, datasets/visa_raw/)")
    ap.add_argument("--visa-root", default="", help="기본: {base}/datasets/visa_raw")
    ap.add_argument("--split-csv", default="", help="기본: {base}/비전/splits/visa_split_v1.csv")
    ap.add_argument("--items", nargs="+", default=["cashew"])
    ap.add_argument("--n-train", nargs="+", type=int, default=[20, 50, 100], help="curve 모드")
    ap.add_argument("--cpu-n", type=int, default=20, help="CPU 시간 잴 장수")
    ap.add_argument("--model-version", default="patchcore_v1")
    ap.add_argument("--out-name", default="scores_val",
                    help="점수·meta 파일 이름 (예: scores_val_v2). train·rescore용. test 모드는 쓰지 않음 (항상 scores/scores_test.csv)")
    ap.add_argument("--overwrite", action="store_true", help="이미 있는 품목 체크포인트를 다시 학습할 때만")
    ap.add_argument("--image-size", type=int, default=256, help="입력 크기 (기본 256 = 지금 확정 모델)")
    ap.add_argument("--coreset", type=float, default=CFG["coreset_sampling_ratio"], help="코어셋 비율 (기본 0.1)")
    ap.add_argument("--train-n", type=int, default=0, help="학습 정상 중 N장만 (0 = 전부). train·exp 모드")
    ap.add_argument("--tag", default="", help="exp 모드 실험 이름 (기본: s크기_n장수_c코어셋)")
    ap.add_argument("--work", default="/content/work")
    ap.add_argument("--final-eval", action="store_true", help="test 모드: 1/3 최종 평가 때만")
    ap.add_argument("--thresholds", default="thresholds_v3.json", help="testmaps 모드: 놓친 불량을 고를 기준선 (비전/eval/)")
    ap.add_argument("--image-ids", nargs="*", default=[], help="testmaps 모드: 맵을 그릴 테스트 image_id를 직접 지정")
    a = ap.parse_args()

    base = Path(a.base)
    vision = base / "비전"
    root = Path(a.visa_root) if a.visa_root else base / "datasets" / "visa_raw"
    a.split_csv = a.split_csv or str(vision / "splits" / "visa_split_v1.csv")
    split, split_sha = read_split_checked(Path(a.split_csv))
    if a.mode not in ("test", "testmaps"):  # 그 밖의 모드는 test 줄을 아예 버림 (실수로 채점할 수 없게)
        split = split[split.split != "test"].reset_index(drop=True)
    missing = [i for i in a.items if i not in set(split.item)]
    if missing:
        raise SystemExit(f"[멈춤] 분할 파일에 없는 품목: {missing}")
    {"train": run_train, "exp": run_exp, "curve": run_curve, "test": run_test, "verify": run_verify, "rescore": run_rescore,
     "testmaps": run_testmaps}[a.mode](
        a, split, split_sha, root, vision, Path(a.work))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
