# -*- coding: utf-8 -*-
"""데이터 넣기 (12/16): 새 MES 엑셀, 검색량(네이버 데이터랩), 공휴일 표를 받아 앱·모델이 읽는 표를 다시 만든다.

- 원래 파일(말달리자/전처리, 외부데이터, 제공데이터셋)은 건드리지 않는다.
- 받은 데이터를 합친 원본은 data/source/, 다시 만든 표는 data/live/ 아래에 말달리자 폴더와 같은 모양으로 둔다.
    data/live/전처리/plan_result_daily.csv, plan_result_workorder.csv, features_weekly.csv, item_flags.csv, group_map.csv
    data/live/외부데이터/정리본/ext_merged_weekly.csv
    data/live/제공데이터셋/MES_2026-06_10.xlsx (합친 MES), 완제품_포장재_대응표.csv, item_info_*.csv
- data/live/가 있으면 앱·모델이 그쪽을 읽는다 (core.data_root()). 없으면 원래 파일.
- 전처리는 팀 코드(전처리/join_plan_result.py, make_workorder_table.py, make_features.py)를 그대로 불러서
  기간(END)과 읽는 위치만 바꿔 돌린다. 규칙(이상치 수정, 실적 날짜 = 작업지시 계획 날짜, 피처)은 팀 코드 그대로.
- 받는 파일
    MES 엑셀: '생산계획…'·'생산결과…' 시트가 있는 엑셀 (품목정보·원료 시트는 있으면 같이). 파일에 든 기간의 줄을 새 것으로 바꿈
    검색량: 네이버 데이터랩 '일간' 엑셀 (냉면·쫄면·떡볶이·수제비·떡국). 데이터랩은 받은 기간 안에서 최댓값을 100으로
            다시 맞추기 때문에 5/25 이전부터 지금까지 한 번에 받은 파일만 받고, 검색량 전체를 그 파일로 바꿈
    공휴일 표: date(또는 날짜)와 holiday_name(또는 공휴일명) 칸이 있는 CSV/엑셀. 날짜별로 더하거나 바꿈
"""
from __future__ import annotations

import base64
import importlib
import json
import shutil
import sys
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                         # 말달리자 폴더
DATA_DIR = HERE / "data"
LIVE = DATA_DIR / "live"
SOURCE = DATA_DIR / "source"
PENDING = DATA_DIR / "uploads"
BACKUP = DATA_DIR / "live_backup"

ORIG_MES = ROOT / "제공데이터셋" / "MES_2026-06_10.xlsx"
ORIG_SEARCH = ROOT / "외부데이터" / "정리본" / "ext_search.csv"
ORIG_CAL = ROOT / "외부데이터" / "정리본" / "달력_공휴일_가동.csv"
ORIG_EXT = ROOT / "외부데이터" / "정리본" / "ext_merged_weekly.csv"
PREP = ROOT / "전처리"

SHEETS = {"plan": "생산계획(daily_production_plan)", "result": "생산결과(prod_result_order)",
          "purchase": "원료(purchase_info)", "info": "품목정보(item_info)"}
KEYWORDS = {"냉면": "search_naengmyeon", "쫄면": "search_jjolmyeon", "떡볶이": "search_tteokbokki",
            "수제비": "search_sujebi", "떡국": "search_tteokguk"}
FIRST_DAY = pd.Timestamp("2026-06-01")            # 분석 시작 (팀 규칙)
SEARCH_NEED_FROM = pd.Timestamp("2026-05-25")     # 6/1 주 피처는 5/25 주 검색량(지난주 값)을 씀
MES_FILE_NAME = ORIG_MES.name                     # 팀 코드가 이 이름으로 읽음


class UploadError(Exception):
    """화면에 그대로 보여 줄 오류 (보고서체)."""


# --------------------------------------------------------------------------- 지금 쓰는 데이터
def is_live() -> bool:
    return (LIVE / "전처리" / "plan_result_daily.csv").exists()


def data_root() -> Path:
    """앱·모델이 읽을 말달리자 폴더 모양의 위치: 데이터를 넣었으면 data/live, 아니면 원래 말달리자 폴더."""
    return LIVE if is_live() else ROOT


def _read_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def history() -> list:
    return _read_json(SOURCE / "history.json", [])


def holidays() -> pd.DataFrame:
    """공휴일 표 (date, holiday_name). 넣은 것이 없으면 원래 달력 파일."""
    f = SOURCE / "holidays.csv"
    if f.exists():
        h = pd.read_csv(f, encoding="utf-8-sig", parse_dates=["date"])
    else:
        c = pd.read_csv(ORIG_CAL, encoding="utf-8-sig", parse_dates=["date"])
        h = c[c["공휴일"].astype(bool)].rename(columns={"공휴일명": "holiday_name"})[["date", "holiday_name"]]
    return h.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- 원본 (합친 것)
def _load_mes_master() -> dict:
    src = SOURCE / MES_FILE_NAME if (SOURCE / MES_FILE_NAME).exists() else ORIG_MES
    x = pd.read_excel(src, sheet_name=None, dtype=str)
    out = {}
    for k, name in SHEETS.items():
        out[k] = x.get(name, pd.DataFrame())
    return out


def _clean_sheet(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    need = {"plan": ["workorder_cd", "item_cd", "reg_dtm", "actual_qty"], "result": ["workorder_cd", "item_cd", "reg_dtm", "actual_qty"],
            "purchase": ["item_cd", "reg_dtm", "actual_qty"], "info": ["item_cd", "item_gb_name", "item_name", "type"]}[kind]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise UploadError(f"'{SHEETS[kind]}' 시트에 없는 칸: {', '.join(miss)}")
    d = df[need].copy()
    for c in need:
        d[c] = d[c].astype(str).str.strip()
    if "actual_qty" in d:
        d["actual_qty"] = pd.to_numeric(d["actual_qty"], errors="coerce")
        d = d.dropna(subset=["actual_qty"])
    if "reg_dtm" in d:
        t = pd.to_datetime(d["reg_dtm"], errors="coerce")
        d = d[t.notna()].copy()
        d["reg_dtm"] = t[t.notna()].dt.strftime("%Y-%m-%d %H:%M:%S")
    return d


def _period(df: pd.DataFrame):
    t = pd.to_datetime(df["reg_dtm"]).dt.normalize()
    return t.min(), t.max()


def _merge_period(old: pd.DataFrame, new: pd.DataFrame) -> tuple:
    """새 파일에 든 기간(처음 날 ~ 마지막 날)의 기존 줄을 지우고 새 줄을 넣음. (합친 표, 바뀐 기존 줄 수)"""
    if new.empty:
        return old, 0
    lo, hi = _period(new)
    if old.empty:
        return new.copy(), 0
    od = pd.to_datetime(old["reg_dtm"]).dt.normalize()
    drop = (od >= lo) & (od <= hi)
    merged = pd.concat([old[~drop], new], ignore_index=True).sort_values("reg_dtm", kind="stable").reset_index(drop=True)
    return merged, int(drop.sum())


# --------------------------------------------------------------------------- 이상값 알림
BIG_TIMES = 3        # 하루 수량이 그 품목의 이전 하루 최대보다 이 배수를 넘으면 알림
BIG_MIN_DAYS = 5     # 이전 기록이 이만큼은 있어야 비교 (새 품목은 비교할 값이 없음)


def find_odd(new: dict, old: dict) -> list:
    """새 MES 파일에서 평소보다 너무 큰 하루 수량과 0보다 작은 수량을 찾음. 막지 않고 알려 주기만 함.
    제공 데이터로 재 보면 3배 기준에서 실제 입력 실수 2건(팀 전처리 FIXES)이 모두 걸리고, 그 밖에는 계획 2건만 걸림.
    팀 전처리가 이미 고쳐 쓰는 값은 고친 값으로 보고 비교."""
    jpr = _import_team()[0]
    info = pd.concat([v["info"] for v in (new, old) if len(v.get("info", []))])
    names = dict(zip(info["item_cd"], info["item_name"]))
    out = []
    for k, label in (("plan", "계획"), ("result", "실적")):
        nw = new.get(k)
        if nw is None or not len(nw):
            continue
        both = _merge_period(old.get(k, pd.DataFrame()), nw)[0].copy()
        both["day"] = pd.to_datetime(both["reg_dtm"]).dt.normalize()
        if k == "result":
            for cd, d, before, after in jpr.FIXES:
                both.loc[(both["item_cd"] == cd) & (both["day"] == d) & (both["actual_qty"] == before), "actual_qty"] = after
        lo, hi = _period(nw)
        inside = both["day"].between(lo, hi)
        for r in both[inside & (both["actual_qty"] < 0)].itertuples():
            out.append({"kind": label, "item": names.get(r.item_cd, r.item_cd), "code": r.item_cd, "date": f"{r.day:%m.%d}",
                        "qty": int(round(r.actual_qty)), "max": None, "times": None})
        s = both.groupby(["item_cd", "day"])["actual_qty"].sum()
        s = s[s > 0].reset_index()
        g = s.groupby("item_cd")["actual_qty"]
        s["before"] = g.transform(lambda x: x.cummax().shift())
        s["n"] = g.cumcount()
        big = s[s["day"].between(lo, hi) & (s["n"] >= BIG_MIN_DAYS) & (s["actual_qty"] > BIG_TIMES * s["before"])]
        for r in big.itertuples():
            out.append({"kind": label, "item": names.get(r.item_cd, r.item_cd), "code": r.item_cd, "date": f"{r.day:%m.%d}",
                        "qty": int(round(r.actual_qty)), "max": int(round(r.before)), "times": round(r.actual_qty / r.before, 1)})
    return sorted(out, key=lambda o: -(o["times"] or 9999))


# --------------------------------------------------------------------------- 파일 알아보기
def _f(d) -> str:
    return f"{d:%Y.%m.%d}"


def _parse_mes(xl: dict) -> dict:
    names = list(xl)
    pick = {}
    for k, full in SHEETS.items():
        head = full.split("(")[0]
        hit = [n for n in names if n == full or n.startswith(head)]
        if hit:
            pick[k] = _clean_sheet(xl[hit[0]], k)
    return pick


def _parse_search(raw: pd.DataFrame) -> pd.DataFrame:
    col0 = raw.iloc[:, 0].astype(str).str.strip()
    per = raw[col0 == "기간"]
    if len(per) and "주간" in str(per.iloc[0, 1]) or len(per) and "월간" in str(per.iloc[0, 1]):
        raise UploadError("데이터랩 '일간'으로 받은 파일 필요 (지금 파일은 " + str(per.iloc[0, 1]).split(":")[0].strip() + ")")
    hrow = col0[col0 == "날짜"].index
    if not len(hrow):
        raise UploadError("데이터랩 파일에서 '날짜' 줄을 찾지 못함")
    h = raw.index.get_loc(hrow[0])
    header = raw.iloc[h].tolist()
    data = raw.iloc[h + 1:]
    parts = []
    for i in range(0, len(header) - 1, 2):
        kw = str(header[i + 1]).strip()
        if kw in KEYWORDS:
            parts.append(pd.DataFrame({"date": pd.to_datetime(data.iloc[:, i], errors="coerce"), "keyword": kw,
                                       "index": pd.to_numeric(data.iloc[:, i + 1], errors="coerce")}))
    got = {p["keyword"].iloc[0] for p in parts if len(p)}
    miss = [k for k in KEYWORDS if k not in got]
    if miss:
        raise UploadError(f"데이터랩 파일에 없는 검색어: {', '.join(miss)} (냉면·쫄면·떡볶이·수제비·떡국 다섯 개를 한 번에 받은 파일 필요)")
    s = pd.concat(parts, ignore_index=True).dropna(subset=["date", "index"])
    if s["date"].min() > SEARCH_NEED_FROM:
        raise UploadError(f"검색량은 {_f(SEARCH_NEED_FROM)} 이전부터 지금까지 한 번에 받은 파일 필요 "
                          f"(지금 파일 {_f(s['date'].min())}부터). 데이터랩은 받은 기간 안에서 최댓값을 100으로 다시 맞춰서 기간을 이어 붙이면 숫자 기준이 달라짐")
    return s.sort_values(["keyword", "date"]).reset_index(drop=True)


def _parse_holiday(df: pd.DataFrame) -> pd.DataFrame:
    cols = {str(c).strip(): c for c in df.columns}
    dc = next((cols[c] for c in ("date", "날짜", "일자") if c in cols), None)
    nc = next((cols[c] for c in ("holiday_name", "공휴일명", "이름", "휴일명") if c in cols), None)
    if dc is None or nc is None:
        raise UploadError("공휴일 표에는 date(또는 날짜)·holiday_name(또는 공휴일명) 칸 필요")
    h = pd.DataFrame({"date": pd.to_datetime(df[dc], errors="coerce"), "holiday_name": df[nc].astype(str).str.strip()})
    h = h.dropna(subset=["date"])
    h = h[h["holiday_name"].ne("") & h["holiday_name"].ne("nan")]
    if h.empty:
        raise UploadError("공휴일 표에 날짜·이름이 있는 줄 없음")
    return h


def detect(name: str, raw: bytes) -> dict:
    """올린 파일이 무엇인지 알아보고 요약을 돌려줌. 맞지 않으면 UploadError."""
    low = name.lower()
    if low.endswith((".xlsx", ".xlsm")):
        try:
            xl = pd.read_excel(BytesIO(raw), sheet_name=None, dtype=str, header=0)
        except Exception as e:  # noqa: BLE001
            raise UploadError(f"엑셀을 열지 못함 ({type(e).__name__})") from e
        if any(n.startswith("생산계획") for n in xl) and any(n.startswith("생산결과") for n in xl):
            m = _parse_mes(xl)
            lines = []
            for k, label in (("plan", "생산계획"), ("result", "생산결과"), ("purchase", "원료")):
                if k in m and len(m[k]):
                    lo, hi = _period(m[k])
                    lines.append(f"{label} {_f(lo)} ~ {_f(hi)}, {len(m[k]):,}줄")
            if "info" in m:
                lines.append(f"품목정보 {len(m['info']):,}개")
            if not len(m.get("plan", [])) and not len(m.get("result", [])):
                raise UploadError("생산계획·생산결과 시트에 날짜가 있는 줄 없음")
            old = {k: (_clean_sheet(v, k) if len(v) else v) for k, v in _load_mes_master().items()}
            return {"kind": "mes", "label": "MES 생산 데이터", "lines": lines, "odd": find_odd(m, old)}
        first = next(iter(xl.values()))
        rawdf = pd.read_excel(BytesIO(raw), sheet_name=0, header=None, dtype=str)
        if len(rawdf) and str(rawdf.iloc[0, 0]).strip() == "url" and "datalab" in str(rawdf.iloc[0, 1]):
            s = _parse_search(rawdf)
            return {"kind": "search", "label": "검색량 (네이버 데이터랩)",
                    "lines": [f"{_f(s['date'].min())} ~ {_f(s['date'].max())}, 검색어 {s['keyword'].nunique()}개",
                              "검색량 전체를 이 파일로 바꿈 (데이터랩은 받을 때마다 숫자 기준이 달라짐)"]}
        h = _parse_holiday(first)
        return {"kind": "holiday", "label": "공휴일 표", "lines": [f"{_f(h['date'].min())} ~ {_f(h['date'].max())}, 공휴일 {len(h)}일"]}
    if low.endswith(".csv"):
        for enc in ("utf-8-sig", "cp949"):
            try:
                df = pd.read_csv(BytesIO(raw), encoding=enc, dtype=str)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise UploadError("CSV 글자 형식을 읽지 못함 (utf-8 또는 cp949 필요)")
        h = _parse_holiday(df)
        return {"kind": "holiday", "label": "공휴일 표", "lines": [f"{_f(h['date'].min())} ~ {_f(h['date'].max())}, 공휴일 {len(h)}일"]}
    raise UploadError("엑셀(.xlsx) 또는 CSV 파일만 가능")


def stage(name: str, b64: str) -> dict:
    """올린 파일을 data/uploads/에 잠시 두고 무엇인지 알려 줌 (아직 반영 안 함)."""
    try:
        raw = base64.b64decode(b64.split(",")[-1])
    except Exception as e:  # noqa: BLE001
        raise UploadError("파일을 읽지 못함") from e
    if len(raw) > 30 * 1024 * 1024:
        raise UploadError("파일이 너무 큼 (30MB까지)")
    info = detect(name, raw)
    PENDING.mkdir(parents=True, exist_ok=True)
    for old in PENDING.glob("*"):
        old.unlink()
    pid = uuid.uuid4().hex[:12]
    ext = Path(name).suffix.lower()
    (PENDING / f"{pid}{ext}").write_bytes(raw)
    (PENDING / f"{pid}.json").write_text(json.dumps({"name": name, "ext": ext, **info}, ensure_ascii=False), encoding="utf-8")
    return {"id": pid, "name": name, **info}


# --------------------------------------------------------------------------- 반영
def _seed_sources() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    if not (SOURCE / MES_FILE_NAME).exists():
        shutil.copy2(ORIG_MES, SOURCE / MES_FILE_NAME)
    if not (SOURCE / "search_daily.csv").exists():
        shutil.copy2(ORIG_SEARCH, SOURCE / "search_daily.csv")
    if not (SOURCE / "holidays.csv").exists():
        h = holidays()
        h["date"] = h["date"].dt.strftime("%Y-%m-%d")
        h.to_csv(SOURCE / "holidays.csv", index=False, encoding="utf-8-sig")


def _write_mes(m: dict, path: Path) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for k, name in SHEETS.items():
            m.get(k, pd.DataFrame()).to_excel(w, sheet_name=name, index=False)


def apply(pid: str) -> dict:
    meta = _read_json(PENDING / f"{pid}.json", None)
    if not meta:
        raise UploadError("올린 파일을 찾지 못함. 다시 올려 주세요")
    raw = (PENDING / f"{pid}{meta['ext']}").read_bytes()
    _seed_sources()
    notes = []
    if meta["kind"] == "mes":
        new = _parse_mes(pd.read_excel(BytesIO(raw), sheet_name=None, dtype=str))
        old = {k: (_clean_sheet(v, k) if len(v) else v) for k, v in _load_mes_master().items()}
        merged = dict(old)
        for k, label in (("plan", "생산계획"), ("result", "생산결과"), ("purchase", "원료")):
            if k in new and len(new[k]):
                merged[k], n_old = _merge_period(old.get(k, pd.DataFrame()), new[k])
                notes.append(f"{label}: 새 {len(new[k]):,}줄" + (f" (같은 기간 기존 {n_old:,}줄 바꿈)" if n_old else ""))
        if "info" in new and len(new["info"]):
            merged["info"] = pd.concat([new["info"], old["info"]]).drop_duplicates("item_cd").reset_index(drop=True)
            n_new = len(set(new["info"]["item_cd"]) - set(old["info"]["item_cd"]))
            if n_new:
                notes.append(f"새 품목 {n_new}개")
        if meta.get("odd"):
            notes.append(f"[주의] 평소와 다른 수량 {len(meta['odd'])}건 확인 후 반영")
        miss = set(pd.concat([merged["plan"]["item_cd"], merged["result"]["item_cd"]])) - set(merged["info"]["item_cd"])
        if miss:
            notes.append(f"[주의] 품목정보에 없는 품목 {len(miss)}개 → 분류·이름 없이 계산됨 (품목정보 시트가 든 MES 파일 필요)")
        tmp = SOURCE / f"_new_{MES_FILE_NAME}"
        _write_mes(merged, tmp)
        candidate = {"mes": tmp}
    elif meta["kind"] == "search":
        rawdf = pd.read_excel(BytesIO(raw), sheet_name=0, header=None, dtype=str)
        s = _parse_search(rawdf)
        s["date"] = s["date"].dt.strftime("%Y-%m-%d")
        tmp = SOURCE / "_new_search_daily.csv"
        s.to_csv(tmp, index=False, encoding="utf-8-sig")
        notes.append(f"검색량 {s['date'].min()} ~ {s['date'].max()}로 바꿈")
        candidate = {"search": tmp}
    else:
        if meta["ext"] == ".csv":
            for enc in ("utf-8-sig", "cp949"):
                try:
                    df = pd.read_csv(BytesIO(raw), encoding=enc, dtype=str)
                    break
                except UnicodeDecodeError:
                    continue
        else:
            df = pd.read_excel(BytesIO(raw), sheet_name=0, dtype=str)
        h = _parse_holiday(df)
        old = holidays()
        merged = pd.concat([h, old[~old["date"].isin(h["date"])]]).sort_values("date")
        merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
        tmp = SOURCE / "_new_holidays.csv"
        merged.to_csv(tmp, index=False, encoding="utf-8-sig")
        notes.append(f"공휴일 {len(h)}일 넣음")
        candidate = {"holiday": tmp}

    summary = rebuild(candidate)          # 실패하면 예외 → 원본·live 그대로
    for kind, tmp in candidate.items():   # 성공했을 때만 원본을 바꿈
        dest = {"mes": SOURCE / MES_FILE_NAME, "search": SOURCE / "search_daily.csv", "holiday": SOURCE / "holidays.csv"}[kind]
        shutil.move(str(tmp), str(dest))
    rec = {"at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "name": meta["name"], "label": meta["label"],
           "notes": notes + summary["notes"], "data_end": summary["data_end"], "base_week": summary["base_week"]}
    hist = history()
    hist.insert(0, rec)
    (SOURCE / "history.json").write_text(json.dumps(hist[:50], ensure_ascii=False, indent=1), encoding="utf-8")
    for f in PENDING.glob(f"{pid}*"):
        f.unlink()
    return rec


def _analysis_end(data_end: pd.Timestamp, hol: pd.DataFrame | None = None) -> pd.Timestamp:
    """분석 끝 = 다 찬 마지막 주의 일요일. 공장은 월~토라 마지막 기록 뒤 그 주 남은 월~토가 모두 공휴일이면(예: 추석)
    그 주까지, 아니면 그 전 주까지 (덜 찬 주가 예측에 섞이지 않게)."""
    sunday = data_end + pd.Timedelta(days=6 - data_end.day_of_week)
    rest = pd.date_range(data_end + pd.Timedelta(days=1), sunday - pd.Timedelta(days=1))   # 남은 월~토
    off = set(hol["date"]) if hol is not None else set()
    return sunday if all(d in off for d in rest) else sunday - pd.Timedelta(weeks=1)


def _import_team():
    if str(PREP) not in sys.path:
        sys.path.insert(0, str(PREP))
    jpr = importlib.import_module("join_plan_result")
    mwt = importlib.import_module("make_workorder_table")
    mf = importlib.import_module("make_features")
    return jpr, mwt, mf


def _ext_weekly(root: Path, mes_path: Path, search_path: Path, hol: pd.DataFrame, end: pd.Timestamp) -> tuple:
    """ext_merged_weekly.csv: 원래 표의 날씨 등 칸은 그대로 두고, 검색량·공휴일 수·공장 쉰 날 수를 다시 계산.
    공장 쉰 날 = 월~토 중 생산계획·생산결과 줄이 하나도 없는 날 (원래 달력 파일 MES_가동과 같은 규칙)."""
    orig = pd.read_csv(ORIG_EXT, encoding="utf-8-sig", parse_dates=["week_start"])
    first = orig["week_start"].min()
    weeks = pd.date_range(first, end - pd.Timedelta(days=6), freq="7D")
    w = pd.DataFrame({"week_start": weeks}).merge(orig, on="week_start", how="left")

    days = pd.DataFrame({"date": pd.date_range(first, end)})
    days["week_start"] = days["date"] - pd.to_timedelta(days["date"].dt.day_of_week, unit="D")
    x = pd.read_excel(mes_path, sheet_name=[SHEETS["plan"], SHEETS["result"]], dtype=str)
    run = pd.concat([pd.to_datetime(v["reg_dtm"]).dt.normalize() for v in x.values()]).value_counts()
    days["running"] = days["date"].map(run).fillna(0) > 0
    days["is_holiday"] = days["date"].isin(hol["date"]).astype(int)
    known = days["date"] >= FIRST_DAY                       # 달력은 6/1부터 (그 전 주는 원래 표처럼 빈칸)
    ms = days[(days["date"].dt.day_of_week < 6) & known]
    off = (~ms["running"]).groupby(ms["week_start"]).sum()
    holi = days[known].groupby("week_start")["is_holiday"].sum()
    w["n_factory_off"] = w["week_start"].map(off).astype(float)
    w["n_holiday"] = w["week_start"].map(holi).astype(float)

    s = pd.read_csv(search_path, encoding="utf-8-sig", parse_dates=["date"])
    s = s.pivot_table(index="date", columns="keyword", values="index").rename(columns=KEYWORDS)
    s["week_start"] = s.index - pd.to_timedelta(s.index.day_of_week, unit="D")
    sw = s.groupby("week_start")[list(KEYWORDS.values())].mean().round(2)
    for c in KEYWORDS.values():
        w[c] = w["week_start"].map(sw[c]) if c in sw else float("nan")
    notes = []
    last_search = sw.index.max() if len(sw) else None
    if last_search is not None and last_search < weeks.max():
        notes.append(f"[주의] 검색량이 {last_search:%m.%d} 주까지만 있어서 그 뒤 주는 마지막 값으로 채움 (데이터랩 파일을 새로 받아 넣으면 정확해짐)")
    w["week_start"] = w["week_start"].dt.strftime("%Y-%m-%d")
    out = root / "외부데이터" / "정리본"
    out.mkdir(parents=True, exist_ok=True)
    w.to_csv(out / "ext_merged_weekly.csv", index=False, encoding="utf-8-sig")
    return w, notes


def rebuild(candidate: dict | None = None) -> dict:
    """data/source(+ 새로 넣을 후보)로 data/live를 다시 만든다. 다 만든 뒤에 바꿔 끼워서, 중간에 실패해도 지금 화면은 그대로."""
    candidate = candidate or {}
    _seed_sources()
    mes_src = candidate.get("mes", SOURCE / MES_FILE_NAME)
    search_src = candidate.get("search", SOURCE / "search_daily.csv")
    hol_src = candidate.get("holiday", SOURCE / "holidays.csv")
    hol = pd.read_csv(hol_src, encoding="utf-8-sig", parse_dates=["date"])

    tmp = DATA_DIR / "_live_new"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "전처리").mkdir(parents=True)
    (tmp / "제공데이터셋").mkdir(parents=True)
    shutil.copy2(mes_src, tmp / "제공데이터셋" / MES_FILE_NAME)
    for f in ("완제품_포장재_대응표.csv",):
        shutil.copy2(ROOT / "제공데이터셋" / f, tmp / "제공데이터셋" / f)
    shutil.copy2(PREP / "group_map.csv", tmp / "전처리" / "group_map.csv")

    x = pd.read_excel(tmp / "제공데이터셋" / MES_FILE_NAME, sheet_name=[SHEETS["plan"], SHEETS["result"]], dtype=str)
    data_end = max(pd.to_datetime(v["reg_dtm"]).max() for v in x.values()).normalize()
    end = _analysis_end(data_end, hol)
    if end < FIRST_DAY + pd.Timedelta(weeks=8):
        raise UploadError("데이터가 너무 짧음 (6/1부터 8주 넘게 필요)")
    notes = []
    if end < data_end:
        notes.append(f"마지막 주({data_end - pd.Timedelta(days=data_end.day_of_week):%m.%d} 주)는 토요일까지 기록이 없어 덜 찬 주라 예측에 안 씀 (다음에 넣으면 반영)")

    jpr, mwt, mf = _import_team()
    keep = {m: {k: getattr(m, k) for k in ("END", "HERE", "ROOT", "load_mes") if hasattr(m, k)} for m in (jpr, mwt, mf)}
    orig_load_mes = jpr.load_mes
    try:
        mes_path = tmp / "제공데이터셋" / MES_FILE_NAME
        loader = lambda path=None: orig_load_mes(mes_path)  # noqa: E731
        jpr.load_mes = loader
        mwt.load_mes = loader
        jpr.END = mwt.END = f"{end:%Y-%m-%d}"
        mf.END = end
        mf.HERE = tmp / "전처리"
        mf.ROOT = tmp

        daily = jpr.build()
        daily.to_csv(tmp / "전처리" / "plan_result_daily.csv", index=False, encoding="utf-8-sig")
        wo = mwt.build()
        wo.to_csv(tmp / "전처리" / "plan_result_workorder.csv", index=False, encoding="utf-8-sig")
        _, ext_notes = _ext_weekly(tmp, mes_path, search_src, hol, end)
        notes += ext_notes
        d = mf.load_daily()
        items = d.sort_values("date").groupby("item_cd", as_index=False).last()[["item_cd", "item_name", "group"]]
        feat = mf.build_features(d, items)
        flags = mf.build_flags(d, items)
        feat.to_csv(tmp / "전처리" / "features_weekly.csv", index=False, encoding="utf-8-sig")
        flags.to_csv(tmp / "전처리" / "item_flags.csv", index=False, encoding="utf-8-sig")
    finally:
        for m, kv in keep.items():
            for k, v in kv.items():
                setattr(m, k, v)

    gm = pd.read_csv(PREP / "group_map.csv", encoding="utf-8-sig")
    unknown = sorted(set(daily.loc[daily["type"] == "FERT", "item_gb_name"].dropna()) - set(gm["item_gb_name"]))
    if unknown:
        notes.append(f"[주의] 분류표(group_map)에 없는 품목 구분 {len(unknown)}개 → '기타' ({', '.join(unknown[:5])})")
    base_week = end + pd.Timedelta(days=1)
    meta = {"data_end": f"{data_end:%Y-%m-%d}", "analysis_end": f"{end:%Y-%m-%d}", "base_week": f"{base_week:%Y-%m-%d}",
            "built_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "weeks": int(feat["week_start"].nunique())}
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    if LIVE.exists():                     # 바꿔 끼우기 (예전 것은 백업, 최근 3개만)
        BACKUP.mkdir(parents=True, exist_ok=True)
        LIVE.rename(BACKUP / pd.Timestamp.now().strftime("%Y%m%d_%H%M%S"))
        for old in sorted(BACKUP.iterdir())[:-3]:
            shutil.rmtree(old, ignore_errors=True)
    tmp.rename(LIVE)
    return {**meta, "notes": notes}


def meta() -> dict:
    return _read_json(LIVE / "meta.json", {}) if is_live() else {}


def reset() -> dict:
    """원래 데이터(말달리자 폴더의 파일)로 되돌리기. 넣은 데이터는 지우지 않고 백업으로 옮김."""
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    keep = DATA_DIR / "reset_backup" / stamp          # 자동 정리(최근 3개)하는 live_backup과 따로 둠
    keep.mkdir(parents=True, exist_ok=True)
    moved = False
    for d, name in ((LIVE, "live"), (SOURCE, "source")):
        if d.exists():
            d.rename(keep / name)
            moved = True
    return {"ok": True, "moved": moved}
