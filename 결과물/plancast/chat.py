# -*- coding: utf-8 -*-
"""규칙 기반 챗봇 (12/4, 팀 문서 소프트웨어대전 '내일 할 것' 계획대로).

- 바깥 AI(API)를 쓰지 않음: 인터넷·키·설치 필요 없음, 회사 데이터가 밖으로 안 나감
- 질문에서 기간·대상·묻는 것을 찾아 → 앱이 이미 쓰는 데이터로 계산 → 정해진 문장 틀에 숫자를 넣어 답함
- 숫자는 계산에서만, "이유"는 단정하지 않고 "데이터로 보이는 이유", 모든 답에 기준을 붙임
- 기준 주 = 데이터 마지막 다음 주 (원래 데이터면 10/12 주 → "지난주" = 10/5 주, "지난달" = 9월, "이번 달" = 10월(10/10까지)).
  12/16부터 화면에서 새 데이터를 넣으면 기준 주가 따라 바뀜
- 질문 기록은 저장하지 않음
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import pandas as pd

import core

# 품목 이름 앞에 붙는 회사 이름은 빼고 찾음 (회사 이름은 공개하지 않는 private_rules.json의 "brand"에 둠)
_RULES_FILE = core.ROOT / "전처리" / "private_rules.json"
BRAND = json.loads(_RULES_FILE.read_text(encoding="utf-8")).get("brand", "") if _RULES_FILE.exists() else ""

GROUPS = ["면류", "냉쫄면류", "떡볶이", "수제비", "떡류", "떡국떡"]
GROUP_ALIAS = {"냉쫄면류": "냉쫄면류", "냉쫄면": "냉쫄면류", "떡국떡": "떡국떡", "떡볶이": "떡볶이", "수제비": "수제비",
               "떡류": "떡류", "면류": "면류"}
KEYWORD = {"면류": "냉면", "냉쫄면류": "쫄면", "떡볶이": "떡볶이", "수제비": "수제비", "떡국떡": "떡국"}   # 그 분류에 맞는 검색어 (떡류는 없음)
BASIS = "완제품, 제공 데이터 기준"
EXAMPLES = ["지난달 생산이 줄어든 이유가 뭐야?", "예측 얼마나 맞아?", "지난주 생산 얼마나 늘었어?", "이번 주 떡볶이 얼마나 만들어?",
            "계획보다 많이 만든 품목은?", "냉면1kg 요즘 왜 안 만들어?", "뭐 물어볼 수 있어?"]


def _fmt(x) -> str:
    return f"{int(round(float(x))):,}"


def _pct(a, b):
    return None if not b else (a / b - 1) * 100


def _pct_txt(v) -> str:
    return "-" if v is None else f"{'+' if v >= 0 else '−'}{abs(v):.0f}%"


def _norm(s: str) -> str:
    return re.sub(r"[\s()·\-_/]", "", str(s)).replace(BRAND, "").lower()


# ---------- 데이터 ----------
def _daily() -> pd.DataFrame:
    return core.fert()


@lru_cache
def _search_by_week() -> pd.DataFrame:
    """분류 × 주 검색 지수. 파일 값은 '1주 전' 값이라 다음 주 줄의 값을 그 주 값으로 씀."""
    if not core.FEATURES.exists():
        return pd.DataFrame()
    f = pd.read_csv(core.FEATURES, encoding="utf-8-sig", parse_dates=["week_start"])
    f = f[f["level"] == "group"][["key", "week_start", "search_match_lag1"]].copy()
    f["week_start"] = f["week_start"] - pd.Timedelta(days=7)
    return f.dropna()


@lru_cache
def _items() -> list:
    d = _daily().drop_duplicates("item_cd")
    out = [(str(r.item_cd), str(r.item_name), _norm(r.item_name), str(r.group)) for r in d.itertuples()]
    return sorted(out, key=lambda x: -len(x[2]))


# ---------- 질문 읽기 ----------
def _period(q: str):
    """(시작, 끝, 이름, 비교 시작, 비교 끝, 비교 이름). 기준 주 = 데이터 마지막 다음 주 (데이터를 넣으면 바뀜), 데이터 끝 이후는 잘라냄."""
    data_end = _daily()["date"].max()
    base = core.next_week()
    last_w = base - pd.Timedelta(weeks=1)

    def week(s, name):
        e = s + pd.Timedelta(days=5)
        ps = s - pd.Timedelta(weeks=1)
        return s, min(e, data_end), name, ps, ps + pd.Timedelta(days=5), f"그 전 주({ps:%m.%d} 주)"

    def mstart(m):   # 12/16: 데이터가 해를 넘겨도 맞게 (데이터 마지막 달보다 큰 달은 작년)
        return pd.Timestamp(data_end.year if m <= data_end.month else data_end.year - 1, m, 1)

    def month(m, name):
        s = mstart(m)
        e = s + pd.offsets.MonthEnd(0)
        if e > data_end:   # 덜 찬 달은 같은 날수끼리 비교
            n = (data_end - s).days
            ps = s - pd.offsets.MonthBegin(1)
            return s, data_end, f"{name}({s:%m.%d}~{data_end:%m.%d})", ps, ps + pd.Timedelta(days=n), f"{ps.month}월 같은 기간({ps:%m.%d}~{ps + pd.Timedelta(days=n):%m.%d})"
        ps = s - pd.offsets.MonthBegin(1)
        return s, e, name, ps, s - pd.Timedelta(days=1), f"{ps.month}월"

    if "추석" in q:
        return week(pd.Timestamp("2026-09-21"), "추석 주(09.21 주)")
    if any(w in q for w in ("어제", "오늘", "마지막 기록일")):   # 12/16: 기준 주가 데이터 다음 주라 '어제/오늘' = 마지막 기록일, 1주 전 같은 요일과 비교 ('하루 평균'은 기간 그대로, a_compare에서 일평균)
        ps = data_end - pd.Timedelta(weeks=1)
        return data_end, data_end, f"마지막 기록일({data_end:%m.%d})", ps, ps, f"1주 전 같은 요일({ps:%m.%d})"
    if "최근 4주" in q or "최근4주" in q:
        s = last_w - pd.Timedelta(weeks=3)
        return s, data_end, f"최근 4주({s:%m.%d}~{data_end:%m.%d})", s - pd.Timedelta(weeks=4), s - pd.Timedelta(days=1), "그 전 4주"
    if "지난주" in q or "지난 주" in q:
        return week(last_w, f"지난주({last_w:%m.%d} 주)")
    if "이번 달" in q or "이번달" in q:
        return month(data_end.month, f"{data_end.month}월")
    if "지난달" in q or "지난 달" in q:
        pm = (data_end.replace(day=1) - pd.Timedelta(days=1)).month
        return month(pm, f"{pm}월")
    ms = sorted({int(x) for x in re.findall(r"(?<!\d)(1[0-2]|[1-9])\s*월", q)}, key=mstart)
    if len(ms) >= 2:   # 12/16: "9월 대비 10월"처럼 두 달을 말하면 늦은 달을 이른 달과 비교 (덜 찬 달은 같은 날수끼리)
        a, b = ms[0], ms[-1]
        s, e, name = month(b, f"{b}월")[:3]
        ps = mstart(a)
        pe = ps + pd.offsets.MonthEnd(0)
        if e == data_end and e < s + pd.offsets.MonthEnd(0):
            pe = ps + pd.Timedelta(days=(data_end - s).days)
            return s, e, name, ps, pe, f"{a}월 같은 기간({ps:%m.%d}~{pe:%m.%d})"
        return s, e, name, ps, pe, f"{a}월"
    m = re.search(r"(?<!\d)(1[0-2]|[1-9])\s*월", q)
    if m:
        return month(int(m.group(1)), f"{int(m.group(1))}월")
    return None


def _target(q: str):
    nq = _norm(q)
    for code, name, nn, grp in _items():
        if (len(nn) >= 3 and nn in nq) or re.search(rf"(?<!\d){re.escape(code)}(?!\d)", q):
            return {"kind": "item", "key": code, "name": name, "group": grp}
    for alias in sorted(GROUP_ALIAS, key=len, reverse=True):
        if alias in q:
            g = GROUP_ALIAS[alias]
            return {"kind": "group", "key": g, "name": g, "group": g}
    return {"kind": "all", "key": "전체", "name": "전체", "group": None}


def _vs(base_name, base, pct) -> str:
    """12/16: '지난주 실적 1,234 대비 −21%예요.' / 비교할 값이 0이면 '지난주 실적은 0이었어요.'"""
    return f"{base_name} {_fmt(base)} 대비 {_pct_txt(pct)}예요." if pct is not None else f"{base_name}은 {_fmt(base)}이었어요."


def _wa(word) -> str:
    """12/16: 앞말 받침에 맞춰 와/과 (숫자는 읽는 소리 기준: 끝자리 2/4/5/9면 받침 없음, 0으로 끝나면 십/백/천/만이라 받침 있음)."""
    s = str(word).strip().replace(",", "")
    c = s[-1:] if s else ""
    if c.isdigit():
        return "와" if c in "2459" else "과"
    if "가" <= c <= "힣":
        return "과" if (ord(c) - 0xAC00) % 28 else "와"
    return "와"


def _intent(q: str, t: dict, p=None) -> str:
    has = lambda *ws: any(w in q for w in ws)  # noqa: E731
    if has("재고", "판매", "주문", "매출"):   # 12/16: 앱에 없는 데이터는 기간을 묻지 않고 바로 없다고 답함
        return "nodata"
    if has("뭐 물어", "무엇을 물", "도움", "사용법", "어떻게 써", "뭘 물어", "질문 예"):
        return "help"
    if has("불량", "품질", "재검", "비전", "수량 검사", "수량검사", "생산량 검사", "생산량검사", "개수 검사"):   # 12/22 모델 담당: "비전 정확도는?"이 예측 정확도로 가지 않게 정확도보다 먼저 (chat_sql이 "수량"을 "생산량"으로 바꿔서 둘 다)
        return "quality"
    if has("정확", "얼마나 맞", "잘 맞", "맞아", "맞았", "맞나", "믿을", "믿어도", "오차", "적중", "빗나") and not (has("계획") and not has("예측", "예상")):   # 12/17: 예측 점검 탭 대신 챗봇이 정확도를 쉬운 말로
        return "accuracy"
    if has("근거", "왜 그렇게 예측", "왜 이렇게 예측", "예측 이유", "왜 예측"):
        return "explain"
    if has("계획보다", "계획 대비", "계획대비", "달성", "계획이랑", "계획과"):
        return "plan"
    if has("예측", "예상", "만들어야", "이번 주", "이번주", "다음 주", "다음주") or (has("얼마나 만들") and p is None and not has("만들었", "만든", "오늘", "어제")):
        return "forecast"
    if t["kind"] == "item" and has("안 만들", "왜 안", "상태", "요즘", "생산 중단", "계절"):
        return "status"
    if t["kind"] == "item" and p is None and not has("왜", "이유", "원인", "때문", "얼마나", "늘었", "줄었", "비교", "변화", "실적", "생산량", "많이", "적게", "만들었", "만든", "얼마", "몇"):
        return "status"   # 12/16: 기간 없이 품목만 물으면 ("냉면1kg 어때?", "냉면1kg 생산 현황") 품목 상태로
    if has("왜", "이유", "원인", "때문"):
        return "reason"
    if has("얼마나", "비교", "변화", "늘었", "줄었", "많이", "적게", "생산량", "실적",
           "어땠", "어때", "어떻게 됐", "어떻게 되", "현황", "생산", "만들었", "얼마"):   # 12/16: "지난주 생산 어땠어?"도 기간 비교로
        return "compare"
    if p is not None:   # 12/16: 기간만 말하고 묻는 게 없으면 (예: "9월 떡류는?") 그 기간 생산을 앞 기간과 비교
        return "compare"
    if t["kind"] == "item":
        return "status"
    return "unknown"


# ---------- 답 만들기 ----------
def _sum(s, e, t):
    d = _daily()
    d = d[(d["date"] >= s) & (d["date"] <= e)]
    if t["kind"] == "group":
        d = d[d["group"] == t["key"]]
    elif t["kind"] == "item":
        d = d[d["item_cd"] == t["key"]]
    return d


def _off_days(s, e) -> list:
    d = _daily()
    days = pd.date_range(s, e)
    days = days[days.day_of_week < 6]
    act = d.groupby("date")[["plan_qty", "result_qty"]].sum().sum(axis=1)
    return [x for x in days if act.get(x, 0) == 0]


def _search_change(g, s, e, ps, pe):
    f = _search_by_week()
    if f.empty or g not in KEYWORD:
        return None
    x = f[f["key"] == g]
    a = x[(x["week_start"] >= s - pd.Timedelta(days=6)) & (x["week_start"] <= e)]["search_match_lag1"].mean()
    b = x[(x["week_start"] >= ps - pd.Timedelta(days=6)) & (x["week_start"] <= pe)]["search_match_lag1"].mean()
    if pd.isna(a) or pd.isna(b) or not b:
        return None
    return KEYWORD[g], (a / b - 1) * 100


def _ans(text, bullets=None, basis="", follow=None, kind=""):
    return {"text": text, "bullets": bullets or [], "basis": basis, "follow": follow or [], "kind": kind}


def _need_period(q):
    return _ans("기간을 같이 말해 주세요. 예: \"지난달\", \"지난주\", \"9월\", \"추석\", \"최근 4주\"",
                follow=["지난달 생산이 줄어든 이유가 뭐야?", "지난주 생산 얼마나 늘었어?", "9월 면류 왜 줄었어?"], kind="need_period")


def a_compare(q, t, p, reason=False):
    s, e, name, ps, pe, pname = p
    cur, prev = _sum(s, e, t), _sum(ps, pe, t)
    a, b = float(cur["result_qty"].sum()), float(prev["result_qty"].sum())
    ch = _pct(a, b)
    who = "완제품 생산" if t["kind"] == "all" else f"{t['name']} 생산"
    word = "늘었어요" if (ch or 0) > 0 else "줄었어요" if (ch or 0) < 0 else "같아요"
    text = (f"{name} {who}: {_fmt(a)}, {pname} {_fmt(b)}보다 {abs(ch):.0f}% {word}." if ch is not None and round(abs(ch)) > 0
            else f"{name} {who}: {_fmt(a)}, {pname} {_fmt(b)}{_wa(_fmt(b))} 거의 같아요." if ch is not None else f"{name} {who}: {_fmt(a)}, {pname}에는 생산이 없었어요.")
    if any(w in q for w in ("하루 평균", "하루평균", "일평균", "일 평균")) and s != e:   # 12/16: 그 기간 합 ÷ 완제품 생산이 있던 날 수
        def _avg(d0, d1, x):
            days = _sum(d0, d1, {"kind": "all"}).groupby("date")["result_qty"].sum()
            n = int((days > 0).sum())
            return (float(x["result_qty"].sum()) / n if n else None), n
        av, n = _avg(s, e, cur)
        pv, pn = _avg(ps, pe, prev)
        if av is not None:
            c2 = _pct(av, pv) if pv else None
            text = (f"{name} {who} 하루 평균: {_fmt(av)} (생산한 {n}일 기준), " +
                    (f"{pname} {_fmt(pv)}보다 {abs(c2):.0f}% {'늘었어요' if c2 > 0 else '줄었어요'}." if c2 is not None and round(abs(c2)) > 0
                     else f"{pname} {_fmt(pv)}{_wa(_fmt(pv))} 거의 같아요." if c2 is not None else f"{pname}에는 생산이 없었어요."))
    bullets = []
    if t["kind"] in ("all",):   # 분류별로 얼마나 변했는지 (변화량 큰 순)
        g = cur.groupby("group")["result_qty"].sum().subtract(prev.groupby("group")["result_qty"].sum(), fill_value=0)
        pg = prev.groupby("group")["result_qty"].sum()
        for k, v in g.reindex(g.abs().sort_values(ascending=False).index).head(3).items():
            bullets.append(f"{k}: {'+' if v >= 0 else '−'}{_fmt(abs(v))} ({_pct_txt(_pct(float(cur[cur['group'] == k]['result_qty'].sum()), float(pg.get(k, 0))))})")
    elif t["kind"] == "group":   # 그 분류 안에서 많이 변한 품목
        it = cur.groupby("item_cd")["result_qty"].sum().subtract(prev.groupby("item_cd")["result_qty"].sum(), fill_value=0)
        names = core.item_names()
        for k, v in it.reindex(it.abs().sort_values(ascending=False).index).head(3).items():
            f = core.flags(k)
            tag = " (계절 품목)" if f.get("seasonal") else " (몰아서 생산)" if f.get("batch") else ""
            bullets.append(f"{names.get(k, k)}{tag}: {'+' if v >= 0 else '−'}{_fmt(abs(v))}")
    if reason:
        off_c, off_p = _off_days(s, e), _off_days(ps, pe)
        if off_c or off_p:
            bullets.append(f"완제품 생산 기록이 없는 날 (월~토, 계획/실적 모두 0): {name} {len(off_c)}일" + (f"({', '.join(f'{x:%m/%d}' for x in off_c)})" if off_c else "") + f", {pname} {len(off_p)}일")
        gs = [t["key"]] if t["kind"] == "group" else ([t["group"]] if t["kind"] == "item" else [])
        if t["kind"] == "all":   # 전체면 가장 많이 변한 분류의 검색량
            g = cur.groupby("group")["result_qty"].sum().subtract(prev.groupby("group")["result_qty"].sum(), fill_value=0)
            gs = [g.abs().idxmax()] if len(g) else []
        for g in gs:
            sc = _search_change(g, s, e, ps, pe)
            if sc:
                bullets.append(f"{g}{_wa(g)} 맞는 검색어 '{sc[0]}' 검색량: {_pct_txt(sc[1])} (네이버 데이터랩 주별 지수)")
        if t["kind"] == "item":
            f = core.flags(t["key"])
            if f.get("seasonal"):
                bullets.append("한철에만 생산하는 계절 품목이에요")
        text += " 같은 기간에 달라진 항목이에요."
    basis = f"기준: {name} vs {pname}, 실적 날짜 = 작업지시 계획 날짜, {BASIS}" + (", 주문과 판매 기록이 없어 정확한 원인은 알 수 없어요" if reason else "")
    follow = ["계획보다 많이 만든 품목은?", "이번 주 예측은?"]
    if t["kind"] == "all":   # 가장 많이 변한 분류로 이어서 묻기
        g = cur.groupby("group")["result_qty"].sum().subtract(prev.groupby("group")["result_qty"].sum(), fill_value=0)
        if len(g):
            k = g.abs().idxmax()
            follow.insert(0, f"{name.split('(')[0]} {k} 왜 {'늘었어' if g[k] > 0 else '줄었어'}?")
    return _ans(text, bullets, basis, follow, "reason" if reason else "compare")


def a_forecast(q, t):
    lv = "item" if t["kind"] == "item" else "group"
    fc = core.forecast_payload(lv)
    ri = core.range_info()
    nxt = any(w in q for w in ("다음 주", "다음주"))   # 12/16: '다음 주' = 기준 주 다음 주(2주 앞, 사전 전망)
    h = 1 if nxt else 0
    if t["kind"] == "all":
        rows = [r for r in fc["rows"] if len(r["weeks"]) > h]
        if not nxt:
            nt, lt = fc["next_total"], fc["last_total"]
            text = f"이번 주({fc['start'][5:]} 주) 완제품 예상 생산량은 {_fmt(nt)} 정도예요. {_vs('지난주 실적', lt, _pct(nt, lt))}"
            bullets = [f"{r['name']}: {_fmt(r['next'])} (지난주 {_fmt(r['last'])})" for r in sorted(rows, key=lambda r: -r["next"])]
        else:
            wk = rows[0]["weeks"][h]["week"] if rows else ""
            nt, ct = sum(r["weeks"][h]["pred"] for r in rows), fc["next_total"]
            text = f"다음 주({wk} 주) 완제품 예상 생산량은 {_fmt(nt)} 정도예요. {_vs('이번 주 예상', ct, _pct(nt, ct))}"
            bullets = [f"{r['name']}: {_fmt(r['weeks'][h]['pred'])} (이번 주 예상 {_fmt(r['next'])})" for r in sorted(rows, key=lambda r: -r["weeks"][h]["pred"])]
    else:
        r = next((x for x in fc["rows"] if x["key"] == t["key"]), None)
        if r is None or len(r["weeks"]) <= h:
            return _ans(f"{t['name']}의 {'다음 주' if nxt else '이번 주'} 예측이 없어요.", basis=BASIS, kind="forecast")
        w = r["weeks"][h]
        if not nxt:
            text = f"이번 주({fc['start'][5:]} 주) {t['name']} 예상 생산량은 {_fmt(r['next'])} 정도예요. {_vs('지난주 실적', r['last'], r['change'])}"
        else:
            text = f"다음 주({w['week']} 주) {t['name']} 예상 생산량은 {_fmt(w['pred'])} 정도예요. {_vs('이번 주 예상', r['next'], _pct(w['pred'], r['next']))}"
        bullets = [f"일평균(참고): {_fmt(w['pred'] / 6)} (주 예상 ÷ 6일)"]
        if r.get("range_ok", True):
            bullets.append(f"{ri['short']}: {_fmt(w['lower'])} ~ {_fmt(w['upper'])}")
        f = core.flags(t["key"]) if t["kind"] == "item" else {}
        if f.get("seasonal"):
            bullets.append("계절 품목이에요 (한철에만 만드는 품목)")
        if f.get("stopped"):
            bullets.append("최근 4주 동안 생산 기록이 없어요")
    if nxt and core.is_team_model():
        bullets.append("다음 주는 2주 앞 예측이에요. 2~3주 앞까지는 계획에 활용하고 4주 앞은 참고해 주세요")
    basis = f"기준: 기준 주 {fc['start']} 주 고정, 모델 {fc['model']}, {BASIS}"
    return _ans(text, bullets, basis, ["왜 그렇게 예측했어?", "지난주 생산 얼마나 늘었어?"], "forecast")


def a_explain(q, t):
    e = core.explain_payload()
    if not e.get("available"):
        why = "기준모델은 최근 4주 평균으로 이번 주 예측값을 계산해요. 별도의 요인 분석은 제공하지 않아요." if e.get("reason") == "baseline" else "근거 파일이 없어요."
        return _ans(why, basis=f"모델: {core.model_source()}", follow=["이번 주 예측은?"], kind="explain")
    nxt = any(w in q for w in ("다음 주", "다음주"))   # 12/16: 근거 파일은 한 주(지금 10/12 주) 것만 있음
    gs = [t["key"]] if t["kind"] == "group" else ([t["group"]] if t["kind"] == "item" else list(e["groups"]))
    bullets = []
    for g in gs:
        x = e["groups"].get(g)
        if not x:
            continue
        up = ", ".join(f"{u['label']} ▲{abs(u['pct'])}%" for u in x["up"]) or "없음"
        dn = ", ".join(f"{u['label']} ▼{abs(u['pct'])}%" for u in x["down"]) or "없음"
        bullets.append(f"{g}: 올린 이유 {up} / 내린 이유 {dn}")
    ew = e.get("week") or ""
    same = ew == f"{core.next_week():%Y-%m-%d}"
    wl = f"{ew[5:].replace('-', '.')} 주" + ("(이번 주)" if same else "")
    head = (f"다음 주 예측의 근거는 아직 없어요. 지금 있는 근거는 {wl} 예측 기준이에요." if nxt
            else "평소(학습 기간 평균)와 비교해서 예측을 올리고 내린 이유예요." + ("" if same or not ew else f" 다만 근거 파일은 {wl} 기준이라 지금 기준 주({core.next_week():%m.%d} 주)와 달라요."))
    return _ans(head, bullets,
                f"기준: SHAP 분석 결과{', ' + e['week'] + ' 주 기준' if e.get('week') else ''}, {BASIS}",
                ["이번 주 예측은?"], "explain")


def a_plan(q, t, p):
    if p is None:
        lw = core.next_week() - pd.Timedelta(weeks=1)
        p = (lw, lw + pd.Timedelta(days=5), f"지난주({lw:%m.%d} 주)", None, None, "")
    s, e, name = p[0], p[1], p[2]
    d = _sum(s, e, t)
    tot_p, tot_a = float(d["plan_qty"].sum()), float(d["result_qty"].sum())
    who = "완제품" if t["kind"] == "all" else t["name"]
    text = f"{name} {who}: 계획 {_fmt(tot_p)}, 실적 {_fmt(tot_a)}, 달성률 {tot_a / tot_p * 100:.0f}%예요." if tot_p else f"{name} {who}: 계획이 없어요."
    it = d.groupby("item_cd")[["plan_qty", "result_qty"]].sum()
    it = it[(it["plan_qty"] > 0) & (it[["plan_qty", "result_qty"]].max(axis=1) >= 30)]
    it["rate"] = it["result_qty"] / it["plan_qty"] * 100
    names = core.item_names()
    want_less = any(w in q for w in ("적게", "덜", "모자", "못 만든", "부족"))
    it = it[it["rate"] < 95] if want_less else it[it["rate"] > 105]
    pick = it.sort_values("rate", ascending=want_less).head(3)
    head = "계획보다 적게 만든 품목" if want_less else "계획보다 많이 만든 품목"
    bullets = [f"{head}:" if len(pick) else f"{head}: 없어요 (계획의 ±5% 안)"] + [f"{names.get(k, k)}{' (계획 100 고정)' if core.flags(k).get('fixed') else ''}: 실적 {_fmt(r.result_qty)} / 계획 {_fmt(r.plan_qty)} ({r.rate:.0f}%)"
                              for k, r in pick.iterrows()]
    return _ans(text, bullets, f"기준: {name}, 계획/실적 30 이상 품목, 실적 날짜 = 작업지시 계획 날짜, {BASIS}",
                ["계획보다 적게 만든 품목은?" if not want_less else "계획보다 많이 만든 품목은?", "지난주 생산 얼마나 늘었어?"], "plan")


def a_status(q, t):
    if t["kind"] != "item":
        return _ans("어느 품목인지 이름을 같이 말해 주세요. 예: \"냉면1kg 요즘 왜 안 만들어?\"", follow=["냉면1kg 요즘 왜 안 만들어?"], kind="need_item")
    d = _daily()
    x = d[(d["item_cd"] == t["key"]) & (d["result_qty"] > 0)]
    f = core.flags(t["key"])
    last = x["date"].max() if len(x) else None
    w = core.weekly("item")
    recent = float(w.loc[t["key"]].iloc[-4:].sum()) if t["key"] in w.index else 0.0
    tags = [n for n, k in (("계절 품목", "seasonal"), ("4주째 생산 없음", "stopped"), ("몰아서 생산", "batch"), ("계획 100 고정", "fixed")) if f.get(k)]
    text = f"{t['name']}({t['key']})" + (f"의 마지막 생산은 {last:%m/%d}이에요." if last is not None else "은 생산 기록이 없어요.")
    bullets = [f"최근 4주 생산: {_fmt(recent)}", f"앱 표시: {', '.join(tags) if tags else '특별한 표시 없음'}"]
    if f.get("seasonal"):
        bullets.append("계절 품목이라 최근 생산 기록이 없어도 생산 중단으로 분류하지 않아요")
    if f.get("fixed"):
        bullets.append("계획 100 고정: 계획이 대부분 100이라 실적과 단위가 달라 보여요")
    return _ans(text, bullets, f"기준: 6/1~10/10, {BASIS}", ["이번 주 " + t["name"] + " 예측은?"], "status")


def a_quality(q, t):   # 12/21: 비전 AI는 앱에서 빼고 보고서로만 씀
    return _ans("품질(비전 AI 불량 검사, 수량 검사)은 이 앱에서 다루지 않아요. 비전 AI 결과는 팀 보고서에서 볼 수 있어요.",
                follow=["지난주 생산 얼마나 늘었어?", "뭐 물어볼 수 있어?"], kind="quality")


def a_accuracy(q, t):
    """12/17 3차 멘토링: 정확도를 전문 용어(WAPE, P10~P90) 없이. 숫자는 예측 점검 계산 그대로 (core.backtest_payload)"""
    b = core.backtest_payload()
    g, it = b["group"], b["item"]
    hz = b.get("horizons") or {}
    rows = [r for r in hz.get("rows", []) if r["level"] == "group"]
    per100 = lambda v: f"{v:.0f}개"  # noqa: E731
    text = (f"지난 {b['n_weeks']}주 동안 매주 1주 앞을 미리 맞혀 봤더니, 실제로 100개 만들 때 "
            f"예측은 평균 {per100(g['pred_err'])}쯤 빗나갔어요. 기존 생산계획은 {per100(g['plan_err'])}쯤 빗나갔어요.")
    bullets = [f"분류 6개 기준: 예측 {per100(g['pred_err'])}, 기존 계획 {per100(g['plan_err'])} 빗나감 (100개당)"]
    if rows:
        h1 = next((r for r in rows if r["h"] == 1), None)
        if h1 and h1.get("cover") is not None:
            bullets.append(f"예측 범위 안에 실제가 든 주: 10번 중 {h1['cover'] / 10:.0f}번쯤")
        far = [f"{r['h']}주 앞 {per100(r['model'])}" for r in rows]
        bullets.append("멀리 볼수록 더 빗나가요: " + ", ".join(far) + " (100개당)")
        bullets.append("그래서 2~3주 앞까지는 계획에 쓸 만하고, 4주 앞은 참고만 해 주세요")
    bullets.append(f"품목 하나하나는 100개당 {per100(it['pred_err'])}쯤 빗나가서, 분류 단위로 보는 게 좋아요")
    basis = (f"기준: {hz.get('first', b['first'])}~{hz.get('last', b['last'])} 주 {b['n_weeks']}주, 완제품, "
             f"매주 그 주 직전까지 데이터로 예측해 실적과 비교. 빗나간 양 = 실적과 다른 양의 합 ÷ 실적 합")
    r = _ans(text, bullets, basis, follow=["다음 주 예측", "지난주 계획 대비 실적은?"], kind="accuracy")
    r["calc"] = ("주마다: 예측 = 그 주 직전까지 데이터로 1주 앞 예측\n"
                 "빗나간 양 = Σ |실적 − 예측| ÷ Σ 실적  (분류 6개 × 15주)\n"
                 "비교: 같은 식으로 기존 생산계획")
    return r


def a_help():
    return _ans("생산 실적, 예측, 계획에 대해 물어보세요.",
                ["기간 비교: \"지난달 생산 얼마나 줄었어?\" (지난주/지난달/9월/추석/최근 4주)",
                 "줄어든/늘어난 이유: \"9월 면류 왜 줄었어?\"",
                 "이번 주 예측: \"이번 주 떡볶이 얼마나 만들어?\"",
                 "예측 근거: \"왜 그렇게 예측했어?\"",
                 "계획 대비: \"계획보다 많이(적게) 만든 품목은?\"",
                 "품목 상태: \"냉면1kg 요즘 왜 안 만들어?\""],
                f"기준 주는 {core.next_week():%m.%d} 주라서 지난주 = {core.next_week() - pd.Timedelta(weeks=1):%m.%d} 주예요", EXAMPLES, "help")


# 12/16 챗봇 캐릭터 (12/17 이름 싸리, 팀 캐릭터 기획서): 답마다 표정(mood)과 짧은 한마디. 앱 숫자는 생산량이라 '수요' 대신 '생산'으로
MOOD_MSG = {"up": "생산 증가가 예상돼요.", "down": "생산량이 줄어들 것으로 예상돼요.",
            "warn": "최근 4주간 생산 기록이 없어요.", "done": "", "base": ""}


def _mood(r: dict) -> str:
    k, text = r.get("kind", ""), r.get("text", "")
    if k == "forecast":
        return "up" if "대비 +" in text else "down" if "대비 −" in text else "done"
    if k == "status":
        tags = " ".join(r.get("bullets", []))
        return "done" if "계절 품목" in tags else "warn" if "4주째 생산 없음" in tags or "최근 4주 생산: 0" in tags else "done"
    if k in ("compare", "reason", "explain", "plan", "quality"):
        return "done"
    if k == "error":
        return "warn"
    return "base"


def answer(q: str) -> dict:
    r = _answer(q)
    r["mood"] = _mood(r)
    r["mood_msg"] = "확인이 필요해요." if r.get("kind") == "error" else MOOD_MSG[r["mood"]]
    return r


def _answer(q: str) -> dict:
    q = (q or "").strip()[:200]
    if not q:
        return a_help()
    if any(w in q for w in ("안녕", "고마워", "감사", "반가")) and len(q) <= 12:   # 12/16: 인사에는 인사로
        h = a_help()
        h["text"] = ("천만에요! " if any(w in q for w in ("고마워", "감사")) else "안녕하세요! ") + h["text"]
        return h
    t, p = _target(q), _period(q)
    it = _intent(q, t, p)
    try:
        if it == "help":
            return a_help()
        if it == "nodata":
            return _ans("재고/주문/판매/매출 데이터는 앱에 없어요 (MES 생산 계획/실적만 써요). 생산 실적/예측/계획은 물어볼 수 있어요.", follow=EXAMPLES, kind="nodata")
        if it == "accuracy":
            return a_accuracy(q, t)
        if it == "quality":
            return a_quality(q, t)
        if it == "explain":
            return a_explain(q, t)
        if it == "plan":
            return a_plan(q, t, p)
        if it == "forecast":
            return a_forecast(q, t)
        if it == "status":
            return a_status(q, t)
        if it in ("reason", "compare"):
            return a_compare(q, t, p, reason=(it == "reason")) if p else _need_period(q)
    except Exception as e:  # noqa: BLE001 - 계산이 안 되면 모른다고 답함 (지어내지 않음)
        print(f"  [주의] 챗봇 계산 실패: {e!r} (질문: {q})")
        return _ans("계산 중 오류가 났어요. 잠시 뒤 다시 물어봐 주세요.", follow=EXAMPLES, kind="error")
    return _ans("잘 못 알아들었어요. 아래 예시처럼 물어봐 주세요.", follow=EXAMPLES, kind="unknown")
