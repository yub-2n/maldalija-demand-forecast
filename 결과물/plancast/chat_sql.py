# -*- coding: utf-8 -*-
"""챗봇 싸리 - 생산 데이터 계산을 SQL로 (멘토링 피드백 "text-to-SQL 연결").

방식: 규칙 기반 Text-to-SQL (LLM 없음, 바깥 AI 없음, 회사 데이터가 밖으로 안 나감)
  1) 질문 읽기 : chat.py의 _target(대상) / _period(기간) / _intent(의도)를 그대로 씀
  2) SQL 고르기: 의도마다 미리 써 둔 SQL 템플릿 (TEMPLATES). 질문 글자는 SQL에 들어가지 않고
                 값은 모두 파라미터(:s, :e, :key …)로만 넣음 → SQL 인젝션 없음, 조회만 실행
  3) 실행      : 앱 데이터를 메모리 SQLite에 올려 읽기 전용으로 실행
                 production    = core.fert() (완제품 일별 계획/실적)
                 item_flags    = 전처리/item_flags.csv (계절·몰아서 생산·계획 100 고정)
                 search_weekly = 전처리/features_weekly.csv 분류별 검색 지수 (chat.py와 같은 1주 당김)
  4) 답        : 생산 실적/계획 숫자(기간 비교·이유·계획 대비·품목 상태·순위)는 전부 SQL 결과로 만들고,
                 문장 틀은 chat.py와 똑같이 씀. 실행한 SQL은 r["calc"] → 화면 '계산 방법 보기'
                 예측·근거·정확도·불량률은 모델/비전 결과 파일이라 chat.py 그대로 (SQL 대상 아님)

chat.py는 고치지 않음. server.py에서 chat.answer → chat_sql.answer 한 줄만 바꾸면 연결됨.
test_chat_sql.py가 같은 질문에 chat.py(pandas)와 글자 하나까지 같은 답이 나오는지 확인함.
Python 기본 sqlite3만 써서 새로 설치할 것 없음.
"""
from __future__ import annotations

import re
import sqlite3

import pandas as pd

import chat
import core
from chat import BASIS, KEYWORD, _ans, _fmt, _pct, _pct_txt, _wa

# =====================================================================
# 1. 표 (스키마)
# =====================================================================
SCHEMA = """
CREATE TABLE production (
    date        TEXT,   -- 실적 날짜 = 작업지시 계획 날짜 (YYYY-MM-DD)
    week_start  TEXT,   -- 그 주 월요일
    item_cd     TEXT,   -- 품목코드 (문자열, 앞 0 유지)
    item_name   TEXT,   -- 품목명
    grp         TEXT,   -- 분류 (면류, 냉쫄면류, 떡볶이, 수제비, 떡류, 떡국떡)
    plan_qty    REAL,   -- 계획 수량
    result_qty  REAL    -- 실적 수량
);
CREATE TABLE item_flags (
    item_cd  TEXT PRIMARY KEY,
    seasonal INTEGER,   -- 계절 품목
    batch    INTEGER,   -- 몰아서 생산
    fixed    INTEGER    -- 계획 100 고정
);
CREATE TABLE search_weekly (
    grp        TEXT,
    week_start TEXT,    -- 그 주 (파일의 1주 전 값을 그 주 값으로 당김, chat.py와 같음)
    idx        REAL     -- 네이버 데이터랩 주별 검색 지수
);
"""

_DB = {"sig": None, "con": None}


def _mtime(f):
    try:
        return f.stat().st_mtime if f is not None else None
    except OSError:
        return None


def _sig():
    """데이터를 새로 넣으면(core.use_data_root) 표도 다시 만들도록, 읽는 파일·분석 끝 날짜로 확인."""
    return tuple((str(f), _mtime(f)) for f in (core.DATA, core.FLAGS, core.FEATURES)) + (str(core.contract.ANALYSIS_END),)


def _ymd(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def db() -> sqlite3.Connection:
    if _DB["con"] is not None and _DB["sig"] == _sig():
        return _DB["con"]
    con = sqlite3.connect(":memory:", check_same_thread=False)
    con.executescript(SCHEMA)
    d = core.fert()
    con.executemany("INSERT INTO production VALUES (?,?,?,?,?,?,?)", zip(
        _ymd(d["date"]), _ymd(d["week_start"]), d["item_cd"].astype(str), d["item_name"].astype(str),
        d["group"].astype(str), d["plan_qty"].astype(float), d["result_qty"].astype(float)))
    con.executemany("INSERT INTO item_flags VALUES (?,?,?,?)",
                    [(k, int(v["seasonal"]), int(v["batch"]), int(v["fixed"])) for k, v in core.item_flags().items()])
    s = chat._search_by_week()
    if not s.empty:
        con.executemany("INSERT INTO search_weekly VALUES (?,?,?)",
                        zip(s["key"].astype(str), _ymd(s["week_start"]), s["search_match_lag1"].astype(float)))
    con.execute("CREATE INDEX ix_prod_date ON production(date)")
    con.execute("CREATE INDEX ix_prod_item ON production(item_cd)")
    con.execute("PRAGMA query_only = ON")   # 이후로는 읽기만 가능
    _DB.update(sig=_sig(), con=con)
    return con


# =====================================================================
# 2. SQL 템플릿
#    {filt}에는 FILTERS 중 하나(고정 문자열)만 들어감. 사용자 입력은 전부 :파라미터로만.
# =====================================================================
FILTERS = {"all": "", "group": "AND grp = :key", "item": "AND item_cd = :key"}

TEMPLATES = {
    "total": ("기간 합계", """
SELECT COALESCE(SUM(result_qty), 0) AS 실적, COALESCE(SUM(plan_qty), 0) AS 계획
FROM production
WHERE date BETWEEN :s AND :e {filt}"""),

    "active_days": ("완제품 생산이 있던 날 수", """
SELECT COUNT(*) AS 생산한_날
FROM (SELECT date, SUM(result_qty) AS r FROM production
      WHERE date BETWEEN :s AND :e GROUP BY date HAVING r > 0)"""),

    "group_change": ("분류별 변화 (변화량 큰 순)", """
WITH cur  AS (SELECT grp, SUM(result_qty) AS r FROM production WHERE date BETWEEN :s AND :e GROUP BY grp),
     prev AS (SELECT grp, SUM(result_qty) AS r FROM production WHERE date BETWEEN :ps AND :pe GROUP BY grp),
     g    AS (SELECT grp FROM cur UNION SELECT grp FROM prev)
SELECT g.grp AS 분류, COALESCE(cur.r, 0) AS 이번, COALESCE(prev.r, 0) AS 비교,
       COALESCE(cur.r, 0) - COALESCE(prev.r, 0) AS 변화
FROM g LEFT JOIN cur USING (grp) LEFT JOIN prev USING (grp)
ORDER BY ABS(변화) DESC, 분류"""),

    "item_change": ("분류 안 품목별 변화 (변화량 큰 순)", """
WITH cur  AS (SELECT item_cd, SUM(result_qty) AS r FROM production WHERE date BETWEEN :s AND :e AND grp = :key GROUP BY item_cd),
     prev AS (SELECT item_cd, SUM(result_qty) AS r FROM production WHERE date BETWEEN :ps AND :pe AND grp = :key GROUP BY item_cd),
     i    AS (SELECT item_cd FROM cur UNION SELECT item_cd FROM prev)
SELECT i.item_cd AS 품목코드, (SELECT item_name FROM production p WHERE p.item_cd = i.item_cd LIMIT 1) AS 품목,
       COALESCE(cur.r, 0) - COALESCE(prev.r, 0) AS 변화,
       COALESCE(f.seasonal, 0) AS 계절, COALESCE(f.batch, 0) AS 몰아서
FROM i LEFT JOIN cur USING (item_cd) LEFT JOIN prev USING (item_cd) LEFT JOIN item_flags f USING (item_cd)
ORDER BY ABS(변화) DESC, 품목코드
LIMIT 3"""),

    "off_days": ("완제품 생산 기록이 없는 날 (월~토, 계획/실적 모두 0)", """
WITH RECURSIVE cal(d) AS (SELECT :s UNION ALL SELECT date(d, '+1 day') FROM cal WHERE d < :e)
SELECT d AS 날짜
FROM cal
WHERE strftime('%w', d) <> '0'
  AND COALESCE((SELECT SUM(plan_qty) + SUM(result_qty) FROM production WHERE date = cal.d), 0) = 0
ORDER BY d"""),

    "search_avg": ("분류 검색 지수 평균", """
SELECT AVG(idx) AS 검색지수
FROM search_weekly
WHERE grp = :g AND week_start BETWEEN :a AND :b"""),

    "item_flag": ("품목 표시", """
SELECT COALESCE(MAX(seasonal), 0) AS 계절, COALESCE(MAX(batch), 0) AS 몰아서, COALESCE(MAX(fixed), 0) AS 계획100고정
FROM item_flags
WHERE item_cd = :key"""),

    "plan_over": ("계획보다 많이 만든 품목 (계획의 105% 초과)", """
SELECT p.item_cd AS 품목코드, p.item_name AS 품목, SUM(p.plan_qty) AS 계획, SUM(p.result_qty) AS 실적,
       100.0 * SUM(p.result_qty) / SUM(p.plan_qty) AS 달성률, COALESCE(MAX(f.fixed), 0) AS 계획100고정
FROM production p LEFT JOIN item_flags f USING (item_cd)
WHERE p.date BETWEEN :s AND :e {filt}
GROUP BY p.item_cd, p.item_name
HAVING SUM(p.plan_qty) > 0 AND MAX(SUM(p.plan_qty), SUM(p.result_qty)) >= 30
   AND 100.0 * SUM(p.result_qty) / SUM(p.plan_qty) > 105
ORDER BY 달성률 DESC, 품목코드
LIMIT 3"""),

    "plan_under": ("계획보다 적게 만든 품목 (계획의 95% 미만)", """
SELECT p.item_cd AS 품목코드, p.item_name AS 품목, SUM(p.plan_qty) AS 계획, SUM(p.result_qty) AS 실적,
       100.0 * SUM(p.result_qty) / SUM(p.plan_qty) AS 달성률, COALESCE(MAX(f.fixed), 0) AS 계획100고정
FROM production p LEFT JOIN item_flags f USING (item_cd)
WHERE p.date BETWEEN :s AND :e {filt}
GROUP BY p.item_cd, p.item_name
HAVING SUM(p.plan_qty) > 0 AND MAX(SUM(p.plan_qty), SUM(p.result_qty)) >= 30
   AND 100.0 * SUM(p.result_qty) / SUM(p.plan_qty) < 95
ORDER BY 달성률 ASC, 품목코드
LIMIT 3"""),

    "item_status": ("품목 상태 (마지막 생산일, 최근 4주, 표시)", """
WITH wk AS (SELECT DISTINCT week_start FROM production ORDER BY week_start DESC LIMIT 4)
SELECT (SELECT MAX(date) FROM production WHERE item_cd = :key AND result_qty > 0) AS 마지막_생산일,
       (SELECT COALESCE(SUM(result_qty), 0) FROM production
         WHERE item_cd = :key AND week_start IN (SELECT week_start FROM wk)) AS 최근4주_실적,
       (SELECT COALESCE(SUM(result_qty), 0) FROM production WHERE item_cd = :key) AS 전체_실적,
       COALESCE(MAX(f.seasonal), 0) AS 계절, COALESCE(MAX(f.batch), 0) AS 몰아서, COALESCE(MAX(f.fixed), 0) AS 계획100고정
FROM (SELECT :key AS item_cd) k LEFT JOIN item_flags f USING (item_cd)"""),

    "rank_top": ("많이 만든 품목 순위", """
SELECT item_name AS 품목, grp AS 분류, SUM(result_qty) AS 실적
FROM production
WHERE date BETWEEN :s AND :e {filt}
GROUP BY item_cd, item_name, grp
HAVING SUM(result_qty) > 0
ORDER BY 실적 DESC, item_cd
LIMIT :n"""),

    "rank_low": ("적게 만든 품목 순위 (생산 있는 품목 중)", """
SELECT item_name AS 품목, grp AS 분류, SUM(result_qty) AS 실적
FROM production
WHERE date BETWEEN :s AND :e {filt}
GROUP BY item_cd, item_name, grp
HAVING SUM(result_qty) > 0
ORDER BY 실적 ASC, item_cd
LIMIT :n"""),

    "trend": ("주별 생산 추이", """
SELECT week_start AS 주, COALESCE(SUM(result_qty), 0) AS 실적, COALESCE(SUM(plan_qty), 0) AS 계획
FROM production
WHERE week_start BETWEEN :ws AND :we {filt}
GROUP BY week_start
ORDER BY week_start"""),

    "monthly": ("달별 생산", """
SELECT substr(date, 1, 7) AS 달, COALESCE(SUM(result_qty), 0) AS 실적
FROM production
WHERE 1 = 1 {filt}
GROUP BY substr(date, 1, 7)
ORDER BY 달"""),

    "data_end": ("데이터 마지막 날", """
SELECT MAX(date) AS 마지막_날 FROM production"""),

    "weeks": ("데이터에 있는 주", """
SELECT DISTINCT week_start AS 주 FROM production ORDER BY week_start"""),

    "group_pair": ("두 분류 비교", """
SELECT grp AS 분류, COALESCE(SUM(result_qty), 0) AS 실적, COALESCE(SUM(plan_qty), 0) AS 계획
FROM production
WHERE date BETWEEN :s AND :e AND grp IN (:g1, :g2)
GROUP BY grp"""),

    "change_group": ("두 기간 사이 분류별 변화 순위", """
WITH cur  AS (SELECT grp, SUM(result_qty) AS r FROM production WHERE date BETWEEN :s AND :e GROUP BY grp),
     prev AS (SELECT grp, SUM(result_qty) AS r FROM production WHERE date BETWEEN :ps AND :pe GROUP BY grp),
     g    AS (SELECT grp FROM cur UNION SELECT grp FROM prev)
SELECT g.grp AS 분류, COALESCE(cur.r, 0) AS 이번, COALESCE(prev.r, 0) AS 비교,
       COALESCE(cur.r, 0) - COALESCE(prev.r, 0) AS 변화
FROM g LEFT JOIN cur USING (grp) LEFT JOIN prev USING (grp)
WHERE (COALESCE(cur.r, 0) - COALESCE(prev.r, 0)) * :dir > 0
ORDER BY (COALESCE(cur.r, 0) - COALESCE(prev.r, 0)) * :dir DESC, 분류
LIMIT :n"""),

    "change_item": ("두 기간 사이 품목별 변화 순위", """
WITH cur  AS (SELECT item_cd, SUM(result_qty) AS r FROM production WHERE date BETWEEN :s AND :e {filt} GROUP BY item_cd),
     prev AS (SELECT item_cd, SUM(result_qty) AS r FROM production WHERE date BETWEEN :ps AND :pe {filt} GROUP BY item_cd),
     i    AS (SELECT item_cd FROM cur UNION SELECT item_cd FROM prev)
SELECT i.item_cd AS 품목코드, (SELECT item_name FROM production p WHERE p.item_cd = i.item_cd LIMIT 1) AS 품목,
       COALESCE(cur.r, 0) AS 이번, COALESCE(prev.r, 0) AS 비교, COALESCE(cur.r, 0) - COALESCE(prev.r, 0) AS 변화
FROM i LEFT JOIN cur USING (item_cd) LEFT JOIN prev USING (item_cd)
WHERE (COALESCE(cur.r, 0) - COALESCE(prev.r, 0)) * :dir > 0
ORDER BY (COALESCE(cur.r, 0) - COALESCE(prev.r, 0)) * :dir DESC, 품목코드
LIMIT :n"""),

    "plan_gap": ("계획과 실적 차이가 큰 품목", """
SELECT item_cd AS 품목코드, item_name AS 품목, SUM(plan_qty) AS 계획, SUM(result_qty) AS 실적,
       SUM(result_qty) - SUM(plan_qty) AS 차이
FROM production
WHERE date BETWEEN :s AND :e {filt}
GROUP BY item_cd, item_name
HAVING MAX(SUM(plan_qty), SUM(result_qty)) >= 30
ORDER BY ABS(SUM(result_qty) - SUM(plan_qty)) DESC, item_cd
LIMIT :n"""),

    "plan_gap_avg": ("계획과 실적 하루 평균 차이가 큰 품목", """
SELECT item_cd AS 품목코드, item_name AS 품목, COUNT(*) AS 날수,
       AVG(ABS(result_qty - plan_qty)) AS 하루_평균_차이, SUM(plan_qty) AS 계획, SUM(result_qty) AS 실적
FROM production
WHERE date BETWEEN :s AND :e {filt} AND (plan_qty > 0 OR result_qty > 0)
GROUP BY item_cd, item_name
HAVING MAX(SUM(plan_qty), SUM(result_qty)) >= 30 AND COUNT(*) >= 3
ORDER BY 하루_평균_차이 DESC, item_cd
LIMIT :n"""),

    "plan_hit_group": ("분류별 계획 적중 (실적이 계획 ±10% 안)", """
SELECT grp AS 분류, COUNT(*) AS 날수,
       100.0 * AVG(CASE WHEN ABS(result_qty - plan_qty) <= 0.1 * plan_qty THEN 1.0 ELSE 0.0 END) AS 맞은_비율
FROM production
GROUP BY grp
ORDER BY 맞은_비율, grp"""),

    "rank_group": ("분류별 생산 순위", """
SELECT grp AS 분류, SUM(result_qty) AS 실적
FROM production
WHERE date BETWEEN :s AND :e
GROUP BY grp
ORDER BY 실적 DESC, grp"""),
}


def _day(x) -> str:
    return pd.Timestamp(x).strftime("%Y-%m-%d")


class Runner:
    """한 질문에서 실행한 SQL을 모아 두었다가 '계산 방법 보기'로 보여 줌."""

    def __init__(self):
        self.log = []

    def __call__(self, name: str, kind: str = "all", label: str = "", **params) -> list:
        title, sql = TEMPLATES[name]
        sql = sql.format(filt=FILTERS[kind]).strip()
        if not sql.upper().startswith(("SELECT", "WITH")):   # 템플릿만 쓰지만 한 번 더 막음
            raise ValueError("조회(SELECT)만 실행해요")
        params = {k: (_day(v) if isinstance(v, pd.Timestamp) else v) for k, v in params.items()}
        cur = db().execute(sql, params)
        cols = [c[0] for c in cur.description]
        rows = [list(r) for r in cur.fetchall()]
        self.log.append({"title": (label + " " + title).strip(), "sql": sql, "params": params, "columns": cols, "rows": rows})
        return rows


# =====================================================================
# 3. 답 만들기 (문장 틀은 chat.py와 같음, 숫자는 전부 SQL)
# =====================================================================
def _kp(t):
    return {} if t["kind"] == "all" else {"key": t["key"]}


def _flags(sql, key) -> dict:
    r = sql("item_flag", key=key)[0]
    return {"seasonal": bool(r[0]), "batch": bool(r[1]), "fixed": bool(r[2])}


def a_compare(q, t, p, sql, reason=False):
    s, e, name, ps, pe, pname = p
    a, _ = sql("total", t["kind"], f"[{name}]", s=s, e=e, **_kp(t))[0]
    b, _ = sql("total", t["kind"], f"[{pname}]", s=ps, e=pe, **_kp(t))[0]
    ch = _pct(a, b)
    who = "완제품 생산" if t["kind"] == "all" else f"{t['name']} 생산"
    word = "늘었어요" if (ch or 0) > 0 else "줄었어요" if (ch or 0) < 0 else "같아요"
    text = (f"{name} {who}: {_fmt(a)}, {pname} {_fmt(b)}보다 {abs(ch):.0f}% {word}." if ch is not None and round(abs(ch)) > 0
            else f"{name} {who}: {_fmt(a)}, {pname} {_fmt(b)}{_wa(_fmt(b))} 거의 같아요." if ch is not None else f"{name} {who}: {_fmt(a)}, {pname}에는 생산이 없었어요.")
    if any(w in q for w in ("하루 평균", "하루평균", "일평균", "일 평균")) and s != e:   # 그 기간 합 ÷ 완제품 생산이 있던 날 수
        n = sql("active_days", label=f"[{name}]", s=s, e=e)[0][0]
        pn = sql("active_days", label=f"[{pname}]", s=ps, e=pe)[0][0]
        av, pv = (a / n if n else None), (b / pn if pn else None)
        if av is not None:
            c2 = _pct(av, pv) if pv else None
            text = (f"{name} {who} 하루 평균: {_fmt(av)} (생산한 {n}일 기준), " +
                    (f"{pname} {_fmt(pv)}보다 {abs(c2):.0f}% {'늘었어요' if c2 > 0 else '줄었어요'}." if c2 is not None and round(abs(c2)) > 0
                     else f"{pname} {_fmt(pv)}{_wa(_fmt(pv))} 거의 같아요." if c2 is not None else f"{pname}에는 생산이 없었어요."))
    bullets, top_grp = [], None
    if t["kind"] == "all":
        gc = sql("group_change", label=f"[{name} vs {pname}]", s=s, e=e, ps=ps, pe=pe)
        top_grp = gc[0] if gc else None
        for g, cur_v, prev_v, v in gc[:3]:
            bullets.append(f"{g}: {'+' if v >= 0 else '−'}{_fmt(abs(v))} ({_pct_txt(_pct(cur_v, prev_v))})")
    elif t["kind"] == "group":
        for _, nm, v, seas, batch in sql("item_change", label=f"[{name} vs {pname}]", s=s, e=e, ps=ps, pe=pe, key=t["key"]):
            tag = " (계절 품목)" if seas else " (몰아서 생산)" if batch else ""
            bullets.append(f"{nm}{tag}: {'+' if v >= 0 else '−'}{_fmt(abs(v))}")
    if reason:
        off_c = [pd.Timestamp(r[0]) for r in sql("off_days", label=f"[{name}]", s=s, e=e)]
        off_p = [pd.Timestamp(r[0]) for r in sql("off_days", label=f"[{pname}]", s=ps, e=pe)]
        if off_c or off_p:
            bullets.append(f"완제품 생산 기록이 없는 날 (월~토, 계획/실적 모두 0): {name} {len(off_c)}일" + (f"({', '.join(f'{x:%m/%d}' for x in off_c)})" if off_c else "") + f", {pname} {len(off_p)}일")
        gs = [t["key"]] if t["kind"] == "group" else ([t["group"]] if t["kind"] == "item" else ([top_grp[0]] if top_grp else []))
        for g in gs:
            if g not in KEYWORD:
                continue
            x = sql("search_avg", label=f"[{g} {name}]", g=g, a=s - pd.Timedelta(days=6), b=e)[0][0]
            y = sql("search_avg", label=f"[{g} {pname}]", g=g, a=ps - pd.Timedelta(days=6), b=pe)[0][0]
            if x is not None and y:
                bullets.append(f"{g}{_wa(g)} 맞는 검색어 '{KEYWORD[g]}' 검색량: {_pct_txt((x / y - 1) * 100)} (네이버 데이터랩 주별 지수)")
        if t["kind"] == "item" and _flags(sql, t["key"])["seasonal"]:
            bullets.append("한철에만 생산하는 계절 품목이에요")
        text += " 같은 기간에 달라진 항목이에요."
    basis = f"기준: {name} vs {pname}, 실적 날짜 = 작업지시 계획 날짜, {BASIS}" + (", 주문과 판매 기록이 없어 정확한 원인은 알 수 없어요" if reason else "")
    follow = ["계획보다 많이 만든 품목은?", "이번 주 예측은?"]
    if top_grp:
        follow.insert(0, f"{name.split('(')[0]} {top_grp[0]} 왜 {'늘었어' if top_grp[3] > 0 else '줄었어'}?")
    return _ans(text, bullets, basis, follow, "reason" if reason else "compare")


def a_plan(q, t, p, sql):
    if p is None:
        lw = core.next_week() - pd.Timedelta(weeks=1)
        p = (lw, lw + pd.Timedelta(days=5), f"지난주({lw:%m.%d} 주)")
    s, e, name = p[0], p[1], p[2]
    tot_a, tot_p = sql("total", t["kind"], f"[{name}]", s=s, e=e, **_kp(t))[0]
    who = "완제품" if t["kind"] == "all" else t["name"]
    text = f"{name} {who}: 계획 {_fmt(tot_p)}, 실적 {_fmt(tot_a)}, 달성률 {tot_a / tot_p * 100:.0f}%예요." if tot_p else f"{name} {who}: 계획이 없어요."
    want_less = any(w in q for w in ("적게", "덜", "모자", "못 만든", "부족"))
    pick = sql("plan_under" if want_less else "plan_over", t["kind"], f"[{name}]", s=s, e=e, **_kp(t))
    head = "계획보다 적게 만든 품목" if want_less else "계획보다 많이 만든 품목"
    bullets = [f"{head}:" if pick else f"{head}: 없어요 (계획의 ±5% 안)"] + [
        f"{nm}{' (계획 100 고정)' if fixed else ''}: 실적 {_fmt(res)} / 계획 {_fmt(pl)} ({rate:.0f}%)"
        for _, nm, pl, res, rate, fixed in pick]
    return _ans(text, bullets, f"기준: {name}, 계획/실적 30 이상 품목, 실적 날짜 = 작업지시 계획 날짜, {BASIS}",
                ["계획보다 적게 만든 품목은?" if not want_less else "계획보다 많이 만든 품목은?", "지난주 생산 얼마나 늘었어?"], "plan")


def a_status(q, t, sql):
    last, recent, total, seas, batch, fixed = sql("item_status", key=t["key"])[0]
    stopped = recent == 0 and total > 0 and not seas   # core.stopped_items와 같은 규칙 (최근 4주 0, 전에는 만듦, 계절 품목 제외)
    f = {"seasonal": bool(seas), "stopped": bool(stopped), "batch": bool(batch), "fixed": bool(fixed)}
    tags = [n for n, k in (("계절 품목", "seasonal"), ("4주째 생산 없음", "stopped"), ("몰아서 생산", "batch"), ("계획 100 고정", "fixed")) if f.get(k)]
    text = f"{t['name']}({t['key']})" + (f"의 마지막 생산은 {pd.Timestamp(last):%m/%d}이에요." if last is not None else "은 생산 기록이 없어요.")
    bullets = [f"최근 4주 생산: {_fmt(recent)}", f"앱 표시: {', '.join(tags) if tags else '특별한 표시 없음'}"]
    if f["seasonal"]:
        bullets.append("계절 품목이라 최근 생산 기록이 없어도 생산 중단으로 분류하지 않아요")
    if f["fixed"]:
        bullets.append("계획 100 고정: 계획이 대부분 100이라 실적과 단위가 달라 보여요")
    return _ans(text, bullets, f"기준: 6/1~10/10, {BASIS}", ["이번 주 " + t["name"] + " 예측은?"], "status")


# ---- 새 의도: 순위 ----
RANK_WORDS = ("상위", "순위", "top", "가장 많이", "제일 많이", "많이 만든 품목", "많이 생산한 품목", "생산 많은 품목",
              "하위", "가장 적게", "제일 적게", "적게 만든 품목", "적게 생산한 품목", "생산 적은 품목")


UP_WORDS = ("늘었", "늘어난", "늘어", "증가", "올랐", "오른")
DOWN_WORDS = ("줄었", "줄어든", "줄어", "감소", "떨어진", "떨어졌")
OBJECT_WORDS = ("품목", "분류", "상위", "하위", "순위", "top")


def rank_request(q: str):
    """순위 질문인지. '계획보다 많이 만든 품목'은 기존 계획 대비 의도로 둠.
    '가장 많이 늘어난 분류'처럼 늘/줄 말이 있으면 변화량 순위(change),
           '지난주가 제일 많았어?'처럼 품목·분류 말이 없으면 주 순위(best_week → 추이 답)."""
    ql = q.lower()
    if "계획" in q:
        return None
    best = re.search(r"(가장|제일)\s*(많|적)", q)
    if not (any(w in ql for w in RANK_WORDS) or best):
        return None
    m = re.search(r"(\d+)\s*(개|위|등|가지)", q)
    has_obj = any(w in ql for w in OBJECT_WORDS) or m is not None
    up, down = any(w in q for w in UP_WORDS), any(w in q for w in DOWN_WORDS)
    if re.search(r"날은|날이|날짜|요일|며칠|몇 일|일자", q) and not any(w in ql for w in OBJECT_WORDS):   # 날짜별 순위는 없음
        return {"best_week": True, "unit": "day", "low": False}
    if up or down:
        return {"change": "up" if up and not down else "down", "n": max(1, min(int(m.group(1)), 20)) if m else 3,
                "by_group": "분류" in q, "low": False}
    if not has_obj:
        unit = "day" if re.search(r"날은|날이|날짜|요일|며칠|몇 일|일자", q) else (
            "month" if re.search(r"달은|달이|달에|몇\s*월|월별|어느 달|무슨 달", q) else "week")
        return {"best_week": True, "unit": unit, "low": bool(best and best.group(2) == "적")}
    low = any(w in q for w in ("하위", "가장 적게", "제일 적게", "적게 만든", "적게 생산", "생산 적은"))
    return {"low": low, "n": max(1, min(int(m.group(1)), 20)) if m else 5, "by_group": "분류" in q}


def _iga(word) -> str:
    c = str(word)[-1:]
    return "이" if "가" <= c <= "힣" and (ord(c) - 0xAC00) % 28 else "가"


def _eun(word) -> str:
    return "은" if _iga(word) == "이" else "는"


def _week_pair():
    lw = core.next_week() - pd.Timedelta(weeks=1)
    ps = lw - pd.Timedelta(weeks=1)
    return (lw, lw + pd.Timedelta(days=5), f"지난주({lw:%m.%d} 주)", ps, ps + pd.Timedelta(days=5), f"그 전 주({ps:%m.%d} 주)")


def _chg(cur, prev) -> str:
    return _pct_txt(_pct(cur, prev)) if prev else ("새로 생산" if cur else "-")


def a_change_rank(q, t, p, rk, sql):
    """'가장 많이 늘어난/줄어든 분류·품목' = 두 기간 사이 변화량 순위."""
    if p is None or len(p) < 6:
        p = _week_pair()
    s, e, name, ps, pe, pname = p
    up = rk["change"] == "up"
    word = "늘어난" if up else "줄어든"
    obj = "분류" if rk["by_group"] else "품목"
    if rk["by_group"]:
        rows = sql("change_group", label=f"[{name} vs {pname}]", s=s, e=e, ps=ps, pe=pe, dir=1 if up else -1, n=rk["n"])
        rows = [(g, g, c, b, v) for g, c, b, v in rows]
    else:
        rows = sql("change_item", t["kind"] if t["kind"] == "group" else "all", f"[{name} vs {pname}]",
                   s=s, e=e, ps=ps, pe=pe, dir=1 if up else -1, n=rk["n"], **({"key": t["key"]} if t["kind"] == "group" else {}))
    where = "" if t["kind"] != "group" or rk["by_group"] else f"{t['name']} 중 "
    if not rows:
        text = f"{name}에는 {pname}보다 {word} {obj}{_iga(obj)} 없어요."
        bullets = []
    else:
        _, nm, c, b, v = rows[0]
        text = (f"{name}{' ' + t['name'] + '에서' if where else '에'} {pname}보다 가장 많이 {word} {obj}: {nm} "
                f"({'+' if v >= 0 else '−'}{_fmt(abs(v))}, {_chg(c, b)}).")
        bullets = [f"{i}. {r[1]}: {'+' if r[4] >= 0 else '−'}{_fmt(abs(r[4]))} ({_chg(r[2], r[3])}), {_fmt(r[3])} → {_fmt(r[2])}"
                   for i, r in enumerate(rows, 1)]
    return _ans(text, bullets, f"기준: {name} vs {pname}, 실적 합계, 실적 날짜 = 작업지시 계획 날짜, {BASIS}",
                [f"{name.split('(')[0]} 생산 얼마나 {'늘었어' if up else '줄었어'}?", f"{name.split('(')[0]} 가장 많이 만든 {obj}{_eun(obj)}?"], "rank")


def a_rank(q, t, p, rk, sql):
    if rk.get("change"):
        return a_change_rank(q, t, p, rk, sql)
    if p is None:   # 기간이 없으면 지난주
        lw = core.next_week() - pd.Timedelta(weeks=1)
        p = (lw, lw + pd.Timedelta(days=5), f"지난주({lw:%m.%d} 주)")
    s, e, name = p[0], p[1], p[2]
    word = "적게" if rk["low"] else "많이"
    if rk["by_group"]:
        rows = sql("rank_group", s=s, e=e)
        rows = sorted(rows, key=lambda r: r[1], reverse=not rk["low"])
        tot = sum(r[1] for r in rows) or 1
        text = f"{name} 분류별 생산은 {rows[0][0]}{_iga(rows[0][0])} 가장 {word} 만들었어요." if rows else f"{name}에는 생산 기록이 없어요."
        bullets = [f"{i}. {r[0]}: {_fmt(r[1])} ({r[1] / tot * 100:.0f}%)" for i, r in enumerate(rows, 1)]
    else:
        rows = sql("rank_low" if rk["low"] else "rank_top", t["kind"], s=s, e=e, n=rk["n"], **_kp(t))
        who = "완제품" if t["kind"] == "all" else t["name"]
        text = (f"{name} {who} 중 {word} 만든 품목 {len(rows)}개예요." + (" (생산이 있었던 품목 중)" if rk["low"] else "")
                if rows else f"{name} {who}에는 생산 기록이 없어요.")
        bullets = [f"{i}. {r[0]} ({r[1]}): {_fmt(r[2])}" for i, r in enumerate(rows, 1)]
    return _ans(text, bullets, f"기준: {name}, 실적 합계, 실적 날짜 = 작업지시 계획 날짜, {BASIS}",
                ["계획보다 많이 만든 품목은?", f"{name.split('(')[0]} 생산 얼마나 늘었어?"], "rank")


# =====================================================================
# 3-2. 말투가 다른 질문: 정규화 사전 → 새 의도(추이·두 분류 비교·데이터 없는 기간) → 비슷한 질문 추천
# =====================================================================
# (패턴, 바꿀 말). 앞뒤가 한글이면 안 바꾸는 패턴은 품목명 안의 글자(예: 막국수)를 건드리지 않으려는 것
NORMALIZE = [
    (r"저번\s*주|지난\s*주간|전주(?=\s*(대비|보다|랑|와|하고|에|$))", "지난주"),
    (r"저번\s*달|전월|지난\s*월(?![가-힣])", "지난달"),
    (r"금주|이번\s*주간", "이번 주"),
    (r"차주|다음\s*주간", "다음 주"),
    (r"금월|당월|이달(?![가-힣])", "이번 달"),
    (r"잘\s*나간|많이\s*나간|잘\s*팔린|많이\s*팔린|인기(\s*(있는|많은))?", "많이 만든"),
    (r"적게\s*나간|안\s*나간|안\s*팔린", "적게 만든"),
    (r"(?<!완)제품|상품", "품목"),
    (r"(제일|가장)?\s*잘\s*안\s*나온\s*(실적|품목)?|(제일|가장)?\s*(부진한|저조한)\s*(실적|품목)?", "계획보다 적게 만든 품목"),
    (r"(가장|제일)?\s*생산이?\s*(시급한|급한)\s*품목", "계획보다 적게 만든 품목"),
    (r"증가했|증가한|늘어났|올랐|뛰었", "늘었"),
    (r"감소했|감소한|줄어들었|떨어졌|빠졌", "줄었"),
    (r"(?<![가-힣])증가(?![가-힣])", "늘었"),
    (r"(?<![가-힣])감소(?![가-힣])", "줄었"),
    (r"목표\s*(대비|보다)", r"계획\1"),
    (r"물량|수량|생산 실적", "생산량"),
    (r"(?<![가-힣])국수(?![가-힣])|(?<![가-힣])면(?=\s|$|은|는|이|도)", "면류"),
    (r"(?<![가-힣])떡국(?!떡)", "떡국떡"),
    (r"(?<![가-힣])(냉면|쫄면)(?![가-힣0-9A-Za-z])", "면류"),   # 냉면·쫄면 품목은 거의 다 면류 (일부만 냉쫄면류)
    (r"(?<![가-힣])떡(?=\s|$|은|는|이|도)", "떡류"),
]
SALES_WORDS = ("잘 나간", "잘나간", "많이 나간", "팔린", "인기")
TREND_WORDS = ("추이", "추세", "흐름", "그래프", "주별", "주마다", "매주")
NOPERIOD_WORDS = ("작년", "전년", "지난해", "1년 전", "일년 전", "2025", "2024")
SUGGEST = chat.EXAMPLES + ["9월 많이 만든 품목 5개", "9월 가장 많이 만든 분류는?", "면류 최근 8주 추이",
                           "9월 면류랑 떡류 비교", "계획보다 적게 만든 품목은?", "9월 면류 왜 줄었어?",
                           "다음 주 예측은?", "왜 그렇게 예측했어?", "최근 4주 생산 얼마나 줄었어?"]


def normalize(q: str) -> str:
    out = q
    for pat, rep in NORMALIZE:
        out = re.sub(pat, rep, out)
    return re.sub(r"\s+", " ", out).strip()


def groups_in(q: str) -> list:
    """질문에 나온 분류 (긴 이름부터 지워 가며 찾음: '냉쫄면류' 안의 '면류'를 따로 세지 않게)."""
    found, rest = {}, q
    for alias in sorted(chat.GROUP_ALIAS, key=len, reverse=True):
        i = rest.find(alias)
        if i >= 0:
            g = chat.GROUP_ALIAS[alias]
            found.setdefault(g, i)
            rest = rest.replace(alias, " " * len(alias))   # 자리는 그대로 두어 질문 속 순서를 지킴
    return sorted(found, key=found.get)


def a_trend(q, t, p, sql, best=None):
    weeks = [r[0] for r in sql("weeks")]
    m = re.search(r"(\d+)\s*주(?!가)", q) if not best else None
    asked = p
    if best and best.get("unit") == "month":   # '가장 많이 만든 달은?' → 달끼리
        return a_month_best(q, t, p if (p is not None and "월" in p[2] and "주" not in p[2]) else None, sql, best)
    if best and p is not None and "월" in p[2] and "주" not in p[2]:   # '9월이 제일 적었어?' → 달끼리
        return a_month_best(q, t, p, sql, best)
    if best:   # '지난주가 제일 많았어?' → 최근 8주 안에서 그 주가 몇 위인지
        p = None
    if p is not None and not m:
        ws, we = _day(p[0] - pd.Timedelta(days=p[0].dayofweek)), _day(p[1])
        name = p[2]
    else:
        n = max(2, min(int(m.group(1)) if m else 8, len(weeks)))
        ws, we, name = weeks[-n], weeks[-1], f"최근 {n}주"
    rows = sql("trend", t["kind"], ws=ws, we=we, **_kp(t))
    have = {r[0]: r[1] for r in rows}
    wk = [w for w in weeks if ws <= w <= we]
    vals = [(w, have.get(w, 0.0)) for w in wk]
    who = "완제품" if t["kind"] == "all" else t["name"]
    if not vals:
        return _ans(f"{name} {who} 생산 기록이 없어요.", basis=BASIS, kind="trend")
    (w0, v0), (w1, v1) = vals[0], vals[-1]
    hi = max(vals, key=lambda x: x[1])
    lo = min(vals, key=lambda x: x[1])
    text = (f"{name} {who} 주별 생산이에요. {pd.Timestamp(w0):%m.%d} 주 {_fmt(v0)} → {pd.Timestamp(w1):%m.%d} 주 {_fmt(v1)}"
            + (f" ({_pct_txt(_pct(v1, v0))})." if v0 else "."))
    bullets = [f"{pd.Timestamp(w):%m.%d} 주: {_fmt(v)}" for w, v in vals]
    bullets.append(f"가장 많은 주 {pd.Timestamp(hi[0]):%m.%d} 주 {_fmt(hi[1])}, 가장 적은 주 {pd.Timestamp(lo[0]):%m.%d} 주 {_fmt(lo[1])}")
    if best:
        order = sorted(vals, key=lambda x: x[1], reverse=not best["low"])
        top = order[0]
        word = "적은" if best["low"] else "많은"
        aw = _day(asked[0] - pd.Timedelta(days=asked[0].dayofweek)) if asked is not None else None
        if aw in dict(vals) and asked[0] == asked[1] - pd.Timedelta(days=5):
            rk_ = [w for w, _ in order].index(aw) + 1
            head = (f"네, {asked[2]}{_iga(asked[2])} {name} 중 가장 {word} 주예요 ({_fmt(dict(vals)[aw])})." if rk_ == 1
                    else f"아니요, {asked[2]}{_eun(asked[2])} {name} 중 {rk_}번째로 {word} 주예요 ({_fmt(dict(vals)[aw])}). "
                         f"가장 {word} 주: {pd.Timestamp(top[0]):%m.%d} 주 ({_fmt(top[1])}).")
        else:
            head = f"{name} 중 {who} 생산이 가장 {word} 주: {pd.Timestamp(top[0]):%m.%d} 주 ({_fmt(top[1])})."
        text = head
    r = _ans(text, bullets, f"기준: 주(월~토) 실적 합계, 실적 날짜 = 작업지시 계획 날짜, {BASIS}",
             ["이번 주 예측은?", f"지난주 {'' if t['kind'] == 'all' else t['name'] + ' '}생산 얼마나 늘었어?".replace("  ", " ")], "trend")
    r["chart"] = {"labels": [f"{pd.Timestamp(w):%m.%d}" for w, _ in vals], "values": [round(v) for _, v in vals]}   # 화면에서 쓰고 싶으면
    return r


def a_month_best(q, t, p, sql, best):
    rows = sql("monthly", t["kind"], **_kp(t))
    data_end = pd.Timestamp(sql("data_end")[0][0])
    who = "완제품" if t["kind"] == "all" else t["name"]
    word = "적은" if best["low"] else "많은"
    full = [(m, v) for m, v in rows if pd.Timestamp(m + "-01") + pd.offsets.MonthEnd(0) <= data_end]
    order = sorted(full, key=lambda x: x[1], reverse=not best["low"])
    am = f"{p[0]:%Y-%m}" if p is not None else None
    nm = lambda m: f"{int(m[5:])}월"  # noqa: E731
    if not order:
        return _ans("비교할 수 있는 달이 없어요.", basis=BASIS, kind="trend")
    if am is None:
        text = (f"집계가 끝난 달 {len(order)}개 중 {who} 생산이 가장 {word} 달: {nm(order[0][0])} ({_fmt(order[0][1])})."
                + (f" {data_end.month}월은 월말까지 실적이 없어 비교에서 제외했어요." if len(full) < len(rows) else ""))
    elif am in dict(full):
        k = [m for m, _ in order].index(am) + 1
        text = (f"네, {nm(am)}{_iga(nm(am))} 집계가 끝난 달 중 {who} 생산이 가장 {word} 달이에요 ({_fmt(dict(full)[am])})." if k == 1
                else f"아니요, {nm(am)}{_eun(nm(am))} 집계가 끝난 달 {len(order)}개 중 {k}번째로 {word} 달이에요 ({_fmt(dict(full)[am])}). "
                     f"가장 {word} 달: {nm(order[0][0])} ({_fmt(order[0][1])}).")
    else:
        text = f"{nm(am)}{_eun(nm(am))} 월말까지 실적이 없어 비교에서 제외했어요. 집계가 끝난 달 중 가장 {word} 달: {nm(order[0][0])} ({_fmt(order[0][1])})."
    bullets = [f"{nm(m)}: {_fmt(v)}" + ("" if (m, v) in full else f" ({data_end:%m/%d}까지)") for m, v in rows]
    return _ans(text, bullets, f"기준: 달별 실적 합계, 집계가 끝난 달끼리 비교, {BASIS}", ["면류 최근 8주 추이", "9월 가장 많이 만든 분류는?"], "trend")


def a_pair(q, gs, p, sql):
    if p is None:
        lw = core.next_week() - pd.Timedelta(weeks=1)
        p = (lw, lw + pd.Timedelta(days=5), f"지난주({lw:%m.%d} 주)")
    s, e, name = p[0], p[1], p[2]
    g1, g2 = gs[0], gs[1]
    got = {r[0]: r[1] for r in sql("group_pair", s=s, e=e, g1=g1, g2=g2)}
    a, b = got.get(g1, 0.0), got.get(g2, 0.0)
    if a == b:
        text = f"{name} {g1} {_fmt(a)}, {g2} {_fmt(b)}로 같아요."
    else:
        big, small = (g1, g2) if a > b else (g2, g1)
        text = f"{name} {g1} {_fmt(a)}, {g2} {_fmt(b)}{_ieyo(_fmt(b))}. {big}{_iga(big)} {_fmt(abs(a - b))} 더 많이 만들었어요."
    if len(gs) > 2:
        text = f"두 분류까지만 비교해요. {g1}{_wa(g1)} {g2}만 보여 드릴게요. " + text
    tot = sum(r[1] for r in sql("rank_group", s=s, e=e)) or 1
    bullets = [f"{g}: 완제품 생산의 {v / tot * 100:.0f}%" for g, v in ((g1, a), (g2, b))]
    return _ans(text, bullets, f"기준: {name}, 실적 합계, {BASIS}", [f"{name.split('(')[0]} 가장 많이 만든 분류는?"], "compare")


def _ro(word) -> str:
    """'(으)로' 대신 받침에 맞게. 받침 없음·ㄹ 받침 → 로, 그 밖의 받침 → 으로 (숫자는 읽는 소리)."""
    s = str(word).rstrip(" ?!.~")
    c = s[-1:] if s else ""
    if "가" <= c <= "힣":
        j = (ord(c) - 0xAC00) % 28
        return "로" if j in (0, 8) else "으로"
    if c.isdigit():
        return "으로" if c in "036" else "로"
    return "로"


def _ieyo(word) -> str:
    """숫자·말 끝 받침에 맞춰 이에요/예요 (chat._wa와 같은 규칙: 과=받침 있음)."""
    return "이에요" if _wa(word) == "과" else "예요"


OFF_TOPIC = ("날씨", "점심", "저녁", "메뉴", "주가", "주식", "뉴스", "노래", "농담")


def is_off_topic(q: str) -> bool:
    """'이번 주가', '지난주가', '최근 4주가'의 '주가'는 주식이 아니라 기간."""
    q2 = re.sub(r"(이번|지난|다음|저번|그 전|전|첫|마지막|기준|이|그|어느|무슨|\d)\s*주가", " ", q)
    return any(w in q2 for w in OFF_TOPIC)


def suggest(q: str, k: int = 3) -> list:
    """못 알아들은 질문과 글자가 가장 비슷한 예시 질문 (difflib, 기본 라이브러리)."""
    import difflib
    sc = sorted(SUGGEST, key=lambda x: -difflib.SequenceMatcher(None, q, x).ratio())
    return list(dict.fromkeys(sc))[:k]


# =====================================================================
# 4. 화면용
# =====================================================================
def _show_sql(x) -> str:
    """화면에 보여 줄 때만 파라미터 값을 넣어 읽기 쉽게 (실행은 파라미터로 함)."""
    sql = x["sql"]
    for k, v in sorted(x["params"].items(), key=lambda kv: -len(kv[0])):
        val = str(v) if isinstance(v, (int, float)) else "'" + str(v).replace("'", "''") + "'"
        sql = re.sub(rf":{k}\b", lambda _m, val=val: val, sql)
    return "\n".join(line.rstrip() for line in sql.splitlines() if line.strip())


def _cell(v):
    return f"{v:,.0f}" if isinstance(v, float) else str(v)


def calc_text(log: list, intent: str) -> str:
    lines = [f"질문 → 의도 '{intent}' → SQL {len(log)}개 실행 (읽기 전용, 표: production, item_flags, search_weekly)"]
    for x in log:
        lines += ["", f"-- {x['title']}", _show_sql(x) + ";", "→ " + " | ".join(x["columns"])]
        lines += ["  " + " | ".join(_cell(v) for v in r) for r in x["rows"][:5]]
        if len(x["rows"]) > 5:
            lines.append(f"  … 총 {len(x['rows'])}행")
        if not x["rows"]:
            lines.append("  (결과 없음)")
    return "\n".join(lines)


# =====================================================================
# 3-3. 팀원 질문에서 나온 것: 예측 상위 품목, 계획 점검, 계획 차이 순위, 사용법 안내, 못 하는 질문
# =====================================================================
BIG4 = ["면류", "떡볶이", "수제비", "떡류"]   # 앱 생산 계획 화면과 같음
STAT_WORDS = re.compile(r"중앙값|중간값|표준편차|분산|사분위|최빈값|상관")
EXPORT_WORDS = re.compile(r"엑셀|csv|pdf|파일로|내보내|다운로드|다운 받|저장해")
UPLOAD_WORDS = re.compile(r"업로드|올려야|올리는|넣어야|넣는 법|데이터 넣기|어떤 파일|무슨 파일|필요한 파일")
EQUIP_WORDS = re.compile(r"설비|기계|라인 상태|고장|가동률|가동 상황")
PLAN_MISSING = re.compile(r"(계획|플랜).{0,10}(입력\s*안|입력안|안 넣|안넣|미입력|비어)|(입력\s*안|입력안|안 넣|미입력).{0,10}(계획|품목)")
PLAN_CHECK = re.compile(r"계획 점검|계획점검|재확인|먼저 (봐야|확인|볼)")
PLAN_GAP = re.compile(r"차이가?\s*(가장|제일)\s*(큰|많이 난)|(가장|제일)\s*많이 빗나간|오차가?\s*(가장|제일)\s*큰|차이\s*큰")
FWD = re.compile(r"이번 주|이번주|다음 주|다음주|만들어야|만들까|만들 품목|만들 거|예상|예측")
MORE = re.compile(r"더 만들어야|더 만들|늘려야|더 생산")
TOPW = re.compile(r"가장 많이|제일 많이|상위|순위|top|많이 만들어야|많이 만들 ")

LABEL = {"app_howto": "help", "term": "help", "forecast_daily": "forecast", "plan_gap_avg": "plan", "forecast_top": "forecast", "forecast_more": "forecast", "plan_check": "plan", "plan_gap": "plan",
         "plan_missing": "plan", "guide_export": "help", "guide_upload": "help", "equipment": "nodata",
         "trend_pair": "trend"}


def label_of(intent: str) -> str:
    """새 세부 의도 → 팀 라벨(의도_설명 시트 15가지)."""
    return LABEL.get(intent, intent)


def _fc(level):
    return core.forecast_payload(level)


def a_forecast_rank(q, t, mode):
    """이번 주(다음 주) 예측 상위 품목 / 지난주(또는 입력한 계획)보다 더 만들어야 할 품목. 숫자는 앱 예측(core) 그대로."""
    fc = _fc("item")
    nxt = bool(re.search(r"다음 주|다음주", q))
    h = 1 if nxt else 0
    m = re.search(r"(\d+)\s*(개|위|가지)", q)
    n = max(1, min(int(m.group(1)), 20)) if m else 5
    mine = core.load_my_plan().get("values", {}) if not nxt else {}
    rows = [r for r in fc["rows"] if len(r["weeks"]) > h and (t["kind"] != "group" or r["group"] == t["key"])]
    wk = rows[0]["weeks"][h]["week"] if rows else ""
    when = f"{'다음 주' if nxt else '이번 주'}({wk} 주)"
    where = "" if t["kind"] != "group" else f"{t['name']} "
    pred = lambda r: r["weeks"][h]["pred"]  # noqa: E731
    if mode == "top":
        pick = sorted([r for r in rows if pred(r) > 0], key=lambda r: (-pred(r), r["key"]))[:n]
        text = f"{when} {where}예상 생산량이 가장 큰 품목 {len(pick)}개예요." if pick else f"{when} {where}예상 생산이 있는 품목이 없어요."
        bullets = [f"{i}. {r['name']} ({r['group']}): 예상 {_fmt(pred(r))}" + ("" if nxt else f", 지난주 {_fmt(r['last'])}")
                   for i, r in enumerate(pick, 1)]
        basis = f"기준: 기준 주 {fc['start']} 주, 모델 {fc['model']}, 품목 예측은 분류보다 많이 빗나가요(100개당 약 54개), {BASIS}"
    else:
        def base(r):
            return (int(mine[r["key"]]), "입력한 계획") if r["key"] in mine else (r["last"], "지난주 실적")
        cand = [(r, pred(r) - base(r)[0]) for r in rows]
        pick = sorted([c for c in cand if c[1] > 0], key=lambda c: (-c[1], c[0]["key"]))[:n]
        text = (f"{when} {where}예상이 지난주 실적(계획을 넣은 품목은 입력한 계획)보다 많은 품목 {len(pick)}개예요."
                if pick else f"{when} {where}예상이 지난주나 입력한 계획보다 많은 품목이 없어요.")
        bullets = [f"{i}. {r['name']}: 예상 {_fmt(pred(r))}, {base(r)[1]} {_fmt(base(r)[0])} (+{_fmt(d)})" for i, (r, d) in enumerate(pick, 1)]
        basis = f"기준: 기준 주 {fc['start']} 주, 모델 {fc['model']}, '더 만들어야'는 예측이 비교 기준보다 큰 양이에요(계획을 대신하지 않아요), {BASIS}"
    return _ans(text, bullets, basis, ["이번 주 예측은?", "생산계획이 아직 입력 안 된 품목은?"], "forecast")


def _group_check():
    """앱 생산 계획 화면의 '분류별 계획 점검'과 같은 규칙: 큰 4개 분류, 예상 있는 품목 계획이 다 들어오면
    차이 = |계획 − 모델| ÷ 둘 중 큰 값 > 30%면 재확인 (static/app.js groupCheck와 같음)."""
    mine = core.load_my_plan().get("values", {})
    items, groups = _fc("item")["rows"], _fc("group")["rows"]
    base = [r for r in items if r["next"] > 0 or r["last"] > 0 or r["last_plan"] > 0]
    out = []
    for g in groups:
        its = [r for r in base if r["group"] == g["name"] and r["next"] > 0]
        n_in = sum(1 for r in its if r["key"] in mine)
        plan = sum(int(mine[r["key"]]) for r in base if r["group"] == g["name"] and r["key"] in mine)
        full = len(its) > 0 and n_in == len(its)
        gap = abs(plan - g["next"]) / max(plan, g["next"]) * 100 if full and max(plan, g["next"]) > 0 else None
        out.append({"name": g["name"], "plan": plan, "next": g["next"], "n_in": n_in, "n_all": len(its), "full": full,
                    "gap": gap, "big": g["name"] in BIG4, "flag": g["name"] in BIG4 and gap is not None and gap > 30})
    return out, mine


def a_plan_check(q, sql):
    chk, mine = _group_check()
    big = [g for g in chk if g["big"]]
    flagged = sorted([g for g in big if g["flag"]], key=lambda g: -g["gap"])
    week = f"{core.next_week():%m.%d} 주"
    hist = sql("plan_hit_group")
    hist_line = ("참고(지난 기록): 실적이 계획 ±10% 안에 든 날이 가장 적은 분류는 "
                 f"{hist[0][0]} ({hist[0][2]:.0f}%)예요." if hist else "")
    if flagged:
        text = f"이번 주({week}) 계획에서 먼저 다시 볼 분류: {', '.join(g['name'] for g in flagged)}."
        bullets = [f"{g['name']}: 계획 {_fmt(g['plan'])}, 예측값 {_fmt(g['next'])}, 차이 {g['gap']:.0f}%" for g in flagged]
    elif all(g["full"] for g in big):
        text = f"이번 주({week}) 큰 4개 분류 모두 계획과 예측값 차이가 30% 이하예요."
        bullets = [f"{g['name']}: 계획 {_fmt(g['plan'])}, 예측값 {_fmt(g['next'])}, 차이 {g['gap']:.0f}%" for g in big]
    else:
        n_in = sum(g["n_in"] for g in big)
        n_all = sum(g["n_all"] for g in big)
        text = (f"이번 주({week}) 계획이 아직 다 입력되지 않아서 분류별 계획 점검을 할 수 없어요 "
                f"(큰 4개 분류 품목 {n_all}개 중 {n_in}개 입력). 생산 계획 화면에서 계획을 넣으면 차이 30% 넘는 분류를 '재확인 필요'로 표시해요.")
        bullets = [f"{g['name']}: 품목 {g['n_all']}개 중 {g['n_in']}개 입력" for g in big]
    if hist_line:
        bullets.append(hist_line)
    r = _ans(text, bullets, "기준: 큰 4개 분류(면류, 떡볶이, 수제비, 떡류), 차이 = |계획 − 예측값| ÷ 둘 중 큰 값, "
             "차이가 30%를 넘으면 계획을 다시 확인해 주세요. 계획 수량은 직접 결정해요", ["생산계획이 아직 입력 안 된 품목은?", "지난주 계획과 차이가 가장 큰 품목은?"], "plan")
    return r


def a_plan_missing(q):
    mine = core.load_my_plan().get("values", {})
    items = [r for r in _fc("item")["rows"] if r["next"] > 0]
    miss = sorted([r for r in items if r["key"] not in mine], key=lambda r: (-r["next"], r["key"]))
    week = f"{core.next_week():%m.%d} 주"
    if not miss:
        return _ans(f"이번 주({week}) 예상이 있는 품목 {len(items)}개 모두 계획이 입력돼 있어요.", basis="기준: 생산 계획 화면에 입력한 계획", kind="plan")
    text = (f"이번 주({week}) 계획이 아직 하나도 입력되지 않았어요 (예상이 있는 품목 {len(items)}개)." if len(miss) == len(items)
            else f"이번 주({week}) 예상이 있는 품목 {len(items)}개 중 {len(miss)}개는 계획이 아직 입력되지 않았어요.")
    bullets = [f"{r['name']} ({r['group']}): 예상 {_fmt(r['next'])}" for r in miss[:8]]
    if len(miss) > 8:
        bullets.append(f"… 외 {len(miss) - 8}개 (예상이 큰 순)")
    bullets.append("생산 계획 화면에서 입력하거나 '빈칸을 예상으로 채우기'를 누르면 돼요")
    return _ans(text, bullets, "기준: 생산 계획 화면에 입력한 계획(이 컴퓨터의 PlanCast에 저장된 값)", ["분류별 계획 점검에서 먼저 볼 건?"], "plan")


def a_plan_gap(q, t, p, sql):
    if p is None:
        lw = core.next_week() - pd.Timedelta(weeks=1)
        p = (lw, lw + pd.Timedelta(days=5), f"지난주({lw:%m.%d} 주)")
    s, e, name = p[0], p[1], p[2]
    m = re.search(r"(\d+)\s*(개|위|가지)", q)
    n = max(1, min(int(m.group(1)), 20)) if m else 5
    rows = sql("plan_gap", t["kind"] if t["kind"] != "item" else "all", f"[{name}]", s=s, e=e, n=n,
               **({"key": t["key"]} if t["kind"] == "group" else {}))
    if not rows:
        return _ans(f"{name}에는 계획과 실적이 30 이상인 품목이 없어요.", basis=BASIS, kind="plan")
    _, nm, pl, rs, df = rows[0]
    text = f"{name} 계획과 실적 차이가 가장 큰 품목: {nm} (계획 {_fmt(pl)}, 실적 {_fmt(rs)}, {'+' if df >= 0 else '−'}{_fmt(abs(df))})."
    bullets = [f"{i}. {r[1]}: 계획 {_fmt(r[2])}, 실적 {_fmt(r[3])} ({'+' if r[4] >= 0 else '−'}{_fmt(abs(r[4]))}, "
               f"{'계획보다 많이' if r[4] >= 0 else '계획보다 적게'})" for i, r in enumerate(rows, 1)]
    return _ans(text, bullets, f"기준: {name}, 계획 또는 실적이 30 이상인 품목, 차이 = 실적 − 계획, 실적 날짜 = 작업지시 계획 날짜, {BASIS}",
                ["계획보다 적게 만든 품목은?", "분류별 계획 점검에서 먼저 볼 건?"], "plan")


def a_guide(kind):
    if kind == "guide_export":
        return _ans("엑셀 파일은 각 화면 오른쪽 위 '내보내기' 버튼으로 받을 수 있어요.",
                    ["내용: 지금 보는 표(검색, 정렬 그대로) 또는 기간별 생산 데이터(분류, 품목 / 일, 주, 월)",
                     "형식: 엑셀, CSV, PDF",
                     "기간: 다음 1주, 2주, 4주, 지난 3개월 또는 달력에서 고르기 (지난 기간은 계획과 실적, 앞으로는 예상과 범위)",
                     "엑셀은 맨 앞 '설명' 시트에 칸 뜻이 들어가요"],
                    "기준: PlanCast 화면 안내 (챗봇은 파일을 직접 만들지 않아요)", ["이번 주 예측은?"], "help")
    if kind == "guide_upload":
        return _ans("예측에 쓰는 데이터는 왼쪽 메뉴 맨 아래 '데이터 넣기'에서 올려요.",
                    ["MES 엑셀 (생산 계획, 실적)",
                     "네이버 데이터랩 검색량 (일간, 한 번에 받은 파일)",
                     "공휴일 표",
                     "올리면 종류를 알아서 구분하고, 미리보기를 본 뒤 [반영]을 누르면 1~2분 안에 표, 예측, 챗봇이 새 기준 주로 바뀌어요",
                     "원래 데이터는 그대로 두고, '원래 데이터로 되돌리기'도 있어요"],
                    "기준: PlanCast 화면 안내", ["이번 주 예측은?"], "help")
    return _ans("설비 상태는 MES 데이터에 없어서 답할 수 없어요. 현장 화면의 설비 현황은 예시 데이터예요.",
                [], "기준: MES 제공 데이터(생산 계획, 실적, 작업지시)", ["지난주 생산 얼마나 늘었어?", "이번 주 예측은?"], "nodata")


def a_trend_pair(q, gs, p, sql):
    """'면류와 냉쫄면류 추이 비교' → 두 분류 주별 숫자를 같이."""
    weeks = [r[0] for r in sql("weeks")]
    m = re.search(r"(\d+)\s*주(?!가)", q)
    if p is not None and not m:
        ws, we, name = _day(p[0] - pd.Timedelta(days=p[0].dayofweek)), _day(p[1]), p[2]
    else:
        n = max(2, min(int(m.group(1)) if m else 8, len(weeks)))
        ws, we, name = weeks[-n], weeks[-1], f"최근 {n}주"
    wk = [w for w in weeks if ws <= w <= we]
    ser = {}
    for g in gs[:2]:
        got = {r[0]: r[1] for r in sql("trend", "group", f"[{g}]", ws=ws, we=we, key=g)}
        ser[g] = [got.get(w, 0.0) for w in wk]
    g1, g2 = gs[0], gs[1]
    a, b = sum(ser[g1]), sum(ser[g2])
    text = f"{name} {g1}{_wa(g1)} {g2} 주별 생산이에요. 합계 {g1} {_fmt(a)}, {g2} {_fmt(b)}."
    if len(gs) > 2:   # 세 분류 이상은 앞의 두 개만
        text = f"추이는 두 분류까지만 같이 비교해요. {g1}{_wa(g1)} {g2}만 보여 드릴게요. " + text
    bullets = [f"{pd.Timestamp(w):%m.%d} 주: {g1} {_fmt(ser[g1][i])}, {g2} {_fmt(ser[g2][i])}" for i, w in enumerate(wk)]
    r = _ans(text, bullets, f"기준: 주(월~토) 실적 합계, 실적 날짜 = 작업지시 계획 날짜, {BASIS}",
             [f"{g1} 최근 8주 추이", f"{g2} 최근 8주 추이"], "trend")
    r["chart"] = {"labels": [f"{pd.Timestamp(w):%m.%d}" for w in wk], "values": [round(v) for v in ser[g1]],
                  "series": [{"name": g, "values": [round(v) for v in ser[g]]} for g in (g1, g2)]}
    return r


# =====================================================================
# 3-4. 팀원 test 질문에서 나온 것: 용어 설명, 앱 사용법, 물어볼 수 있는 것, 예측 근거, 계획 특이사항, 일별 예측, 평균 차이
# =====================================================================
HELP_ASK = re.compile(r"(뭐|뭘|무엇|어디)\s*(까지|를|을)?\s*물어|물어볼 수 있|질문할 수 있|뭐 할 수 있|무엇을 할 수")
APP_HOWTO = re.compile(r"(앱|어플|플랜캐스트|plancast|화면|프로그램).{0,8}(사용법|쓰는 법|사용하는 법|어떻게 (써|쓰|사용))|^(사용법|쓰는 법)")
WHY_TERM = re.compile(r"뭐야|뭐예요|뭔가요|무슨|의미|뜻|이란|란\s|설명|왜")
EXPLAIN_SEARCH = re.compile(r"검색.{0,20}(예측|근거|눈에 띄|영향|중요)|(예측|근거).{0,20}검색")
DAILY = re.compile(r"일별|하루하루|요일별|날마다|매일|하루에")


def _glossary():
    f, names = core.item_flags(), core.item_names()
    pick = lambda k: ", ".join(names.get(c, c) for c, v in f.items() if v[k])  # noqa: E731
    return [
        ("계절 품목", ["계절 품목", "계절품목"],
         f"한철에만 만드는 품목이에요 ({pick('seasonal') or '없음'}). 최근 4주 생산이 없어도 생산 중단으로 단정하지 않고 '계절 품목'으로 표시해요."),
        ("계획 100 고정", ["100 고정", "100고정", "계획 고정"],
         f"MES 계획이 대부분 100으로 들어와 있는 품목이에요 ({pick('fixed') or '없음'}). 실적과 단위가 달라 보여서 표시만 하고 계획 정확도에서 빼지는 않아요. "
         "100으로 입력하는 이유는 MES 기록만으로 알 수 없어요."),
        ("몰아서 생산", ["몰아서 생산", "몰아서 만드", "몰아서"],
         "첫 생산일부터 마지막 생산일까지 생산한 주가 전체의 절반 미만인 품목이에요. 분류별 예측값을 먼저 확인해 주세요."),
        ("4주째 생산 없음", ["4주째", "생산 없음"],
         "최근 4주 동안 생산 기록이 없지만 전에는 만들던 품목이에요. 계절 품목은 여기서 빼고 '계절 품목'으로 따로 표시해요."),
        ("예측 범위", ["예측 범위", "예상 범위", "p10", "p90", "범위"],   # 화면 이름 (예상 범위는 옛 이름)
         "실제 생산이 이 안에 들어올 것으로 보는 범위예요(P10~P90). 지난 15주 동안 1주 앞은 10번 중 약 7번 이 안에 들었어요(분류 단위). "
         "팀 모델을 못 불러올 때 나오는 '참고 범위'는 최근 4주 흔들림(± 표준편차)이라 통계적 구간은 아니에요."),
        ("기준 주", ["기준 주", "기준주"],
         "데이터 마지막 주의 다음 주예요. 오늘 날짜가 아니라 데이터에 따라 정해지고, 지난주 = 기준 주 바로 앞 주예요."),
        ("일평균(참고)", ["일평균", "하루 평균 예상"],
         "주 예상 ÷ 6일이에요. 몰아서 만드는 품목이 많아서 실제 하루 생산과는 달라요."),
        ("재확인 필요", ["재확인 필요", "재확인"],
         "생산 계획 화면에서 큰 4개 분류(면류, 떡볶이, 수제비, 떡류)의 계획과 예측값 차이가 30%를 넘으면 붙는 표시예요. 계획 수량은 직접 결정해요."),
        ("달성률", ["달성률"], "실적 ÷ 계획이에요. 실적 날짜는 작업지시 계획 날짜 기준이에요."),
    ]


def term_asked(q: str):
    if not WHY_TERM.search(q):
        return None
    ql = q.lower()
    for name, keys, text in _glossary():
        if any(k in ql for k in keys):
            if name == "예측 범위" and not re.search(r"예측 범위|예상 범위|p10|p90|범위(가|는|란|이)?\s*(뭐|무슨|의미|뜻)", ql):
                continue
            if name == "4주째 생산 없음" and "생산 없음" in ql and not re.search(r"생산 없음(이|은|는|이란)?\s*(뭐|무슨|의미|뜻)", ql) and "4주째" not in ql:
                continue
            if name == "재확인 필요" and not re.search(r"재확인(이|은|는|이란| 필요)", ql):
                continue
            return name, text
    return None


def a_term(name, text):
    return _ans(f"'{name}'{_eun(name.replace('(참고)', ''))} {text}", [], "기준: PlanCast 품목 분류",
                ["뭐 물어볼 수 있어?", "앱 사용법 알려줘"], "help")


def a_app_howto():
    return _ans("PlanCast는 왼쪽 메뉴에서 화면을 골라 써요.",
                ["생산 현황: 이번 주 예상, 지난주 생산, 증감, 생산 흐름 그래프(일, 주, 월)",
                 "품목: 품목별 이번 주, 4주 예상 표 (검색, 분류 필터, 정렬)",
                 "생산 계획: 이번 주 계획을 직접 입력하고 예측과 비교, 큰 4개 분류는 차이 30% 넘으면 '재확인 필요'",
                 "계획 점검: 지난 계획이 실적과 얼마나 맞았는지 (분류별, 주별 히트맵, 품목별)",
                 "현장: 주 단위 달성률, 작업지시",
                 "데이터 넣기: MES 엑셀, 검색량, 공휴일을 올리면 예측까지 다시 계산",
                 "각 화면 오른쪽 위 '내보내기': 엑셀, CSV, PDF",
                 "오른쪽 아래 챗봇 싸리: 숫자를 물어보면 앱 데이터로 계산해서 답해요 (\"뭐 물어볼 수 있어?\")"],
                "기준: PlanCast 화면 안내", ["뭐 물어볼 수 있어?", "엑셀로 받으려면?"], "help")


def a_forecast_daily(q, t):
    """일별 예측은 따로 없음 → 주 예상 ÷ 6일 참고값 (앱의 '일평균(참고)'와 같은 규칙)."""
    fc = _fc("group")
    rows = fc["rows"] if t["kind"] != "group" else [r for r in fc["rows"] if r["key"] == t["key"]]
    tot = sum(r["next"] for r in rows)
    who = "완제품" if t["kind"] != "group" else t["name"]
    text = (f"일별 예측은 따로 만들지 않아요. 이번 주({fc['start'][5:]} 주) {who} 주 예상은 {_fmt(tot)}이고, "
            f"6일로 나누면 하루 약 {_fmt(tot / 6)}{_ieyo(_fmt(tot / 6))} (참고값).")
    bullets = [f"{r['name']}: 주 {_fmt(r['next'])}, 하루 약 {_fmt(r['next'] / 6)}" for r in rows] + \
              ["몰아서 만드는 품목이 많아서 실제 하루 생산은 이 숫자와 많이 달라요. 생산 현황 그래프에서 '일' 단위로 바꾸면 같은 참고값을 볼 수 있어요"]
    return _ans(text, bullets, f"기준: 기준 주 {fc['start']} 주, 모델 {fc['model']}, 일평균 = 주 예상 ÷ 6일(월~토), {BASIS}",
                ["이번 주 예측은?", "이번 주 가장 많이 만들 품목은?"], "forecast")


def a_plan_gap_avg(q, t, p, sql):
    if p is None:
        lw = core.next_week() - pd.Timedelta(weeks=1)
        p = (lw, lw + pd.Timedelta(days=5), f"지난주({lw:%m.%d} 주)")
    s, e, name = p[0], p[1], p[2]
    m = re.search(r"(\d+)\s*(개|위|가지)", q)
    n = max(1, min(int(m.group(1)), 20)) if m else 5
    rows = sql("plan_gap_avg", t["kind"] if t["kind"] != "item" else "all", f"[{name}]", s=s, e=e, n=n,
               **({"key": t["key"]} if t["kind"] == "group" else {}))
    if not rows:
        return _ans(f"{name}에는 계획과 실적이 30 이상인 품목이 없어요.", basis=BASIS, kind="plan")
    text = f"{name} 계획과 실적의 하루 평균 차이가 가장 큰 품목: {rows[0][1]} (하루 평균 {_fmt(rows[0][3])}, {rows[0][2]}일)."
    bullets = [f"{i}. {r[1]}: 하루 평균 {_fmt(r[3])} ({r[2]}일, 계획 {_fmt(r[4])}, 실적 {_fmt(r[5])})" for i, r in enumerate(rows, 1)]
    return _ans(text, bullets, f"기준: {name}, 계획이나 실적이 있는 날만, 하루 차이 = |실적 − 계획|의 평균, 계획 또는 실적 합이 30 이상이고 3일 이상 있는 품목, {BASIS}",
                ["계획과 차이가 가장 큰 품목은?", "계획보다 적게 만든 품목은?"], "plan")


def classify(q: str):
    """정규화한 질문 → (의도, 대상, 기간, 순위 설정, 분류 목록)."""
    t, p = chat._target(q), chat._period(q)
    gs = groups_in(q)
    if is_off_topic(q):
        return "unknown", t, p, None, gs
    if any(w in q for w in NOPERIOD_WORDS):
        return "noperiod", t, p, None, gs
    ql = q.lower()
    if HELP_ASK.search(q):
        return "help", t, p, None, gs
    if APP_HOWTO.search(ql):
        return "app_howto", t, p, None, gs
    if term_asked(q):
        return "term", t, p, None, gs
    if EXPLAIN_SEARCH.search(q):
        return "explain", t, p, None, gs
    if EQUIP_WORDS.search(q):
        return "equipment", t, p, None, gs
    if EXPORT_WORDS.search(ql):
        return "guide_export", t, p, None, gs
    if UPLOAD_WORDS.search(q):
        return "guide_upload", t, p, None, gs
    if PLAN_MISSING.search(q):
        return "plan_missing", t, p, None, gs
    if PLAN_CHECK.search(q) or ("계획" in q and re.search(r"특이사항|특이한|이상한 점|눈에 띄", q)):
        return "plan_check", t, p, None, gs
    if PLAN_GAP.search(q):
        return ("plan_gap_avg" if "평균" in q else "plan_gap"), t, p, None, gs
    if DAILY.search(q) and FWD.search(q):
        return "forecast_daily", t, p, None, gs
    if any(w in q for w in TREND_WORDS):
        return ("trend_pair" if len(gs) >= 2 else "trend"), t, p, None, gs
    q_past = re.sub(r"(지난주|지난 주|저번 주|저번주)\s*(보다|대비|에 비해|랑 비교|와 비교|하고 비교)", " ", q)   # '지난주보다'는 비교 기준
    if FWD.search(q) and not re.search(r"지난주|지난 주|저번|지난달|\d+\s*월", q_past):
        if MORE.search(q):
            return "forecast_more", t, p, None, gs
        if TOPW.search(ql) and not any(w in q for w in UP_WORDS + DOWN_WORDS):
            return "forecast_top", t, p, None, gs
    rk = rank_request(q)
    if rk and rk.get("best_week"):
        return "trend", t, p, rk, gs
    if rk:
        return "rank", t, p, rk, gs
    if len(gs) >= 2 and t["kind"] != "item" and not any(w in q for w in ("예측", "예상", "계획")):
        return "pair", t, p, None, gs
    return chat._intent(q, t, p), t, p, None, gs



# =====================================================================
# 3-4. 되묻기 (가드레일): 애매하면 바로 답하지 않고 버튼으로 확인
#   ① 품목 이름 일부만 말함 ("감자 수제비", "냉면사리") → 어느 품목인지 + 분류 전체
#   ② 기간이 없음 ("면류 얼마나 만들었어?") → 질문은 그대로 두고 기간만 붙인 버튼
# =====================================================================
CLARIFY_INTENTS = {"compare", "reason", "plan", "status", "trend", "plan_gap", "plan_gap_avg", "forecast", "forecast_daily"}
CLARIFY_STOP = {"오늘", "어제", "이번", "지난", "다음", "최근", "우리", "계획", "생산", "실적", "예측", "예상", "품목", "분류",
                "얼마", "얼마나", "이번주", "지난주", "다음주", "지난달", "이번달", "추이", "비교",
                "만든", "만들", "좋은", "요리", "가는", "부드러운", "매콤", "달콤"}   # 품목 이름에 들어 있지만 질문에서는 보통 다른 뜻
JOSA = re.compile(r"(으로|에서|이랑|하고|까지|부터|은|는|이|가|을|를|도|만|의|로|에|랑|과|와)$")
PERIOD_CHOICES = ["지난주", "지난달", "최근 4주"]


def _known(x: str) -> bool:
    n = chat._norm(x)
    return n in _alias() or any(n in it[2] for it in chat._items())


def _alias() -> set:
    return {chat._norm(a) for a in list(chat.GROUP_ALIAS) + list(chat.KEYWORD.values())}   # "냉면", "쫄면"은 분류로 봄


def _name_words(q0: str) -> list:
    """질문의 한글 낱말 [(원래 낱말, 조사 뗀 낱말)] (2글자 이상, 기간·일반 단어 제외).
    조사는 뗀 말이 품목·분류 이름에 있을 때만 뗌 ("떡볶이"의 '이'는 그대로)."""
    out = []
    for w in re.findall(r"[가-힣A-Za-z0-9]+", q0):
        x = w
        if not _known(w):
            w2 = JOSA.sub("", w)
            if w2 != w and _known(w2):
                x = w2
        if normalize(x) != x:   # "국수"→면류, "제품"→품목처럼 사전이 바꾸는 말은 품목 이름으로 보지 않음
            continue
        if len(x) >= 2 and x not in CLARIFY_STOP and not re.fullmatch(r"\d+월?", x):
            out.append((w, x))
    return out


def _name_tokens(q0: str) -> list:
    return list(dict.fromkeys(x for _, x in _name_words(q0)))


def item_candidates(q0: str, t: dict) -> list:
    """품목 이름 일부만 말했을 때 후보 품목 [(코드, 이름, 분류)]. 정확히 한 품목을 말했으면 빈 목록."""
    if t["kind"] == "item":
        return []
    toks = [chat._norm(x) for x in _name_tokens(q0)]
    alias = _alias()
    best, n_best = [], 0
    for code, name, nn, grp in chat._items():
        hit = [x for x in toks if x and x in nn]
        if not any(x not in alias for x in hit):   # 분류 이름("떡볶이")만 걸리면 분류 질문으로 봄
            continue
        if len(hit) > n_best:
            best, n_best = [], len(hit)
        if len(hit) == n_best:
            best.append((code, name, grp))
    vol = _item_volume()
    return sorted(best, key=lambda c: -vol.get(c[0], 0))   # 많이 만든 품목부터


def _item_volume() -> dict:
    d = core.fert()
    return d.groupby(d["item_cd"].astype(str))["result_qty"].sum().to_dict()


def _swap(q0: str, words: list, new: str) -> str:
    """질문에서 품목 낱말을 new로 바꾼 버튼 문구. 첫 낱말 자리에 new, 나머지 낱말은 빼고 조사는 남김."""
    out = q0
    for raw, x in words:
        out = out.replace(raw, "\x00" + raw[len(x):], 1)
    if "\x00" not in out:
        return f"{new} {q0}"
    out = out.replace("\x00", new, 1).replace("\x00", "")
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"\s+(은|는|이|가|을|를|도|만|의|로|으로|에|랑|과|와)(?=[\s?!.]|$)", r"\1", out)
    pair = {"은": "은는", "는": "은는", "이": "이가", "가": "이가", "을": "을를", "를": "을를", "과": "과와", "와": "과와"}
    m = re.match(re.escape(new) + r"(은|는|이|가|을|를|과|와)(?=[\s?!.]|$)", out[out.find(new):])
    if m:   # 바뀐 이름의 받침에 맞게 조사 다시 고름 ("2kg는" → "2kg은")
        j = pair[m.group(1)][0 if _has_final(new) else 1]
        i = out.find(new) + len(new)
        out = out[:i] + j + out[i + 1:]
    return out


def _eun2(word: str) -> str:
    return "은" if _has_final(word) else "는"


def _ro2(word: str) -> str:
    c = str(word)[-1:]
    if "가" <= c <= "힣" or c.isdigit():
        return _ro(word)
    return "으로" if _has_final(word) else "로"


def _has_final(word: str) -> bool:
    """읽을 때 끝에 받침이 있는지 (괄호는 건너뜀, kg·g = 그램, 숫자는 읽는 소리)."""
    c = re.sub(r"[)\]\s]+$", "", str(word))[-1:]
    if "가" <= c <= "힣":
        return (ord(c) - 0xAC00) % 28 != 0
    if c.isdigit():
        return c not in "2459"
    return c.lower() in ("g", "m", "l", "n")


def a_clarify_item(q0: str, cands: list) -> dict:
    words = [(w, x) for w, x in _name_words(q0) if any(chat._norm(x) in chat._norm(c[1]) for c in cands)]
    toks = list(dict.fromkeys(x for _, x in words))
    grps = list(dict.fromkeys(c[2] for c in cands))
    btn = [_swap(q0, words, c[1]) for c in cands[:3]]
    if len(grps) == 1:
        btn.append(_swap(q0, words, grps[0] + " 전체"))
    more = f" (모두 {len(cands)}개 중 많이 만든 3개)" if len(cands) > 3 else ""
    word = " ".join(toks) if toks else "말씀하신 이름"
    head = (f"'{word}'{_eun2(word)} '{cands[0][1]}' 말씀이신가요?" if len(cands) == 1
            else f"'{word}'{_ro2(word)} 찾은 품목이 {len(cands)}개예요. 어느 품목인가요?{more}")
    r = _ans(head,
             basis="품목 이름을 정확히 쓰면 바로 답해요", follow=btn, kind="clarify")
    r["clarify"] = "item"
    r["candidates"] = [{"item_cd": c[0], "name": c[1], "group": c[2]} for c in cands]
    r["mood"], r["mood_msg"] = "think", ""
    return r


ATTR_WORDS = {"리뉴얼", "국산", "수입", "rrp", "유통용", "수출용", "쿠팡용", "벌크", "농협", "청양", "5입"}
SIZE = re.compile(r"\d+(\.\d+)?(kg|g)", re.I)


def is_attr(tok: str) -> bool:
    """용량(1kg)이나 표시(리뉴얼·국산·수입 …)처럼 여러 품목에 붙는 말."""
    x = chat._norm(tok)
    return bool(SIZE.fullmatch(x)) or x in ATTR_WORDS


def a_multi_item(q0: str, cands: list) -> dict:
    """용량·표시만 말한 질문 ("1kg 품목 지난주 실적") → 묶어서는 못 보고 품목 하나씩 볼 수 있다고 안내."""
    words = [(w, x) for w, x in _name_words(q0) if is_attr(x)]
    toks = list(dict.fromkeys(x for _, x in words))
    word = " ".join(toks)
    btn = [re.sub(r"\s*(제품|품목|상품)(?=[\s?!.]|$)", "", _swap(q0, words, c[1]), count=1) for c in cands[:3]]
    r = _ans(f"'{word}' 품목 {len(cands)}개를 묶어서 보는 건 아직 못 해요. 품목 하나씩만 볼 수 있어요.",
             basis="많이 만든 품목 3개를 버튼으로 드려요", follow=btn, kind="clarify")
    r["clarify"] = "multi"
    r["candidates"] = [{"item_cd": c[0], "name": c[1], "group": c[2]} for c in cands]
    r["mood"], r["mood_msg"] = "think", ""
    return r


# 질문에 자주 나오지만 품목 이름은 아닌 말 (없는 이름을 찾을 때 건너뜀)
GENERAL_WORDS = set("""
완제품 전체 공장 생산 생산량 실적 계획 예측 예상 품목 분류 하루 평균 합계 총 대비 이유 원인 왜 얼마나 얼마 많이 적게 가장 제일
순위 추이 그래프 변화 차이 달성 달성률 실제 오차 일별 주별 월별 평균적 불량 불량률 품질 작업 특이사항 흐름 지난주 이번 다음 주간 월 추석 요즘 최근 상태 현황 검색 검색량 정확도 오차 기준 비교
어떻게 혹시 좀 다시 그럼 그래서 그리고 지금 전 그 이 저 거 것 게 뭐 무엇 몇 개 수 숫자 결과 데이터 앱 기간 날 날짜 일 주 달
늘어난 줄어든 늘어 줄어 많은 적은 작년 올해 어제 오늘 내일 마지막 기록 기록일 같은 기간 대해 관련 말 알려 보여
""".split())
VERB_END = re.compile(r"(어|아|요|니|나|까|줘|지|야|래|냐|다|게|고|서|며|면|죠|네|군|함|음|됨|임|해|돼|와|봐|줄|때)$|했|됐|었|았|겠")


NEXT_OK = re.compile(r"^(지난주|지난달|이번|다음|최근|추석|어제|오늘|\d+월|생산|실적|예측|예상|계획|얼마|어때|어땠|요즘|상태|현황|추이|몇|비교)")


def unknown_names(q: str, listed_only: bool = False) -> list:
    """앱 데이터에 없는 품목·분류 이름처럼 보이는 말 ("만두"). 사전으로 다듬은 질문에서 찾음.
    품목 자리에 있는 말만 봄: 은/는/이/가/을/를/도가 붙었거나, 바로 뒤에 기간·생산·실적·얼마 같은 말이 오거나, 질문 끝."""
    ws = re.findall(r"[가-힣A-Za-z0-9]+", q)
    out = []
    for i, w in enumerate(ws):
        if not re.fullmatch(r"[가-힣]+", w):
            continue
        x = w if _known(w) else JOSA.sub("", w)
        josa = w[len(x):]
        nxt = ws[i + 1] if i + 1 < len(ws) else ""
        listed = josa in ("랑", "이랑", "와", "과", "하고") or (nxt and _known(JOSA.sub("", nxt)) and not josa)
        prev = ws[i - 1] if i > 0 else ""
        listed = listed or bool(re.search(r"(랑|이랑|와|과|하고)$", prev) and _known(JOSA.sub("", prev)))   # "면류랑 만두"
        if listed_only and not listed:   # 있는 이름과 나란히 말한 경우만 ("만두랑 면류", "면류랑 만두")
            continue
        if not (josa in ("은", "는", "이", "가", "을", "를", "도") or listed or NEXT_OK.match(nxt) or nxt == ""):
            continue
        if len(x) < 2 or _known(x) or x in CLARIFY_STOP or x in GENERAL_WORDS or w in GENERAL_WORDS:
            continue
        if any(g in x for g in GENERAL_WORDS | CLARIFY_STOP if len(g) >= 2):   # "계획대비"처럼 일반 단어가 든 말
            continue
        if STAT_WORDS.search(x) or normalize(x) != x or (not josa and VERB_END.search(w)) or VERB_END.search(x) or re.search(r"(년|월|주|일|달|별|적)$", x):
            continue
        out.append(x)
    return list(dict.fromkeys(out))


def a_no_name(q0: str, names: list) -> dict:
    word = " ".join(names)
    rest = q0
    for n in names:
        rest = re.sub(re.escape(n) + r"(은|는|이|가|을|를|도|만)?", "", rest, count=1)
    rest = re.sub(r"\s+", " ", rest).strip()
    btn = ([rest] if len(rest) >= 4 else []) + ["뭐 물어볼 수 있어?"]
    r = _ans(f"'{word}'{_eun2(word)} 앱 데이터에 없는 이름이에요. 앱에는 면류, 냉쫄면류, 떡볶이, 수제비, 떡류, 떡국떡 분류의 완제품만 있어요.",
             basis="완제품 전체를 보려면 이름을 빼고 물어봐 주세요", follow=btn, kind="clarify")
    r["clarify"] = "no_name"
    r["mood"], r["mood_msg"] = "think", ""
    return r


def a_clarify_period(q0: str) -> dict:
    r = _ans("언제 기준으로 볼까요? 아래에서 고르거나 기간을 같이 말해 주세요.",
             basis="예: 지난주, 지난달, 9월, 추석, 최근 4주", follow=[f"{w} {q0}" for w in PERIOD_CHOICES], kind="clarify")
    r["clarify"] = "period"
    r["mood"], r["mood_msg"] = "think", ""
    return r


HELP_NEW = ["순위: \"9월 많이 만든 품목 3개\", \"9월 가장 많이 만든 분류는?\"",
            "늘어난/줄어든 순위: \"지난주 가장 많이 늘어난 분류는?\"",
            "추이: \"면류 최근 8주 추이\", \"지난주가 제일 많았어?\"",
            "두 분류 비교: \"9월 면류랑 떡류 비교\", \"면류와 냉쫄면류 추이 비교\"",
            "이번 주 예측 상위: \"이번 주 가장 많이 만들 품목은?\", \"이번 주에 더 만들어야 될 게 뭐야?\"",
            "계획 점검: \"분류별 계획 점검에서 먼저 볼 건?\", \"계획과 차이가 가장 큰 품목은?\", \"계획 입력 안 된 품목은?\"",
            "사용법: \"엑셀로 받으려면?\", \"업로드할 파일은?\""]


def a_help(greet: str = "") -> dict:
    """chat.py 도움말에 chat_sql의 새 질문(순위, 추이, 두 분류 비교)을 더함 (chat.py는 그대로)."""
    h = chat.a_help()
    h["text"] = greet + h["text"]
    if chat.BASIS and chat.BASIS not in h.get("basis", ""):
        h["basis"] = (h.get("basis", "") + f". 모든 답은 {chat.BASIS}이에요").lstrip(". ")
    b = list(h["bullets"])
    at = next((i for i, x in enumerate(b) if x.startswith("계획 대비")), len(b))
    h["bullets"] = b[:at] + HELP_NEW + b[at:]
    h["follow"] = list(dict.fromkeys(list(h["follow"])[:6] + ["9월 많이 만든 품목 3개", "면류 최근 8주 추이"]))
    h["mood"], h["mood_msg"] = chat._mood(h), ""
    return h


YESNO_UP = re.compile(r"많아|많을|많나|많겠|많지|더 많|늘어|늘까|늘겠|늘었|늘지")
YESNO_DOWN = re.compile(r"적어|적을|적나|적겠|적지|더 적|줄어|줄까|줄겠|줄었|줄지|덜")
VS_IN_TEXT = re.compile(r"(지난주 실적|이번 주 예상) [\d,]+ 대비 ([+−])(\d+)%")


ZERO_BASE = re.compile(r"예상 생산량은 ([\d,]+) 정도예요\. (지난주 실적|이번 주 예상)은 0이었어요")


def direction(text: str):
    """예측 답 문장에서 (비교 기준, 변화 %)를 읽음. 기준이 0이면 예상이 0보다 크면 +100, 같으면 0."""
    m = VS_IN_TEXT.search(text)
    if m:
        return ("지난주" if m.group(1).startswith("지난주") else "이번 주"), int(m.group(3)) * (1 if m.group(2) == "+" else -1)
    z = ZERO_BASE.search(text)
    if z:
        return ("지난주" if z.group(2).startswith("지난주") else "이번 주"), (100 if int(z.group(1).replace(",", "")) > 0 else 0)
    return None


def yesno_forecast(q0: str, r: dict) -> dict:
    """'이번 주가 지난주보다 많아?'처럼 많은지/적은지 물으면 예/아니요를 먼저.
    숫자는 chat.py 예측 답 문장의 '… 대비 ±n%'에서 그대로 읽음 (새로 계산하지 않음)."""
    if r.get("kind") != "forecast" or not any(w in q0 for w in ("보다", "대비", "비해")):
        return r
    up_q, down_q = bool(YESNO_UP.search(q0)), bool(YESNO_DOWN.search(q0))
    if up_q == down_q:
        return r
    pct = direction(r.get("text", ""))
    if pct is None:
        return r
    base, pct = pct
    if pct == 0:
        head = f"{base}와 비슷할 것 같아요."
    else:
        more = pct > 0
        yes = more if up_q else not more
        head = f"{'네' if yes else '아니요'}, {base}보다 {'많을' if more else '적을'} 것 같아요."
    r["text"] = head + " " + r["text"]
    r["yesno"] = True
    return r


ABOUT_AI = re.compile(r"(너|넌|싸리|챗봇).{0,6}(ai|인공지능|gpt|지피티|사람|로봇)|^(ai|인공지능|gpt)\s*(야|니|이야|예요|인가)|(ai|인공지능|gpt)(야|니|이야|예요|인가)\??$")
ABOUT_MAKER = re.compile(r"누가 만들|누가 개발|만든 사람|만든 팀|제작자|개발자")
PCT = re.compile(r"[+−-]?\d+(\.\d+)?%")


def polish(r: dict) -> dict:
    """화면에 보일 답을 다듬음 (chat.py 답에도 똑같이 적용).
    - 기준 줄의 '완제품, 제공 데이터 기준'은 첫 인사(도움말)에만 한 번 쓰고 다른 답에서는 뺌
    - 답 문장에 증감 %가 있으면 같은 말을 반복하는 표정 한마디(mood_msg)는 뺌"""
    basis = r.get("basis", "")
    if chat.BASIS and r.get("kind") != "help":
        basis = basis.replace(", " + chat.BASIS, "").replace(chat.BASIS + ", ", "").replace(chat.BASIS, "")
        r["basis"] = re.sub(r",\s*$", "", basis.strip())
    if r.get("mood") in ("up", "down") and PCT.search(r.get("text", "")):
        r["mood_msg"] = ""
    return r


def answer(q: str) -> dict:
    """server.py에서 chat.answer 대신 부름."""
    r = _answer(q)
    q0 = (q or "").strip()[:200]
    if r.get("kind") in ("compare", "reason", "plan", "status", "trend", "forecast"):   # 되묻기 ③-2: 없는 이름 + 있는 이름
        names = [x for x in unknown_names(normalize(q0), listed_only=True) if x in q0]
        if names:
            word = " ".join(names)
            r["text"] = f"'{word}'{_eun2(word)} 앱 데이터에 없어서 빼고 답할게요. " + r["text"]
            r["missing_names"] = names
    if STAT_WORDS.search(q0) and r.get("kind") not in ("unknown", "error", "help"):   # 중앙값 등은 아직 못 함
        r["text"] = "요청한 통계는 아직 계산할 수 없어요. 조회 가능한 생산 실적을 보여 드릴게요. " + r["text"]
        r["stat_unsupported"] = True
    return polish(r)


def _answer(q: str) -> dict:
    q0 = (q or "").strip()[:200]
    if not q0:
        return a_help()
    if any(w in q0 for w in ("고마워", "감사")) and len(q0) <= 12:
        r = _ans("천만에요!", kind="greeting")
        r["mood"], r["mood_msg"] = "done", ""
        return r
    if any(w in q0 for w in ("안녕", "반가")) and len(q0) <= 12:
        return a_help("안녕하세요! ")
    if ABOUT_MAKER.search(q0):
        r = _ans("말달리자 팀이 만들었어요.", kind="about")
        r["mood"], r["mood_msg"] = "done", ""
        return r
    if ABOUT_AI.search(q0.lower()):
        r = _ans("정해진 규칙으로 앱 데이터를 계산해서 답하는 챗봇이에요. 외부 AI는 쓰지 않아요.", kind="about")
        r["mood"], r["mood_msg"] = "done", ""
        return r
    q = normalize(q0)
    it, t, p, rk, gs = classify(q)
    if it == "help":
        return a_help()
    if it in CLARIFY_INTENTS and len(gs) < 2:   # 되묻기 ①: 품목 이름 일부만 말함
        cands = item_candidates(q0, t)
        if cands:
            core_toks = [x for x in _name_tokens(q0) if any(chat._norm(x) in chat._norm(c[1]) for c in cands)]
            if core_toks and all(is_attr(x) for x in core_toks) and len(cands) > 1:   # 용량·표시만 말함 → 묶음 안내
                return a_multi_item(q0, cands)
            return a_clarify_item(q0, cands)
        if t["kind"] == "all":   # 되묻기 ③: 앱에 없는 이름 ("만두")은 완제품 전체로 답하지 않고 없다고 안내
            names = [x for x in unknown_names(q) if x in q0]   # 사전으로 다듬은 질문에서 찾음 ("저번 주"→지난주, "목표"→계획)
            if names:
                return a_no_name(q0, names)
    sql = Runner()
    try:
        if it == "noperiod":
            r = _ans(f"앱에 있는 데이터는 {core.data_period()}뿐이라 작년과 비교할 수 없어요. 대신 앞 기간과 비교해 드릴 수 있어요.",
                     basis="MES 제공 데이터 기간 기준", follow=["9월 대비 10월 생산", "최근 4주 생산 얼마나 줄었어?", "면류 최근 8주 추이"], kind="nodata")
            r["mood"], r["mood_msg"] = "base", ""
            return r
        if it == "unknown":
            head = ("그건 제가 답할 수 없어요. 생산 실적, 예측, 계획은 물어볼 수 있어요." if any(w in q for w in OFF_TOPIC)
                    else "잘 못 알아들었어요.")
            r = _ans(head + " 혹시 이런 질문이었나요?",
                     follow=list(dict.fromkeys(suggest(q0) + ["뭐 물어볼 수 있어?"])), kind="unknown")
            r["mood"], r["mood_msg"] = chat._mood(r), ""
            return r
        if it == "app_howto":
            r = a_app_howto()
        elif it == "term":
            r = a_term(*term_asked(q))
        elif it == "explain":   # '검색 데이터에서 눈에 띄는 항목' → 예측 근거 (chat.py 그대로)
            r = chat.a_explain(q, t)
            if EXPLAIN_SEARCH.search(q) and core.explain_payload().get("available"):   # 검색 질문일 때만
                rest = re.sub(r"^.*?(이에요|예요)\.\s*", "", r["text"], count=1)   # chat.py 첫 문장(평소와 비교한 이유)은 빼고 뒤 안내만 남김
                r["text"] = ("검색량을 포함해 이번 주 예측값이 학습 기간 평균과 달라진 요인이에요. " + rest).strip()
        elif it == "forecast_daily":
            r = a_forecast_daily(q, t)
        elif it == "plan_gap_avg":
            r = a_plan_gap_avg(q, t, p, sql)
        elif it in ("guide_export", "guide_upload", "equipment"):
            r = a_guide(it)
        elif it == "plan_missing":
            r = a_plan_missing(q)
        elif it == "plan_check":
            r = a_plan_check(q, sql)
        elif it == "plan_gap":
            r = a_plan_gap(q, t, p, sql)
        elif it in ("forecast_top", "forecast_more"):
            r = a_forecast_rank(q, t, "top" if it == "forecast_top" else "more")
        elif it == "trend_pair":
            r = a_trend_pair(q, gs, p, sql)
        elif it == "trend" and rk and rk.get("unit") == "day":   # 날짜별 순위는 아직 없음
            r = _ans("날짜별 순위는 아직 못 해요. 주나 달 단위로 물어봐 주세요.", basis=BASIS,
                     follow=["지난주가 제일 많았어?", "가장 많이 만든 달은?", "면류 최근 8주 추이"], kind="unknown")
            r["mood"], r["mood_msg"] = chat._mood(r), ""
            return r
        elif it == "trend":
            r = a_trend(q, t, p, sql, best=rk if rk and rk.get("best_week") else None)
        elif it == "pair":
            r = a_pair(q, gs, p, sql)
        elif it == "rank":
            r = a_rank(q, t, p, rk, sql)
        elif it in ("reason", "compare") and p is not None:
            r = a_compare(q, t, p, sql, reason=(it == "reason"))
        elif it == "plan":
            r = a_plan(q, t, p, sql)
        elif it == "status" and t["kind"] == "item":
            r = a_status(q, t, sql)
        else:   # 예측·근거·정확도·불량률·도움말·기간/품목 되묻기 → chat.py 그대로
            r = yesno_forecast(q0, chat.answer(q))
            if r.get("kind") == "need_period":   # 되묻기 ②: 기간이 없으면 질문은 그대로 두고 기간만 붙인 버튼
                return a_clarify_period(q0)
            if q != q0 and r.get("kind") not in ("unknown", "error", "help"):
                r["understood"] = q
                r["basis"] = f"'{q}'{_ro(q)} 이해했어요. " + r.get("basis", "")
            if r.get("kind") in ("unknown", "error"):   # 못 알아들으면 비슷한 질문 추천
                r["text"] = "잘 못 알아들었어요. 혹시 이런 질문이었나요?"
                r["follow"] = list(dict.fromkeys(suggest(q0) + ["뭐 물어볼 수 있어?"]))
            return r
    except Exception as e:  # noqa: BLE001 - 계산이 안 되면 모른다고 답함 (지어내지 않음)
        print(f"  [주의] 챗봇 SQL 계산 실패: {e!r} (질문: {q})")
        r = _ans("계산 중 오류가 났어요. 잠시 뒤 다시 물어봐 주세요.", follow=chat.EXAMPLES, kind="error")
        r["mood"], r["mood_msg"] = chat._mood(r), "확인이 필요해요."
        return r
    if any(w in q0 for w in SALES_WORDS):   # '잘 나간'은 판매를 뜻하지만 앱에는 생산 데이터만 있음
        r["basis"] = (r.get("basis", "") + ", 판매 데이터가 없어서 생산 기준이에요").lstrip(", ")
    if q != q0:
        r["understood"] = q   # 정규화한 질문 (화면·점검용)
        r["basis"] = f"'{q}'{_ro(q)} 이해했어요. " + r.get("basis", "")
    r["mood"] = chat._mood(r)
    r["mood_msg"] = chat.MOOD_MSG[r["mood"]]
    if sql.log:   # 예측·안내 답은 SQL이 없어서 '계산 방법 보기'를 붙이지 않음
        r["calc"] = (f"질문 다듬기: '{q0}' → '{q}'\n" if q != q0 else "") + calc_text(sql.log, it)
        r["sql"] = [_show_sql(x) for x in sql.log]
    return r
