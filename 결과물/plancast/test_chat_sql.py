# -*- coding: utf-8 -*-
"""chat_sql 점검. 실행: python test_chat_sql.py
1) 평가 질문(chat_sql_eval.csv): 의도를 맞게 골랐는지
2) 같은 질문에 chat.py(pandas)와 chat_sql.py(SQL)가 글자 하나까지 같은 답을 내는지
   (기간 12개 × 대상(전체·분류 6개·품목 전부) × 질문 5종 + 품목 상태 전부)
3) 새 의도 '순위'가 pandas로 다시 계산한 순위와 같은지
4) 안전: 질문 글자가 SQL에 안 들어감, 표 수정 불가
5) 말투가 다른 질문(chat_sql_paraphrase.csv): 다듬은 뒤 원래 질문과 같은 답인지
6) 새 의도 추이·두 분류 비교 숫자가 pandas와 같은지
※ 1)·5)의 질문은 만든 사람이 규칙을 알고 쓴 것이라 실제 정확도보다 높게 나와요. 팀원 질문(질문_모으기.csv)으로 따로 재야 해요.
"""
from pathlib import Path

import pandas as pd

import core

core.use_data_root()
import chat      # noqa: E402
import chat_sql  # noqa: E402

HERE = Path(__file__).resolve().parent
NEW = {"rank", "trend", "pair", "noperiod", "unknown"}   # chat_sql에서 새로 생긴 의도 (pandas와 비교 대상 아님)
KEYS = ("text", "bullets", "basis", "follow", "kind", "mood", "mood_msg")


def intent_of(q):
    return chat_sql.label_of(chat_sql.classify(chat_sql.normalize(q))[0])


# 1) 의도
ev = pd.read_csv(HERE / "chat_sql_eval.csv", encoding="utf-8-sig")
got = [intent_of(q) for q in ev["question"]]
ok1 = sum(g == x for g, x in zip(got, ev["expected_intent"]))
miss1 = [f"  의도 다름: '{q}' → {g} (정답 {x})" for q, g, x in zip(ev["question"], got, ev["expected_intent"]) if g != x]

# 2) pandas vs SQL 같은 답
names = core.item_names()
periods = ["지난주", "지난달", "이번 달", "6월", "7월", "8월", "9월", "10월", "추석 주", "최근 4주", "9월 대비 10월", "어제"]
targets = [""] + chat.GROUPS + list(names.values())
verbs = ["생산 얼마나 늘었어?", "왜 줄었어?", "하루 평균 생산", "계획보다 많이 만든 품목은?", "계획보다 적게 만든 품목은?"]
qs = [f"{p} {t} {v}".replace("  ", " ") for p in periods for t in targets for v in verbs]
qs += [f"{n} 요즘 왜 안 만들어?" for n in names.values()] + [q for q, x in zip(ev["question"], ev["expected_intent"]) if x not in NEW]   # 새 의도는 3)·6)에서
n2 = ok2 = n_sql = tie2 = 0
miss2 = []


def same_but_tie_order(a, b):
    """같은 품목들이 같은 달성률(동률)이라 순서만 다른 경우. pandas sort_values 기본(quicksort)은 동률 순서가
    버전·컴퓨터마다 달라질 수 있고, SQL은 '달성률 → 품목코드'로 늘 같은 순서."""
    if a.get("kind") != "plan" or sorted(a["bullets"]) != sorted(b["bullets"]) or a["text"] != b["text"]:
        return False
    rate = lambda x: x.rsplit("(", 1)[-1]  # noqa: E731
    return [rate(x) for x in a["bullets"]] == [rate(x) for x in b["bullets"]]
for q in qs:
    a, b = chat_sql.polish(chat.answer(q)), chat_sql.answer(q)   # 화면 다듬기(polish)는 두 답에 똑같이
    if b.get("kind") == "help":   # 도움말은 chat_sql이 새 질문을 더해 일부러 다름 → 10)에서
        continue
    if b.get("yesno"):   # 예/아니요 머리말만 더한 것 → 머리말을 떼고 비교, 머리말은 10)에서
        b = dict(b, text=b["text"].split("같아요. ", 1)[1])
    n2 += 1
    n_sql += "calc" in b and "SQL" in b.get("calc", "")
    if all(a.get(k) == b.get(k) for k in KEYS):
        ok2 += 1
    elif same_but_tie_order(a, b) and all(a.get(k) == b.get(k) for k in KEYS if k != "bullets"):
        ok2 += 1
        tie2 += 1
    elif len(miss2) < 10:
        k = next(k for k in KEYS if a.get(k) != b.get(k))
        miss2.append(f"  다름 ({k}): '{q}'\n    pandas: {a.get(k)}\n    SQL   : {b.get(k)}")

# 3) 순위
def plain_rank(q):
    r = chat_sql.rank_request(q)
    return r is not None and not r.get("change") and not r.get("best_week")


rank_q = [q for q in ev["question"] if plain_rank(q)] + [f"{p} {g} 많이 만든 품목 3개" for p in periods for g in [""] + chat.GROUPS]
ok3 = 0
for q in rank_q:
    rk, t, p = chat_sql.rank_request(q), chat._target(q), chat._period(q)
    if p is None:
        lw = core.next_week() - pd.Timedelta(weeks=1)
        p = (lw, lw + pd.Timedelta(days=5))
    d = chat._sum(p[0], p[1], {"kind": "all"} if rk["by_group"] else t)
    g = d.groupby("group" if rk["by_group"] else "item_cd")["result_qty"].sum()
    if not rk["by_group"]:
        g = g[g > 0].sort_values(ascending=rk["low"], kind="stable").head(rk["n"])
    else:
        g = g.sort_values(ascending=rk["low"], kind="stable")
    sql_vals = [float(x.split(": ")[1].split(" ")[0].replace(",", "")) for x in chat_sql.answer(q)["bullets"]]
    ok3 += sql_vals == [round(v) for v in g.values]

# 4) 안전
bad = "냉면1kg'; DROP TABLE production; --"
r = chat_sql.answer(bad)
safe = "DROP" not in "".join(r.get("sql", []))
try:
    chat_sql.db().execute("DELETE FROM production")
    safe = False
except Exception:   # query_only라 막혀야 정상
    pass
safe = safe and chat_sql.db().execute("SELECT COUNT(*) FROM production").fetchone()[0] == len(core.fert())

# 5) 말투
pp = pd.read_csv(HERE / "chat_sql_paraphrase.csv", encoding="utf-8-sig")
ok5, miss5 = 0, []
for a_, b_ in zip(pp["paraphrase"], pp["canonical"]):
    x, y = chat_sql.answer(a_), chat_sql.answer(b_)
    same = x["text"] == y["text"] and x["bullets"] == y["bullets"]
    ok5 += same
    if not same:
        miss5.append(f"  말투 다름: '{a_}' → {x['text'][:50]} / '{b_}' → {y['text'][:50]}")

# 6) 추이·두 분류 비교
d = core.fert()
ok6 = n6 = 0
for g in [""] + chat.GROUPS:
    for nw in (4, 8, 12):
        r = chat_sql.answer(f"{g} 최근 {nw}주 추이".strip())
        x = d if not g else d[d["group"] == g]
        wk = sorted(d["week_start"].unique())[-nw:]
        exp = [round(x[x["week_start"] == w]["result_qty"].sum()) for w in wk]
        n6 += 1
        ok6 += r["chart"]["values"] == exp
for p_ in ["지난주", "9월", "8월"]:
    for i, g1 in enumerate(chat.GROUPS):
        for g2 in chat.GROUPS[i + 1:]:
            q = f"{p_} {g1}랑 {g2} 비교"
            r = chat_sql.answer(q)
            per = chat._period(q)
            s_, e_ = (per[0], per[1]) if per else (core.next_week() - pd.Timedelta(weeks=1), core.next_week() - pd.Timedelta(days=2))
            y = chat._sum(s_, e_, {"kind": "all"}).groupby("group")["result_qty"].sum()
            n6 += 1
            ok6 += r["text"].startswith(f"{per[2] if per else ''}".split("(")[0]) and f"{g1} {chat._fmt(y.get(g1, 0))}" in r["text"] and f"{g2} {chat._fmt(y.get(g2, 0))}" in r["text"]

print(f"1) 의도 맞음: {ok1}/{len(ev)}")
print(f"2) pandas와 같은 답: {ok2}/{n2} (그중 SQL로 계산한 질문 {n_sql}개, 동률 순서만 다른 것 {tie2}개 포함)")
print(f"3) 순위 = pandas 재계산: {ok3}/{len(rank_q)}")
print(f"4) 안전 점검: {'통과' if safe else '실패'}")
print(f"5) 말투가 다른 질문 → 원래 질문과 같은 답: {ok5}/{len(pp)}")
print(f"6) 추이·두 분류 비교 = pandas: {ok6}/{n6}")
# 8) 변화량 순위 ('가장 많이 늘어난/줄어든') = pandas
ok8 = n8 = 0
for p_ in ["지난주", "지난달", "8월", "9월", "최근 4주"]:
    for g in [""] + chat.GROUPS:
        for word, up in (("늘어난", True), ("줄어든", False)):
            for obj in (["분류"] if not g else []) + ["품목"]:
                q = f"{p_} {g} 가장 많이 {word} {obj}".replace("  ", " ")
                per = chat._period(q)
                t_ = chat._target(q)
                cur = chat._sum(per[0], per[1], t_ if obj == "품목" else {"kind": "all"})
                prv = chat._sum(per[3], per[4], t_ if obj == "품목" else {"kind": "all"})
                key = "group" if obj == "분류" else "item_cd"
                dlt = cur.groupby(key)["result_qty"].sum().subtract(prv.groupby(key)["result_qty"].sum(), fill_value=0)
                dlt = dlt[dlt > 0] if up else dlt[dlt < 0]
                exp = [round(v) for v in sorted(dlt.values, key=lambda v: -v if up else v)[:3]]
                got = [round(float(x.split(": ")[1].split(" ")[0].replace(",", "").replace("+", "").replace("−", "-")))
                       for x in chat_sql.answer(q)["bullets"]]
                n8 += 1
                ok8 += got == exp
print(f"8) 변화량 순위 = pandas: {ok8}/{n8}")

# 9) '지난주가 제일 많았어?' = pandas로 센 최근 8주 순위
wk8 = sorted(d["week_start"].unique())[-8:]
tot = {w: d[d["week_start"] == w]["result_qty"].sum() for w in wk8}
lw = max(wk8)
rank_lw = sorted(tot, key=lambda w: -tot[w]).index(lw) + 1
r9 = chat_sql.answer("지난주가 제일 많았어?")["text"]
ok9 = (r9.startswith("네") if rank_lw == 1 else f"{rank_lw}번째" in r9)
print(f"9) '지난주가 제일 많았어?' 순위 = pandas ({rank_lw}위): {'같음' if ok9 else '다름'}")

# 9-2) '가장 많이 만든 달은?' = pandas로 센 다 찬 달 1위, '가장 많이 늘어난 날은?'은 못 한다고 답하는지
mon = d.assign(m=d["date"].dt.to_period("M")).groupby("m")["result_qty"].sum()
full = mon[[(p_.end_time.normalize() <= d["date"].max()) for p_ in mon.index]]
top_m = f"{full.idxmax().month}월"
r92 = chat_sql.answer("가장 많이 만든 달은?")["text"]
r93 = chat_sql.answer("가장 많이 늘어난 날은?")["text"]
ok92 = f"가장 많은 달: {top_m}" in r92 and r93.startswith("날짜별 순위는 아직 못 해요")
print(f"9-2) '가장 많이 만든 달은?' = pandas ({top_m}), 날짜 순위 안내: {'같음' if ok92 else '다름'}")

# 10) 예/아니요 머리말이 숫자 방향과 맞는지, 도움말에 새 질문이 있는지
ok10 = n10 = 0
for who in [""] + chat.GROUPS:
    for when, base in (("이번 주가", "지난주"), ("다음 주가", "이번 주")):
        for ask, up in (("많아?", True), ("적어?", False), ("늘어?", True), ("줄어?", False)):
            q = f"{when} {who} {base}보다 {ask}".replace("  ", " ")
            r = chat_sql.answer(q)
            d_ = chat_sql.direction(r["text"].split("같아요. ", 1)[-1])
            n10 += 1
            if d_ is None:
                continue
            pct = d_[1]
            if pct == 0:
                ok10 += r["text"].startswith(f"{base}와 비슷할")
            else:
                yes = (pct > 0) == up
                ok10 += r["text"].startswith(("네, " if yes else "아니요, ") + f"{base}보다 {'많을' if pct > 0 else '적을'}")
h = chat_sql.answer("뭐 물어볼 수 있어?")
help_ok = all(x in h["bullets"] for x in chat_sql.HELP_NEW) and all(x in h["bullets"] for x in chat.a_help()["bullets"])
josa_ok = all(not f.endswith(("품목는?", "분류은?")) for q in ["지난달 가장 많이 줄어든 품목은?", "지난주 가장 많이 늘어난 분류는?"]
              for f in chat_sql.answer(q)["follow"])
print(f"10) 예/아니요 머리말 = 숫자 방향: {ok10}/{n10}, 도움말 새 질문: {'있음' if help_ok else '없음'}, 버튼 받침: {'맞음' if josa_ok else '틀림'}")

# 11) 새 기능 숫자 = 앱 계산(core)·pandas
ok11, n11 = 0, 0
fc_i = core.forecast_payload("item")
top = sorted([r for r in fc_i["rows"] if r["next"] > 0], key=lambda r: (-r["next"], r["key"]))[:5]
got = chat_sql.answer("이번 주 가장 많이 만들 품목은?")["bullets"]
n11 += 1; ok11 += [b.split(". ", 1)[1].split(" (")[0] for b in got] == [r["name"] for r in top]
lw = core.next_week() - pd.Timedelta(weeks=1)
x = chat._sum(lw, lw + pd.Timedelta(days=5), {"kind": "all"}).groupby("item_cd")[["plan_qty", "result_qty"]].sum()
x = x[x.max(axis=1) >= 30]
x = x.assign(gap=(x["result_qty"] - x["plan_qty"]).abs()).sort_values(["gap"], ascending=False, kind="stable")
got = chat_sql.answer("지난주 계획과 차이가 가장 큰 품목은?")["bullets"]
import re  # noqa: E402
n11 += 1; ok11 += [int(re.search(r"\(([+−])([\d,]+), 계획보다", b_).group(2).replace(",", "")) for b_ in got] == [round(v) for v in x["gap"].head(5)]
pp = core.plan_payload()["groups"]
hist = chat_sql.db().execute(chat_sql.TEMPLATES["plan_hit_group"][1].format(filt="")).fetchall()
n11 += 1; ok11 += hist[0][0] == pp[0]["key"] and abs(hist[0][2] - pp[0]["hit"]) < 0.1
fc_g = {r["name"]: r["next"] for r in core.forecast_payload("group")["rows"]}
orig = core.load_my_plan


def plan_from_group(mult):
    """팀 모델은 분류 예측 ≠ 품목 예측 합이라, 계획을 '분류 예측 × mult'를 그 분류의 예상 있는 품목에
    나눠 넣어 만듦 (분류 계획 합 = 분류 예측 × mult). 챗봇·앱 규칙(groupCheck)은 분류 계획 합과 분류 예측을 비교."""
    vals = {}
    for g, gnext in fc_g.items():
        its = [r["key"] for r in fc_i["rows"] if r["group"] == g and r["next"] > 0]
        if not its:
            continue
        total = round(gnext * mult)
        each = total // len(its)
        for j, k in enumerate(its):
            vals[k] = each + (total - each * len(its) if j == 0 else 0)
    return {"values": vals}


try:
    core.load_my_plan = lambda: plan_from_group(1)
    n11 += 1; ok11 += "모두 계획과 예측값 차이가 30% 이하" in chat_sql.answer("분류별 계획 점검에서 먼저 볼 건?")["text"]
    core.load_my_plan = lambda: plan_from_group(2)
    t11 = chat_sql.answer("분류별 계획 점검에서 먼저 볼 건?")["text"]
    n11 += 1; ok11 += all(g in t11 for g in chat_sql.BIG4 if fc_g.get(g, 0) > 0)
    core.load_my_plan = lambda: {"values": {}}
    n11 += 1; ok11 += "하나도 입력되지 않았어요" in chat_sql.answer("생산계획이 아직 입력 안 된 품목 알려줘")["text"]
finally:
    core.load_my_plan = orig
r11 = chat_sql.answer("면류와 냉쫄면류 최근 8주 추이 비교")
wk8 = sorted(d["week_start"].unique())[-8:]
exp = [[round(d[(d["week_start"] == w) & (d["group"] == g)]["result_qty"].sum()) for w in wk8] for g in ("면류", "냉쫄면류")]
n11 += 1; ok11 += [s_["values"] for s_ in r11["chart"]["series"]] == exp
print(f"11) 새 기능(예측 상위, 계획 차이, 계획 점검 3가지, 미입력, 두 분류 추이) = 앱 계산·pandas: {ok11}/{n11}")

# 12) 둘째 묶음: 하루 평균 차이 = pandas, 용어 설명, 물어볼 수 있는 것, 앱 사용법, 일별 참고값, '품질' 문구 없음
ok12, n12 = 0, 0
mon_s, mon_e = pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-30")
x = chat._sum(mon_s, mon_e, {"kind": "all"})
x = x[(x["plan_qty"] > 0) | (x["result_qty"] > 0)].assign(g=lambda z: (z["result_qty"] - z["plan_qty"]).abs())
agg = x.groupby("item_cd").agg(n=("g", "size"), avg=("g", "mean"), pl=("plan_qty", "sum"), rs=("result_qty", "sum"))
agg = agg[(agg[["pl", "rs"]].max(axis=1) >= 30) & (agg["n"] >= 3)].sort_values("avg", ascending=False, kind="stable")
got = chat_sql.answer("9월 평균적으로 계획과 실제 오차가 가장 큰 품목은?")["bullets"]
n12 += 1; ok12 += [int(re.search(r"하루 평균 ([\d,]+)", b_).group(1).replace(",", "")) for b_ in got] == [round(v) for v in agg["avg"].head(5)]
for term, q in (("계절 품목", "계절 품목은 무슨 뜻이야?"), ("계획 100 고정", "계획 100 고정은 왜 고정했어?"), ("몰아서 생산", "몰아서 생산이 뭐야?"),
                ("4주째 생산 없음", "4주째 생산 없음은 무슨 의미야?"), ("예측 범위", "예측 범위가 뭐야?"), ("예측 범위", "예상 범위가 뭐야?"), ("기준 주", "기준 주가 뭐야?"),
                ("일평균(참고)", "일평균은 뭐야?"), ("재확인 필요", "재확인 필요는 무슨 뜻이야?"), ("달성률", "달성률이 뭐야?")):
    n12 += 1; ok12 += chat_sql.answer(q)["text"].startswith(f"'{term}'")
n12 += 1; ok12 += chat_sql.answer("챗봇한테 뭐까지 물어볼 수 있어?")["kind"] == "help"
n12 += 1; ok12 += chat_sql.answer("플랜캐스트 어플 사용법을 알려줘")["text"].startswith("PlanCast는 왼쪽 메뉴")
fc_g = core.forecast_payload("group")
r12 = chat_sql.answer("이번주 생산량 예측을 일별로 알려줘")["text"]
n12 += 1; ok12 += f"하루 약 {chat._fmt(sum(r_['next'] for r_ in fc_g['rows']) / 6)}" in r12
n12 += 1; ok12 += "품질" not in chat_sql.answer("오늘 날씨 어때")["text"]
print(f"12) 둘째 묶음(하루 평균 차이, 용어 9개, 물어볼 것, 앱 사용법, 일별 참고값, 품질 문구) = 기대값: {ok12}/{n12}")

# 13) 두 가지: '지난주보다 더 만들어야 할 품목' = 예측이 지난주보다 큰 품목, 세 분류 비교는 두 개까지 안내
ok13 = 0
r13 = chat_sql.answer("지난주보다 더 만들어야 할 품목은?")
ok13 += r13["text"].startswith("이번 주(") and "지난주 실적" in r13["text"] and len(r13["bullets"]) > 0
r13 = chat_sql.answer("면류, 떡류, 떡볶이 추이 비교")
ok13 += r13["text"].startswith("추이는 두 분류까지만") and len(r13["chart"]["series"]) == 2
r13 = chat_sql.answer("9월 면류, 떡류, 떡볶이 비교")
ok13 += r13["text"].startswith("두 분류까지만 비교해요")
print(f"13) '지난주보다 더 만들어야', 세 분류 안내: {ok13}/3")

# 14) 답 다듬기와 새 답: 고마워, AI냐는 질문, 누가 만들었는지, 기준 줄 반복 빼기, % 있으면 표정 한마디 빼기
ok14, n14 = 0, 0
n14 += 1; ok14 += chat_sql.answer("고마워")["text"] == "천만에요!" and not chat_sql.answer("고마워")["bullets"]
for q in ("너 AI야?", "넌 인공지능이야?", "싸리 GPT야?"):
    n14 += 1; ok14 += chat_sql.answer(q)["text"] == "정해진 규칙으로 앱 데이터를 계산해서 답하는 챗봇이에요. 외부 AI는 쓰지 않아요."
for q in ("누가 만들었어?", "이 앱 만든 사람 누구야?"):
    n14 += 1; ok14 += chat_sql.answer(q)["text"] == "말달리자 팀이 만들었어요."
checkq = ["지난주 생산 얼마나 늘었어?", "9월 면류 왜 줄었어?", "이번 주 예측은?", "계획보다 많이 만든 품목은?", "냉면1kg 어때?", "9월 많이 만든 품목 3개"]
n14 += 1; ok14 += all(chat.BASIS not in chat_sql.answer(q)["basis"] for q in checkq)
n14 += 1; ok14 += chat.BASIS in chat_sql.answer("뭐 물어볼 수 있어?")["basis"] and chat.BASIS in chat_sql.answer("안녕")["basis"]
mm = [chat_sql.answer(q) for q in ("이번 주 예측은?", "이번 주 떡볶이 얼마나 만들어?", "다음 주 예측은?")]
n14 += 1; ok14 += all(r_["mood_msg"] == "" for r_ in mm if r_["mood"] in ("up", "down") and chat_sql.PCT.search(r_["text"]))
n14 += 1; ok14 += chat_sql.answer("지난주 생산 얼마나 늘었어?")["kind"] == "compare"   # 'AI' 판별이 일반 질문을 잡지 않는지
print(f"14) 답 다듬기·새 답 (고마워, AI, 만든 팀, 기준 줄, 표정 한마디): {ok14}/{n14}")

# 15) 되묻기: 품목 이름 일부만 말하면 어느 품목인지, 기간이 없으면 언제인지 버튼으로 확인
#     (전에는 분류나 완제품 전체로 조용히 답했던 질문), 버튼을 누르면 바로 답, 기존 질문은 되묻지 않음
frags = ["냉면사리", "쫄면사리", "감자수제비", "들깨수제비", "순쌀떡", "칡냉면", "막국수", "꼬마떡볶이", "쌀떡볶이"]
tpl = ["지난주 {} 실적", "9월 {} 얼마나 만들었어?", "{} 최근 4주 생산 어땠어?"]
amb = [x.format(f) for f in frags for x in tpl]
ok15, n15, msg15 = 0, 0, []
for q in amb:
    r = chat_sql.answer(q)
    n15 += 1
    good = r["kind"] == "clarify" and r.get("clarify") == "item" and r["follow"]
    for b in r["follow"]:
        r2 = chat_sql.answer(b)
        good = good and r2["kind"] not in ("clarify", "unknown", "error")
        if r2["kind"] != "clarify" and "전체" not in b:   # 품목 버튼 → 그 품목 하나로 답
            good = good and any(c["name"] in r2["text"] for c in r["candidates"])
    ok15 += bool(good)
    if not good:
        msg15.append(q)
for q in ["면류 얼마나 만들었어?", "떡볶이 어때?", "실적 알려줘"]:
    r = chat_sql.answer(q)
    n15 += 1
    good = r.get("clarify") == "period" and all(b.endswith(q) for b in r["follow"])
    good = good and all(chat_sql.answer(b)["kind"] not in ("clarify", "unknown", "error") for b in r["follow"])
    ok15 += bool(good)
    if not good:
        msg15.append(q)
# 가운뎃점 없이 띄어쓰기, 용량·표시만 말하면 묶음 안내(버튼은 품목 하나씩), 앱에 없는 이름은 없다고 안내
r = chat_sql.answer("감자 수제비 지난주 실적")
n15 += 1; ok15 += "·" not in r["text"] and "'감자 수제비'" in r["text"]
for q in ["1kg 제품 지난주 실적", "지난주 리뉴얼 품목 실적", "9월 국산 품목 얼마나 만들었어?"]:
    r = chat_sql.answer(q)
    good = r.get("clarify") == "multi" and "하나씩" in r["text"] and r["follow"]
    good = good and all(chat_sql.answer(b)["kind"] not in ("clarify", "unknown", "error") for b in r["follow"])
    n15 += 1; ok15 += bool(good)
    if not good:
        msg15.append(q)
for q, w in [("만두 지난주 얼마나 만들었어?", "만두"), ("지난주 만두는 어땠어?", "만두"), ("김치만두 9월 실적", "김치만두"), ("이번 주 만두 예측", "만두")]:
    r = chat_sql.answer(q)
    good = r.get("clarify") == "no_name" and r["text"].startswith(f"'{w}'") and "완제품 생산" not in r["text"]
    n15 += 1; ok15 += bool(good)
    if not good:
        msg15.append(q)
for q, w, key in [("지난주 만두랑 면류 비교", "만두", "면류"), ("지난주 면류랑 만두 비교", "만두", "면류"), ("9월 만두하고 떡류 생산", "만두", "떡류")]:
    r = chat_sql.answer(q)   # 없는 이름 + 있는 분류 → 있는 쪽만 답하고 없는 이름은 앞에서 안내
    good = r["text"].startswith(f"'{w}'") and "빼고 답할게요" in r["text"] and f"{key} 생산" in r["text"]
    n15 += 1; ok15 += bool(good)
    if not good:
        msg15.append(q)
old_q = list(pd.read_csv(HERE / "chat_sql_eval.csv", encoding="utf-8-sig")["question"])
old_q += list(pd.read_csv(HERE / "chat_sql_paraphrase.csv", encoding="utf-8-sig").iloc[:, 0])
old_q += chat_sql.SUGGEST + ["각 예상 생산량의 중앙값을 알려줘", "9월 평균적으로 계획과 실제 오차가 가장 큰 품목은?", "이번주 생산량 예측을 일별로 알려줘"]
over = [q for q in old_q if chat_sql.answer(q)["kind"] == "clarify"]
n15 += 1
ok15 += not over
print(f"15) 되묻기 (품목 이름 일부 {len(amb)}개, 기간 없음 3개, 띄어쓰기 1개, 묶음 안내 3개, 없는 이름 4개, 없는 이름+있는 분류 3개, 기존 질문 {len(old_q)}개는 되묻지 않음): {ok15}/{n15}"
      + (f"  확인: {msg15 + over}" if msg15 or over else ""))

# 7) 팀원 질문 (question_collect.xlsx '질문' 시트, 없으면 question_collect.csv). 정답_의도를 채운 줄만.
#    용도 test 줄은 규칙을 고칠 때 보지 않기
qx, qc = HERE / "question_collect.xlsx", HERE / "question_collect.csv"
c = None
if qx.exists():
    c = pd.read_excel(qx, sheet_name="질문")
    c.columns = [str(x).split(" (")[0] for x in c.columns]   # '정답_의도 (나중에)' → '정답_의도'
elif qc.exists():
    c = pd.read_csv(qc, encoding="utf-8-sig")
if c is not None:
    c = c.dropna(subset=["질문", "정답_의도"])
    c = c[c["작성자"] != "예시"]
    for use in ("dev", "test"):
        x = c[c["용도"] == use]
        if len(x):
            hit = sum(intent_of(q) == a for q, a in zip(x["질문"], x["정답_의도"]))
            print(f"7) 팀원 질문 [{use}] 의도 맞음: {hit}/{len(x)} ({hit / len(x) * 100:.0f}%)")

for m in miss1 + miss2 + miss5:
    print(m)
