"""외부 데이터 합치기 (외부데이터/정리본 폴더에서 실행, 다른 폴더에서 실행해도 됨)
결과: ext_merged_daily.csv (하루 1줄), ext_merged_weekly.csv (주 1줄, 월~일), utf-8-sig
12/1: 모델 피처에는 달력·검색량만 씀 (날씨·특보·환율·쌀값은 피처에서 뺌. 파일에는 남겨 둠)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

days = pd.date_range('2026-05-18', '2026-10-11')
base = pd.DataFrame({'date': days})

def read(name):
    return pd.read_csv(HERE / name, encoding='utf-8-sig', parse_dates=['date'])

# 1) 달력·공휴일·공장 가동 (6/1~10/16만 있음)
cal_name = 'ext_calendar.csv' if (HERE / 'ext_calendar.csv').exists() else '달력_공휴일_가동.csv'
cal = read(cal_name).rename(columns={
    '요일': 'dow_kr', '계획행': 'plan_rows', '실적행': 'result_rows', '원료행': 'purchase_rows',
    'MES_가동': 'mes_running', '공휴일명': 'holiday_name', '공휴일': 'is_holiday', '비고': 'calendar_note'})
cal['factory_off'] = (~cal['mes_running'].astype(bool)).astype(int)
cal['is_holiday'] = cal['is_holiday'].astype(int)
cal = cal[['date', 'is_holiday', 'holiday_name', 'mes_running', 'factory_off', 'calendar_note']]

# 2) 기상: 관측소 3곳(파주·서울·수원) 평균 = 수도권 평균
wx = read('ext_weather.csv')
num = ['avg_temp', 'max_temp', 'min_temp', 'rain_mm', 'humidity',
       'normal_avg_temp', 'normal_max_temp', 'avg_temp_diff', 'max_temp_diff', 'humidity_diff']
wx = wx.groupby('date')[num].mean().round(2).reset_index()

# 3) 특보: 0 없음, 1 주의보, 2 경보 (폭염 중대경보 3은 경보 2로 합침, 팀 결정)
wr = read('ext_warning.csv').rename(columns={'heat_warning': 'heat_level', 'rain_warning': 'rain_level'})
wr['heat_level'] = wr['heat_level'].clip(upper=2)

# 4) 검색량: 키워드별 열로
kw = {'냉면': 'search_naengmyeon', '쫄면': 'search_jjolmyeon', '떡볶이': 'search_tteokbokki',
      '수제비': 'search_sujebi', '떡국': 'search_tteokguk'}
se = read('ext_search.csv').pivot(index='date', columns='keyword', values='index').rename(columns=kw).reset_index()

# 5) 쌀 가격, 6) 환율
ri = read('ext_rice.csv').pivot(index='date', columns='item', values='price')
ri = ri.rename(columns={'쌀': 'rice_20kg', '찹쌀': 'glutinous_rice_1kg'}).reset_index()
fx = read('ext_fx.csv')

daily = base
for t in [cal, wx, wr, se, ri, fx]:
    daily = daily.merge(t, on='date', how='left')
daily.insert(1, 'dow', daily['date'].dt.day_of_week)          # 0=월 ... 6=일
daily.insert(1, 'week_start', daily['date'] - pd.to_timedelta(daily['dow'], unit='D'))

# 주 단위로 묶기 (주 = 월~일, week_start = 그 주 월요일)
g = daily.groupby('week_start')
mon_sat = daily[daily['dow'] < 6].groupby('week_start')
weekly = pd.DataFrame({
    'n_holiday': g['is_holiday'].sum(min_count=1),
    'n_factory_off': mon_sat['factory_off'].sum(min_count=1),        # 월~토 중 공장 쉰 날
    'avg_temp': g['avg_temp'].mean(),
    'max_temp': g['max_temp'].max(),
    'avg_temp_diff': g['avg_temp_diff'].mean(),                      # 평년 대비 차이
    'rain_mm': g['rain_mm'].sum(),
    'rain_days': g['rain_mm'].apply(lambda s: (s >= 1).sum()),
    'humidity': g['humidity'].mean(),
    'hot_days': g['max_temp'].apply(lambda s: (s >= 33).sum()),      # 최고기온 33도 이상
    'heat_warn_days': g['heat_level'].apply(lambda s: (s >= 1).sum()),   # 주의보 이상
    'heat_alert_days': g['heat_level'].apply(lambda s: (s >= 2).sum()),  # 경보 일수(중대경보 포함)
    'heat_max_level': g['heat_level'].max(),
    'rain_warn_days': g['rain_level'].apply(lambda s: (s >= 1).sum()),
    'rain_max_level': g['rain_level'].max(),
    **{c: g[c].mean() for c in kw.values()},
    'rice_20kg': g['rice_20kg'].mean(),
    'glutinous_rice_1kg': g['glutinous_rice_1kg'].mean(),
    'usd_krw': g['usd_krw'].mean(),
}).round(2).reset_index()

for df in (daily, weekly):
    for c in ('date', 'week_start'):
        if c in df: df[c] = df[c].dt.strftime('%Y-%m-%d')
daily.to_csv(HERE / 'ext_merged_daily.csv', index=False, encoding='utf-8-sig')
weekly.to_csv(HERE / 'ext_merged_weekly.csv', index=False, encoding='utf-8-sig')
print(daily.shape, weekly.shape)
