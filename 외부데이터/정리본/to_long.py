"""네이버 데이터랩 검색량 엑셀을 긴 표로 펴기
실행: 이 파일이 있는 '외부데이터/정리본' 폴더에서 python to_long.py (다른 폴더에서 실행해도 됨)
입력: ../raw/datalab.xlsx  ->  출력: ext_search.csv (date, keyword, index), utf-8-sig
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

raw = pd.read_excel(HERE.parent / 'raw' / 'datalab.xlsx', header=None, skiprows=6)  # 7번째 줄(날짜, 냉면, 날짜, 쫄면, ...)부터 읽기
header = raw.iloc[0].tolist()      # ['날짜', '냉면', '날짜', '쫄면', ...]
data = raw.iloc[1:]                # 실제 값

parts = []
for i in range(0, len(header), 2):  # (날짜, 키워드) 두 열씩 묶어서
    parts.append(pd.DataFrame({
        'date': data.iloc[:, i],
        'keyword': header[i + 1],
        'index': data.iloc[:, i + 1],
    }))
df = pd.concat(parts, ignore_index=True)   # 아래로 쌓기

df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
df['index'] = pd.to_numeric(df['index'])
df.to_csv(HERE / 'ext_search.csv', index=False, encoding='utf-8-sig')
print(df.head(), len(df))
