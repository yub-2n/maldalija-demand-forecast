# -*- coding: utf-8 -*-
"""분류 사진 (위키미디어 공용, 자유 이용 허락 사진).

- 서버를 처음 켤 때 static/photos/ 에 없으면 인터넷에서 한 번 내려받아요. 못 받으면 앱은 글자 아이콘으로 보여 줘요.
- 회사 제품 사진을 쓰고 싶으면 static/photos/items/<품목코드>.jpg 로 넣으면 그 품목에 자동으로 나와요
  (예: static/photos/items/12345.jpg). 분류 사진을 바꾸려면 static/photos/<파일이름>.jpg 를 덮어쓰면 돼요.
- CC BY 사진은 출처 표시가 조건이라 앱 '내 정보' 화면에 출처를 보여 줘요.
"""
from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path

DIR = Path(__file__).resolve().parent / "static" / "photos"
ITEM_DIR = DIR / "items"

GROUP_PHOTOS = {
    "면류": {
        "file": "noodle.jpg", "title": "Bibim-naengmyeon", "author": "chomjong", "license": "CC BY 2.0",
        "page": "https://commons.wikimedia.org/wiki/File:Bibim-naengmyeon.jpg",
        "path": "6/62/Bibim-naengmyeon.jpg/500px-Bibim-naengmyeon.jpg",
    },
    "떡볶이": {
        "file": "tteokbokki.jpg", "title": "Korean.snacks-Tteokbokki-08", "author": "jetalone (flickr)", "license": "CC BY 2.0",
        "page": "https://commons.wikimedia.org/wiki/File:Korean.snacks-Tteokbokki-08.jpg",
        "path": "5/56/Korean.snacks-Tteokbokki-08.jpg/500px-Korean.snacks-Tteokbokki-08.jpg",
    },
    "수제비": {
        "file": "sujebi.jpg", "title": "Korean.cuisine-Sujebi-01", "author": "Steve Longus", "license": "CC BY 2.0",
        "page": "https://commons.wikimedia.org/wiki/File:Korean.cuisine-Sujebi-01.jpg",
        "path": "9/96/Korean.cuisine-Sujebi-01.jpg/500px-Korean.cuisine-Sujebi-01.jpg",
    },
    "냉쫄면류": {
        "file": "noodle.jpg", "title": "Bibim-naengmyeon", "author": "chomjong", "license": "CC BY 2.0",
        "page": "https://commons.wikimedia.org/wiki/File:Bibim-naengmyeon.jpg",
        "path": "6/62/Bibim-naengmyeon.jpg/500px-Bibim-naengmyeon.jpg",
    },
    "떡국떡": {
        "file": "tteok.jpg", "title": "Tteokguk", "author": "soscs", "license": "CC0",
        "page": "https://commons.wikimedia.org/wiki/File:Tteokguk.jpg",
        "path": "0/0e/Tteokguk.jpg/500px-Tteokguk.jpg",
    },
    "떡류": {
        "file": "tteok.jpg", "title": "Tteokguk", "author": "soscs", "license": "CC0",
        "page": "https://commons.wikimedia.org/wiki/File:Tteokguk.jpg",
        "path": "0/0e/Tteokguk.jpg/500px-Tteokguk.jpg",
    },
}
HOSTS = ["https://upload.wikimedia.org/wikipedia/commons/thumb/", "https://thumb.wikimedia.org/wikipedia/commons/thumb/"]


def _contexts():
    """맥에서 python.org 파이썬은 인증서가 없어 HTTPS가 실패할 때가 있어요 → certifi가 있으면 그걸로."""
    yield None
    try:
        import certifi
        yield ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass


def ensure_photos() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    ITEM_DIR.mkdir(parents=True, exist_ok=True)
    for g, p in GROUP_PHOTOS.items():
        dest = DIR / p["file"]
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        ok, why = False, ""
        for host in HOSTS:
            for ctx in _contexts():
                try:
                    req = urllib.request.Request(host + p["path"], headers={"User-Agent": "PlanCast/0.2 (student demo; contact: team)"})
                    with urllib.request.urlopen(req, timeout=8, context=ctx) as r:
                        data = r.read()
                    if len(data) > 1000:
                        dest.write_bytes(data)
                        ok = True
                        break
                except Exception as e:  # noqa: BLE001
                    why = repr(e)[:80]
            if ok:
                break
        print(f"  · 사진 받음: {g}" if ok else f"  · 사진 못 받음: {g} (글자 아이콘으로 보여요) {why}")


def group_photo(g: str):
    p = GROUP_PHOTOS.get(g)
    return f"/static/photos/{p['file']}" if p and (DIR / p["file"]).exists() else None


def item_photo(item_cd: str, g: str):
    for ext in ("jpg", "jpeg", "png", "webp"):
        if (ITEM_DIR / f"{item_cd}.{ext}").exists():
            return f"/static/photos/items/{item_cd}.{ext}"
    return group_photo(g)


def credits() -> list:
    return [{"group": g, "title": p["title"], "author": p["author"], "license": p["license"], "page": p["page"]}
            for g, p in GROUP_PHOTOS.items() if (DIR / p["file"]).exists()]
