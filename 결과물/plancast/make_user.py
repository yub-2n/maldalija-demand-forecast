# -*- coding: utf-8 -*-
"""계정 추가 또는 비밀번호 바꾸기.

실행 (이 폴더에서):  python make_user.py
아이디, 이름, 역할, 비밀번호를 물어보고 config.yaml 에 암호화해서 저장해요.
"""
from __future__ import annotations

import secrets
from getpass import getpass
from pathlib import Path

import bcrypt
import yaml

CONFIG = Path(__file__).resolve().parent / "config.yaml"
if CONFIG.exists():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
else:   # 처음이면 새로 만듦 (쿠키 서명 키는 컴퓨터마다 다르게)
    cfg = {"cookie": {"key": secrets.token_hex(32), "expiry_days": 30}, "users": {}}

uid = input("아이디: ").strip()
old = cfg["users"].get(uid, {})
name = input(f"이름 [{old.get('name', '')}]: ").strip() or old.get("name", uid)
role = input(f"역할 [{old.get('role', '관리자')}]: ").strip() or old.get("role", "관리자")
pw = getpass("비밀번호: ")
if not pw:
    raise SystemExit("비밀번호가 비어 있어서 저장하지 않았어요.")
cfg["users"][uid] = {"name": name, "role": role,
                     "password_hash": bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()}
CONFIG.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
print(f"저장했어요: {uid} ({name}, {role}). 앱을 다시 켜면 적용돼요.")
