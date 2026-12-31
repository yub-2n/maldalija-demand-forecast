# -*- coding: utf-8 -*-
"""로그인 (시연용): 계정은 config.yaml, 비밀번호는 bcrypt 암호화, 로그인 상태는 서명된 쿠키."""
from __future__ import annotations

import base64
import hashlib
import hmac
import time
from functools import lru_cache
from pathlib import Path

import bcrypt
import yaml

CONFIG = Path(__file__).resolve().parent / "config.yaml"
SESSION_COOKIE = "plancast_session"
SAVED_ID_COOKIE = "plancast_saved_id"


@lru_cache
def config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def check_password(username: str, password: str) -> bool:
    user = config()["users"].get(username)
    return bool(user) and bcrypt.checkpw(password.encode(), user["password_hash"].encode())


def _sign(payload: str) -> str:
    return hmac.new(config()["cookie"]["key"].encode(), payload.encode(), hashlib.sha256).hexdigest()


def make_token(username: str, days: int) -> str:
    payload = f"{username}|{int(time.time()) + days * 86400}"
    return base64.urlsafe_b64encode(f"{payload}|{_sign(payload)}".encode()).decode()


def read_token(token: str | None):
    """올바른 토큰이면 사용자 정보, 아니면 None."""
    if not token:
        return None
    try:
        username, exp, sig = base64.urlsafe_b64decode(token.encode()).decode().split("|")
    except Exception:
        return None
    if not hmac.compare_digest(sig, _sign(f"{username}|{exp}")) or int(exp) < time.time():
        return None
    info = config()["users"].get(username)
    return None if info is None else {"id": username, "name": info["name"], "role": info["role"]}
