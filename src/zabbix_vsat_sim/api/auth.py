"""Sessões em memória compatíveis com Zabbix 6.x (`auth` no corpo) e 7.x (header Bearer)."""

from __future__ import annotations

import secrets
import threading
from typing import Any

from zabbix_vsat_sim.api.schemas import INVALID_PARAMS, ZabbixRpcError
from zabbix_vsat_sim.config import SimConfig


class TokenStore:
    def __init__(self, config: SimConfig) -> None:
        self._config = config
        self._tokens: set[str] = set()
        self._lock = threading.Lock()

    def login(self, params: Any) -> str:
        if not isinstance(params, dict):
            raise ZabbixRpcError(INVALID_PARAMS, "Invalid parameter \"/\": an array is expected.")
        username = params.get("username", params.get("user"))
        password = params.get("password")
        if username is None or password is None:
            raise ZabbixRpcError(
                INVALID_PARAMS, "Invalid parameter \"/\": the parameter \"username\" is missing."
            )
        if str(username) != self._config.api_user or str(password) != self._config.api_password:
            raise ZabbixRpcError(
                INVALID_PARAMS,
                "Incorrect user name or password or account is temporarily blocked.",
            )
        token = secrets.token_hex(16)
        with self._lock:
            self._tokens.add(token)
        return token

    def logout(self, token: str | None) -> bool:
        with self._lock:
            if token and token in self._tokens:
                self._tokens.discard(token)
                return True
        return False

    def require(self, token: str | None) -> str:
        with self._lock:
            valid = bool(token) and token in self._tokens
        if not valid:
            raise ZabbixRpcError(INVALID_PARAMS, "Not authorized.")
        return str(token)


def extract_token(payload: dict[str, Any], authorization_header: str | None) -> str | None:
    """Header `Authorization: Bearer` (7.x) tem prioridade; senão usa `auth` do corpo (6.x)."""
    if authorization_header:
        parts = authorization_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip()
    body_auth = payload.get("auth")
    if isinstance(body_auth, str) and body_auth:
        return body_auth
    return None
