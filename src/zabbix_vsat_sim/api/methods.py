"""Despacho dos métodos JSON-RPC suportados pelo Mock da Zabbix API."""

from __future__ import annotations

import sqlite3
from typing import Any, Callable

from zabbix_vsat_sim.api.auth import TokenStore
from zabbix_vsat_sim.api.schemas import (
    APPLICATION_ERROR,
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    ZabbixRpcError,
)
from zabbix_vsat_sim.config import SimConfig
from zabbix_vsat_sim.db import connect_readonly, query_history, query_hosts, query_items

QueryFn = Callable[[sqlite3.Connection, dict], Any]

_DATA_METHODS: dict[str, QueryFn] = {
    "host.get": query_hosts,
    "item.get": query_items,
    "history.get": query_history,
}

PUBLIC_METHODS = ("apiinfo.version", "user.login")


def _normalize_params(params: Any) -> dict[str, Any]:
    if params is None:
        return {}
    if isinstance(params, list):
        if len(params) == 0:
            return {}
        raise ZabbixRpcError(INVALID_PARAMS, "Invalid parameter \"/\": an array is not expected.")
    if not isinstance(params, dict):
        raise ZabbixRpcError(INVALID_PARAMS, "Invalid parameter \"/\": an object is expected.")
    return params


def dispatch(
    method: str,
    params: Any,
    token: str | None,
    config: SimConfig,
    tokens: TokenStore,
) -> Any:
    if method == "apiinfo.version":
        return config.api_version

    if method == "user.login":
        return tokens.login(params)

    if method == "user.logout":
        tokens.require(token)
        return tokens.logout(token)

    query_fn = _DATA_METHODS.get(method)
    if query_fn is None:
        raise ZabbixRpcError(METHOD_NOT_FOUND, f'Incorrect API "{method}".')

    tokens.require(token)
    norm = _normalize_params(params)

    try:
        conn = connect_readonly(config.db_path)
    except FileNotFoundError:
        raise ZabbixRpcError(
            APPLICATION_ERROR,
            f"Simulation database not found at {config.db_path}. "
            "Run 'zabbix-vsat-sim generate' first.",
        ) from None

    try:
        return query_fn(conn, norm)
    except (ValueError, TypeError) as exc:
        raise ZabbixRpcError(INVALID_PARAMS, f"Invalid parameter: {exc}") from None
    finally:
        conn.close()
