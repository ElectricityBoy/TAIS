"""Envelope JSON-RPC 2.0 e códigos de erro no padrão da Zabbix API."""

from __future__ import annotations

from typing import Any

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
APPLICATION_ERROR = -32500

_MESSAGES = {
    PARSE_ERROR: "Parse error.",
    INVALID_REQUEST: "Invalid request.",
    METHOD_NOT_FOUND: "Method not found.",
    INVALID_PARAMS: "Invalid params.",
    INTERNAL_ERROR: "Internal error.",
    APPLICATION_ERROR: "Application error.",
}


class ZabbixRpcError(Exception):
    """Erro de aplicação convertido em objeto `error` JSON-RPC."""

    def __init__(self, code: int, data: str, message: str | None = None) -> None:
        super().__init__(data)
        self.code = code
        self.message = message or _MESSAGES.get(code, "Application error.")
        self.data = data


def jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "result": result, "id": req_id}


def jsonrpc_error(req_id: Any, code: int, data: str, message: str | None = None) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "error": {
            "code": code,
            "message": message or _MESSAGES.get(code, "Application error."),
            "data": data,
        },
        "id": req_id,
    }
