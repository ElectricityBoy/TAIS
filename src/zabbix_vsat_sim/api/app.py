"""Aplicação FastAPI: rotas /api_jsonrpc.php, /zabbix/api_jsonrpc.php e /health."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from zabbix_vsat_sim.api.auth import TokenStore, extract_token
from zabbix_vsat_sim.api.methods import dispatch
from zabbix_vsat_sim.api.schemas import (
    INTERNAL_ERROR,
    INVALID_REQUEST,
    PARSE_ERROR,
    ZabbixRpcError,
    jsonrpc_error,
    jsonrpc_result,
)
from zabbix_vsat_sim.config import SimConfig, load_config
from zabbix_vsat_sim.db import connect_readonly, get_db_stats


def create_app(config: SimConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    tokens = TokenStore(cfg)
    app = FastAPI(
        title="Zabbix VSAT Mock API",
        version="0.1.0",
        description="Mock JSON-RPC 2.0 da Zabbix API servindo telemetria sintética de 200 hosts VSAT.",
    )
    app.state.config = cfg
    app.state.tokens = tokens

    def _handle_one(payload: Any, auth_header: str | None) -> dict[str, Any] | None:
        if not isinstance(payload, dict):
            return jsonrpc_error(None, INVALID_REQUEST, "Request must be a JSON object.")
        req_id = payload.get("id")
        is_notification = "id" not in payload
        if payload.get("jsonrpc") != "2.0":
            return jsonrpc_error(req_id, INVALID_REQUEST, 'Invalid parameter "/jsonrpc": value must be "2.0".')
        method = payload.get("method")
        if not isinstance(method, str) or not method:
            return jsonrpc_error(req_id, INVALID_REQUEST, 'Invalid parameter "/method": a character string is expected.')
        try:
            result = dispatch(
                method=method,
                params=payload.get("params"),
                token=extract_token(payload, auth_header),
                config=cfg,
                tokens=tokens,
            )
        except ZabbixRpcError as exc:
            return None if is_notification else jsonrpc_error(req_id, exc.code, exc.data, exc.message)
        except Exception as exc:  # pragma: no cover - rede de segurança
            return None if is_notification else jsonrpc_error(req_id, INTERNAL_ERROR, str(exc))
        return None if is_notification else jsonrpc_result(req_id, result)

    async def _jsonrpc_endpoint(request: Request) -> Response:
        raw = await request.body()
        try:
            payload = json.loads(raw.decode("utf-8") if raw else "")
        except (ValueError, UnicodeDecodeError):
            return JSONResponse(jsonrpc_error(None, PARSE_ERROR, "Invalid JSON. An error occurred on the server while parsing the JSON text."))

        auth_header = request.headers.get("authorization")

        if isinstance(payload, list):
            if not payload:
                return JSONResponse(jsonrpc_error(None, INVALID_REQUEST, "Empty batch request."))
            responses = []
            for entry in payload:
                resp = await run_in_threadpool(_handle_one, entry, auth_header)
                if resp is not None:
                    responses.append(resp)
            return JSONResponse(responses) if responses else Response(status_code=204)

        resp = await run_in_threadpool(_handle_one, payload, auth_header)
        return JSONResponse(resp) if resp is not None else Response(status_code=204)

    for path in ("/api_jsonrpc.php", "/zabbix/api_jsonrpc.php"):
        app.add_api_route(path, _jsonrpc_endpoint, methods=["POST"], include_in_schema=True)

    @app.get("/health")
    def health() -> dict[str, Any]:
        info: dict[str, Any] = {"status": "ok", "db_path": str(cfg.db_path), "db_exists": cfg.db_path.is_file()}
        if info["db_exists"]:
            conn = connect_readonly(cfg.db_path)
            try:
                info["stats"] = get_db_stats(conn)
            finally:
                conn.close()
        return info

    return app


app = create_app()
