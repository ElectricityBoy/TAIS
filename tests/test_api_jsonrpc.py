from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from zabbix_vsat_sim.api.app import create_app
from zabbix_vsat_sim.config import SimConfig
from zabbix_vsat_sim.db import build_simulation_database


def _rpc(
    client: TestClient,
    method: str,
    params=None,
    auth=None,
    bearer: str | None = None,
    req_id: int = 1,
):
    payload = {
        "jsonrpc": "2.0",
        "method": method,
        "params": {} if params is None else params,
        "id": req_id,
    }
    if auth is not None:
        payload["auth"] = auth
    headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
    return client.post("/api_jsonrpc.php", json=payload, headers=headers)


def test_apiinfo_version_accepts_empty_list_params_without_auth(tmp_path: Path):
    cfg = SimConfig(db_path=tmp_path / "sim.db", api_user="Admin", api_password="secret")
    build_simulation_database(cfg.db_path, num_hosts=5, days=1, seed=1)
    client = TestClient(create_app(cfg))

    resp = _rpc(client, "apiinfo.version", params=[])
    assert resp.status_code == 200
    assert resp.json() == {"jsonrpc": "2.0", "result": "7.0.0", "id": 1}


def test_dual_auth_6x_and_7x_and_full_extraction_flow(tmp_path: Path):
    cfg = SimConfig(db_path=tmp_path / "sim.db", api_user="Admin", api_password="secret")
    build_simulation_database(cfg.db_path, num_hosts=8, days=1, seed=10, end_clock=1766448000)
    client = TestClient(create_app(cfg))

    unauth = _rpc(client, "host.get").json()
    assert "error" in unauth

    tok7 = _rpc(client, "user.login", {"username": "Admin", "password": "secret"}).json()["result"]
    tok6 = _rpc(client, "user.login", {"user": "Admin", "password": "secret"}).json()["result"]
    assert isinstance(tok7, str) and len(tok7) >= 16

    hosts = _rpc(client, "host.get", {"output": ["hostid", "host"]}, bearer=tok7).json()["result"]
    assert len(hosts) == 8

    first_hostid = hosts[0]["hostid"]
    items = client.post(
        "/zabbix/api_jsonrpc.php",
        json={
            "jsonrpc": "2.0",
            "method": "item.get",
            "params": {"hostids": first_hostid, "output": ["itemid", "key_", "value_type"]},
            "auth": tok6,
            "id": 2,
        },
    ).json()["result"]
    assert {i["key_"] for i in items} == {"icmpping", "icmppingsec", "icmppingloss"}


def test_history_default_type_and_string_timestamps(tmp_path: Path):
    cfg = SimConfig(db_path=tmp_path / "sim.db", api_user="Admin", api_password="zabbix")
    build_simulation_database(cfg.db_path, num_hosts=4, days=1, seed=3, end_clock=1766448000)
    client = TestClient(create_app(cfg))
    token = _rpc(client, "user.login", {"username": "Admin", "password": "zabbix"}).json()["result"]

    items = _rpc(client, "item.get", {"output": ["itemid", "key_", "value_type"]}, bearer=token).json()["result"]
    ping_id = next(i["itemid"] for i in items if i["key_"] == "icmpping")
    sec_id = next(i["itemid"] for i in items if i["key_"] == "icmppingsec")

    uint_rows = _rpc(client, "history.get", {"itemids": ping_id, "limit": "5"}, bearer=token).json()["result"]
    assert len(uint_rows) == 5
    assert all(r["value"] in ("0", "1") for r in uint_rows)
    assert _rpc(client, "history.get", {"itemids": sec_id, "limit": 5}, bearer=token).json()["result"] == []

    float_rows = _rpc(
        client,
        "history.get",
        {
            "history": "0",
            "itemids": [sec_id],
            "time_from": str(1766448000 - 1800),
            "time_till": str(1766448000),
        },
        bearer=token,
    ).json()["result"]
    assert len(float_rows) > 0
    assert all(isinstance(r["value"], str) for r in float_rows)


def test_batch_jsonrpc_and_missing_db_error(tmp_path: Path):
    cfg = SimConfig(db_path=tmp_path / "does_not_exist.db", api_user="Admin", api_password="zabbix")
    client = TestClient(create_app(cfg))
    token = _rpc(client, "user.login", {"username": "Admin", "password": "zabbix"}).json()["result"]
    res = _rpc(client, "host.get", bearer=token).json()
    assert res["error"]["code"] == -32500
    assert "generate" in res["error"]["data"].lower()

    # Batch JSON-RPC 2.0 array request
    batch_resp = client.post(
        "/api_jsonrpc.php",
        json=[
            {"jsonrpc": "2.0", "method": "apiinfo.version", "params": [], "id": 10},
            {"jsonrpc": "2.0", "method": "unknown.method", "params": {}, "id": 11},
        ],
    )
    assert batch_resp.status_code == 200
    batch_data = batch_resp.json()
    assert len(batch_data) == 2
    assert batch_data[0]["result"] == "7.0.0"
    assert batch_data[1]["error"]["code"] == -32601
