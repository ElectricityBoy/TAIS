from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from examples.test_extraction import run_extraction_demo
from zabbix_vsat_sim.api.app import create_app
from zabbix_vsat_sim.cli import main
from zabbix_vsat_sim.config import SimConfig


def test_full_200_hosts_7_days_cli_and_extraction_demo(tmp_path: Path):
    db_path = tmp_path / "full_200.db"
    rc = main(["generate", "--db", str(db_path), "--hosts", "200", "--days", "7", "--seed", "42"])
    assert rc == 0
    assert db_path.exists()

    rc_inspect = main(["inspect", "--db", str(db_path)])
    assert rc_inspect == 0

    cfg = SimConfig(db_path=db_path)
    with TestClient(create_app(cfg)) as client:
        report = run_extraction_demo(
            api_url="http://testserver/api_jsonrpc.php",
            username=cfg.api_user,
            password=cfg.api_password,
            client=client,
        )
    assert report["total_hosts"] == 200
    assert report["total_items"] == 600
    assert report["sample_hosts_extracted"] >= 5
    assert report["detected_missing_minutes"] > 0


def test_inspect_missing_db_returns_nonzero(tmp_path: Path):
    assert main(["inspect", "--db", str(tmp_path / "nope.db")]) == 1
