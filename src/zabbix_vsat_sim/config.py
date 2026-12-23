"""Configurações de ambiente para o simulador Zabbix VSAT e Mock API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class SimConfig:
    db_path: Path = field(default_factory=lambda: Path("data/zabbix_sim.db"))
    api_user: str = "Admin"
    api_password: str = "zabbix"
    api_version: str = "7.0.0"
    host: str = "127.0.0.1"
    port: int = 8000


def load_config() -> SimConfig:
    return SimConfig(
        db_path=Path(os.environ.get("ZABBIX_SIM_DB_PATH", "data/zabbix_sim.db")),
        api_user=os.environ.get("ZABBIX_SIM_USER", "Admin"),
        api_password=os.environ.get("ZABBIX_SIM_PASSWORD", "zabbix"),
        api_version=os.environ.get("ZABBIX_SIM_API_VERSION", "7.0.0"),
        host=os.environ.get("ZABBIX_SIM_HOST", "127.0.0.1"),
        port=int(os.environ.get("ZABBIX_SIM_PORT", "8000")),
    )
