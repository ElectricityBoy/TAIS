"""Configuração tipada do módulo `extractor/`."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class ExtractionConfig:
    """Parâmetros de extração Zabbix JSON-RPC 2.0 e gravação Parquet/relatórios."""

    api_url: str = "http://127.0.0.1:8000/api_jsonrpc.php"
    username: str | None = "Admin"
    password: str | None = "zabbix"
    api_token: str | None = None
    verify_ssl: bool = True
    host_pattern: str = "CLB_SUB_*_VST"
    out_dir: Path = Path("data")
    days: int = 7
    batch_hosts: int = 25
    window_hours: int = 12
    time_from: int | None = None
    time_till: int | None = None
    timeout_sec: float = 60.0
    max_retries: int = 4
    backoff_base_sec: float = 0.5
    show_progress: bool = True

    def resolved_token(self) -> str | None:
        if self.api_token:
            return self.api_token.strip() or None
        env_tok = os.environ.get("ZABBIX_API_TOKEN", "").strip()
        return env_tok or None

    def resolved_username(self) -> str | None:
        if self.username is not None:
            return self.username
        return os.environ.get("ZABBIX_USER") or os.environ.get("ZABBIX_SIM_USER") or "Admin"

    def resolved_password(self) -> str | None:
        if self.password is not None:
            return self.password
        return os.environ.get("ZABBIX_PASSWORD") or os.environ.get("ZABBIX_SIM_PASSWORD") or "zabbix"
