"""Módulo `extractor/` — Agente 2 (Extração Zabbix JSON-RPC 2.0 -> Parquet Hive)."""

from extractor.client import HostRecord, ItemRecord, ZabbixApiClient, ZabbixRpcClientError
from extractor.config import ExtractionConfig
from extractor.pipeline import build_time_windows, run_extraction

__all__ = [
    "ExtractionConfig",
    "HostRecord",
    "ItemRecord",
    "ZabbixApiClient",
    "ZabbixRpcClientError",
    "build_time_windows",
    "run_extraction",
]
