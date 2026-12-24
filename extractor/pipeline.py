"""Orquestração do pipeline de extração Zabbix JSON-RPC 2.0 → Parquet particionado Hive."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from extractor.client import HostRecord, ItemRecord, ZabbixApiClient
from extractor.config import ExtractionConfig
from extractor.transform import (
    EXPECTED_STEP_SEC,
    HostCompletenessSummary,
    MissingWindowRecord,
    build_host_grid_and_stats,
)

logger = logging.getLogger("extractor.pipeline")


def setup_extractor_logging(log_path: Path) -> None:
    """Configura logging estruturado em console + arquivo `data/logs/extractor.log`."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pkg_logger = logging.getLogger("extractor")
    pkg_logger.setLevel(logging.INFO)
    pkg_logger.propagate = False

    # Fecha handlers antigos para evitar duplicação ou lock de arquivo no Windows em múltiplos runs
    for h in list(pkg_logger.handlers):
        pkg_logger.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(fmt)
    pkg_logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    pkg_logger.addHandler(console_handler)


def align_clock_to_minute(clock: int) -> int:
    return (int(clock) // EXPECTED_STEP_SEC) * EXPECTED_STEP_SEC


def build_time_windows(
    time_from: int,
    time_till: int,
    window_hours: int = 12,
) -> list[tuple[int, int]]:
    """Divide `[time_from, time_till]` em janelas fechadas `[s, min(time_till, s + W - 60)]` sem overlap."""
    if window_hours <= 0:
        raise ValueError("window_hours must be positive")
    start = align_clock_to_minute(time_from)
    end = align_clock_to_minute(time_till)
    if end < start:
        raise ValueError(f"time_till ({end}) must be >= time_from ({start})")

    window_span_sec = int(window_hours) * 3600
    windows: list[tuple[int, int]] = []
    cur = start
    while cur <= end:
        w_end = min(end, cur + window_span_sec - EXPECTED_STEP_SEC)
        windows.append((cur, w_end))
        cur = w_end + EXPECTED_STEP_SEC
    return windows


def chunk_hosts(hosts: list[HostRecord], batch_size: int) -> list[list[HostRecord]]:
    if batch_size <= 0:
        raise ValueError("batch_hosts must be positive")
    return [hosts[i : i + batch_size] for i in range(0, len(hosts), batch_size)]


def write_batch_hive_parquet(
    batch_df: pd.DataFrame,
    parquet_root: Path,
    batch_index: int,
) -> int:
    """Salva um lote de hosts particionado por data UTC (`date=YYYY-MM-DD/part-XXXXX.parquet`)."""
    if batch_df.empty:
        return 0
    date_strs = batch_df["timestamp"].dt.strftime("%Y-%m-%d")
    files_written = 0
    for date_val, sub_df in batch_df.groupby(date_strs, sort=True):
        part_dir = parquet_root / f"date={date_val}"
        part_dir.mkdir(parents=True, exist_ok=True)
        part_file = part_dir / f"part-{batch_index:05d}.parquet"
        sub_df.reset_index(drop=True).to_parquet(
            part_file,
            engine="pyarrow",
            compression="snappy",
            index=False,
        )
        files_written += 1
    return files_written


def write_reports(
    reports_dir: Path,
    summaries: list[HostCompletenessSummary],
    missing_windows: list[MissingWindowRecord],
    manifest: dict[str, Any],
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)

    comp_cols = [
        "host",
        "hostid",
        "expected_points",
        "present_points",
        "missing_points",
        "completeness_pct",
        "n_gaps",
        "longest_gap_min",
        "first_clock",
        "last_clock",
    ]
    comp_df = (
        pd.DataFrame([asdict(s) for s in summaries], columns=comp_cols)
        if summaries
        else pd.DataFrame(columns=comp_cols)
    )
    comp_df.to_csv(reports_dir / "completeness_by_host.csv", index=False)

    win_cols = [
        "host",
        "hostid",
        "gap_id",
        "start_timestamp",
        "end_timestamp",
        "length_min",
    ]
    win_df = (
        pd.DataFrame([asdict(w) for w in missing_windows], columns=win_cols)
        if missing_windows
        else pd.DataFrame(columns=win_cols)
    )
    win_df.to_csv(reports_dir / "missing_windows.csv", index=False)

    manifest_path = reports_dir / "extraction_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def run_extraction(
    config: ExtractionConfig,
    http_client: Any | None = None,
) -> dict[str, Any]:
    """Executa o pipeline completo de extração Zabbix → Parquet Hive + relatórios."""
    t0 = time.perf_counter()
    out_dir = Path(config.out_dir)
    log_path = out_dir / "logs" / "extractor.log"
    parquet_root = out_dir / "parquet" / "vsat_metrics"
    reports_dir = out_dir / "reports"

    setup_extractor_logging(log_path)
    logger.info("Iniciando extração Zabbix API -> Parquet | url=%s | out=%s", config.api_url, out_dir)

    with ZabbixApiClient(
        api_url=config.api_url,
        username=config.resolved_username(),
        password=config.resolved_password(),
        api_token=config.resolved_token(),
        verify_ssl=config.verify_ssl,
        timeout_sec=config.timeout_sec,
        max_retries=config.max_retries,
        backoff_base_sec=config.backoff_base_sec,
        http_client=http_client,
    ) as client:
        api_version = client.get_api_version()
        client.login()
        logger.info("Zabbix API versão detectada: %s", api_version)

        hosts = client.discover_hosts(config.host_pattern)
        if not hosts:
            raise RuntimeError(f"Nenhum host encontrado para o padrão '{config.host_pattern}'.")

        items = client.discover_items([h.hostid for h in hosts])
        if not items:
            raise RuntimeError("Nenhum item (icmpping/icmppingsec/icmppingloss) encontrado para os hosts.")

        logger.info("Descobertos %d hosts e %d itens monitorados.", len(hosts), len(items))

        items_by_host: dict[int, dict[str, ItemRecord]] = {}
        max_lastclock = 0
        for it in items:
            items_by_host.setdefault(it.hostid, {})[it.key_] = it
            if it.lastclock > max_lastclock:
                max_lastclock = it.lastclock

        if config.time_till is not None:
            time_till = align_clock_to_minute(config.time_till)
        elif max_lastclock > 0:
            time_till = align_clock_to_minute(max_lastclock)
        else:
            time_till = align_clock_to_minute(int(time.time()))

        if config.time_from is not None:
            time_from = align_clock_to_minute(config.time_from)
        else:
            time_from = time_till - int(config.days) * 86400 + EXPECTED_STEP_SEC

        if time_till < time_from:
            raise ValueError(f"Janela inválida: time_from={time_from} > time_till={time_till}")

        grid_clocks = np.arange(time_from, time_till + 1, EXPECTED_STEP_SEC, dtype=np.int64)
        windows = build_time_windows(
            time_from=time_from,
            time_till=time_till,
            window_hours=config.window_hours,
        )
        host_batches = chunk_hosts(hosts, config.batch_hosts)

        logger.info(
            "Janela [%d .. %d] (%d min/host) | %d lotes de hosts (batch=%d) x %d janelas de %dh = %d chunks",
            time_from,
            time_till,
            len(grid_clocks),
            len(host_batches),
            config.batch_hosts,
            len(windows),
            config.window_hours,
            len(host_batches) * len(windows),
        )

        # Limpa dataset Parquet anterior para evitar mistura de partições antigas
        if parquet_root.exists():
            shutil.rmtree(parquet_root)
        parquet_root.mkdir(parents=True, exist_ok=True)

        total_chunks = len(host_batches) * len(windows)
        summaries: list[HostCompletenessSummary] = []
        all_missing_windows: list[MissingWindowRecord] = []
        total_raw_uint_rows = 0
        total_raw_float_rows = 0
        total_parquet_files = 0
        total_grid_rows = 0

        pbar = tqdm(
            total=total_chunks,
            desc="Extraindo lotes Zabbix",
            unit="chunk",
            disable=not config.show_progress,
        )
        try:
            for batch_idx, h_batch in enumerate(host_batches):
                ping_item_to_host: dict[int, int] = {}
                sec_item_to_host: dict[int, int] = {}
                loss_item_to_host: dict[int, int] = {}

                for h in h_batch:
                    h_items = items_by_host.get(h.hostid, {})
                    if "icmpping" in h_items:
                        ping_item_to_host[h_items["icmpping"].itemid] = h.hostid
                    if "icmppingsec" in h_items:
                        sec_item_to_host[h_items["icmppingsec"].itemid] = h.hostid
                    if "icmppingloss" in h_items:
                        loss_item_to_host[h_items["icmppingloss"].itemid] = h.hostid

                ping_itemids = sorted(ping_item_to_host.keys())
                float_itemids = sorted(set(sec_item_to_host.keys()) | set(loss_item_to_host.keys()))

                ping_by_host: dict[int, dict[int, int]] = {h.hostid: {} for h in h_batch}
                sec_by_host: dict[int, dict[int, float]] = {h.hostid: {} for h in h_batch}
                loss_by_host: dict[int, dict[int, float]] = {h.hostid: {} for h in h_batch}

                for w_start, w_end in windows:
                    # Consulta até w_end + 59s para capturar coletas reais do poller nos segundos :01..:59 sem overlap
                    query_till = w_end + EXPECTED_STEP_SEC - 1
                    uint_rows = client.fetch_history(
                        history_type=3,
                        itemids=ping_itemids,
                        time_from=w_start,
                        time_till=query_till,
                    )
                    float_rows = client.fetch_history(
                        history_type=0,
                        itemids=float_itemids,
                        time_from=w_start,
                        time_till=query_till,
                    )
                    total_raw_uint_rows += len(uint_rows)
                    total_raw_float_rows += len(float_rows)

                    for r in uint_rows:
                        iid = int(r["itemid"])
                        hid = ping_item_to_host.get(iid)
                        if hid is not None:
                            clk = align_clock_to_minute(int(r["clock"]))
                            ping_by_host[hid][clk] = int(r["value"])

                    for r in float_rows:
                        iid = int(r["itemid"])
                        clk = align_clock_to_minute(int(r["clock"]))
                        val = float(r["value"])
                        if iid in sec_item_to_host:
                            sec_by_host[sec_item_to_host[iid]][clk] = val
                        elif iid in loss_item_to_host:
                            loss_by_host[loss_item_to_host[iid]][clk] = val

                    pbar.update(1)

                batch_dfs: list[pd.DataFrame] = []
                for h in h_batch:
                    hdf, h_sum, h_wins = build_host_grid_and_stats(
                        hostid=h.hostid,
                        host=h.host,
                        grid_clocks=grid_clocks,
                        ping_points=ping_by_host[h.hostid],
                        sec_points=sec_by_host[h.hostid],
                        loss_points=loss_by_host[h.hostid],
                    )
                    batch_dfs.append(hdf)
                    summaries.append(h_sum)
                    all_missing_windows.extend(h_wins)
                    total_grid_rows += len(hdf)

                combined_batch_df = pd.concat(batch_dfs, ignore_index=True)
                total_parquet_files += write_batch_hive_parquet(
                    batch_df=combined_batch_df,
                    parquet_root=parquet_root,
                    batch_index=batch_idx,
                )
        finally:
            pbar.close()

        retries_used = client.retry_count
        relogins_used = client.relogin_count
        client.logout()

    elapsed_sec = round(time.perf_counter() - t0, 3)
    total_missing_rows = sum(s.missing_points for s in summaries)
    total_present_rows = sum(s.present_points for s in summaries)
    overall_completeness_pct = (
        round(100.0 * total_present_rows / total_grid_rows, 4) if total_grid_rows > 0 else 0.0
    )

    partitions = sorted(
        p.name.split("=", 1)[1]
        for p in parquet_root.iterdir()
        if p.is_dir() and p.name.startswith("date=")
    )

    manifest: dict[str, Any] = {
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_url": config.api_url,
        "api_version": api_version,
        "host_pattern": config.host_pattern,
        "time_from": int(time_from),
        "time_till": int(time_till),
        "time_from_iso": pd.Timestamp(time_from, unit="s", tz="UTC").isoformat(),
        "time_till_iso": pd.Timestamp(time_till, unit="s", tz="UTC").isoformat(),
        "expected_minutes_per_host": int(len(grid_clocks)),
        "num_hosts": len(hosts),
        "num_items": len(items),
        "total_rows": int(total_grid_rows),
        "present_rows": int(total_present_rows),
        "missing_rows": int(total_missing_rows),
        "overall_completeness_pct": overall_completeness_pct,
        "total_missing_windows": len(all_missing_windows),
        "raw_history_uint_rows": int(total_raw_uint_rows),
        "raw_history_float_rows": int(total_raw_float_rows),
        "parquet_partitions": partitions,
        "parquet_part_files": int(total_parquet_files),
        "duration_seconds": elapsed_sec,
        "resilience": {
            "retries": int(retries_used),
            "relogins": int(relogins_used),
        },
        "chunking": {
            "batch_hosts": int(config.batch_hosts),
            "window_hours": int(config.window_hours),
            "num_host_batches": len(host_batches),
            "num_time_windows": len(windows),
            "total_chunks": int(total_chunks),
            "history_calls": int(total_chunks * 2),
        },
    }

    write_reports(
        reports_dir=reports_dir,
        summaries=summaries,
        missing_windows=all_missing_windows,
        manifest=manifest,
    )

    logger.info(
        "Extração concluída em %.2fs | linhas=%d (presentes=%d, ausentes=%d, completude=%.2f%%) | partições=%d",
        elapsed_sec,
        total_grid_rows,
        total_present_rows,
        total_missing_rows,
        overall_completeness_pct,
        len(partitions),
    )

    # Fecha handlers de arquivo para liberar o arquivo de log no Windows
    pkg_logger = logging.getLogger("extractor")
    for h in list(pkg_logger.handlers):
        if isinstance(h, logging.FileHandler):
            pkg_logger.removeHandler(h)
            h.close()

    return manifest
