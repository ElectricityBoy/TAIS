"""Utilitários de fixture para testes e geração de Parquet conforme docs/pipeline-contract.md."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


CONTRACT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "clock",
    "hostid",
    "host",
    "ping",
    "response_time_ms",
    "packet_loss_pct",
    "is_missing",
    "gap_id",
    "gap_length_min",
)


def compute_gap_metadata(is_missing: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula gap_id (1..K por host) e gap_length_min para sequências contíguas ausentes.

    Retorna (gap_id_vals, gap_len_vals, na_mask) prontos para pd.arrays.IntegerArray(..., dtype='Int32').
    """
    n = len(is_missing)
    gap_ids = np.zeros(n, dtype=np.int32)
    gap_lens = np.zeros(n, dtype=np.int32)
    na_mask = ~is_missing

    if np.any(is_missing):
        padded = np.empty(n + 2, dtype=np.int8)
        padded[0] = 0
        padded[-1] = 0
        padded[1:-1] = is_missing.astype(np.int8)
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)
        for gid, (s, e) in enumerate(zip(starts, ends), start=1):
            gap_ids[s:e] = gid
            gap_lens[s:e] = e - s

    return gap_ids, gap_lens, na_mask


def sqlite_to_contract_parquet(
    db_path: Path | str,
    parquet_dir: Path | str,
    start_clock: int | None = None,
    end_clock: int | None = None,
) -> Path:
    """Constrói Parquet particionado Hive (`date=YYYY-MM-DD/part-0.parquet`) direto do SQLite do simulador.

    Segue rigorosamente o schema e semântica de `docs/pipeline-contract.md`:
    - Grade completa de 1 minuto (60s) por host;
    - Timestamps ausentes => `is_missing=True`, `ping=<NA>`, `response_time_ms=NaN`, `packet_loss_pct=NaN`;
    - `gap_id` e `gap_length_min` (`Int32` nulável) numerados sequencialmente por host.
    """
    db_path = Path(db_path)
    parquet_dir = Path(parquet_dir)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        hosts_rows = conn.execute(
            "SELECT hostid, host FROM hosts ORDER BY hostid ASC"
        ).fetchall()
        if not hosts_rows:
            raise ValueError(f"Nenhum host encontrado em {db_path}")

        items_rows = conn.execute(
            "SELECT itemid, hostid, key_ FROM items ORDER BY hostid ASC, itemid ASC"
        ).fetchall()
        items_by_host: dict[int, dict[str, int]] = {}
        for itemid, hostid, key_ in items_rows:
            items_by_host.setdefault(int(hostid), {})[str(key_)] = int(itemid)

        if start_clock is None or end_clock is None:
            u_min, u_max = conn.execute(
                "SELECT MIN(clock), MAX(clock) FROM history_uint"
            ).fetchone()
            f_min, f_max = conn.execute(
                "SELECT MIN(clock), MAX(clock) FROM history"
            ).fetchone()
            mins = [c for c in (u_min, f_min) if c is not None]
            maxs = [c for c in (u_max, f_max) if c is not None]
            if not mins or not maxs:
                raise ValueError(f"Tabelas history/history_uint vazias em {db_path}")
            min_c = (int(min(mins)) // 60) * 60 if start_clock is None else (int(start_clock) // 60) * 60
            max_c = (int(max(maxs)) // 60) * 60 if end_clock is None else (int(end_clock) // 60) * 60
        else:
            min_c = (int(start_clock) // 60) * 60
            max_c = (int(end_clock) // 60) * 60

        base_clocks = np.arange(min_c, max_c + 1, 60, dtype=np.int64)
        n_steps = len(base_clocks)
        n_hosts = len(hosts_rows)
        total_rows = n_hosts * n_steps

        all_clocks = np.tile(base_clocks, n_hosts)
        all_hostids = np.repeat(
            np.array([int(r[0]) for r in hosts_rows], dtype=np.int64),
            n_steps,
        )
        all_hosts = np.repeat(
            np.array([str(r[1]) for r in hosts_rows], dtype=object),
            n_steps,
        )

        ping_vals = np.zeros(total_rows, dtype=np.int8)
        ping_na = np.ones(total_rows, dtype=bool)
        sec_vals = np.full(total_rows, np.nan, dtype=np.float64)
        loss_vals = np.full(total_rows, np.nan, dtype=np.float64)
        is_missing_all = np.ones(total_rows, dtype=bool)
        gap_id_vals = np.zeros(total_rows, dtype=np.int32)
        gap_len_vals = np.zeros(total_rows, dtype=np.int32)
        gap_na = np.ones(total_rows, dtype=bool)

        for idx_h, (raw_hid, _raw_hname) in enumerate(hosts_rows):
            hid = int(raw_hid)
            offset = idx_h * n_steps
            sl = slice(offset, offset + n_steps)
            h_items = items_by_host.get(hid, {})

            has_any = np.zeros(n_steps, dtype=bool)

            ping_id = h_items.get("icmpping")
            if ping_id is not None:
                p_rows = conn.execute(
                    "SELECT clock, value FROM history_uint WHERE itemid = ? AND clock >= ? AND clock <= ?",
                    (ping_id, min_c, max_c),
                ).fetchall()
                if p_rows:
                    arr = np.array(p_rows, dtype=np.int64)
                    pos = (arr[:, 0] - min_c) // 60
                    valid = (pos >= 0) & (pos < n_steps) & ((arr[:, 0] - min_c) % 60 == 0)
                    pos = pos[valid]
                    p_sub = ping_vals[sl]
                    p_na_sub = ping_na[sl]
                    p_sub[pos] = arr[valid, 1].astype(np.int8)
                    p_na_sub[pos] = False
                    has_any[pos] = True

            sec_id = h_items.get("icmppingsec")
            if sec_id is not None:
                s_rows = conn.execute(
                    "SELECT clock, value FROM history WHERE itemid = ? AND clock >= ? AND clock <= ?",
                    (sec_id, min_c, max_c),
                ).fetchall()
                if s_rows:
                    c_arr = np.fromiter((r[0] for r in s_rows), dtype=np.int64, count=len(s_rows))
                    v_arr = np.fromiter((r[1] for r in s_rows), dtype=np.float64, count=len(s_rows))
                    pos = (c_arr - min_c) // 60
                    valid = (pos >= 0) & (pos < n_steps) & ((c_arr - min_c) % 60 == 0)
                    pos = pos[valid]
                    sec_sub = sec_vals[sl]
                    sec_sub[pos] = v_arr[valid]
                    has_any[pos] = True

            loss_id = h_items.get("icmppingloss")
            if loss_id is not None:
                l_rows = conn.execute(
                    "SELECT clock, value FROM history WHERE itemid = ? AND clock >= ? AND clock <= ?",
                    (loss_id, min_c, max_c),
                ).fetchall()
                if l_rows:
                    c_arr = np.fromiter((r[0] for r in l_rows), dtype=np.int64, count=len(l_rows))
                    v_arr = np.fromiter((r[1] for r in l_rows), dtype=np.float64, count=len(l_rows))
                    pos = (c_arr - min_c) // 60
                    valid = (pos >= 0) & (pos < n_steps) & ((c_arr - min_c) % 60 == 0)
                    pos = pos[valid]
                    loss_sub = loss_vals[sl]
                    loss_sub[pos] = v_arr[valid]
                    has_any[pos] = True

            miss_host = ~has_any
            is_missing_all[sl] = miss_host
            g_ids, g_lens, g_na_host = compute_gap_metadata(miss_host)
            gap_id_vals[sl] = g_ids
            gap_len_vals[sl] = g_lens
            gap_na[sl] = g_na_host
    finally:
        conn.close()

    timestamps = pd.to_datetime(all_clocks, unit="s", utc=True).as_unit("ns")
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "clock": all_clocks,
            "hostid": all_hostids,
            "host": pd.Series(all_hosts, dtype="string"),
            "ping": pd.arrays.IntegerArray(ping_vals, mask=ping_na),
            "response_time_ms": sec_vals,
            "packet_loss_pct": loss_vals,
            "is_missing": is_missing_all,
            "gap_id": pd.arrays.IntegerArray(gap_id_vals, mask=gap_na),
            "gap_length_min": pd.arrays.IntegerArray(gap_len_vals, mask=gap_na),
        }
    )

    date_strs = df["timestamp"].dt.strftime("%Y-%m-%d")
    for day_str, part_df in df.groupby(date_strs, sort=True):
        day_dir = parquet_dir / f"date={day_str}"
        day_dir.mkdir(parents=True, exist_ok=True)
        out_df = part_df.loc[:, list(CONTRACT_COLUMNS)].sort_values(
            ["hostid", "clock"], kind="mergesort"
        )
        out_df.to_parquet(day_dir / "part-0.parquet", index=False)

    return parquet_dir


def make_synthetic_host_frame(
    hostid: int = 10001,
    host: str = "CLB_SUB_TST01_VST",
    start_clock: int = 1765843200,
    ping: list[int | None] | None = None,
    response_time_ms: list[float | None] | None = None,
    packet_loss_pct: list[float | None] | None = None,
) -> pd.DataFrame:
    """Cria DataFrame sintético de 1 minuto no schema exato do contrato para testes unitários."""
    if ping is None:
        raise ValueError("ping list is required")
    n = len(ping)
    if response_time_ms is None or len(response_time_ms) != n:
        raise ValueError("response_time_ms must match ping length")
    if packet_loss_pct is None or len(packet_loss_pct) != n:
        raise ValueError("packet_loss_pct must match ping length")

    clocks = start_clock + np.arange(n, dtype=np.int64) * 60
    is_missing = np.array(
        [
            (p is None) and (rt is None or np.isnan(rt)) and (pl is None or np.isnan(pl))
            for p, rt, pl in zip(ping, response_time_ms, packet_loss_pct)
        ],
        dtype=bool,
    )
    ping_vals = np.array([0 if p is None else int(p) for p in ping], dtype=np.int8)
    ping_na = np.array([p is None for p in ping], dtype=bool)
    rt_vals = np.array([np.nan if rt is None else float(rt) for rt in response_time_ms], dtype=np.float64)
    pl_vals = np.array([np.nan if pl is None else float(pl) for pl in packet_loss_pct], dtype=np.float64)
    g_ids, g_lens, g_na = compute_gap_metadata(is_missing)

    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(clocks, unit="s", utc=True).as_unit("ns"),
            "clock": clocks,
            "hostid": np.full(n, hostid, dtype=np.int64),
            "host": pd.Series([host] * n, dtype="string"),
            "ping": pd.arrays.IntegerArray(ping_vals, mask=ping_na),
            "response_time_ms": rt_vals,
            "packet_loss_pct": pl_vals,
            "is_missing": is_missing,
            "gap_id": pd.arrays.IntegerArray(g_ids, mask=g_na),
            "gap_length_min": pd.arrays.IntegerArray(g_lens, mask=g_na),
        }
    )
