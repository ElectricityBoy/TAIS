"""Pivoteamento, grade completa de 1 minuto, detecção de buracos e relatórios de completude."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

EXPECTED_STEP_SEC = 60


@dataclass(frozen=True)
class HostCompletenessSummary:
    host: str
    hostid: int
    expected_points: int
    present_points: int
    missing_points: int
    completeness_pct: float
    n_gaps: int
    longest_gap_min: int
    first_clock: int | None
    last_clock: int | None


@dataclass(frozen=True)
class MissingWindowRecord:
    host: str
    hostid: int
    gap_id: int
    start_timestamp: str
    end_timestamp: str
    length_min: int


def compute_gap_arrays(is_missing: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Calcula `gap_id` (1..K) e `gap_length_min` para sequências contíguas onde `is_missing=True`.

    Retorna:
      - gap_ids: array int32 com -1 onde presente e 1..K onde ausente
      - gap_lengths: array int32 com -1 onde presente e tamanho do bloco onde ausente
      - spans: lista de pares `(start_idx, end_idx_exclusive)` de cada gap contíguo
    """
    n = len(is_missing)
    gap_ids = np.full(n, -1, dtype=np.int32)
    gap_lengths = np.full(n, -1, dtype=np.int32)
    if n == 0 or not np.any(is_missing):
        return gap_ids, gap_lengths, []

    padded = np.empty(n + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = is_missing
    padded[-1] = False

    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    spans: list[tuple[int, int]] = []
    for idx, (s, e) in enumerate(zip(starts.tolist(), ends.tolist()), start=1):
        length = e - s
        gap_ids[s:e] = idx
        gap_lengths[s:e] = length
        spans.append((s, e))

    return gap_ids, gap_lengths, spans


def build_host_grid_dataframe(
    hostid: int,
    host: str,
    grid_clocks: np.ndarray,
    ping_points: Mapping[int, int],
    sec_points: Mapping[int, float],
    loss_points: Mapping[int, float],
) -> pd.DataFrame:
    """Constrói o DataFrame completo de 1 minuto de um host obedecendo estritamente ao contrato.

    Regras críticas:
    - Timestamps ausentes (nenhuma das 3 métricas presente) recebem `is_missing=True` e `ping=<NA>`
      (JAMAIS `ping=0`).
    - Se ao menos 1 métrica veio no minuto, `is_missing=False` e métricas ausentes ficam `<NA>`/`NaN`.
    """
    df, _, _ = build_host_grid_and_stats(
        hostid=hostid,
        host=host,
        grid_clocks=grid_clocks,
        ping_points=ping_points,
        sec_points=sec_points,
        loss_points=loss_points,
    )
    return df


def build_host_grid_and_stats(
    hostid: int,
    host: str,
    grid_clocks: np.ndarray,
    ping_points: Mapping[int, int],
    sec_points: Mapping[int, float],
    loss_points: Mapping[int, float],
) -> tuple[pd.DataFrame, HostCompletenessSummary, list[MissingWindowRecord]]:
    """Constrói o DataFrame tipado do host + sumário de completude + janelas faltantes."""
    n = len(grid_clocks)
    first_clk = int(grid_clocks[0]) if n > 0 else 0

    ping_vals = np.zeros(n, dtype=np.int8)
    ping_mask = np.ones(n, dtype=bool)  # True em MaskedArray = valor ausente (<NA>)

    sec_vals = np.full(n, np.nan, dtype=np.float64)
    sec_present = np.zeros(n, dtype=bool)

    loss_vals = np.full(n, np.nan, dtype=np.float64)
    loss_present = np.zeros(n, dtype=bool)

    if n > 0:
        end_clk = int(grid_clocks[-1])

        if ping_points:
            p_clks = np.fromiter(ping_points.keys(), dtype=np.int64, count=len(ping_points))
            p_v = np.fromiter(ping_points.values(), dtype=np.int8, count=len(ping_points))
            valid = (
                (p_clks >= first_clk)
                & (p_clks <= end_clk)
                & (((p_clks - first_clk) % EXPECTED_STEP_SEC) == 0)
            )
            if not np.all(valid):
                p_clks = p_clks[valid]
                p_v = p_v[valid]
            idx = (p_clks - first_clk) // EXPECTED_STEP_SEC
            ping_vals[idx] = p_v
            ping_mask[idx] = False

        if sec_points:
            s_clks = np.fromiter(sec_points.keys(), dtype=np.int64, count=len(sec_points))
            s_v = np.fromiter(sec_points.values(), dtype=np.float64, count=len(sec_points))
            valid = (
                (s_clks >= first_clk)
                & (s_clks <= end_clk)
                & (((s_clks - first_clk) % EXPECTED_STEP_SEC) == 0)
            )
            if not np.all(valid):
                s_clks = s_clks[valid]
                s_v = s_v[valid]
            idx = (s_clks - first_clk) // EXPECTED_STEP_SEC
            sec_vals[idx] = s_v
            sec_present[idx] = True

        if loss_points:
            l_clks = np.fromiter(loss_points.keys(), dtype=np.int64, count=len(loss_points))
            l_v = np.fromiter(loss_points.values(), dtype=np.float64, count=len(loss_points))
            valid = (
                (l_clks >= first_clk)
                & (l_clks <= end_clk)
                & (((l_clks - first_clk) % EXPECTED_STEP_SEC) == 0)
            )
            if not np.all(valid):
                l_clks = l_clks[valid]
                l_v = l_v[valid]
            idx = (l_clks - first_clk) // EXPECTED_STEP_SEC
            loss_vals[idx] = l_v
            loss_present[idx] = True

    ping_present = ~ping_mask
    any_present = ping_present | sec_present | loss_present
    is_missing = ~any_present

    gap_ids_raw, gap_lens_raw, spans = compute_gap_arrays(is_missing)
    gap_na_mask = ~is_missing

    ping_array = pd.arrays.IntegerArray(ping_vals, mask=ping_mask.copy())
    gap_id_array = pd.arrays.IntegerArray(gap_ids_raw, mask=gap_na_mask.copy())
    gap_len_array = pd.arrays.IntegerArray(gap_lens_raw, mask=gap_na_mask.copy())

    timestamps = pd.to_datetime(grid_clocks, unit="s", utc=True).as_unit("ns")
    host_series = pd.Series(np.repeat(host, n), dtype="string")

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "clock": grid_clocks.astype(np.int64, copy=False),
            "hostid": np.full(n, int(hostid), dtype=np.int64),
            "host": host_series,
            "ping": ping_array,
            "response_time_ms": sec_vals,
            "packet_loss_pct": loss_vals,
            "is_missing": is_missing,
            "gap_id": gap_id_array,
            "gap_length_min": gap_len_array,
        }
    )

    present_points = int(np.sum(any_present))
    missing_points = int(n - present_points)
    completeness_pct = round((100.0 * present_points / n), 4) if n > 0 else 0.0

    present_indices = np.flatnonzero(any_present)
    obs_first_clock = int(grid_clocks[present_indices[0]]) if len(present_indices) > 0 else None
    obs_last_clock = int(grid_clocks[present_indices[-1]]) if len(present_indices) > 0 else None

    longest_gap = max((e - s for s, e in spans), default=0)
    summary = HostCompletenessSummary(
        host=host,
        hostid=int(hostid),
        expected_points=int(n),
        present_points=present_points,
        missing_points=missing_points,
        completeness_pct=completeness_pct,
        n_gaps=len(spans),
        longest_gap_min=int(longest_gap),
        first_clock=obs_first_clock,
        last_clock=obs_last_clock,
    )

    windows: list[MissingWindowRecord] = []
    for gid, (s, e) in enumerate(spans, start=1):
        s_ts = pd.Timestamp(int(grid_clocks[s]), unit="s", tz="UTC").isoformat()
        e_ts = pd.Timestamp(int(grid_clocks[e - 1]), unit="s", tz="UTC").isoformat()
        windows.append(
            MissingWindowRecord(
                host=host,
                hostid=int(hostid),
                gap_id=gid,
                start_timestamp=s_ts,
                end_timestamp=e_ts,
                length_min=int(e - s),
            )
        )

    return df, summary, windows
