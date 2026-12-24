"""Definição causal de alvos de queda futura (horizontes 15m e 30m) sem vazamento."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ml.eda import extract_ping_codes


def _compute_host_targets_uniform(
    ping_codes: np.ndarray,
    is_missing: np.ndarray,
    horizons: tuple[int, ...],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Calcula target_{h}m (vals int8, na_mask bool) em grade uniforme de 60s para um host."""
    n = len(ping_codes)
    is_down = (ping_codes == 0).astype(np.int32)
    is_miss = is_missing.astype(np.int32)
    is_operational = (ping_codes == 1) & (~is_missing)

    cs_down = np.concatenate(([0], np.cumsum(is_down)))
    cs_miss = np.concatenate(([0], np.cumsum(is_miss)))
    idx = np.arange(n, dtype=np.int64)

    results: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for h in horizons:
        # Janela futura estrita (t, t + h]: índices i+1 .. i+h (inclusive) -> slice cs[hi] - cs[lo]
        lo = np.minimum(idx + 1, n)
        hi_raw = idx + 1 + h
        hi = np.minimum(hi_raw, n)
        beyond_end = np.maximum(0, hi_raw - n)

        down_future = cs_down[hi] - cs_down[lo]
        miss_future = (cs_miss[hi] - cs_miss[lo]) + beyond_end

        vals = np.where(down_future >= 1, np.int8(1), np.int8(0))
        # Descartar:
        # 1) Instante atual não operacional (ping != 1 ou is_missing == True)
        # 2) Nenhuma falha observada na janela futura E >50% dos minutos futuros ausentes
        discard = (~is_operational) | ((down_future == 0) & (miss_future > 0.5 * h))
        results[h] = (vals, discard)

    return results


def add_outage_targets(
    df: pd.DataFrame,
    horizons: Iterable[int] = (15, 30),
) -> pd.DataFrame:
    """Adiciona colunas `target_{h}m` (`Int8` nulável) ao DataFrame ordenado por `(hostid, clock)`."""
    h_tuple = tuple(int(h) for h in horizons)
    out = df.copy()

    n_total = len(out)
    ping_all = extract_ping_codes(out)
    miss_all = out["is_missing"].to_numpy(dtype=bool, copy=False)
    clock_all = out["clock"].to_numpy(dtype=np.int64, copy=False)

    target_vals: dict[int, np.ndarray] = {
        h: np.zeros(n_total, dtype=np.int8) for h in h_tuple
    }
    target_na: dict[int, np.ndarray] = {
        h: np.ones(n_total, dtype=bool) for h in h_tuple
    }

    for _hid, idx in out.groupby("hostid", sort=False).indices.items():
        clocks = clock_all[idx]
        p = ping_all[idx]
        m = miss_all[idx]

        if len(clocks) <= 1 or np.all(np.diff(clocks) == 60):
            host_res = _compute_host_targets_uniform(p, m, h_tuple)
            for h in h_tuple:
                v, na = host_res[h]
                target_vals[h][idx] = v
                target_na[h][idx] = na
        else:
            # Fallback defensivo caso algum DataFrame sintético não esteja em grade contínua de 60s
            min_c = int(clocks[0])
            max_c = int(clocks[-1])
            grid_len = int((max_c - min_c) // 60) + 1
            p_grid = np.full(grid_len, -1, dtype=np.int8)
            m_grid = np.ones(grid_len, dtype=bool)
            pos = (clocks - min_c) // 60
            p_grid[pos] = p
            m_grid[pos] = m
            host_res = _compute_host_targets_uniform(p_grid, m_grid, h_tuple)
            for h in h_tuple:
                v, na = host_res[h]
                target_vals[h][idx] = v[pos]
                target_na[h][idx] = na[pos]

    for h in h_tuple:
        out[f"target_{h}m"] = pd.arrays.IntegerArray(target_vals[h], mask=target_na[h])

    return out
