"""EDA automatizada por host e assinatura pré-falha (T-45m..T-1m antes de ping == 0)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def detect_outage_onset_positions(ping_codes: np.ndarray) -> np.ndarray:
    """Retorna índices locais de início de episódio de queda (`ping == 0`).

    `ping_codes`: array int8 por host ordenado no tempo onde:
      - `1`  => host online (`ping == 1`, `is_missing == False`)
      - `0`  => host em queda (`ping == 0`, `is_missing == False`)
      - `-1` => dado ausente (`is_missing == True` ou `ping` nulo)

    Um novo episódio inicia quando `ping_codes[i] == 0` e o último estado observado anterior não era `0`
    (assim buracos de coleta no meio de uma queda em andamento `0 -> -1 -> 0` não duplicam o episódio).
    """
    n = len(ping_codes)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    obs_pos = np.where(ping_codes >= 0, np.arange(n, dtype=np.int64), -1)
    last_obs = np.maximum.accumulate(obs_pos)

    prev_obs = np.full(n, -1, dtype=np.int64)
    if n > 1:
        prev_obs[1:] = last_obs[:-1]

    prev_state = np.where(prev_obs >= 0, ping_codes[np.maximum(prev_obs, 0)], -1)
    # Se começa em queda no instante 0 sem estado prévio, não há transição observada; para i>0 conta se prev_state != 0
    is_onset = (ping_codes == 0) & (prev_state == 1)
    return np.flatnonzero(is_onset)


def extract_ping_codes(df: pd.DataFrame) -> np.ndarray:
    """Converte colunas `ping` (Int8 nulável) e `is_missing` em códigos int8 (-1, 0, 1)."""
    is_miss = df["is_missing"].to_numpy(dtype=bool, copy=False)
    ping_na = df["ping"].isna().to_numpy(dtype=bool, copy=False)
    ping_raw = df["ping"].fillna(-1).to_numpy(dtype=np.int8, copy=False)
    return np.where(is_miss | ping_na, np.int8(-1), ping_raw)


def compute_eda_host_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Gera estatísticas consolidadas por host (`eda_host_stats.csv`)."""
    ping_all = extract_ping_codes(df)
    rt_all = df["response_time_ms"].to_numpy(dtype=np.float64, copy=False)
    loss_all = df["packet_loss_pct"].to_numpy(dtype=np.float64, copy=False)
    miss_all = df["is_missing"].to_numpy(dtype=bool, copy=False)

    rows: list[dict[str, object]] = []
    for (hostid, host), idx in df.groupby(["hostid", "host"], sort=True).indices.items():
        p = ping_all[idx]
        rt = rt_all[idx]
        loss = loss_all[idx]
        miss = miss_all[idx]

        total_min = int(len(idx))
        missing_min = int(np.sum(miss))
        present_min = total_min - missing_min
        online_mask = (p == 1) & np.isfinite(rt)
        outage_mask = p == 0

        online_min = int(np.sum(online_mask))
        outage_min = int(np.sum(outage_mask))

        if online_min > 0:
            rt_on = rt[online_mask]
            q25, q50, q75, q95 = np.percentile(rt_on, [25.0, 50.0, 75.0, 95.0])
            lat_med = float(q50)
            lat_iqr = float(q75 - q25)
            lat_p95 = float(q95)
        else:
            lat_med = np.nan
            lat_iqr = np.nan
            lat_p95 = np.nan

        online_loss_mask = (p == 1) & np.isfinite(loss)
        if np.any(online_loss_mask):
            l_on = loss[online_loss_mask]
            loss_mean = float(np.mean(l_on))
            loss_p95 = float(np.percentile(l_on, 95.0))
        else:
            loss_mean = np.nan
            loss_p95 = np.nan

        onsets = detect_outage_onset_positions(p)
        failure_rate_pct = (100.0 * outage_min / present_min) if present_min > 0 else 0.0
        missing_pct = (100.0 * missing_min / total_min) if total_min > 0 else 0.0

        rows.append(
            {
                "hostid": int(hostid),
                "host": str(host),
                "total_minutes": total_min,
                "present_minutes": present_min,
                "online_minutes": online_min,
                "outage_minutes": outage_min,
                "missing_minutes": missing_min,
                "missing_pct": round(missing_pct, 4),
                "failure_rate_pct": round(failure_rate_pct, 4),
                "latency_median_ms": round(lat_med, 4) if np.isfinite(lat_med) else np.nan,
                "latency_iqr_ms": round(lat_iqr, 4) if np.isfinite(lat_iqr) else np.nan,
                "latency_p95_ms": round(lat_p95, 4) if np.isfinite(lat_p95) else np.nan,
                "online_loss_mean_pct": round(loss_mean, 4) if np.isfinite(loss_mean) else np.nan,
                "online_loss_p95_pct": round(loss_p95, 4) if np.isfinite(loss_p95) else np.nan,
                "n_outage_episodes": int(len(onsets)),
            }
        )

    return pd.DataFrame(rows).sort_values("hostid").reset_index(drop=True)


def compute_pre_failure_patterns(
    df: pd.DataFrame,
    max_lookback_min: int = 45,
) -> pd.DataFrame:
    """Analisa assinatura pré-falha de `T-45m` até `T-1m` antes do início de `ping == 0`."""
    ping_all = extract_ping_codes(df)
    rt_all = df["response_time_ms"].to_numpy(dtype=np.float64, copy=False)
    loss_all = df["packet_loss_pct"].to_numpy(dtype=np.float64, copy=False)
    clock_all = df["clock"].to_numpy(dtype=np.int64, copy=False)

    elev_by_k: dict[int, list[np.ndarray]] = {k: [] for k in range(1, max_lookback_min + 1)}
    loss_by_k: dict[int, list[np.ndarray]] = {k: [] for k in range(1, max_lookback_min + 1)}

    for _hid, idx in df.groupby("hostid", sort=False).indices.items():
        p = ping_all[idx]
        rt = rt_all[idx]
        loss = loss_all[idx]
        clocks = clock_all[idx]

        online_mask = (p == 1) & np.isfinite(rt)
        if not np.any(online_mask):
            continue
        host_median = float(np.median(rt[online_mask]))

        onsets = detect_outage_onset_positions(p)
        if len(onsets) == 0:
            continue

        onset_clocks = clocks[onsets]
        for k in range(1, max_lookback_min + 1):
            target_clocks = onset_clocks - k * 60
            cand_pos = np.searchsorted(clocks, target_clocks)
            in_bounds = cand_pos < len(clocks)
            if not np.any(in_bounds):
                continue
            cand_pos = cand_pos[in_bounds]
            matched = clocks[cand_pos] == target_clocks[in_bounds]
            cand_pos = cand_pos[matched]
            if len(cand_pos) == 0:
                continue

            valid_active = (
                (p[cand_pos] == 1)
                & np.isfinite(rt[cand_pos])
                & np.isfinite(loss[cand_pos])
            )
            active_pos = cand_pos[valid_active]
            if len(active_pos) > 0:
                elev_by_k[k].append(rt[active_pos] - host_median)
                loss_by_k[k].append(loss[active_pos])

    records: list[dict[str, float | int]] = []
    for k in range(max_lookback_min, 0, -1):
        if elev_by_k[k]:
            elev_arr = np.concatenate(elev_by_k[k])
            loss_arr = np.concatenate(loss_by_k[k])
            n_samp = int(len(elev_arr))
            e_med, e_p75, e_p90 = np.percentile(elev_arr, [50.0, 75.0, 90.0])
            l_med, l_p75, l_p90 = np.percentile(loss_arr, [50.0, 75.0, 90.0])
            records.append(
                {
                    "offset_min": -k,
                    "minutes_before_outage": k,
                    "n_samples": n_samp,
                    "latency_elev_mean_ms": round(float(np.mean(elev_arr)), 4),
                    "latency_elev_median_ms": round(float(e_med), 4),
                    "latency_elev_p75_ms": round(float(e_p75), 4),
                    "latency_elev_p90_ms": round(float(e_p90), 4),
                    "packet_loss_mean_pct": round(float(np.mean(loss_arr)), 4),
                    "packet_loss_median_pct": round(float(l_med), 4),
                    "packet_loss_p75_pct": round(float(l_p75), 4),
                    "packet_loss_p90_pct": round(float(l_p90), 4),
                    "pct_loss_gt_0": round(float(100.0 * np.mean(loss_arr > 0.0)), 4),
                }
            )
        else:
            records.append(
                {
                    "offset_min": -k,
                    "minutes_before_outage": k,
                    "n_samples": 0,
                    "latency_elev_mean_ms": 0.0,
                    "latency_elev_median_ms": 0.0,
                    "latency_elev_p75_ms": 0.0,
                    "latency_elev_p90_ms": 0.0,
                    "packet_loss_mean_pct": 0.0,
                    "packet_loss_median_pct": 0.0,
                    "packet_loss_p75_pct": 0.0,
                    "packet_loss_p90_pct": 0.0,
                    "pct_loss_gt_0": 0.0,
                }
            )

    return pd.DataFrame(records)
