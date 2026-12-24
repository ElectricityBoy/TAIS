"""Engenharia de features causais por host sem data leakage (janelas 5m/15m/60m + z-score robusto)."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ml.eda import extract_ping_codes

MAX_ELAPSED_CAP_MIN = 1440.0

GLOBAL_MODEL_FEATURE_COLS: tuple[str, ...] = (
    "lat_rz",
    "loss_rz",
    "packet_loss_pct_f32",
    "lat_loss_interaction",
    "minutes_since_last_outage",
    "minutes_since_last_gap",
    # 5m
    "valid_count_5m",
    "active_ratio_5m",
    "lat_mean_5m_rz",
    "lat_std_5m_norm",
    "lat_max_5m_rz",
    "lat_slope_5m_norm",
    "loss_mean_5m",
    "loss_std_5m",
    "loss_max_5m",
    "loss_slope_5m",
    "loss_nonzero_ratio_5m",
    # 15m
    "valid_count_15m",
    "active_ratio_15m",
    "lat_mean_15m_rz",
    "lat_std_15m_norm",
    "lat_max_15m_rz",
    "lat_slope_15m_norm",
    "loss_mean_15m",
    "loss_std_15m",
    "loss_max_15m",
    "loss_slope_15m",
    "loss_nonzero_ratio_15m",
    # 60m
    "valid_count_60m",
    "active_ratio_60m",
    "lat_mean_60m_rz",
    "lat_std_60m_norm",
    "lat_max_60m_rz",
    "lat_slope_60m_norm",
    "loss_mean_60m",
    "loss_std_60m",
    "loss_max_60m",
    "loss_slope_60m",
    "loss_nonzero_ratio_60m",
    # Deltas curto vs longo prazo
    "lat_delta_cur_5m_rz",
    "lat_delta_cur_15m_rz",
    "lat_delta_cur_60m_rz",
    "lat_delta_5m_15m_rz",
    "lat_delta_5m_60m_rz",
    "lat_delta_15m_60m_rz",
    "loss_delta_cur_15m",
    "loss_delta_5m_15m",
    "loss_delta_5m_60m",
)

IFOREST_FEATURE_COLS: tuple[str, ...] = (
    "lat_rz",
    "lat_mean_5m_rz",
    "lat_mean_15m_rz",
    "lat_slope_15m_norm",
    "lat_delta_5m_60m_rz",
    "packet_loss_pct_f32",
    "loss_mean_5m",
    "loss_mean_15m",
    "loss_nonzero_ratio_15m",
)


def fit_host_robust_stats(
    df: pd.DataFrame,
    train_end_clock: int,
    eps: float = 1.0,
) -> pd.DataFrame:
    """Calcula mediana e IQR por host EXCLUSIVAMENTE nos minutos online (`ping==1`) do período de treino."""
    if eps <= 0:
        raise ValueError("eps deve ser positivo")

    ping_codes = extract_ping_codes(df)
    clocks = df["clock"].to_numpy(dtype=np.int64, copy=False)
    rt = df["response_time_ms"].to_numpy(dtype=np.float64, copy=False)
    loss = df["packet_loss_pct"].to_numpy(dtype=np.float64, copy=False)

    online_train = (
        (clocks < int(train_end_clock))
        & (ping_codes == 1)
        & np.isfinite(rt)
        & np.isfinite(loss)
    )

    if np.any(online_train):
        g_lat_q25, g_lat_med, g_lat_q75 = np.percentile(rt[online_train], [25.0, 50.0, 75.0])
        g_lat_iqr = float(g_lat_q75 - g_lat_q25)
        g_loss_q25, g_loss_med, g_loss_q75 = np.percentile(loss[online_train], [25.0, 50.0, 75.0])
        g_loss_iqr = float(g_loss_q75 - g_loss_q25)
    else:
        g_lat_med, g_lat_iqr = 600.0, 20.0
        g_loss_med, g_loss_iqr = 0.0, 1.0

    all_hostids = np.sort(df["hostid"].unique())
    train_sub = df.loc[online_train, ["hostid", "response_time_ms", "packet_loss_pct"]]
    grouped = train_sub.groupby("hostid", sort=True)

    stats_by_host: dict[int, tuple[float, float, float, float, int]] = {}
    for hid, grp in grouped:
        h_rt = grp["response_time_ms"].to_numpy(dtype=np.float64, copy=False)
        h_ls = grp["packet_loss_pct"].to_numpy(dtype=np.float64, copy=False)
        lq25, lmed, lq75 = np.percentile(h_rt, [25.0, 50.0, 75.0])
        pq25, pmed, pq75 = np.percentile(h_ls, [25.0, 50.0, 75.0])
        stats_by_host[int(hid)] = (
            float(lmed),
            float(lq75 - lq25),
            float(pmed),
            float(pq75 - pq25),
            int(len(h_rt)),
        )

    rows: list[dict[str, float | int]] = []
    for raw_hid in all_hostids:
        hid = int(raw_hid)
        if hid in stats_by_host:
            lmed, liqr, pmed, piqr, cnt = stats_by_host[hid]
        else:
            lmed, liqr, pmed, piqr, cnt = (
                float(g_lat_med),
                float(g_lat_iqr),
                float(g_loss_med),
                float(g_loss_iqr),
                0,
            )
        rows.append(
            {
                "hostid": hid,
                "train_online_count": cnt,
                "lat_median_train": lmed,
                "lat_iqr_train": liqr,
                "lat_scale_train": max(liqr, float(eps)),
                "loss_median_train": pmed,
                "loss_iqr_train": piqr,
                "loss_scale_train": max(piqr, float(eps)),
                "eps": float(eps),
            }
        )

    return pd.DataFrame(rows).sort_values("hostid").reset_index(drop=True)


def _causal_window_stats_1d(
    vals: np.ndarray,
    active: np.ndarray,
    windows: tuple[int, ...],
    center: float,
    count_positive: bool = False,
) -> dict[int, dict[str, np.ndarray]]:
    """Calcula estatísticas móveis estritamente causais sobre pontos ativos (`active == True`) em O(N)."""
    n = len(vals)
    v = active.astype(np.float64)
    x = np.where(active, vals - center, 0.0)
    x2 = x * x

    t = np.arange(n, dtype=np.float64) - (n * 0.5)
    vt = np.where(active, t, 0.0)
    vt2 = np.where(active, t * t, 0.0)
    vtx = np.where(active, t * x, 0.0)

    cs_v = np.concatenate(([0.0], np.cumsum(v)))
    cs_x = np.concatenate(([0.0], np.cumsum(x)))
    cs_x2 = np.concatenate(([0.0], np.cumsum(x2)))
    cs_vt = np.concatenate(([0.0], np.cumsum(vt)))
    cs_vt2 = np.concatenate(([0.0], np.cumsum(vt2)))
    cs_vtx = np.concatenate(([0.0], np.cumsum(vtx)))

    if count_positive:
        pos_flag = (active & (vals > 0.0)).astype(np.float64)
        cs_pos = np.concatenate(([0.0], np.cumsum(pos_flag)))
    else:
        cs_pos = None

    masked_vals = np.where(active, vals, np.nan)
    s_masked = pd.Series(masked_vals, copy=False)
    idx = np.arange(n, dtype=np.int64)
    hi = idx + 1

    out: dict[int, dict[str, np.ndarray]] = {}
    for w in windows:
        lo = np.maximum(0, idx - w + 1)
        cnt = cs_v[hi] - cs_v[lo]
        safe_cnt = np.maximum(cnt, 1.0)

        sum_x = cs_x[hi] - cs_x[lo]
        sum_x2 = cs_x2[hi] - cs_x2[lo]
        mean = np.where(cnt > 0.0, center + (sum_x / safe_cnt), np.nan)

        ss = np.maximum(0.0, sum_x2 - (sum_x * sum_x) / safe_cnt)
        std = np.where(
            cnt >= 2.0,
            np.sqrt(ss / np.maximum(cnt - 1.0, 1.0)),
            np.where(cnt == 1.0, 0.0, np.nan),
        )

        rmax = s_masked.rolling(w, min_periods=1).max().to_numpy(dtype=np.float64, copy=False)

        sum_t = cs_vt[hi] - cs_vt[lo]
        sum_t2 = cs_vt2[hi] - cs_vt2[lo]
        sum_tx = cs_vtx[hi] - cs_vtx[lo]
        denom_t = sum_t2 - (sum_t * sum_t) / safe_cnt
        num_tx = sum_tx - (sum_t * sum_x) / safe_cnt
        slope = np.where(
            (cnt >= 2.0) & (denom_t > 1e-9),
            num_tx / np.maximum(denom_t, 1e-9),
            0.0,
        )

        entry: dict[str, np.ndarray] = {
            "count": cnt,
            "mean": mean,
            "std": std,
            "max": rmax,
            "slope": slope,
        }
        if cs_pos is not None:
            pos_cnt = cs_pos[hi] - cs_pos[lo]
            entry["nonzero_ratio"] = np.where(cnt > 0.0, pos_cnt / safe_cnt, 0.0)
        out[w] = entry

    return out


def _elapsed_since_flag(flag: np.ndarray, cap: float = MAX_ELAPSED_CAP_MIN) -> np.ndarray:
    """Retorna tempo causal (em minutos na grade de 60s) desde a última ocorrência `flag == True`."""
    n = len(flag)
    pos = np.where(flag, np.arange(n, dtype=np.int64), -1)
    last_pos = np.maximum.accumulate(pos)
    elapsed = np.where(
        last_pos >= 0,
        (np.arange(n, dtype=np.float64) - last_pos.astype(np.float64)),
        cap,
    )
    return np.minimum(elapsed, cap)


def engineer_features(
    df: pd.DataFrame,
    host_stats: pd.DataFrame,
    windows: Iterable[int] = (5, 15, 60),
) -> pd.DataFrame:
    """Constrói matriz de features causais em `float32` mascarando `ping==0` e `is_missing==True`."""
    w_tuple = tuple(int(w) for w in windows)
    n_total = len(df)

    stats_indexed = host_stats.set_index("hostid")
    ping_all = extract_ping_codes(df)
    miss_all = df["is_missing"].to_numpy(dtype=bool, copy=False)
    clock_all = df["clock"].to_numpy(dtype=np.int64, copy=False)
    rt_all = df["response_time_ms"].to_numpy(dtype=np.float64, copy=False)
    loss_all = df["packet_loss_pct"].to_numpy(dtype=np.float64, copy=False)

    col_names_f32: list[str] = [
        "lat_rz",
        "loss_rz",
        "packet_loss_pct_f32",
        "lat_loss_interaction",
        "minutes_since_last_outage",
        "minutes_since_last_gap",
    ]
    for w in w_tuple:
        col_names_f32.extend(
            [
                f"valid_count_{w}m",
                f"active_ratio_{w}m",
                f"lat_mean_{w}m",
                f"lat_std_{w}m",
                f"lat_max_{w}m",
                f"lat_slope_{w}m",
                f"lat_mean_{w}m_rz",
                f"lat_std_{w}m_norm",
                f"lat_max_{w}m_rz",
                f"lat_slope_{w}m_norm",
                f"loss_mean_{w}m",
                f"loss_std_{w}m",
                f"loss_max_{w}m",
                f"loss_slope_{w}m",
                f"loss_nonzero_ratio_{w}m",
            ]
        )
    if (5 in w_tuple) and (15 in w_tuple) and (60 in w_tuple):
        col_names_f32.extend(
            [
                "lat_delta_cur_5m_rz",
                "lat_delta_cur_15m_rz",
                "lat_delta_cur_60m_rz",
                "lat_delta_5m_15m_rz",
                "lat_delta_5m_60m_rz",
                "lat_delta_15m_60m_rz",
                "loss_delta_cur_15m",
                "loss_delta_5m_15m",
                "loss_delta_5m_60m",
            ]
        )

    buffers: dict[str, np.ndarray] = {
        name: np.full(n_total, np.nan, dtype=np.float32) for name in col_names_f32
    }

    for raw_hid, idx in df.groupby("hostid", sort=False).indices.items():
        hid = int(raw_hid)
        st = stats_indexed.loc[hid]
        lat_med = float(st["lat_median_train"])
        lat_scale = float(st["lat_scale_train"])
        loss_med = float(st["loss_median_train"])
        loss_scale = float(st["loss_scale_train"])

        clocks = clock_all[idx]
        p = ping_all[idx]
        miss = miss_all[idx]
        rt = rt_all[idx]
        ls = loss_all[idx]

        # Garante grade uniforme de 60s para janelas temporais exatas em minutos
        is_uniform = (len(clocks) <= 1) or bool(np.all(np.diff(clocks) == 60))
        if is_uniform:
            p_g, miss_g, rt_g, ls_g = p, miss, rt, ls
            pos_back = None
        else:
            min_c, max_c = int(clocks[0]), int(clocks[-1])
            g_len = int((max_c - min_c) // 60) + 1
            pos_back = (clocks - min_c) // 60
            p_g = np.full(g_len, -1, dtype=np.int8)
            miss_g = np.ones(g_len, dtype=bool)
            rt_g = np.full(g_len, np.nan, dtype=np.float64)
            ls_g = np.full(g_len, np.nan, dtype=np.float64)
            p_g[pos_back] = p
            miss_g[pos_back] = miss
            rt_g[pos_back] = rt
            ls_g[pos_back] = ls

        active_g = (p_g == 1) & (~miss_g) & np.isfinite(rt_g) & np.isfinite(ls_g)
        rt_act = np.where(active_g, rt_g, np.nan)
        ls_act = np.where(active_g, ls_g, np.nan)

        lat_rz_g = (rt_act - lat_med) / lat_scale
        loss_rz_g = (ls_act - loss_med) / loss_scale
        inter_g = np.maximum(0.0, lat_rz_g) * np.log1p(np.maximum(0.0, ls_act))

        min_since_out_g = _elapsed_since_flag(p_g == 0)
        min_since_gap_g = _elapsed_since_flag(miss_g)

        lat_win = _causal_window_stats_1d(rt_g, active_g, w_tuple, center=lat_med, count_positive=False)
        loss_win = _causal_window_stats_1d(ls_g, active_g, w_tuple, center=0.0, count_positive=True)

        def _take(arr: np.ndarray) -> np.ndarray:
            sliced = arr if pos_back is None else arr[pos_back]
            return sliced.astype(np.float32, copy=False)

        buffers["lat_rz"][idx] = _take(lat_rz_g)
        buffers["loss_rz"][idx] = _take(loss_rz_g)
        buffers["packet_loss_pct_f32"][idx] = _take(ls_act)
        buffers["lat_loss_interaction"][idx] = _take(inter_g)
        buffers["minutes_since_last_outage"][idx] = _take(min_since_out_g)
        buffers["minutes_since_last_gap"][idx] = _take(min_since_gap_g)

        for w in w_tuple:
            lw = lat_win[w]
            pw = loss_win[w]
            buffers[f"valid_count_{w}m"][idx] = _take(lw["count"])
            buffers[f"active_ratio_{w}m"][idx] = _take(lw["count"] / float(w))
            buffers[f"lat_mean_{w}m"][idx] = _take(lw["mean"])
            buffers[f"lat_std_{w}m"][idx] = _take(lw["std"])
            buffers[f"lat_max_{w}m"][idx] = _take(lw["max"])
            buffers[f"lat_slope_{w}m"][idx] = _take(lw["slope"])

            buffers[f"lat_mean_{w}m_rz"][idx] = _take((lw["mean"] - lat_med) / lat_scale)
            buffers[f"lat_std_{w}m_norm"][idx] = _take(lw["std"] / lat_scale)
            buffers[f"lat_max_{w}m_rz"][idx] = _take((lw["max"] - lat_med) / lat_scale)
            buffers[f"lat_slope_{w}m_norm"][idx] = _take(lw["slope"] / lat_scale)

            buffers[f"loss_mean_{w}m"][idx] = _take(pw["mean"])
            buffers[f"loss_std_{w}m"][idx] = _take(pw["std"])
            buffers[f"loss_max_{w}m"][idx] = _take(pw["max"])
            buffers[f"loss_slope_{w}m"][idx] = _take(pw["slope"])
            buffers[f"loss_nonzero_ratio_{w}m"][idx] = _take(pw["nonzero_ratio"])

        if (5 in w_tuple) and (15 in w_tuple) and (60 in w_tuple):
            m5 = lat_win[5]["mean"]
            m15 = lat_win[15]["mean"]
            m60 = lat_win[60]["mean"]
            l5 = loss_win[5]["mean"]
            l15 = loss_win[15]["mean"]
            l60 = loss_win[60]["mean"]

            buffers["lat_delta_cur_5m_rz"][idx] = _take((rt_act - m5) / lat_scale)
            buffers["lat_delta_cur_15m_rz"][idx] = _take((rt_act - m15) / lat_scale)
            buffers["lat_delta_cur_60m_rz"][idx] = _take((rt_act - m60) / lat_scale)
            buffers["lat_delta_5m_15m_rz"][idx] = _take((m5 - m15) / lat_scale)
            buffers["lat_delta_5m_60m_rz"][idx] = _take((m5 - m60) / lat_scale)
            buffers["lat_delta_15m_60m_rz"][idx] = _take((m15 - m60) / lat_scale)

            buffers["loss_delta_cur_15m"][idx] = _take(ls_act - l15)
            buffers["loss_delta_5m_15m"][idx] = _take(l5 - l15)
            buffers["loss_delta_5m_60m"][idx] = _take(l5 - l60)

    feat_df = pd.DataFrame(buffers, index=df.index)
    return pd.concat([df, feat_df], axis=1)
