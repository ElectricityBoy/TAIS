"""Avaliação orientada a eventos raros: PR-AUC, Event Recall, Lead Time, Falsos Alertas/host-dia e estratificação."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from ml.eda import extract_ping_codes


def _count_contiguous_false_bursts(
    alert_flags: np.ndarray,
    is_true_positive_window: np.ndarray,
    is_valid_eval: np.ndarray,
) -> int:
    """Conta episódios contíguos de alerta (`alert_flags == True`) que não antecipam nenhuma queda real."""
    n = len(alert_flags)
    if n == 0 or not np.any(alert_flags):
        return 0

    padded = np.empty(n + 2, dtype=np.int8)
    padded[0] = 0
    padded[-1] = 0
    padded[1:-1] = alert_flags.astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    false_bursts = 0
    for s, e in zip(starts, ends):
        if not np.any(is_true_positive_window[s:e]) and np.any(is_valid_eval[s:e]):
            false_bursts += 1
    return false_bursts


def _match_sim_event_type(
    host_events: list[tuple[int, int, str]],
    onset_clock: int,
) -> str:
    """Associa um início de queda observado no Parquet ao evento correspondente em `sim_events`."""
    for start_c, _end_c, ev_type in host_events:
        if start_c == onset_clock:
            return ev_type
    for start_c, end_c, ev_type in host_events:
        if (start_c - 60) <= onset_clock <= end_c:
            return ev_type
    return "unmatched"


def evaluate_predictions(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    horizon_min: int,
    sim_events: pd.DataFrame | None = None,
    prior_ping_by_host: dict[int, int] | None = None,
) -> dict[str, float | int]:
    """Calcula métricas por minuto e por episódio no conjunto de teste (com estratificação pós-predição opcional)."""
    target_col = f"target_{horizon_min}m"
    if target_col not in test_df.columns:
        raise ValueError(f"Coluna alvo '{target_col}' ausente em test_df")

    n = len(test_df)
    if len(y_pred) != n or len(y_score) != n:
        raise ValueError("y_pred e y_score devem ter o mesmo comprimento de test_df")

    ping_codes = extract_ping_codes(test_df)
    clock_all = test_df["clock"].to_numpy(dtype=np.int64, copy=False)
    target_na = test_df[target_col].isna().to_numpy(dtype=bool, copy=False)
    target_vals = test_df[target_col].fillna(0).to_numpy(dtype=np.int8, copy=False)

    # Alertas só podem ser emitidos em minutos ativos (ping == 1 e is_missing == False)
    active_online = ping_codes == 1
    alerts_active = (np.asarray(y_pred) == 1) & active_online
    scores_clean = np.nan_to_num(
        np.asarray(y_score, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0
    )

    eval_mask = active_online & (~target_na)
    y_true_m = target_vals[eval_mask]
    y_pred_m = alerts_active[eval_mask].astype(np.int8)
    y_score_m = scores_clean[eval_mask]

    if len(y_true_m) > 0:
        precision = float(precision_score(y_true_m, y_pred_m, zero_division=0))
        recall_min = float(recall_score(y_true_m, y_pred_m, zero_division=0))
        f1 = float(f1_score(y_true_m, y_pred_m, zero_division=0))
        pr_auc = (
            float(average_precision_score(y_true_m, y_score_m))
            if int(np.sum(y_true_m)) > 0
            else 0.0
        )
        fp_minutes = int(np.sum((y_pred_m == 1) & (y_true_m == 0)))
    else:
        precision, recall_min, f1, pr_auc = 0.0, 0.0, 0.0, 0.0
        fp_minutes = 0

    events_by_host: dict[int, list[tuple[int, int, str]]] = {}
    if sim_events is not None and len(sim_events) > 0:
        outage_ev = sim_events[
            sim_events["event_type"].isin(["rain_fade_outage", "abrupt_outage"])
        ]
        for row in outage_ev.itertuples(index=False):
            events_by_host.setdefault(int(row.hostid), []).append(
                (int(row.start_clock), int(row.end_clock), str(row.event_type))
            )

    horizon_sec = int(horizon_min) * 60
    total_host_days = 0.0
    total_false_bursts = 0

    episodes: list[dict[str, object]] = []

    for raw_hid, idx in test_df.groupby("hostid", sort=False).indices.items():
        hid = int(raw_hid)
        clocks = clock_all[idx]
        p = ping_codes[idx]
        al = alerts_active[idx]
        t_val = target_vals[idx]
        t_valid = ~target_na[idx]

        if len(clocks) >= 2:
            total_host_days += float(clocks[-1] - clocks[0] + 60) / 86400.0
        elif len(clocks) == 1:
            total_host_days += 1.0 / 1440.0

        is_tp_win = t_valid & (t_val == 1)
        total_false_bursts += _count_contiguous_false_bursts(al, is_tp_win, t_valid)

        # Detecta inícios de episódios de queda (transição 1 -> 0) no período de teste
        obs_pos = np.where(p >= 0, np.arange(len(p), dtype=np.int64), -1)
        last_obs = np.maximum.accumulate(obs_pos)
        prev_obs = np.full(len(p), -1, dtype=np.int64)
        if len(p) > 1:
            prev_obs[1:] = last_obs[:-1]
        init_prev = prior_ping_by_host.get(hid, -1) if prior_ping_by_host is not None else -1
        prev_state = np.where(prev_obs >= 0, p[np.maximum(prev_obs, 0)], init_prev)
        onsets = np.flatnonzero((p == 0) & (prev_state == 1))

        host_evs = events_by_host.get(hid, [])
        for pos_on in onsets:
            onset_clock = int(clocks[pos_on])
            win_start_clock = onset_clock - horizon_sec
            lo_pos = int(np.searchsorted(clocks, win_start_clock, side="left"))
            hi_pos = int(pos_on)

            alert_rel = np.flatnonzero(al[lo_pos:hi_pos])
            if len(alert_rel) > 0:
                first_alert_clock = int(clocks[lo_pos + int(alert_rel[0])])
                detected = True
                lead_min = float(onset_clock - first_alert_clock) / 60.0
            else:
                detected = False
                lead_min = np.nan

            ev_type = (
                _match_sim_event_type(host_evs, onset_clock)
                if sim_events is not None
                else "unknown"
            )
            episodes.append(
                {
                    "hostid": hid,
                    "onset_clock": onset_clock,
                    "detected": detected,
                    "lead_time_min": lead_min,
                    "event_type": ev_type,
                }
            )

    n_episodes = len(episodes)
    detected_leads = [
        float(ep["lead_time_min"]) for ep in episodes if bool(ep["detected"])
    ]
    n_detected = len(detected_leads)
    event_recall = (float(n_detected) / n_episodes) if n_episodes > 0 else 0.0
    mean_lead = float(np.mean(detected_leads)) if n_detected > 0 else 0.0

    safe_days = max(total_host_days, 1e-9)
    false_alerts_hd = float(total_false_bursts) / safe_days
    fp_minutes_hd = float(fp_minutes) / safe_days

    result: dict[str, float | int] = {
        "precision": round(precision, 6),
        "recall_minute": round(recall_min, 6),
        "f1": round(f1, 6),
        "pr_auc": round(pr_auc, 6),
        "n_test_episodes": int(n_episodes),
        "detected_episodes": int(n_detected),
        "event_recall": round(event_recall, 6),
        "mean_lead_time_min": round(mean_lead, 4),
        "false_alerts_per_host_day": round(false_alerts_hd, 4),
        "fp_minutes_per_host_day": round(fp_minutes_hd, 4),
    }

    if sim_events is not None:
        rf_eps = [ep for ep in episodes if ep["event_type"] == "rain_fade_outage"]
        ab_eps = [ep for ep in episodes if ep["event_type"] == "abrupt_outage"]

        rf_leads = [float(ep["lead_time_min"]) for ep in rf_eps if bool(ep["detected"])]
        ab_leads = [float(ep["lead_time_min"]) for ep in ab_eps if bool(ep["detected"])]

        result["n_rain_fade_episodes"] = len(rf_eps)
        result["event_recall_rain_fade"] = (
            round(len(rf_leads) / len(rf_eps), 6) if rf_eps else 0.0
        )
        result["mean_lead_time_rain_fade_min"] = (
            round(float(np.mean(rf_leads)), 4) if rf_leads else 0.0
        )

        result["n_abrupt_episodes"] = len(ab_eps)
        result["event_recall_abrupt"] = (
            round(len(ab_leads) / len(ab_eps), 6) if ab_eps else 0.0
        )
        result["mean_lead_time_abrupt_min"] = (
            round(float(np.mean(ab_leads)), 4) if ab_leads else 0.0
        )
    else:
        result["n_rain_fade_episodes"] = np.nan
        result["event_recall_rain_fade"] = np.nan
        result["mean_lead_time_rain_fade_min"] = np.nan
        result["n_abrupt_episodes"] = np.nan
        result["event_recall_abrupt"] = np.nan
        result["mean_lead_time_abrupt_min"] = np.nan

    return result
