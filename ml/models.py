"""Modelos preditivos (LightGBM Global, IsolationForest por Host e Baseline Heurístico) calibrados na validação."""

from __future__ import annotations

from dataclasses import dataclass

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

from ml.eda import extract_ping_codes
from ml.features import GLOBAL_MODEL_FEATURE_COLS, IFOREST_FEATURE_COLS
from ml.split import TemporalSplit


@dataclass(frozen=True)
class ModelPredictionResult:
    model_name: str
    horizon_min: int
    threshold_rule: str
    val_f1: float
    test_y_pred: np.ndarray
    test_y_score: np.ndarray
    feature_importances: dict[str, float] | None = None


def _fast_binary_f1(y_true_bool: np.ndarray, y_pred_bool: np.ndarray, n_pos: int) -> float:
    if n_pos == 0:
        return 0.0
    pred_pos = int(np.count_nonzero(y_pred_bool))
    if pred_pos == 0:
        return 0.0
    tp = int(np.count_nonzero(y_pred_bool & y_true_bool))
    return float((2.0 * tp) / (pred_pos + n_pos))


def _compute_host_row_starts(hostids: np.ndarray) -> np.ndarray:
    """Para um array `hostids` agrupado/ordenado por host, retorna o índice inicial do bloco de cada linha."""
    n = len(hostids)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    change = np.empty(n, dtype=bool)
    change[0] = True
    if n > 1:
        change[1:] = hostids[1:] != hostids[:-1]
    start_pos = np.where(change, np.arange(n, dtype=np.int64), 0)
    return np.maximum.accumulate(start_pos)


def _segmented_causal_sum(values: np.ndarray, host_starts: np.ndarray, window: int) -> np.ndarray:
    """Soma móvel causal de tamanho `window` respeitando fronteiras de host em O(N)."""
    n = len(values)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(values, dtype=np.float64, out=cs[1:])
    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(host_starts, idx - int(window) + 1)
    return cs[idx + 1] - cs[lo]


def select_best_f1_threshold(y_val: np.ndarray, scores_val: np.ndarray) -> tuple[float, float]:
    """Escolhe o threshold ótimo de F1 exclusivamente nos scores out-of-sample de validação."""
    y_bin = np.asarray(y_val, dtype=np.int8)
    s_arr = np.nan_to_num(np.asarray(scores_val, dtype=np.float64), nan=0.0)
    if len(y_bin) == 0 or int(np.sum(y_bin)) == 0:
        return 0.5, 0.0

    prec, rec, thresholds = precision_recall_curve(y_bin, s_arr)
    if len(thresholds) == 0:
        return 0.5, 0.0

    p_sub = prec[:-1]
    r_sub = rec[:-1]
    denom = p_sub + r_sub
    f1_arr = np.where(denom > 1e-12, (2.0 * p_sub * r_sub) / np.maximum(denom, 1e-12), 0.0)
    best_idx = int(np.argmax(f1_arr))
    best_tau = float(np.clip(thresholds[best_idx], 0.02, 0.995))
    best_f1 = float(f1_arr[best_idx])
    return best_tau, best_f1


def _make_lgbm_classifier(n_train_rows: int, random_state: int = 42) -> LGBMClassifier:
    min_child = max(10, min(60, n_train_rows // 250))
    return LGBMClassifier(
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=min_child,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )


def run_global_lightgbm(
    df: pd.DataFrame,
    split: TemporalSplit,
    feature_cols: tuple[str, ...] = GLOBAL_MODEL_FEATURE_COLS,
    random_state: int = 42,
) -> ModelPredictionResult:
    """Treina LightGBM global com features normalizadas por host e calibra threshold apenas em `val`."""
    h = split.horizon_min
    target_col = f"target_{h}m"

    ping_codes = extract_ping_codes(df)
    active_online = ping_codes == 1
    target_na = df[target_col].isna().to_numpy(dtype=bool, copy=False)
    y_all = df[target_col].fillna(0).to_numpy(dtype=np.int8, copy=False)

    subtrain_rows = split.subtrain_mask & active_online & (~target_na)
    val_rows = split.val_mask & active_online & (~target_na)
    train_full_rows = split.train_full_mask & active_online & (~target_na)

    feat_list = list(feature_cols)
    X_sub = df.loc[subtrain_rows, feat_list].to_numpy(dtype=np.float32, copy=False)
    y_sub = y_all[subtrain_rows]

    X_val = df.loc[val_rows, feat_list].to_numpy(dtype=np.float32, copy=False)
    y_val = y_all[val_rows]

    # Caso degenerado em datasets sintéticos minúsculos sem exemplos positivos
    if len(X_sub) < 10 or len(np.unique(y_sub)) < 2:
        n_test = int(np.sum(split.test_mask))
        return ModelPredictionResult(
            model_name="LightGBM_Global",
            horizon_min=h,
            threshold_rule="prob>=0.500 (fallback)",
            val_f1=0.0,
            test_y_pred=np.zeros(n_test, dtype=np.int8),
            test_y_score=np.zeros(n_test, dtype=np.float32),
            feature_importances={},
        )

    clf_sub = _make_lgbm_classifier(len(X_sub), random_state=random_state)
    clf_sub.fit(X_sub, y_sub)

    if len(X_val) > 0:
        val_probs = clf_sub.predict_proba(X_val)[:, 1]
        best_tau, val_f1 = select_best_f1_threshold(y_val, val_probs)
    else:
        best_tau, val_f1 = 0.5, 0.0

    # Retreina no treino completo [t0, t0+5d-h) mantendo o threshold calibrado out-of-sample em val
    X_full = df.loc[train_full_rows, feat_list].to_numpy(dtype=np.float32, copy=False)
    y_full = y_all[train_full_rows]
    clf_full = _make_lgbm_classifier(len(X_full), random_state=random_state)
    clf_full.fit(X_full, y_full)

    test_indices = np.flatnonzero(split.test_mask)
    test_active_rel = active_online[test_indices]
    n_test = len(test_indices)
    test_scores = np.zeros(n_test, dtype=np.float32)
    test_preds = np.zeros(n_test, dtype=np.int8)

    if np.any(test_active_rel):
        active_global_idx = test_indices[test_active_rel]
        X_test_act = df.iloc[active_global_idx][feat_list].to_numpy(dtype=np.float32, copy=False)
        probs_test = clf_full.predict_proba(X_test_act)[:, 1].astype(np.float32)
        test_scores[test_active_rel] = probs_test
        test_preds[test_active_rel] = (probs_test >= best_tau).astype(np.int8)

    importances_raw = clf_full.feature_importances_
    total_imp = float(np.sum(importances_raw)) or 1.0
    feat_imp = {
        col: round(float(val) / total_imp, 6)
        for col, val in sorted(
            zip(feat_list, importances_raw), key=lambda kv: kv[1], reverse=True
        )
    }

    return ModelPredictionResult(
        model_name="LightGBM_Global",
        horizon_min=h,
        threshold_rule=f"prob>={best_tau:.4f}",
        val_f1=round(val_f1, 6),
        test_y_pred=test_preds,
        test_y_score=test_scores,
        feature_importances=feat_imp,
    )


@dataclass(frozen=True)
class PrecomputedHostAnomalyScores:
    """Scores brutos e limiares quantílicos por host gerados por IsolationForest individual."""

    raw_scores: np.ndarray
    norm_excess: np.ndarray
    thresholds_by_q: dict[float, np.ndarray]


def fit_score_per_host_iforest(
    df: pd.DataFrame,
    normal_subtrain_mask: np.ndarray,
    feature_cols: tuple[str, ...] = IFOREST_FEATURE_COLS,
    quantiles: tuple[float, ...] = (0.92, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995),
    random_state: int = 42,
    subtrain_mask: np.ndarray | None = None,
) -> PrecomputedHostAnomalyScores:
    """Ajusta 1 `IsolationForest` por host apenas nos minutos normais de subtreino."""
    n_total = len(df)
    ping_codes = extract_ping_codes(df)
    active_all = ping_codes == 1

    X_all = np.nan_to_num(
        df.loc[:, list(feature_cols)].to_numpy(dtype=np.float32, copy=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    raw_scores = np.zeros(n_total, dtype=np.float32)
    norm_excess = np.zeros(n_total, dtype=np.float32)
    thr_arrays: dict[float, np.ndarray] = {
        q: np.full(n_total, np.inf, dtype=np.float32) for q in quantiles
    }

    for raw_hid, idx in df.groupby("hostid", sort=False).indices.items():
        hid = int(raw_hid)
        act_local = active_all[idx]
        if not np.any(act_local):
            continue

        norm_local = normal_subtrain_mask[idx] & act_local
        if int(np.sum(norm_local)) < 20 and subtrain_mask is not None:
            # Fallback estritamente restrito ao período de subtreino (zero leakage)
            norm_local = subtrain_mask[idx] & act_local
        if int(np.sum(norm_local)) < 5:
            continue

        X_train_h = X_all[idx[norm_local]]
        clf = IsolationForest(
            n_estimators=50,
            max_samples=min(256, len(X_train_h)),
            contamination="auto",
            random_state=random_state + (hid % 997),
            n_jobs=1,
        )
        clf.fit(X_train_h)

        act_global_idx = idx[act_local]
        s_act = (-clf.score_samples(X_all[act_global_idx])).astype(np.float32)
        raw_scores[act_global_idx] = s_act

        s_norm = (-clf.score_samples(X_train_h)).astype(np.float64)
        q_vals = np.quantile(s_norm, [0.50, 0.95, *quantiles])
        med_s = float(q_vals[0])
        spread_s = max(float(q_vals[1] - q_vals[0]), 1e-4)

        z_s = (s_act.astype(np.float64) - med_s) / spread_s
        # Sigmoid suave em [0, 1] para composição de score contínuo de PR-AUC
        sig_s = 1.0 / (1.0 + np.exp(-np.clip(z_s - 1.0, -20.0, 20.0)))
        norm_excess[act_global_idx] = sig_s.astype(np.float32)

        for qi, q in enumerate(quantiles):
            thr_arrays[q][idx] = np.float32(q_vals[2 + qi])

    return PrecomputedHostAnomalyScores(
        raw_scores=raw_scores,
        norm_excess=norm_excess,
        thresholds_by_q=thr_arrays,
    )


def run_per_host_isolation_forest(
    df: pd.DataFrame,
    split: TemporalSplit,
    precomputed: PrecomputedHostAnomalyScores | None = None,
    random_state: int = 42,
) -> ModelPredictionResult:
    """Calibra regra de persistência (`k` de últimos `m` minutos anômalos) em `val` e avalia em `test`."""
    h = split.horizon_min
    target_col = f"target_{h}m"

    ping_codes = extract_ping_codes(df)
    active_online = ping_codes == 1
    target_na = df[target_col].isna().to_numpy(dtype=bool, copy=False)
    y_all = df[target_col].fillna(0).to_numpy(dtype=np.int8, copy=False)

    if precomputed is None:
        loss_clean = df["packet_loss_pct"].fillna(0.0).to_numpy(dtype=np.float64, copy=False) == 0.0
        normal_sub = split.subtrain_mask & active_online & (~target_na) & (y_all == 0) & loss_clean
        precomputed = fit_score_per_host_iforest(
            df,
            normal_subtrain_mask=normal_sub,
            random_state=random_state,
            subtrain_mask=split.subtrain_mask,
        )

    # Fatia de validação (Dia 5) para busca de (q, m, k)
    val_slice_idx = np.flatnonzero(split.val_mask)
    val_host_starts = _compute_host_row_starts(
        df["hostid"].to_numpy(dtype=np.int64, copy=False)[val_slice_idx]
    )
    val_active = active_online[val_slice_idx]
    val_eval_rel = val_active & (~target_na[val_slice_idx])
    y_val_bool = y_all[val_slice_idx[val_eval_rel]] == 1
    n_val_pos = int(np.count_nonzero(y_val_bool))

    raw_val = precomputed.raw_scores[val_slice_idx]
    best_f1 = -1.0
    best_params = (0.98, 5, 3)

    m_grid = (3, 5, 8, 10)
    for q, thr_full in precomputed.thresholds_by_q.items():
        anom_val = (val_active & (raw_val >= thr_full[val_slice_idx])).astype(np.float64)
        for m in m_grid:
            cnt_m = _segmented_causal_sum(anom_val, val_host_starts, m)
            cnt_eval = cnt_m[val_eval_rel]
            for k in range(2, m + 1):
                pred_bool = cnt_eval >= (k - 1e-9)
                f1_cand = _fast_binary_f1(y_val_bool, pred_bool, n_val_pos)
                if f1_cand > best_f1:
                    best_f1 = f1_cand
                    best_params = (float(q), int(m), int(k))

    best_q, best_m, best_k = best_params
    best_f1 = max(0.0, best_f1)

    # Aplica causalmente na série completa por host (para que os primeiros m minutos do teste tenham contexto causal)
    full_host_starts = _compute_host_row_starts(
        df["hostid"].to_numpy(dtype=np.int64, copy=False)
    )
    anom_full = (
        active_online & (precomputed.raw_scores >= precomputed.thresholds_by_q[best_q])
    ).astype(np.float64)
    cnt_full = _segmented_causal_sum(anom_full, full_host_starts, best_m)
    exc_sum_full = _segmented_causal_sum(
        np.where(active_online, precomputed.norm_excess, 0.0),
        full_host_starts,
        best_m,
    )
    act_cnt_full = np.maximum(
        1.0,
        _segmented_causal_sum(active_online.astype(np.float64), full_host_starts, best_m),
    )

    score_full = 0.70 * (cnt_full / float(best_m)) + 0.30 * (exc_sum_full / act_cnt_full)
    pred_full = (active_online & (cnt_full >= (best_k - 1e-9))).astype(np.int8)

    test_idx = np.flatnonzero(split.test_mask)
    return ModelPredictionResult(
        model_name="IsolationForest_PerHost",
        horizon_min=h,
        threshold_rule=f"train_q>={best_q:.3f},persist={best_k}/{best_m}m",
        val_f1=round(best_f1, 6),
        test_y_pred=pred_full[test_idx],
        test_y_score=np.where(active_online[test_idx], score_full[test_idx], 0.0).astype(
            np.float32
        ),
    )


def run_heuristic_persistence_baseline(
    df: pd.DataFrame,
    split: TemporalSplit,
) -> ModelPredictionResult:
    """Baseline heurístico interpretável: persistência em Z-score robusto de latência + perda de pacotes."""
    h = split.horizon_min
    target_col = f"target_{h}m"

    ping_codes = extract_ping_codes(df)
    active_online = ping_codes == 1
    target_na = df[target_col].isna().to_numpy(dtype=bool, copy=False)
    y_all = df[target_col].fillna(0).to_numpy(dtype=np.int8, copy=False)

    lat_rz_all = np.nan_to_num(
        df["lat_rz"].to_numpy(dtype=np.float64, copy=False), nan=-999.0
    )
    loss_all = np.nan_to_num(
        df["packet_loss_pct"].to_numpy(dtype=np.float64, copy=False), nan=-1.0
    )

    val_idx = np.flatnonzero(split.val_mask)
    val_host_starts = _compute_host_row_starts(
        df["hostid"].to_numpy(dtype=np.int64, copy=False)[val_idx]
    )
    val_active = active_online[val_idx]
    val_eval_rel = val_active & (~target_na[val_idx])
    y_val_bool = y_all[val_idx[val_eval_rel]] == 1
    n_val_pos = int(np.count_nonzero(y_val_bool))

    lat_val = lat_rz_all[val_idx]
    loss_val = loss_all[val_idx]

    z_grid = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
    loss_grid = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0)
    m_grid = (3, 5, 8)

    best_f1 = -1.0
    best_params = (2.5, 5.0, 5, 3)

    for z_thr in z_grid:
        z_cond = val_active & (lat_val >= z_thr)
        if not np.any(z_cond):
            continue
        for l_thr in loss_grid:
            deg_val = (z_cond & (loss_val >= l_thr)).astype(np.float64)
            if not np.any(deg_val):
                continue
            for m in m_grid:
                cnt_m = _segmented_causal_sum(deg_val, val_host_starts, m)
                cnt_eval = cnt_m[val_eval_rel]
                for k in range(2, m + 1):
                    pred_bool = cnt_eval >= (k - 1e-9)
                    f1_cand = _fast_binary_f1(y_val_bool, pred_bool, n_val_pos)
                    if f1_cand > best_f1:
                        best_f1 = f1_cand
                        best_params = (float(z_thr), float(l_thr), int(m), int(k))

    best_z, best_loss, best_m, best_k = best_params
    best_f1 = max(0.0, best_f1)

    full_host_starts = _compute_host_row_starts(
        df["hostid"].to_numpy(dtype=np.int64, copy=False)
    )
    deg_full = (
        active_online & (lat_rz_all >= best_z) & (loss_all >= best_loss)
    ).astype(np.float64)
    cnt_full = _segmented_causal_sum(deg_full, full_host_starts, best_m)

    sev_min = np.where(
        active_online,
        0.5 * np.clip(lat_rz_all / max(best_z, 0.5), 0.0, 4.0)
        + 0.5 * np.clip(loss_all / max(best_loss, 1.0), 0.0, 4.0),
        0.0,
    )
    sev_sum = _segmented_causal_sum(sev_min, full_host_starts, best_m)
    act_cnt = np.maximum(
        1.0,
        _segmented_causal_sum(active_online.astype(np.float64), full_host_starts, best_m),
    )

    score_full = 0.65 * (cnt_full / float(best_m)) + 0.35 * ((sev_sum / act_cnt) / 4.0)
    pred_full = (active_online & (cnt_full >= (best_k - 1e-9))).astype(np.int8)

    test_idx = np.flatnonzero(split.test_mask)
    return ModelPredictionResult(
        model_name="Heuristic_Persistence_Baseline",
        horizon_min=h,
        threshold_rule=f"lat_rz>={best_z:.1f}&loss>={best_loss:.1f}%,persist={best_k}/{best_m}m",
        val_f1=round(best_f1, 6),
        test_y_pred=pred_full[test_idx],
        test_y_score=np.where(active_online[test_idx], score_full[test_idx], 0.0).astype(
            np.float32
        ),
    )
