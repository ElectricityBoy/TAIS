"""Orquestração completa do pipeline de EDA, Feature Engineering, Treino e Benchmark VSAT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ml.eda import (
    compute_eda_host_stats,
    compute_pre_failure_patterns,
    extract_ping_codes,
)
from ml.evaluate import evaluate_predictions
from ml.features import engineer_features, fit_host_robust_stats
from ml.io import load_metrics_parquet, load_sim_events_readonly, resolve_parquet_path
from ml.models import (
    fit_score_per_host_iforest,
    run_global_lightgbm,
    run_heuristic_persistence_baseline,
    run_per_host_isolation_forest,
)
from ml.report import write_benchmark_markdown
from ml.split import make_temporal_split
from ml.targets import add_outage_targets


@dataclass(frozen=True)
class PipelineRunOutputs:
    eda_host_stats_path: Path
    pre_failure_patterns_path: Path
    benchmark_csv_path: Path
    benchmark_md_path: Path
    benchmark_df: pd.DataFrame
    elapsed_seconds: float


def _compute_prior_ping_before_test(
    df: pd.DataFrame,
    train_end_clock: int,
) -> dict[int, int]:
    """Obtém o último estado `ping` observado (`0` ou `1`) antes de `train_end_clock` por host."""
    ping_codes = extract_ping_codes(df)
    clocks = df["clock"].to_numpy(dtype=np.int64, copy=False)
    prior_map: dict[int, int] = {}

    for raw_hid, idx in df.groupby("hostid", sort=False).indices.items():
        hid = int(raw_hid)
        c_h = clocks[idx]
        p_h = ping_codes[idx]
        pre_obs = p_h[(c_h < train_end_clock) & (p_h >= 0)]
        prior_map[hid] = int(pre_obs[-1]) if len(pre_obs) > 0 else -1
    return prior_map


def run_ml_pipeline(
    data_path: Path | str,
    out_dir: Path | str,
    sqlite_path: Path | str | None = None,
    horizons: tuple[int, ...] = (15, 30),
    train_days: float = 5.0,
    val_days: float = 1.0,
    random_state: int = 42,
) -> PipelineRunOutputs:
    """Executa EDA, feature engineering sem vazamento e benchmark nos horizontes 15m e 30m."""
    t0_wall = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_parquet = resolve_parquet_path(data_path)
    df = load_metrics_parquet(resolved_parquet)

    # 1. EDA automatizada
    eda_df = compute_eda_host_stats(df)
    pre_failure_df = compute_pre_failure_patterns(df, max_lookback_min=45)

    eda_path = out_dir / "eda_host_stats.csv"
    pre_path = out_dir / "pre_failure_patterns.csv"
    eda_df.to_csv(eda_path, index=False)
    pre_failure_df.to_csv(pre_path, index=False)

    # 2. Alvos causais e fronteira temporal de treino (primeiros 5 dias, ou 5/7 proporcional em janelas curtas)
    df = add_outage_targets(df, horizons=horizons)
    span_days = float(int(df["clock"].max()) - int(df["clock"].min()) + 60) / 86400.0
    eff_train_days = train_days
    eff_val_days = val_days
    if span_days > 0.0 and train_days >= span_days * 0.95:
        eff_train_days = max(0.5, span_days * (5.0 / 7.0))
        eff_val_days = min(eff_train_days * 0.35, max(0.15, span_days * (1.0 / 7.0)))

    max_h = max(horizons)
    ref_split = make_temporal_split(
        df, horizon_min=max_h, train_days=eff_train_days, val_days=eff_val_days
    )

    # 3. Estatísticas robustas por host exclusivamente nos 5 dias de treino online
    host_stats = fit_host_robust_stats(
        df, train_end_clock=ref_split.train_end_clock, eps=1.0
    )
    df = engineer_features(df, host_stats=host_stats, windows=(5, 15, 60))

    # 4. Pré-computa scores de IsolationForest individual por host apenas nos minutos normais do subtreino
    ping_codes = extract_ping_codes(df)
    max_target_col = f"target_{max_h}m"
    loss_zero = df["packet_loss_pct"].fillna(0.0).to_numpy(dtype=np.float64, copy=False) == 0.0
    normal_subtrain = (
        ref_split.subtrain_mask
        & (ping_codes == 1)
        & (~df[max_target_col].isna().to_numpy(dtype=bool, copy=False))
        & (df[max_target_col].fillna(0).to_numpy(dtype=np.int8, copy=False) == 0)
        & loss_zero
    )
    precomputed_iforest = fit_score_per_host_iforest(
        df,
        normal_subtrain_mask=normal_subtrain,
        random_state=random_state,
        subtrain_mask=ref_split.subtrain_mask,
    )

    # 5. Carrega sim_events APENAS para estratificação na avaliação pós-predição
    sim_events = load_sim_events_readonly(sqlite_path)
    prior_ping = _compute_prior_ping_before_test(df, ref_split.train_end_clock)

    benchmark_rows: list[dict[str, object]] = []
    feature_importances_by_h: dict[int, dict[str, float]] = {}

    for h in horizons:
        split_h = make_temporal_split(
            df, horizon_min=h, train_days=eff_train_days, val_days=eff_val_days
        )
        test_df_h = df.loc[
            split_h.test_mask,
            ["clock", "hostid", "host", "ping", "is_missing", f"target_{h}m"],
        ]

        lgbm_res = run_global_lightgbm(df, split=split_h, random_state=random_state)
        if lgbm_res.feature_importances is not None:
            feature_importances_by_h[h] = lgbm_res.feature_importances

        iforest_res = run_per_host_isolation_forest(
            df,
            split=split_h,
            precomputed=precomputed_iforest,
            random_state=random_state,
        )
        heur_res = run_heuristic_persistence_baseline(df, split=split_h)

        for model_res in (lgbm_res, iforest_res, heur_res):
            eval_metrics = evaluate_predictions(
                test_df=test_df_h,
                y_pred=model_res.test_y_pred,
                y_score=model_res.test_y_score,
                horizon_min=h,
                sim_events=sim_events,
                prior_ping_by_host=prior_ping,
            )
            row: dict[str, object] = {
                "horizon_min": int(h),
                "model": model_res.model_name,
                "threshold_rule": model_res.threshold_rule,
                "val_f1": model_res.val_f1,
                **eval_metrics,
            }
            benchmark_rows.append(row)

    benchmark_df = pd.DataFrame(benchmark_rows)
    bench_csv_path = out_dir / "benchmark.csv"
    benchmark_df.to_csv(bench_csv_path, index=False)

    elapsed = time.perf_counter() - t0_wall
    metadata = {
        "total_rows": len(df),
        "parquet_path": str(resolved_parquet),
        "start_timestamp": pd.to_datetime(ref_split.start_clock, unit="s", utc=True).isoformat(),
        "split_timestamp": pd.to_datetime(ref_split.train_end_clock, unit="s", utc=True).isoformat(),
        "end_timestamp": pd.to_datetime(ref_split.end_clock, unit="s", utc=True).isoformat(),
        "elapsed_seconds": round(elapsed, 3),
        "has_sim_events": sim_events is not None,
    }

    bench_md_path = out_dir / "benchmark.md"
    write_benchmark_markdown(
        out_path=bench_md_path,
        eda_df=eda_df,
        pre_failure_df=pre_failure_df,
        benchmark_df=benchmark_df,
        feature_importances_by_h=feature_importances_by_h,
        metadata=metadata,
    )

    return PipelineRunOutputs(
        eda_host_stats_path=eda_path,
        pre_failure_patterns_path=pre_path,
        benchmark_csv_path=bench_csv_path,
        benchmark_md_path=bench_md_path,
        benchmark_df=benchmark_df,
        elapsed_seconds=round(elapsed, 3),
    )
