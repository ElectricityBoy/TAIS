"""Testes TDD anti-leakage e de integração ponta a ponta do módulo ml/ (Agente 3)."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest

from zabbix_vsat_sim.db import build_simulation_database
from tests.ml_fixtures import make_synthetic_host_frame, sqlite_to_contract_parquet


def test_rolling_windows_uncontaminated_by_outage_and_missing() -> None:
    """(a) Janelas móveis causais (5m, 15m, 60m) ignoram ping==0 (0 ms, 100% loss) e is_missing==True."""
    from ml.features import engineer_features, fit_host_robust_stats

    # 10 minutos:
    # idx 0: ping=1, 600ms, 0%
    # idx 1: ping=1, 610ms, 2%
    # idx 2: ping=0, 0ms, 100%       <-- queda! NÃO pode puxar média para baixo nem loss para 100%
    # idx 3: ping=None (missing)     <-- buraco de coleta! NÃO pode contaminar
    # idx 4: ping=1, 620ms, 4%
    # idx 5: ping=1, 650ms, 10%
    df = make_synthetic_host_frame(
        ping=[1, 1, 0, None, 1, 1],
        response_time_ms=[600.0, 610.0, 0.0, None, 620.0, 650.0],
        packet_loss_pct=[0.0, 2.0, 100.0, None, 4.0, 10.0],
    )
    train_end_clock = int(df["clock"].max()) + 60
    stats = fit_host_robust_stats(df, train_end_clock=train_end_clock)
    feat = engineer_features(df, stats)

    # No idx 4 (janela 5m cobre idx 0..4 -> ativos são idx 0, 1, 4 => [600, 610, 620] e loss [0, 2, 4]):
    row4 = feat.iloc[4]
    assert row4["valid_count_5m"] == pytest.approx(3.0)
    assert row4["lat_mean_5m"] == pytest.approx(610.0, abs=1e-4)
    assert row4["lat_max_5m"] == pytest.approx(620.0, abs=1e-4)
    assert row4["lat_std_5m"] == pytest.approx(np.std([600.0, 610.0, 620.0], ddof=1), abs=1e-3)
    assert row4["loss_mean_5m"] == pytest.approx(2.0, abs=1e-4)
    assert row4["loss_max_5m"] == pytest.approx(4.0, abs=1e-4)
    # Tempo desde última falha (idx 2 -> idx 4 = 2 min) e desde último gap (idx 3 -> idx 4 = 1 min)
    assert row4["minutes_since_last_outage"] == pytest.approx(2.0)
    assert row4["minutes_since_last_gap"] == pytest.approx(1.0)

    # No idx 5 (janela 5m cobre idx 1..5 -> ativos são idx 1, 4, 5 => [610, 620, 650] e loss [2, 4, 10]):
    row5 = feat.iloc[5]
    assert row5["valid_count_5m"] == pytest.approx(3.0)
    assert row5["lat_mean_5m"] == pytest.approx((610.0 + 620.0 + 650.0) / 3.0, abs=1e-3)
    assert row5["loss_mean_5m"] == pytest.approx((2.0 + 4.0 + 10.0) / 3.0, abs=1e-3)
    # Janela 15m no idx 5 cobre idx 0..5 -> ativos idx 0, 1, 4, 5 => [600, 610, 620, 650]
    assert row5["valid_count_15m"] == pytest.approx(4.0)
    assert row5["lat_mean_15m"] == pytest.approx(620.0, abs=1e-3)
    # Causalidade estrita: alterar idx 5 não pode mudar nada nos índices 0..4
    df_perturbed = df.copy()
    df_perturbed.loc[5, "response_time_ms"] = 2500.0
    feat_perturbed = engineer_features(df_perturbed, stats)
    pd.testing.assert_frame_equal(
        feat.iloc[:5].reset_index(drop=True),
        feat_perturbed.iloc[:5].reset_index(drop=True),
    )


def test_robust_zscore_depends_exclusively_on_online_train_period() -> None:
    """(b) Mediana e IQR do z-score robusto usam apenas dados online (ping==1) do treino."""
    from ml.features import engineer_features, fit_host_robust_stats

    start_clock = 1765843200
    # 6 minutos no treino (0..5) + 4 minutos no teste (6..9)
    # Treino online: [500, 510, 520, 530] -> mediana = 515.0, q25 = 507.5, q75 = 522.5 => IQR = 15.0
    # Treino inclui também 1 minuto de queda (0ms) e 1 minuto missing (None), que devem ser ignorados.
    ping = [1, 1, 0, None, 1, 1, 1, 1, 1, 1]
    rt_a = [500.0, 510.0, 0.0, None, 520.0, 530.0, 545.0, 560.0, 575.0, 590.0]
    loss_a = [0.0, 0.0, 100.0, None, 0.0, 0.0, 5.0, 10.0, 15.0, 20.0]

    df_a = make_synthetic_host_frame(
        start_clock=start_clock,
        ping=ping,
        response_time_ms=rt_a,
        packet_loss_pct=loss_a,
    )
    train_end_clock = start_clock + 6 * 60  # primeiros 6 minutos = treino

    # Perturba drasticamente os valores do conjunto de TESTE
    rt_b = [500.0, 510.0, 0.0, None, 520.0, 530.0, 9999.0, 9999.0, 9999.0, 9999.0]
    loss_b = [0.0, 0.0, 100.0, None, 0.0, 0.0, 95.0, 95.0, 95.0, 95.0]
    df_b = make_synthetic_host_frame(
        start_clock=start_clock,
        ping=ping,
        response_time_ms=rt_b,
        packet_loss_pct=loss_b,
    )

    stats_a = fit_host_robust_stats(df_a, train_end_clock=train_end_clock, eps=1.0)
    stats_b = fit_host_robust_stats(df_b, train_end_clock=train_end_clock, eps=1.0)

    pd.testing.assert_frame_equal(stats_a, stats_b)
    assert stats_a.loc[0, "lat_median_train"] == pytest.approx(515.0)
    assert stats_a.loc[0, "lat_iqr_train"] == pytest.approx(15.0)

    feat_a = engineer_features(df_a, stats_a)
    feat_b = engineer_features(df_b, stats_b)

    # No idx 6 de df_a: rt = 545.0 => z = (545 - 515) / 15 = 2.0
    assert feat_a.loc[6, "lat_rz"] == pytest.approx(2.0, abs=1e-4)
    # Todas as features nos minutos de treino permanecem idênticas apesar da mudança extrema no teste
    pd.testing.assert_frame_equal(feat_a.iloc[:6], feat_b.iloc[:6])


def test_targets_15m_30m_exact_window_and_exclusions() -> None:
    """(c) Target 15m/30m olha exatamente (t, t+h], exclui ping!=1 atual e janelas sem queda com >50% missing."""
    from ml.targets import add_outage_targets

    # Série de 80 minutos:
    # - Queda em idx 35..36 (ping=0)
    # - Buraco longo de 10 minutos sem queda em idx 55..64 (10 min missing: >50% de 15m, mas <=50% de 30m!)
    n = 80
    ping: list[int | None] = [1] * n
    rt: list[float | None] = [600.0] * n
    loss: list[float | None] = [0.0] * n

    for idx in (35, 36):
        ping[idx] = 0
        rt[idx] = 0.0
        loss[idx] = 100.0

    for idx in range(55, 65):  # 10 minutos ausentes
        ping[idx] = None
        rt[idx] = None
        loss[idx] = None

    df = make_synthetic_host_frame(ping=ping, response_time_ms=rt, packet_loss_pct=loss)
    out = add_outage_targets(df, horizons=(15, 30))

    # 1. Para h=15m e queda em idx=35:
    # idx 19 olha (19, 34] -> sem queda => 0
    # idx 20 olha (20, 35] -> inclui idx 35 => 1
    # idx 34 olha (34, 49] -> inclui idx 35, 36 => 1
    assert out.loc[19, "target_15m"] == 0
    for idx in range(20, 35):
        assert out.loc[idx, "target_15m"] == 1

    # 2. Para h=30m e queda em idx=35:
    # idx 4 olha (4, 34] -> 0
    # idx 5 olha (5, 35] -> 1
    assert out.loc[4, "target_30m"] == 0
    for idx in range(5, 35):
        assert out.loc[idx, "target_30m"] == 1

    # 3. Instantes já em queda (idx 35, 36) ou ausentes (idx 55..64) devem ser excluídos (<NA>)
    for idx in [35, 36, *range(55, 65)]:
        assert pd.isna(out.loc[idx, "target_15m"])
        assert pd.isna(out.loc[idx, "target_30m"])

    # 4. idx 37 (primeiro minuto recuperado ping=1 após queda em 35..36): (37, 52] não tem queda => 0
    assert out.loc[37, "target_15m"] == 0

    # 5. Regra >50% missing quando NÃO há falha observada:
    # No idx 54 (ping=1), janela futura de 15m é idx 55..69 -> contém 10 minutos ausentes (10/15 > 0.5) => <NA>
    assert pd.isna(out.loc[54, "target_15m"])
    # Já para 30m no idx 45 (ping=1), janela futura idx 46..75 tem 10/30 = 33.3% missing (<= 50%) e 0 quedas => 0
    assert out.loc[45, "target_30m"] == 0


def test_temporal_split_5d_2d_with_embargo_has_zero_label_leakage() -> None:
    """(d) Split 5d treino / 2d teste com embargo de h minutos impede qualquer vazamento na fronteira."""
    from ml.split import make_temporal_split

    t0 = 1765843200
    clocks = t0 + np.arange(7 * 1440, dtype=np.int64) * 60
    df = pd.DataFrame(
        {
            "clock": clocks,
            "hostid": np.full(len(clocks), 10001, dtype=np.int64),
        }
    )

    for h in (15, 30):
        sp = make_temporal_split(df, horizon_min=h, train_days=5, val_days=1)

        assert sp.train_end_clock == t0 + 5 * 86400
        assert sp.val_start_clock == t0 + 4 * 86400

        subtrain_clocks = df.loc[sp.subtrain_mask, "clock"]
        val_clocks = df.loc[sp.val_mask, "clock"]
        train_full_clocks = df.loc[sp.train_full_mask, "clock"]
        test_clocks = df.loc[sp.test_mask, "clock"]

        # Nenhuma interseção entre máscaras
        assert not np.any(sp.subtrain_mask & sp.val_mask)
        assert not np.any(sp.train_full_mask & sp.test_mask)

        # Embargo estrito: janela futura (t, t + h*60] de subtrain NUNCA alcança val_start_clock
        assert int(subtrain_clocks.max()) + h * 60 < sp.val_start_clock
        # Embargo estrito: janela futura (t, t + h*60] de val e train_full NUNCA alcança train_end_clock (início do teste)
        assert int(val_clocks.max()) + h * 60 < sp.train_end_clock
        assert int(train_full_clocks.max()) + h * 60 < sp.train_end_clock
        # Teste começa exatamente em t0 + 5d (2 dias completos = 2880 minutos)
        assert int(test_clocks.min()) == sp.train_end_clock
        assert len(test_clocks) == 2 * 1440


def test_rare_event_metrics_lead_time_and_sim_events_stratification() -> None:
    """(e) Event recall, lead time médio, falsos alertas/host-dia e estratificação rain_fade vs abrupt."""
    from ml.evaluate import evaluate_predictions
    from ml.targets import add_outage_targets

    start_clock = 1765843200
    # 1440 minutos = exatamente 1.0 host-dia
    n = 1440
    ping: list[int | None] = [1] * n
    rt: list[float | None] = [600.0] * n
    loss: list[float | None] = [0.0] * n

    # Episódio 1 (rain_fade_outage): onset no minuto 200..210
    for i in range(200, 211):
        ping[i] = 0
        rt[i] = 0.0
        loss[i] = 100.0

    # Episódio 2 (abrupt_outage): onset no minuto 600..615
    for i in range(600, 616):
        ping[i] = 0
        rt[i] = 0.0
        loss[i] = 100.0

    # Episódio 3 (rain_fade_outage): onset no minuto 1000..1010
    for i in range(1000, 1011):
        ping[i] = 0
        rt[i] = 0.0
        loss[i] = 100.0

    df = make_synthetic_host_frame(
        hostid=10001,
        start_clock=start_clock,
        ping=ping,
        response_time_ms=rt,
        packet_loss_pct=loss,
    )
    df = add_outage_targets(df, horizons=(15,))

    y_pred = np.zeros(n, dtype=np.int8)
    y_score = np.full(n, 0.05, dtype=np.float32)

    # Alertas antes do Episódio 1 (onset=200): alertas em 188 e 195 => primeiro alerta em 188 => lead time = 12 min
    y_pred[188] = 1
    y_pred[195] = 1
    y_score[188:200] = 0.90

    # Sem alertas antes do Episódio 2 (onset=600) => não detectado

    # Alertas antes do Episódio 3 (onset=1000): alerta contínuo 992..998 => primeiro alerta em 992 => lead time = 8 min
    y_pred[992:999] = 1
    y_score[992:1000] = 0.85

    # Dois bursts falsos isolados longe de qualquer queda (minuto 400..402 e minuto 1200) => 2 falsos alertas em 1.0 host-dia
    y_pred[400:403] = 1
    y_score[400:403] = 0.75
    y_pred[1200] = 1
    y_score[1200] = 0.70

    sim_events = pd.DataFrame(
        [
            {
                "hostid": 10001,
                "event_type": "rain_fade_outage",
                "start_clock": start_clock + 200 * 60,
                "end_clock": start_clock + 210 * 60,
            },
            {
                "hostid": 10001,
                "event_type": "abrupt_outage",
                "start_clock": start_clock + 600 * 60,
                "end_clock": start_clock + 615 * 60,
            },
            {
                "hostid": 10001,
                "event_type": "rain_fade_outage",
                "start_clock": start_clock + 1000 * 60,
                "end_clock": start_clock + 1010 * 60,
            },
        ]
    )

    metrics = evaluate_predictions(
        test_df=df,
        y_pred=y_pred,
        y_score=y_score,
        horizon_min=15,
        sim_events=sim_events,
    )

    assert metrics["n_test_episodes"] == 3
    assert metrics["detected_episodes"] == 2
    assert metrics["event_recall"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    # Média entre 12 min e 8 min = 10.0 min
    assert metrics["mean_lead_time_min"] == pytest.approx(10.0, abs=1e-4)
    # 2 bursts falsos em 1.0 host-dia (e 4 minutos FP em 1.0 host-dia)
    assert metrics["false_alerts_per_host_day"] == pytest.approx(2.0, abs=1e-4)
    assert metrics["fp_minutes_per_host_day"] == pytest.approx(4.0, abs=1e-4)

    # Estratificação por sim_events
    assert metrics["n_rain_fade_episodes"] == 2
    assert metrics["event_recall_rain_fade"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["mean_lead_time_rain_fade_min"] == pytest.approx(10.0, abs=1e-4)
    assert metrics["n_abrupt_episodes"] == 1
    assert metrics["event_recall_abrupt"] == pytest.approx(0.0, abs=1e-4)


def test_full_ml_pipeline_and_cli_on_small_simulation_db(tmp_path: Path) -> None:
    """(f) Execução ponta a ponta (8 hosts x 7 dias) via fixture SQLite->Parquet gerando os 4 artefatos."""
    from ml.cli import main as ml_cli_main

    db_path = tmp_path / "zabbix_vsat_sim.db"
    build_simulation_database(
        db_path=db_path,
        num_hosts=8,
        days=7,
        seed=21,
        end_clock=1766448000,
    )

    data_root = tmp_path / "data"
    parquet_dir = data_root / "parquet" / "vsat_metrics"
    sqlite_to_contract_parquet(db_path=db_path, parquet_dir=parquet_dir)

    # Verifica contrato básico do Parquet gerado pelo fixture
    sample_df = pd.read_parquet(parquet_dir)
    assert len(sample_df) == 8 * 7 * 1440
    assert sample_df.loc[sample_df["is_missing"], "ping"].isna().all()

    out_dir = tmp_path / "reports" / "ml"
    exit_code = ml_cli_main(
        [
            "run",
            "--data",
            str(data_root),
            "--sqlite",
            str(db_path),
            "--out",
            str(out_dir),
        ]
    )
    assert exit_code == 0

    eda_path = out_dir / "eda_host_stats.csv"
    pre_path = out_dir / "pre_failure_patterns.csv"
    bench_csv_path = out_dir / "benchmark.csv"
    bench_md_path = out_dir / "benchmark.md"

    for p in (eda_path, pre_path, bench_csv_path, bench_md_path):
        assert p.is_file(), f"Arquivo esperado não foi gerado: {p}"
        assert p.stat().st_size > 0

    eda_df = pd.read_csv(eda_path)
    assert len(eda_df) == 8
    for col in (
        "hostid",
        "host",
        "latency_median_ms",
        "latency_iqr_ms",
        "latency_p95_ms",
        "online_loss_mean_pct",
        "failure_rate_pct",
        "missing_pct",
        "n_outage_episodes",
    ):
        assert col in eda_df.columns

    pre_df = pd.read_csv(pre_path)
    assert len(pre_df) == 45
    assert set(pre_df["minutes_before_outage"]) == set(range(1, 46))

    bench_df = pd.read_csv(bench_csv_path)
    # 3 modelos x 2 horizontes (15m e 30m) = 6 linhas
    assert len(bench_df) == 6
    assert set(bench_df["horizon_min"]) == {15, 30}
    assert len(set(bench_df["model"])) == 3
    for col in (
        "precision",
        "recall_minute",
        "f1",
        "pr_auc",
        "event_recall",
        "mean_lead_time_min",
        "false_alerts_per_host_day",
        "event_recall_rain_fade",
        "event_recall_abrupt",
    ):
        assert col in bench_df.columns

    md_text = bench_md_path.read_text(encoding="utf-8")
    assert "LightGBM" in md_text
    assert "IsolationForest" in md_text
    assert "rain_fade_outage" in md_text


def test_contract_violation_missing_with_zero_ping_raises(tmp_path: Path) -> None:
    """Garante que is_missing=True com ping=0 seja rejeitado pela camada de IO."""
    from ml.io import load_metrics_parquet

    bad_df = make_synthetic_host_frame(
        ping=[1, 0],
        response_time_ms=[600.0, 0.0],
        packet_loss_pct=[0.0, 100.0],
    )
    bad_df.loc[1, "is_missing"] = True  # violação explícita: ping=0 com is_missing=True
    p_path = tmp_path / "bad.parquet"
    bad_df.to_parquet(p_path, index=False)

    with pytest.raises(ValueError, match="is_missing=True"):
        load_metrics_parquet(p_path)


def test_threshold_calibration_is_completely_blind_to_test_labels() -> None:
    """Prova matemática de zero leakage na calibração: inverter rótulos do teste não altera threshold nem predições."""
    from ml.features import engineer_features, fit_host_robust_stats
    from ml.models import (
        run_global_lightgbm,
        run_heuristic_persistence_baseline,
        run_per_host_isolation_forest,
    )
    from ml.split import make_temporal_split
    from ml.targets import add_outage_targets

    rng = np.random.default_rng(123)
    n = 7 * 1440
    ping: list[int | None] = [1] * n
    rt = (600.0 + rng.normal(0.0, 12.0, size=n)).tolist()
    loss = [0.0] * n

    # Injeta rampas + quedas nos dias de subtreino (1..4), validação (5) e teste (6..7)
    for onset in (1500, 3500, 6200, 8000, 9200):
        for k in range(1, 21):
            u = (21 - k) / 20.0
            rt[onset - k] = 600.0 + 260.0 * u
            loss[onset - k] = 60.0 * u
        for j in range(onset, onset + 10):
            ping[j] = 0
            rt[j] = 0.0
            loss[j] = 100.0

    df_orig = make_synthetic_host_frame(ping=ping, response_time_ms=rt, packet_loss_pct=loss)
    df_orig = add_outage_targets(df_orig, horizons=(15,))
    sp = make_temporal_split(df_orig, horizon_min=15, train_days=5, val_days=1)
    stats = fit_host_robust_stats(df_orig, train_end_clock=sp.train_end_clock)
    df_orig = engineer_features(df_orig, stats)

    # Corrompe todos os rótulos do conjunto de teste
    df_corrupted_test = df_orig.copy()
    test_valid = sp.test_mask & df_corrupted_test["target_15m"].notna().to_numpy()
    df_corrupted_test.loc[test_valid, "target_15m"] = (
        1 - df_corrupted_test.loc[test_valid, "target_15m"].astype("int8")
    ).astype("Int8")

    for runner in (
        run_global_lightgbm,
        run_per_host_isolation_forest,
        run_heuristic_persistence_baseline,
    ):
        res_a = runner(df_orig, sp)
        res_b = runner(df_corrupted_test, sp)
        assert res_a.threshold_rule == res_b.threshold_rule
        assert res_a.val_f1 == res_b.val_f1
        np.testing.assert_array_equal(res_a.test_y_pred, res_b.test_y_pred)
        np.testing.assert_allclose(res_a.test_y_score, res_b.test_y_score, atol=1e-6)



def test_cold_start_host_iforest_never_touches_test_rows() -> None:
    """Garante que host recém-ativado no período de teste nunca ajuste IsolationForest usando dados de teste."""
    from ml.features import engineer_features, fit_host_robust_stats
    from ml.models import fit_score_per_host_iforest
    from ml.split import make_temporal_split

    n = 7 * 1440
    # Primeiros 5 dias 100% sem coleta (is_missing=True), online apenas nos últimos 2 dias (teste)
    n_train = 5 * 1440
    n_test = n - n_train
    ping: list[int | None] = [None] * n_train + [1] * n_test
    rt: list[float | None] = [None] * n_train + [610.0 + (i % 7) * 3.0 for i in range(n_test)]
    loss: list[float | None] = [None] * n_train + [0.0] * n_test

    df = make_synthetic_host_frame(ping=ping, response_time_ms=rt, packet_loss_pct=loss)
    sp = make_temporal_split(df, horizon_min=15, train_days=5, val_days=1)
    stats = fit_host_robust_stats(df, train_end_clock=sp.train_end_clock)
    df = engineer_features(df, stats)

    pre = fit_score_per_host_iforest(df, normal_subtrain_mask=sp.subtrain_mask)
    assert np.all(pre.raw_scores == 0.0)
    assert np.all(np.isinf(pre.thresholds_by_q[0.99]))


def test_short_window_ml_pipeline_scales_train_val_days(tmp_path: Path) -> None:
    """Garante que datasets curtos (ex.: -Days 2 ou 3) ajustem proporcionalmente o split e tenham amostras de teste."""
    from ml.pipeline import run_ml_pipeline

    db_path = tmp_path / "short_3d.db"
    build_simulation_database(db_path=db_path, num_hosts=4, days=3, seed=17, end_clock=1766448000)
    parquet_dir = tmp_path / "data" / "parquet" / "vsat_metrics"
    sqlite_to_contract_parquet(db_path=db_path, parquet_dir=parquet_dir)

    outputs = run_ml_pipeline(
        data_path=tmp_path / "data",
        out_dir=tmp_path / "reports" / "ml",
        sqlite_path=db_path,
    )
    assert (outputs.benchmark_df["n_test_episodes"] > 0).all()
