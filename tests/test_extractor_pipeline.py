"""Testes TDD de integração e resiliência do módulo `extractor/`."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pandas as pd
import pytest

from extractor.client import ZabbixApiClient, ZabbixRpcClientError
from extractor.config import ExtractionConfig
from extractor.pipeline import build_time_windows, run_extraction
from zabbix_vsat_sim.api.app import create_app
from zabbix_vsat_sim.config import SimConfig
from zabbix_vsat_sim.db import build_simulation_database

END_CLOCK = 1766448000  # 2025-12-23T00:00:00Z
NUM_HOSTS = 6
DAYS = 2
EXPECTED_MINUTES_PER_HOST = DAYS * 1440  # 2880


@pytest.fixture(scope="module")
def sim_db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    db_dir = tmp_path_factory.mktemp("sim_db")
    db_path = db_dir / "small_vsat.db"
    build_simulation_database(
        db_path=db_path,
        num_hosts=NUM_HOSTS,
        days=DAYS,
        seed=11,
        end_clock=END_CLOCK,
    )
    return db_path


def test_build_time_windows_closed_12h_no_overlap_no_gaps() -> None:
    # 2 dias = 2880 minutos -> [END_CLOCK - 2*86400 + 60, END_CLOCK]
    time_till = END_CLOCK
    time_from = time_till - DAYS * 86400 + 60
    windows = build_time_windows(time_from=time_from, time_till=time_till, window_hours=12)

    assert len(windows) == 4
    for s, e in windows:
        assert (e - s) == 43200 - 60
        assert s % 60 == 0
        assert e % 60 == 0

    # Verifica que não há sobreposição nem lacunas (próximo início == fim anterior + 60)
    for (_, prev_end), (next_start, _) in zip(windows, windows[1:]):
        assert next_start == prev_end + 60

    # Cobertura exata de todos os 2880 timestamps de 60s
    covered: list[int] = []
    for s, e in windows:
        covered.extend(range(s, e + 1, 60))
    expected = list(range(time_from, time_till + 1, 60))
    assert covered == expected


def test_full_pipeline_schema_gaps_ground_truth_and_reports(
    sim_db_path: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "out_data"
    sim_cfg = SimConfig(db_path=sim_db_path)
    app = create_app(sim_cfg)

    with TestClient(app) as test_client:
        cfg = ExtractionConfig(
            api_url="http://testserver/api_jsonrpc.php",
            username=sim_cfg.api_user,
            password=sim_cfg.api_password,
            out_dir=out_dir,
            days=DAYS,
            batch_hosts=2,
            window_hours=12,
            show_progress=False,
        )
        manifest = run_extraction(cfg, http_client=test_client)

    parquet_dir = out_dir / "parquet" / "vsat_metrics"
    assert parquet_dir.is_dir()

    # Verifica particionamento estilo Hive date=YYYY-MM-DD/part-*.parquet
    hive_dirs = sorted(p for p in parquet_dir.iterdir() if p.is_dir())
    assert len(hive_dirs) >= 2
    for hd in hive_dirs:
        assert hd.name.startswith("date=")
        part_files = list(hd.glob("part-*.parquet"))
        assert len(part_files) >= 1

    # (d) Leitura via pd.read_parquet validando colunas e dtypes do contrato
    df = pd.read_parquet(parquet_dir)
    assert len(df) == NUM_HOSTS * EXPECTED_MINUTES_PER_HOST  # 6 * 2880 = 17280

    required_cols = [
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
    ]
    for col in required_cols:
        assert col in df.columns, f"Coluna obrigatória ausente: {col}"

    assert str(df["timestamp"].dtype) == "datetime64[ns, UTC]"
    assert df["clock"].dtype == np.dtype("int64")
    assert df["hostid"].dtype == np.dtype("int64")
    assert pd.api.types.is_string_dtype(df["host"].dtype)
    assert str(df["ping"].dtype) == "Int8"
    assert df["response_time_ms"].dtype == np.dtype("float64")
    assert df["packet_loss_pct"].dtype == np.dtype("float64")
    assert df["is_missing"].dtype == np.dtype("bool")
    assert str(df["gap_id"].dtype) == "Int32"
    assert str(df["gap_length_min"].dtype) == "Int32"

    # Sem duplicatas nem lacunas na grade (hostid, clock)
    df_sorted = df.sort_values(["hostid", "clock"]).reset_index(drop=True)
    assert not df_sorted.duplicated(subset=["hostid", "clock"]).any()

    expected_clocks = np.arange(END_CLOCK - DAYS * 86400 + 60, END_CLOCK + 1, 60, dtype=np.int64)
    for hostid, hdf in df_sorted.groupby("hostid", sort=True):
        assert len(hdf) == EXPECTED_MINUTES_PER_HOST
        assert np.array_equal(hdf["clock"].to_numpy(), expected_clocks)

    # (a) Regra inegociável: is_missing=True -> ping=<NA> (jamais 0), métricas float NaN
    missing_rows = df_sorted[df_sorted["is_missing"]]
    present_rows = df_sorted[~df_sorted["is_missing"]]
    assert len(missing_rows) > 0
    assert missing_rows["ping"].isna().all()
    assert not (missing_rows["ping"] == 0).any()
    assert missing_rows["response_time_ms"].isna().all()
    assert missing_rows["packet_loss_pct"].isna().all()
    assert missing_rows["gap_id"].notna().all()
    assert missing_rows["gap_length_min"].notna().all()

    # Nas linhas presentes, gap_id e gap_length_min são <NA>, e ping é 0 ou 1
    assert present_rows["gap_id"].isna().all()
    assert present_rows["gap_length_min"].isna().all()
    assert set(present_rows["ping"].dropna().unique().tolist()).issubset({0, 1})

    # Confronta 100% dos minutos is_missing com maintenance_gap + random_gap de sim_events
    conn = sqlite3.connect(str(sim_db_path))
    try:
        ev_rows = conn.execute(
            """
            SELECT hostid, start_clock, end_clock
            FROM sim_events
            WHERE event_type IN ('maintenance_gap', 'random_gap')
            ORDER BY hostid ASC, start_clock ASC
            """
        ).fetchall()
    finally:
        conn.close()

    expected_missing_by_host: dict[int, set[int]] = {
        int(hid): set() for hid in df_sorted["hostid"].unique()
    }
    for hid, s_clk, e_clk in ev_rows:
        expected_missing_by_host[int(hid)].update(range(int(s_clk), int(e_clk) + 1, 60))

    for hostid, hdf in df_sorted.groupby("hostid", sort=True):
        actual_missing_clocks = set(hdf.loc[hdf["is_missing"], "clock"].astype(int).tolist())
        assert actual_missing_clocks == expected_missing_by_host[int(hostid)]

        # Verifica sequência gap_id = 1..K e gap_length_min exato para cada bloco contíguo
        m_sub = hdf[hdf["is_missing"]]
        gap_ids = m_sub["gap_id"].drop_duplicates().astype(int).tolist()
        assert gap_ids == list(range(1, len(gap_ids) + 1))
        for gid, gdf in m_sub.groupby("gap_id", sort=True):
            g_clocks = gdf["clock"].to_numpy()
            if len(g_clocks) > 1:
                assert np.all(np.diff(g_clocks) == 60)
            assert (gdf["gap_length_min"] == len(gdf)).all()

    # Valida relatórios gerados em data/reports/
    comp_path = out_dir / "reports" / "completeness_by_host.csv"
    win_path = out_dir / "reports" / "missing_windows.csv"
    man_path = out_dir / "reports" / "extraction_manifest.json"
    log_path = out_dir / "logs" / "extractor.log"

    assert comp_path.is_file()
    assert win_path.is_file()
    assert man_path.is_file()
    assert log_path.is_file()

    comp_df = pd.read_csv(comp_path)
    assert list(comp_df.columns) == [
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
    assert len(comp_df) == NUM_HOSTS
    assert (comp_df["expected_points"] == EXPECTED_MINUTES_PER_HOST).all()
    assert (
        comp_df["present_points"] + comp_df["missing_points"] == comp_df["expected_points"]
    ).all()

    win_df = pd.read_csv(win_path)
    assert list(win_df.columns) == [
        "host",
        "hostid",
        "gap_id",
        "start_timestamp",
        "end_timestamp",
        "length_min",
    ]
    assert int(win_df["length_min"].sum()) == int(df_sorted["is_missing"].sum())
    assert len(win_df) == int(comp_df["n_gaps"].sum())

    man_data = json.loads(man_path.read_text(encoding="utf-8"))
    assert man_data["num_hosts"] == NUM_HOSTS
    assert man_data["num_items"] == NUM_HOSTS * 3
    assert man_data["total_rows"] == NUM_HOSTS * EXPECTED_MINUTES_PER_HOST
    assert man_data["time_till"] == END_CLOCK
    assert man_data["time_from"] == END_CLOCK - DAYS * 86400 + 60
    assert man_data["chunking"]["batch_hosts"] == 2
    assert man_data["chunking"]["window_hours"] == 12
    assert manifest["total_rows"] == man_data["total_rows"]


def test_partial_metrics_row_stays_not_missing(tmp_path: Path) -> None:
    """Se apenas 1 das 3 métricas vier num minuto, is_missing=False e as demais ficam NaN/<NA>."""
    from extractor.transform import build_host_grid_dataframe

    clocks = np.array([1766448000, 1766448060, 1766448120], dtype=np.int64)
    # Minuto 0: completo; Minuto 1: só ping=1 (sem sec/loss); Minuto 2: totalmente ausente
    df = build_host_grid_dataframe(
        hostid=10101,
        host="CLB_SUB_PARCIAL_VST",
        grid_clocks=clocks,
        ping_points={1766448000: 1, 1766448060: 1},
        sec_points={1766448000: 540.5},
        loss_points={1766448000: 0.0},
    )
    assert df["is_missing"].tolist() == [False, False, True]
    assert int(df.loc[1, "ping"]) == 1
    assert np.isnan(df.loc[1, "response_time_ms"])
    assert np.isnan(df.loc[1, "packet_loss_pct"])
    assert pd.isna(df.loc[1, "gap_id"])
    assert pd.isna(df.loc[2, "ping"])
    assert int(df.loc[2, "gap_id"]) == 1
    assert int(df.loc[2, "gap_length_min"]) == 1


def test_retry_on_transient_failure_and_auto_relogin_on_expired_token(
    sim_db_path: Path,
    tmp_path: Path,
) -> None:
    sim_cfg = SimConfig(db_path=sim_db_path)
    app = create_app(sim_cfg)

    class FaultInjectingHttpClient:
        """Injeta erro transitório 503, ConnectError e invalida o token no meio da extração."""

        def __init__(self, inner: TestClient) -> None:
            self.inner = inner
            self.history_calls = 0
            self.login_calls = 0
            self.injected_503 = False
            self.injected_transport_err = False
            self.invalidated_token = False

        def post(self, url: str, **kwargs: Any) -> Any:
            payload = kwargs.get("json") or {}
            method = payload.get("method")
            if method == "user.login":
                self.login_calls += 1

            if method == "history.get":
                self.history_calls += 1
                if not self.injected_503 and self.history_calls == 2:
                    self.injected_503 = True
                    return httpx.Response(
                        status_code=503,
                        text="Service Unavailable",
                        request=httpx.Request("POST", url),
                    )
                if not self.injected_transport_err and self.history_calls == 4:
                    self.injected_transport_err = True
                    raise httpx.ConnectError("Simulated transient connection reset")
                if not self.invalidated_token and self.history_calls == 6:
                    self.invalidated_token = True
                    # Limpa os tokens ativos no servidor para forçar -32602 "Not authorized."
                    app.state.tokens._tokens.clear()

            return self.inner.post(url, **kwargs)

    out_dir = tmp_path / "out_resilient"
    with TestClient(app) as base_client:
        faulty = FaultInjectingHttpClient(base_client)
        cfg = ExtractionConfig(
            api_url="http://testserver/api_jsonrpc.php",
            username=sim_cfg.api_user,
            password=sim_cfg.api_password,
            out_dir=out_dir,
            days=DAYS,
            batch_hosts=3,
            window_hours=12,
            max_retries=3,
            backoff_base_sec=0.001,
            show_progress=False,
        )
        manifest = run_extraction(cfg, http_client=faulty)

    assert faulty.injected_503 is True
    assert faulty.injected_transport_err is True
    assert faulty.invalidated_token is True
    assert faulty.login_calls == 2  # Login inicial + 1 re-login automático após -32602
    assert manifest["total_rows"] == NUM_HOSTS * EXPECTED_MINUTES_PER_HOST

    df = pd.read_parquet(out_dir / "parquet" / "vsat_metrics")
    assert len(df) == NUM_HOSTS * EXPECTED_MINUTES_PER_HOST


def test_direct_api_token_mode_without_login(sim_db_path: Path) -> None:
    sim_cfg = SimConfig(db_path=sim_db_path)
    app = create_app(sim_cfg)

    with TestClient(app) as tc:
        # Pré-registra um API token estático no TokenStore (como ZABBIX_API_TOKEN no Zabbix 6.x/7.x)
        static_token = "static_api_token_123456"
        app.state.tokens._tokens.add(static_token)

        zbx = ZabbixApiClient(
            api_url="http://testserver/api_jsonrpc.php",
            api_token=static_token,
            http_client=tc,
            backoff_base_sec=0.001,
        )
        hosts = zbx.discover_hosts("CLB_SUB_*_VST")
        assert len(hosts) == NUM_HOSTS

        # Se o token estático for inválido e não houver credenciais de re-login, deve falhar claramente
        app.state.tokens._tokens.clear()
        with pytest.raises(ZabbixRpcClientError):
            zbx.discover_hosts("CLB_SUB_*_VST")


def test_cli_parser_flags() -> None:
    from extractor.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "--url",
            "https://zabbix.corp/api_jsonrpc.php",
            "--out",
            "custom_data",
            "--days",
            "3",
            "--batch-hosts",
            "10",
            "--window-hours",
            "6",
            "--user",
            "svc_zbx",
            "--password",
            "secret",
            "--time-from",
            "1766000000",
            "--time-till",
            "1766259200",
            "--no-verify-ssl",
        ]
    )
    assert args.url == "https://zabbix.corp/api_jsonrpc.php"
    assert args.out == "custom_data"
    assert args.days == 3
    assert args.batch_hosts == 10
    assert args.window_hours == 6
    assert args.user == "svc_zbx"
    assert args.password == "secret"
    assert args.time_from == 1766000000
    assert args.time_till == 1766259200
    assert args.no_verify_ssl is True



def test_non_minute_aligned_real_zabbix_clocks_across_chunk_boundary(tmp_path: Path) -> None:
    """Garante que coletas reais em segundos :01..:59 na fronteira de janelas de 12h não sejam perdidas."""
    import sqlite3

    db_file = tmp_path / "real_zbx_seconds.db"
    build_simulation_database(db_file, num_hosts=2, days=1, seed=5, end_clock=1766448000)

    # Desloca todos os timestamps em +23s (simulando fping poller real do Zabbix fora do segundo :00)
    conn = sqlite3.connect(str(db_file))
    try:
        with conn:
            conn.execute("UPDATE history_uint SET clock = clock + 23")
            conn.execute("UPDATE history SET clock = clock + 23")
            conn.execute("UPDATE items SET lastclock = lastclock + 23")
            expected_present = conn.execute("SELECT COUNT(*) FROM history_uint").fetchone()[0]
    finally:
        conn.close()

    sim_cfg = SimConfig(db_path=db_file)
    out_dir = tmp_path / "out_unaligned"
    with TestClient(create_app(sim_cfg)) as tc:
        manifest = run_extraction(
            ExtractionConfig(
                api_url="http://testserver/api_jsonrpc.php",
                username=sim_cfg.api_user,
                password=sim_cfg.api_password,
                out_dir=out_dir,
                days=1,
                batch_hosts=2,
                window_hours=12,
                show_progress=False,
            ),
            http_client=tc,
        )

    assert manifest["present_rows"] == expected_present
