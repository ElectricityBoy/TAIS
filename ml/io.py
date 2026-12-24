"""Leitura validada de Parquet particionado conforme docs/pipeline-contract.md e sim_events (pós-predição)."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pandas as pd


REQUIRED_CONTRACT_COLS: tuple[str, ...] = (
    "timestamp",
    "clock",
    "hostid",
    "host",
    "ping",
    "response_time_ms",
    "packet_loss_pct",
    "is_missing",
)

OPTIONAL_CONTRACT_COLS: tuple[str, ...] = (
    "gap_id",
    "gap_length_min",
)


def _contains_parquet(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_file() and path.suffix == ".parquet":
        return True
    if path.is_dir():
        for _ in path.rglob("*.parquet"):
            return True
    return False


def resolve_parquet_path(data_path: Path | str) -> Path:
    """Resolve o diretório/arquivo Parquet de entrada suportando `--data data` ou caminhos diretos."""
    base = Path(data_path)
    candidates = [
        base / "parquet" / "vsat_metrics",
        base / "vsat_metrics",
        base / "dev_parquet" / "vsat_metrics",
        base,
    ]
    for cand in candidates:
        if _contains_parquet(cand):
            return cand
    raise FileNotFoundError(
        f"Nenhum dataset Parquet encontrado em '{base}' "
        "(esperado data/parquet/vsat_metrics, data/dev_parquet/vsat_metrics ou diretório Parquet direto)."
    )


def load_metrics_parquet(data_path: Path | str) -> pd.DataFrame:
    """Carrega e valida o dataset Parquet particionado garantindo invariantes do contrato."""
    resolved = resolve_parquet_path(data_path)
    df = pd.read_parquet(resolved)

    missing_cols = [c for c in REQUIRED_CONTRACT_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Parquet em '{resolved}' viola docs/pipeline-contract.md; colunas ausentes: {missing_cols}"
        )

    keep_cols = list(REQUIRED_CONTRACT_COLS) + [
        c for c in OPTIONAL_CONTRACT_COLS if c in df.columns
    ]
    df = df.loc[:, keep_cols].copy()

    df["clock"] = df["clock"].astype("int64")
    df["hostid"] = df["hostid"].astype("int64")
    df["host"] = df["host"].astype("string")
    df["is_missing"] = df["is_missing"].astype(bool)
    df["ping"] = df["ping"].astype("Int8")
    df["response_time_ms"] = df["response_time_ms"].astype("float64")
    df["packet_loss_pct"] = df["packet_loss_pct"].astype("float64")

    if not isinstance(df["timestamp"].dtype, pd.DatetimeTZDtype):
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    # Regra global inegociável: timestamps ausentes nunca podem ter ping == 0 (devem ser <NA>)
    invalid_missing = df["is_missing"] & df["ping"].notna()
    if bool(invalid_missing.any()):
        n_bad = int(invalid_missing.sum())
        raise ValueError(
            f"Violação de contrato: {n_bad} linhas com is_missing=True possuem ping não-nulo."
        )

    df = df.sort_values(["hostid", "clock"], kind="mergesort").reset_index(drop=True)
    return df


def load_sim_events_readonly(sqlite_path: Path | str | None) -> pd.DataFrame | None:
    """Carrega `sim_events` em modo somente-leitura EXCLUSIVAMENTE para estratificação na avaliação final."""
    if sqlite_path is None:
        return None
    db_file = Path(sqlite_path)
    if not db_file.is_file():
        return None

    uri = f"file:{db_file.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "sim_events" not in tables:
            return None
        events_df = pd.read_sql_query(
            "SELECT event_id, hostid, event_type, start_clock, end_clock, details "
            "FROM sim_events ORDER BY hostid ASC, start_clock ASC",
            conn,
        )
    finally:
        conn.close()

    events_df["hostid"] = events_df["hostid"].astype("int64")
    events_df["start_clock"] = events_df["start_clock"].astype("int64")
    events_df["end_clock"] = events_df["end_clock"].astype("int64")
    return events_df
