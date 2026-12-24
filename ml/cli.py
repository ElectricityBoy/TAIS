"""Interface de linha de comando (`python -m ml run --data data --out data/reports/ml`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from ml.pipeline import run_ml_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ml",
        description="EDA, Feature Engineering sem leakage e Benchmark Preditivo VSAT (Agente 3).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run",
        help="Executa EDA + benchmark preditivo (15m e 30m) sobre métricas Parquet VSAT.",
    )
    run_p.add_argument(
        "--data",
        type=Path,
        default=Path("data"),
        help="Diretório raiz de dados ou caminho Parquet (padrão: data).",
    )
    run_p.add_argument(
        "--sqlite",
        type=Path,
        default=None,
        help="Banco SQLite opcional (padrão: data/zabbix_sim.db se existir) apenas para estratificar avaliação.",
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=Path("data/reports/ml"),
        help="Diretório de saída dos relatórios ML (padrão: data/reports/ml).",
    )
    run_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semente aleatória para reprodutibilidade dos modelos (padrão: 42).",
    )
    return parser


def _resolve_default_sqlite(explicit_sqlite: Path | None, data_arg: Path) -> Path | None:
    if explicit_sqlite is not None:
        return explicit_sqlite if explicit_sqlite.is_file() else None
    candidates = [
        data_arg / "zabbix_sim.db",
        Path("data") / "zabbix_sim.db",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        sqlite_path = _resolve_default_sqlite(args.sqlite, args.data)
        outputs = run_ml_pipeline(
            data_path=args.data,
            out_dir=args.out,
            sqlite_path=sqlite_path,
            random_state=args.seed,
        )
        print(
            f"[ml] Concluído em {outputs.elapsed_seconds:.2f}s -> {outputs.benchmark_csv_path}"
        )
        return 0

    parser.print_help(sys.stderr)
    return 1
