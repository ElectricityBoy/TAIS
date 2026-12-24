"""CLI do módulo `extractor/` (`python -m extractor`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from extractor.config import ExtractionConfig
from extractor.pipeline import run_extraction


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="extractor",
        description="Extrator resiliente Zabbix JSON-RPC 2.0 -> Parquet particionado Hive (VSAT).",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/api_jsonrpc.php",
        help="URL do endpoint JSON-RPC 2.0 do Zabbix (padrão: http://127.0.0.1:8000/api_jsonrpc.php)",
    )
    parser.add_argument(
        "--out",
        default="data",
        help="Diretório raiz de saída para parquet/, reports/ e logs/ (padrão: data)",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=7,
        help="Quantidade de dias a extrair quando --time-from não é informado (padrão: 7)",
    )
    parser.add_argument(
        "--batch-hosts",
        type=int,
        default=25,
        help="Quantidade de hosts por lote de extração (padrão: 25)",
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=12,
        help="Tamanho da janela temporal em horas por chamada history.get (padrão: 12)",
    )
    parser.add_argument(
        "--user",
        default=None,
        help="Usuário da Zabbix API (padrão: Admin ou env ZABBIX_USER/ZABBIX_SIM_USER)",
    )
    parser.add_argument(
        "--password",
        default=None,
        help="Senha da Zabbix API (padrão: zabbix ou env ZABBIX_PASSWORD/ZABBIX_SIM_PASSWORD)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Token de API Zabbix direto (ou defina a variável de ambiente ZABBIX_API_TOKEN)",
    )
    parser.add_argument(
        "--host-pattern",
        default="CLB_SUB_*_VST",
        help="Padrão wildcard para descoberta de hosts (padrão: CLB_SUB_*_VST)",
    )
    parser.add_argument(
        "--time-from",
        type=int,
        default=None,
        help="Timestamp Unix inicial (segundos UTC, alinhado ao minuto)",
    )
    parser.add_argument(
        "--time-till",
        type=int,
        default=None,
        help="Timestamp Unix final (segundos UTC, alinhado ao minuto)",
    )
    parser.add_argument(
        "--no-verify-ssl",
        action="store_true",
        help="Desabilita verificação de certificado TLS/SSL ao conectar no Zabbix HTTPS",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Oculta a barra de progresso tqdm",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = ExtractionConfig(
        api_url=args.url,
        username=args.user,
        password=args.password,
        api_token=args.token,
        verify_ssl=not bool(args.no_verify_ssl),
        host_pattern=args.host_pattern,
        out_dir=Path(args.out),
        days=args.days,
        batch_hosts=args.batch_hosts,
        window_hours=args.window_hours,
        time_from=args.time_from,
        time_till=args.time_till,
        show_progress=not bool(args.no_progress),
    )

    manifest = run_extraction(cfg)
    summary = {
        "api_version": manifest["api_version"],
        "num_hosts": manifest["num_hosts"],
        "num_items": manifest["num_items"],
        "time_from": manifest["time_from"],
        "time_till": manifest["time_till"],
        "total_rows": manifest["total_rows"],
        "present_rows": manifest["present_rows"],
        "missing_rows": manifest["missing_rows"],
        "overall_completeness_pct": manifest["overall_completeness_pct"],
        "parquet_partitions": manifest["parquet_partitions"],
        "duration_seconds": manifest["duration_seconds"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
