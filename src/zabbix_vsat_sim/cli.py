"""CLI: `zabbix-vsat-sim generate | serve | inspect`."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

from zabbix_vsat_sim.config import load_config


def _fmt_clock(clock: int | None) -> str:
    if clock is None:
        return "-"
    return datetime.fromtimestamp(clock, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _cmd_generate(args: argparse.Namespace) -> int:
    from zabbix_vsat_sim.db import build_simulation_database

    db_path = Path(args.db)
    print(f"[generate] {args.hosts} hosts x {args.days} dias (seed={args.seed}) -> {db_path}")
    summary = build_simulation_database(
        db_path=db_path,
        num_hosts=args.hosts,
        days=args.days,
        seed=args.seed,
        end_clock=args.end_clock,
    )
    size_mb = db_path.stat().st_size / (1024 * 1024)
    print(
        f"[generate] OK em {summary.elapsed_seconds:.1f}s | itens={summary.num_items} "
        f"| history_uint={summary.history_uint_rows:,} | history={summary.history_float_rows:,} "
        f"| eventos={summary.event_rows} | {size_mb:.0f} MB"
    )
    print(f"[generate] Janela: {_fmt_clock(summary.start_clock)} -> {_fmt_clock(summary.end_clock)}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from zabbix_vsat_sim.db import connect_readonly, get_db_stats

    try:
        conn = connect_readonly(Path(args.db))
    except FileNotFoundError as exc:
        print(f"[inspect] {exc}. Rode 'zabbix-vsat-sim generate' primeiro.", file=sys.stderr)
        return 1
    try:
        stats = get_db_stats(conn)
    finally:
        conn.close()
    print(f"[inspect] {args.db}")
    print(f"  hosts={stats['hosts']} itens={stats['items']}")
    print(f"  history_uint={stats['history_uint_rows']:,} history={stats['history_float_rows']:,}")
    print(f"  janela: {_fmt_clock(stats['min_clock'])} -> {_fmt_clock(stats['max_clock'])}")
    print("  eventos simulados (ground truth em sim_events):")
    for etype, cnt in stats["events_by_type"].items():
        print(f"    {etype:<24} {cnt}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    os.environ["ZABBIX_SIM_DB_PATH"] = str(args.db)
    from zabbix_vsat_sim.api.app import create_app
    from zabbix_vsat_sim.config import load_config as _reload

    cfg = _reload()
    if not cfg.db_path.is_file():
        print(f"[serve] Aviso: banco {cfg.db_path} não existe; rode 'generate' antes.", file=sys.stderr)
    print(f"[serve] Zabbix Mock API em http://{args.host}:{args.port}/api_jsonrpc.php (usuário {cfg.api_user})")
    uvicorn.run(create_app(cfg), host=args.host, port=args.port, log_level=args.log_level)
    return 0


def build_parser() -> argparse.ArgumentParser:
    cfg = load_config()
    parser = argparse.ArgumentParser(prog="zabbix-vsat-sim", description="Simulador Zabbix VSAT + Mock JSON-RPC")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Gera o banco SQLite sintético")
    gen.add_argument("--db", default=str(cfg.db_path))
    gen.add_argument("--hosts", type=int, default=200)
    gen.add_argument("--days", type=int, default=7)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--end-clock", type=int, default=None, help="Timestamp Unix final (padrão: agora)")
    gen.set_defaults(func=_cmd_generate)

    srv = sub.add_parser("serve", help="Sobe o Mock da Zabbix API")
    srv.add_argument("--db", default=str(cfg.db_path))
    srv.add_argument("--host", default=cfg.host)
    srv.add_argument("--port", type=int, default=cfg.port)
    srv.add_argument("--log-level", default="warning")
    srv.set_defaults(func=_cmd_serve)

    ins = sub.add_parser("inspect", help="Resumo do banco e dos eventos simulados")
    ins.add_argument("--db", default=str(cfg.db_path))
    ins.set_defaults(func=_cmd_inspect)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
