"""Camada SQLite indexada (WITHOUT ROWID), pipeline streaming de baixa RAM e queries Zabbix."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable

import numpy as np

from zabbix_vsat_sim.catalog import (
    HOST_GROUP_ID,
    HOST_GROUP_NAME,
    ItemSpec,
    build_inventory,
)
from zabbix_vsat_sim.generator import (
    build_clock_grid,
    generate_host_series,
    plan_regional_maintenance,
)

HOST_DEFAULT_FIELDS: tuple[str, ...] = ("hostid", "host", "name", "status", "description")
ITEM_DEFAULT_FIELDS: tuple[str, ...] = (
    "itemid",
    "hostid",
    "name",
    "key_",
    "value_type",
    "units",
    "delay",
    "status",
    "state",
    "lastvalue",
    "lastclock",
)
HISTORY_DEFAULT_FIELDS: tuple[str, ...] = ("itemid", "clock", "value", "ns")


@dataclass(frozen=True)
class SimulationSummary:
    db_path: Path
    num_hosts: int
    num_items: int
    start_clock: int
    end_clock: int
    history_float_rows: int
    history_uint_rows: int
    event_rows: int
    elapsed_seconds: float


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS host_groups (
    groupid INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hosts (
    hostid INTEGER PRIMARY KEY,
    host TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    status INTEGER NOT NULL DEFAULT 0,
    description TEXT NOT NULL DEFAULT '',
    sigla TEXT NOT NULL,
    city TEXT NOT NULL,
    region TEXT NOT NULL,
    base_latency_ms REAL NOT NULL,
    noise_std_ms REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS hosts_groups (
    hostid INTEGER NOT NULL,
    groupid INTEGER NOT NULL,
    PRIMARY KEY (hostid, groupid)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS items (
    itemid INTEGER PRIMARY KEY,
    hostid INTEGER NOT NULL,
    name TEXT NOT NULL,
    key_ TEXT NOT NULL,
    value_type INTEGER NOT NULL,
    units TEXT NOT NULL DEFAULT '',
    delay TEXT NOT NULL DEFAULT '1m',
    status INTEGER NOT NULL DEFAULT 0,
    state INTEGER NOT NULL DEFAULT 0,
    lastvalue TEXT NOT NULL DEFAULT '0',
    lastclock INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_items_hostid_key ON items (hostid, key_);
CREATE INDEX IF NOT EXISTS idx_items_key ON items (key_);

CREATE TABLE IF NOT EXISTS history (
    itemid INTEGER NOT NULL,
    clock INTEGER NOT NULL,
    value REAL NOT NULL,
    ns INTEGER NOT NULL,
    PRIMARY KEY (itemid, clock)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS history_uint (
    itemid INTEGER NOT NULL,
    clock INTEGER NOT NULL,
    value INTEGER NOT NULL,
    ns INTEGER NOT NULL,
    PRIMARY KEY (itemid, clock)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS sim_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    hostid INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    start_clock INTEGER NOT NULL,
    end_clock INTEGER NOT NULL,
    details TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sim_events_host_clock ON sim_events (hostid, start_clock);
CREATE INDEX IF NOT EXISTS idx_sim_events_type ON sim_events (event_type);
"""


def _format_float(val: float) -> str:
    text = f"{float(val):.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def build_simulation_database(
    db_path: Path,
    num_hosts: int = 200,
    days: int = 7,
    seed: int = 42,
    end_clock: int | None = None,
    overwrite: bool = True,
) -> SimulationSummary:
    """Gera e persiste os dados sintéticos VSAT em streaming host-a-host com baixo uso de RAM."""
    t0 = time.perf_counter()
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if overwrite:
        for suffix in ("", "-wal", "-shm", "-journal"):
            candidate = Path(f"{db_path}{suffix}")
            if candidate.exists():
                candidate.unlink()
    elif db_path.exists():
        raise FileExistsError(f"Database already exists: {db_path}")

    hosts, items = build_inventory(num_hosts=num_hosts, seed=seed)
    clocks = build_clock_grid(days=days, end_clock=end_clock)
    rng = np.random.default_rng(seed + 1000)
    maint_by_region = plan_regional_maintenance([h.region for h in hosts], clocks, rng)

    items_by_host: dict[int, dict[str, ItemSpec]] = {}
    for it in items:
        items_by_host.setdefault(it.hostid, {})[it.key_] = it

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            PRAGMA page_size = 4096;
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            PRAGMA temp_store = MEMORY;
            PRAGMA cache_size = -65536;
            PRAGMA locking_mode = EXCLUSIVE;
            """
        )
        conn.executescript(SCHEMA_SQL)

        total_uint_rows = 0
        total_float_rows = 0
        total_events = 0

        with conn:
            conn.execute(
                "INSERT INTO host_groups (groupid, name) VALUES (?, ?)",
                (HOST_GROUP_ID, HOST_GROUP_NAME),
            )
            conn.executemany(
                """
                INSERT INTO hosts (
                    hostid, host, name, status, description,
                    sigla, city, region, base_latency_ms, noise_std_ms
                ) VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        h.hostid,
                        h.host,
                        h.name,
                        f"Terminal VSAT {h.city} ({h.region}) - baseline {h.base_latency_ms:.1f}ms",
                        h.sigla,
                        h.city,
                        h.region,
                        h.base_latency_ms,
                        h.noise_std_ms,
                    )
                    for h in hosts
                ],
            )
            conn.executemany(
                "INSERT INTO hosts_groups (hostid, groupid) VALUES (?, ?)",
                [(h.hostid, HOST_GROUP_ID) for h in hosts],
            )
            conn.executemany(
                """
                INSERT INTO items (
                    itemid, hostid, name, key_, value_type, units, delay, status, state
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0)
                """,
                [
                    (it.itemid, it.hostid, it.name, it.key_, it.value_type, it.units, it.delay)
                    for it in items
                ],
            )

            # Streaming host-a-host: mantém apenas 1 host em RAM e insere em ordem crescente de (itemid, clock)
            for h in hosts:
                series = generate_host_series(
                    host=h,
                    base_clocks=clocks,
                    rng=rng,
                    maintenance_slices=maint_by_region[h.region],
                )
                n_pts = len(series.clocks)
                host_items = items_by_host[h.hostid]
                ping_id = host_items["icmpping"].itemid
                sec_id = host_items["icmppingsec"].itemid
                loss_id = host_items["icmppingloss"].itemid

                if n_pts > 0:
                    ns_list = rng.integers(10_000_000, 999_999_999, size=n_pts, dtype=np.int64).tolist()
                    clock_list = series.clocks.tolist()
                    ping_list = series.ping.tolist()
                    sec_list = series.sec_ms.tolist()
                    loss_list = series.loss_pct.tolist()

                    conn.executemany(
                        "INSERT INTO history_uint (itemid, clock, value, ns) VALUES (?, ?, ?, ?)",
                        zip(itertools.repeat(ping_id), clock_list, ping_list, ns_list),
                    )
                    # sec_id < loss_id: inserir sec_id completo antes de loss_id mantém append monotônico no B-Tree
                    conn.executemany(
                        "INSERT INTO history (itemid, clock, value, ns) VALUES (?, ?, ?, ?)",
                        zip(itertools.repeat(sec_id), clock_list, sec_list, ns_list),
                    )
                    conn.executemany(
                        "INSERT INTO history (itemid, clock, value, ns) VALUES (?, ?, ?, ?)",
                        zip(itertools.repeat(loss_id), clock_list, loss_list, ns_list),
                    )

                    last_clock = int(clock_list[-1])
                    conn.executemany(
                        "UPDATE items SET lastvalue = ?, lastclock = ? WHERE itemid = ?",
                        [
                            (str(int(ping_list[-1])), last_clock, ping_id),
                            (_format_float(sec_list[-1]), last_clock, sec_id),
                            (_format_float(loss_list[-1]), last_clock, loss_id),
                        ],
                    )
                    total_uint_rows += n_pts
                    total_float_rows += 2 * n_pts

                if series.events:
                    conn.executemany(
                        """
                        INSERT INTO sim_events (hostid, event_type, start_clock, end_clock, details)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        [
                            (ev.hostid, ev.event_type, ev.start_clock, ev.end_clock, ev.details)
                            for ev in series.events
                        ],
                    )
                    total_events += len(series.events)

        conn.executescript(
            """
            PRAGMA locking_mode = NORMAL;
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            """
        )
    finally:
        conn.close()

    elapsed = time.perf_counter() - t0
    return SimulationSummary(
        db_path=db_path,
        num_hosts=len(hosts),
        num_items=len(items),
        start_clock=int(clocks[0]),
        end_clock=int(clocks[-1]),
        history_float_rows=total_float_rows,
        history_uint_rows=total_uint_rows,
        event_rows=total_events,
        elapsed_seconds=round(elapsed, 3),
    )


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"Simulation database not found: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def get_db_stats(conn: sqlite3.Connection) -> dict[str, Any]:
    hosts_cnt = conn.execute("SELECT COUNT(*) FROM hosts").fetchone()[0]
    items_cnt = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    uint_cnt = conn.execute("SELECT COUNT(*) FROM history_uint").fetchone()[0]
    float_cnt = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
    min_max = conn.execute("SELECT MIN(clock), MAX(clock) FROM history_uint").fetchone()
    events_rows = conn.execute(
        "SELECT event_type, COUNT(*) AS cnt FROM sim_events GROUP BY event_type ORDER BY event_type"
    ).fetchall()
    return {
        "hosts": int(hosts_cnt),
        "items": int(items_cnt),
        "history_uint_rows": int(uint_cnt),
        "history_float_rows": int(float_cnt),
        "min_clock": int(min_max[0]) if min_max[0] is not None else None,
        "max_clock": int(min_max[1]) if min_max[1] is not None else None,
        "events_by_type": {str(r["event_type"]): int(r["cnt"]) for r in events_rows},
    }


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, (str, int)):
        return [str(val)]
    if isinstance(val, Iterable):
        return [str(v) for v in val if v is not None]
    return [str(val)]


def _is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes")
    return bool(val)


def _select_fields(output_param: Any, allowed: tuple[str, ...]) -> list[str]:
    if output_param is None or output_param == "extend":
        return list(allowed)
    requested = _as_str_list(output_param)
    valid = [f for f in requested if f in allowed]
    return valid if valid else list(allowed)


def _like_pattern(raw: str, wildcards_enabled: bool) -> str:
    escaped = raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    if wildcards_enabled:
        return escaped.replace("*", "%").replace("?", "_")
    return f"%{escaped}%"


def _build_order_limit(
    params: dict[str, Any],
    allowed_sort: dict[str, str],
    default_order_sql: str = "",
) -> tuple[str, list[Any]]:
    sql_parts: list[str] = []
    bind: list[Any] = []

    sortfields = _as_str_list(params.get("sortfield"))
    sortorders = _as_str_list(params.get("sortorder"))
    order_clauses: list[str] = []
    for idx, sf in enumerate(sortfields):
        col = allowed_sort.get(sf)
        if col:
            direction = "ASC"
            if idx < len(sortorders) and sortorders[idx].upper() == "DESC":
                direction = "DESC"
            elif idx >= len(sortorders) and sortorders and sortorders[0].upper() == "DESC":
                direction = "DESC"
            order_clauses.append(f"{col} {direction}")

    if order_clauses:
        sql_parts.append("ORDER BY " + ", ".join(order_clauses))
    elif default_order_sql:
        sql_parts.append(default_order_sql)

    if params.get("limit") is not None:
        limit_val = int(params["limit"])
        if limit_val < 0:
            raise ValueError("limit must be non-negative")
        sql_parts.append("LIMIT ?")
        bind.append(limit_val)

    return (" " + " ".join(sql_parts)) if sql_parts else "", bind


def query_hosts(conn: sqlite3.Connection, params: dict[str, Any]) -> list[dict[str, Any]] | str:
    where: list[str] = []
    bind: list[Any] = []

    hostids = [int(x) for x in _as_str_list(params.get("hostids"))]
    if hostids:
        placeholders = ",".join("?" for _ in hostids)
        where.append(f"h.hostid IN ({placeholders})")
        bind.extend(hostids)

    groupids = [int(x) for x in _as_str_list(params.get("groupids"))]
    if groupids:
        placeholders = ",".join("?" for _ in groupids)
        where.append(
            f"h.hostid IN (SELECT hostid FROM hosts_groups WHERE groupid IN ({placeholders}))"
        )
        bind.extend(groupids)

    if _is_truthy(params.get("monitored_hosts")):
        where.append("h.status = 0")

    flt = params.get("filter")
    if isinstance(flt, dict):
        filter_cols = {"hostid": "h.hostid", "host": "h.host", "name": "h.name", "status": "h.status"}
        for key, col in filter_cols.items():
            vals = _as_str_list(flt.get(key))
            if vals:
                placeholders = ",".join("?" for _ in vals)
                where.append(f"{col} IN ({placeholders})")
                if key in ("hostid", "status"):
                    bind.extend(int(v) for v in vals)
                else:
                    bind.extend(vals)

    srch = params.get("search")
    if isinstance(srch, dict):
        wildcards = _is_truthy(params.get("searchWildcardsEnabled"))
        by_any = _is_truthy(params.get("searchByAny"))
        search_clauses: list[str] = []
        search_cols = {"host": "h.host", "name": "h.name", "description": "h.description"}
        for key, col in search_cols.items():
            vals = _as_str_list(srch.get(key))
            for val in vals:
                search_clauses.append(f"{col} LIKE ? ESCAPE '\\'")
                bind.append(_like_pattern(val, wildcards))
        if search_clauses:
            joiner = " OR " if by_any else " AND "
            where.append("(" + joiner.join(search_clauses) + ")")

    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    if _is_truthy(params.get("countOutput")):
        cnt = conn.execute(f"SELECT COUNT(*) FROM hosts h{where_sql}", bind).fetchone()[0]
        return str(int(cnt))

    order_limit_sql, tail_bind = _build_order_limit(
        params,
        allowed_sort={"hostid": "h.hostid", "host": "h.host", "name": "h.name", "status": "h.status"},
        default_order_sql="ORDER BY h.hostid ASC",
    )
    rows = conn.execute(
        f"SELECT h.hostid, h.host, h.name, h.status, h.description FROM hosts h{where_sql}{order_limit_sql}",
        bind + tail_bind,
    ).fetchall()

    out_fields = _select_fields(params.get("output"), HOST_DEFAULT_FIELDS)
    select_items = params.get("selectItems")
    select_groups = params.get("selectHostGroups", params.get("selectGroups"))

    items_by_host: dict[int, list[dict[str, str]]] = {}
    if select_items is not None and rows:
        found_hostids = [int(r["hostid"]) for r in rows]
        ph = ",".join("?" for _ in found_hostids)
        it_rows = conn.execute(
            f"""
            SELECT itemid, hostid, name, key_, value_type, units, delay, status, state, lastvalue, lastclock
            FROM items WHERE hostid IN ({ph}) ORDER BY itemid ASC
            """,
            found_hostids,
        ).fetchall()
        it_fields = (
            list(ITEM_DEFAULT_FIELDS)
            if select_items == "extend"
            else _select_fields(select_items, ITEM_DEFAULT_FIELDS)
        )
        for ir in it_rows:
            hid = int(ir["hostid"])
            items_by_host.setdefault(hid, []).append({f: str(ir[f]) for f in it_fields})

    groups_by_host: dict[int, list[dict[str, str]]] = {}
    if select_groups is not None and rows:
        found_hostids = [int(r["hostid"]) for r in rows]
        ph = ",".join("?" for _ in found_hostids)
        gr_rows = conn.execute(
            f"""
            SELECT hg.hostid, g.groupid, g.name
            FROM hosts_groups hg
            JOIN host_groups g ON g.groupid = hg.groupid
            WHERE hg.hostid IN ({ph})
            """,
            found_hostids,
        ).fetchall()
        gr_fields = _select_fields(select_groups, ("groupid", "name"))
        for gr in gr_rows:
            hid = int(gr["hostid"])
            groups_by_host.setdefault(hid, []).append({f: str(gr[f]) for f in gr_fields})

    result: list[dict[str, Any]] = []
    for r in rows:
        hid = int(r["hostid"])
        obj: dict[str, Any] = {f: str(r[f]) for f in out_fields}
        if select_items == "count":
            obj["items"] = str(len(items_by_host.get(hid, [])))
        elif select_items is not None:
            obj["items"] = items_by_host.get(hid, [])
        if select_groups is not None:
            group_key = "hostgroups" if "selectHostGroups" in params else "groups"
            obj[group_key] = groups_by_host.get(hid, [])
        result.append(obj)
    return result


def query_items(conn: sqlite3.Connection, params: dict[str, Any]) -> list[dict[str, Any]] | str:
    where: list[str] = []
    bind: list[Any] = []
    need_host_join = False

    itemids = [int(x) for x in _as_str_list(params.get("itemids"))]
    if itemids:
        ph = ",".join("?" for _ in itemids)
        where.append(f"i.itemid IN ({ph})")
        bind.extend(itemids)

    hostids = [int(x) for x in _as_str_list(params.get("hostids"))]
    if hostids:
        ph = ",".join("?" for _ in hostids)
        where.append(f"i.hostid IN ({ph})")
        bind.extend(hostids)

    host_names = _as_str_list(params.get("host"))
    if host_names:
        need_host_join = True
        ph = ",".join("?" for _ in host_names)
        where.append(f"h.host IN ({ph})")
        bind.extend(host_names)

    groupids = [int(x) for x in _as_str_list(params.get("groupids"))]
    if groupids:
        ph = ",".join("?" for _ in groupids)
        where.append(f"i.hostid IN (SELECT hostid FROM hosts_groups WHERE groupid IN ({ph}))")
        bind.extend(groupids)

    if _is_truthy(params.get("monitored")):
        need_host_join = True
        where.append("i.status = 0 AND h.status = 0")

    flt = params.get("filter")
    if isinstance(flt, dict):
        filter_cols = {
            "itemid": ("i.itemid", True),
            "hostid": ("i.hostid", True),
            "name": ("i.name", False),
            "key_": ("i.key_", False),
            "value_type": ("i.value_type", True),
            "units": ("i.units", False),
            "delay": ("i.delay", False),
            "status": ("i.status", True),
            "state": ("i.state", True),
            "host": ("h.host", False),
        }
        for key, (col, is_int) in filter_cols.items():
            vals = _as_str_list(flt.get(key))
            if vals:
                if key == "host":
                    need_host_join = True
                ph = ",".join("?" for _ in vals)
                where.append(f"{col} IN ({ph})")
                bind.extend([int(v) for v in vals] if is_int else vals)

    srch = params.get("search")
    if isinstance(srch, dict):
        wildcards = _is_truthy(params.get("searchWildcardsEnabled"))
        by_any = _is_truthy(params.get("searchByAny"))
        search_clauses: list[str] = []
        search_cols = {"key_": "i.key_", "name": "i.name", "units": "i.units"}
        for key, col in search_cols.items():
            for val in _as_str_list(srch.get(key)):
                search_clauses.append(f"{col} LIKE ? ESCAPE '\\'")
                bind.append(_like_pattern(val, wildcards))
        if search_clauses:
            joiner = " OR " if by_any else " AND "
            where.append("(" + joiner.join(search_clauses) + ")")

    join_sql = " JOIN hosts h ON h.hostid = i.hostid" if need_host_join else ""
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    if _is_truthy(params.get("countOutput")):
        cnt = conn.execute(f"SELECT COUNT(*) FROM items i{join_sql}{where_sql}", bind).fetchone()[0]
        return str(int(cnt))

    order_limit_sql, tail_bind = _build_order_limit(
        params,
        allowed_sort={
            "itemid": "i.itemid",
            "hostid": "i.hostid",
            "name": "i.name",
            "key_": "i.key_",
            "status": "i.status",
        },
        default_order_sql="ORDER BY i.itemid ASC",
    )
    rows = conn.execute(
        f"""
        SELECT i.itemid, i.hostid, i.name, i.key_, i.value_type, i.units,
               i.delay, i.status, i.state, i.lastvalue, i.lastclock
        FROM items i{join_sql}{where_sql}{order_limit_sql}
        """,
        bind + tail_bind,
    ).fetchall()

    out_fields = _select_fields(params.get("output"), ITEM_DEFAULT_FIELDS)
    select_hosts = params.get("selectHosts")
    hosts_by_id: dict[int, dict[str, str]] = {}
    if select_hosts is not None and rows:
        hids = sorted({int(r["hostid"]) for r in rows})
        ph = ",".join("?" for _ in hids)
        h_rows = conn.execute(
            f"SELECT hostid, host, name, status, description FROM hosts WHERE hostid IN ({ph})",
            hids,
        ).fetchall()
        h_fields = _select_fields(select_hosts, HOST_DEFAULT_FIELDS)
        for hr in h_rows:
            hosts_by_id[int(hr["hostid"])] = {f: str(hr[f]) for f in h_fields}

    result: list[dict[str, Any]] = []
    for r in rows:
        obj: dict[str, Any] = {f: str(r[f]) for f in out_fields}
        if select_hosts is not None:
            hid = int(r["hostid"])
            obj["hosts"] = [hosts_by_id[hid]] if hid in hosts_by_id else []
        result.append(obj)
    return result


def query_history(conn: sqlite3.Connection, params: dict[str, Any]) -> list[dict[str, Any]] | str:
    raw_history = params.get("history", 3)
    history_type = int(raw_history)
    if history_type not in (0, 1, 2, 3, 4):
        raise ValueError(f"Unsupported Zabbix history value type: {raw_history}")

    # Nosso simulador possui itens float (0) e unsigned int (3); tipos texto/log retornam vazio como no Zabbix
    if history_type in (1, 2, 4):
        return "0" if _is_truthy(params.get("countOutput")) else []

    table = "history_uint" if history_type == 3 else "history"
    is_float = history_type == 0

    itemids_set: set[int] | None = None
    raw_itemids = _as_str_list(params.get("itemids"))
    if raw_itemids:
        itemids_set = {int(x) for x in raw_itemids}

    raw_hostids = _as_str_list(params.get("hostids"))
    if raw_hostids:
        hids = [int(x) for x in raw_hostids]
        ph = ",".join("?" for _ in hids)
        host_item_rows = conn.execute(
            f"SELECT itemid FROM items WHERE hostid IN ({ph}) AND value_type = ?",
            hids + [history_type],
        ).fetchall()
        host_itemids = {int(r["itemid"]) for r in host_item_rows}
        itemids_set = host_itemids if itemids_set is None else (itemids_set & host_itemids)

    if itemids_set is not None and len(itemids_set) == 0:
        return "0" if _is_truthy(params.get("countOutput")) else []

    where: list[str] = []
    bind: list[Any] = []

    if itemids_set is not None:
        sorted_ids = sorted(itemids_set)
        ph = ",".join("?" for _ in sorted_ids)
        where.append(f"itemid IN ({ph})")
        bind.extend(sorted_ids)

    if params.get("time_from") is not None:
        where.append("clock >= ?")
        bind.append(int(params["time_from"]))

    if params.get("time_till") is not None:
        where.append("clock <= ?")
        bind.append(int(params["time_till"]))

    where_sql = (" WHERE " + " AND ".join(where)) if where else ""

    if _is_truthy(params.get("countOutput")):
        cnt = conn.execute(f"SELECT COUNT(*) FROM {table}{where_sql}", bind).fetchone()[0]
        return str(int(cnt))

    order_limit_sql, tail_bind = _build_order_limit(
        params,
        allowed_sort={"itemid": "itemid", "clock": "clock"},
        default_order_sql="ORDER BY itemid ASC, clock ASC",
    )

    out_fields = _select_fields(params.get("output"), HISTORY_DEFAULT_FIELDS)
    select_cols = ", ".join(out_fields)

    cur = conn.execute(
        f"SELECT {select_cols} FROM {table}{where_sql}{order_limit_sql}",
        bind + tail_bind,
    )

    result: list[dict[str, str]] = []
    for row in cur:
        entry: dict[str, str] = {}
        for f in out_fields:
            if f == "value":
                entry["value"] = _format_float(row["value"]) if is_float else str(int(row["value"]))
            else:
                entry[f] = str(int(row[f]))
        result.append(entry)
    return result
