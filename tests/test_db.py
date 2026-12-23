from __future__ import annotations

from pathlib import Path

from zabbix_vsat_sim.db import (
    build_simulation_database,
    connect_readonly,
    get_db_stats,
    query_history,
    query_hosts,
    query_items,
)


def test_build_and_query_sqlite_schema(tmp_path: Path):
    db_file = tmp_path / "zabbix_test.db"
    summary = build_simulation_database(
        db_path=db_file, num_hosts=12, days=2, seed=42, end_clock=1766448000
    )
    assert db_file.exists()
    assert summary.num_hosts == 12
    assert summary.num_items == 36
    assert summary.history_float_rows == 2 * summary.history_uint_rows
    assert 0 < summary.history_uint_rows < 12 * 2880

    conn = connect_readonly(db_file)
    try:
        stats = get_db_stats(conn)
        assert stats["hosts"] == 12

        hosts = query_hosts(
            conn,
            {
                "search": {"host": "CLB_SUB_*_VST"},
                "searchWildcardsEnabled": True,
                "selectItems": ["itemid", "key_"],
            },
        )
        assert len(hosts) == 12
        assert isinstance(hosts[0]["hostid"], str)
        assert len(hosts[0]["items"]) == 3

        sec_items = query_items(
            conn,
            {"hostids": hosts[0]["hostid"], "filter": {"key_": "icmppingsec"}},
        )
        assert len(sec_items) == 1
        sec_itemid = sec_items[0]["itemid"]
        assert sec_items[0]["value_type"] == "0"
        assert sec_items[0]["units"] == "ms"

        # Default history=3 against float itemid returns empty list (Zabbix fidelity)
        assert query_history(conn, {"itemids": sec_itemid, "limit": 5}) == []

        # history=0 returns string-formatted millisecond rows; unbounded when limit omitted
        all_12h_rows = query_history(
            conn,
            {
                "history": 0,
                "itemids": [sec_itemid],
                "time_from": 1766448000 - 12 * 3600,
                "time_till": 1766448000,
                "sortfield": "clock",
                "sortorder": "ASC",
            },
        )
        assert len(all_12h_rows) > 500

        rows = query_history(
            conn,
            {
                "history": 0,
                "itemids": [sec_itemid],
                "time_from": 1766448000 - 3600,
                "time_till": 1766448000,
                "sortfield": "clock",
                "sortorder": "ASC",
                "limit": 10,
            },
        )
        assert 1 <= len(rows) <= 10
        assert all(isinstance(r[k], str) for r in rows for k in ("itemid", "clock", "value", "ns"))
        clocks = [int(r["clock"]) for r in rows]
        assert clocks == sorted(clocks)
    finally:
        conn.close()
