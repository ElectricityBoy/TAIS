from __future__ import annotations

import re
from collections import Counter

from zabbix_vsat_sim.catalog import build_inventory


def test_inventory_counts_and_naming_rules():
    hosts, items = build_inventory(num_hosts=200, seed=42)
    assert len(hosts) == 200
    assert len(items) == 600
    assert len({h.host for h in hosts}) == 200
    assert len({h.hostid for h in hosts}) == 200

    counts_by_sigla = Counter(h.sigla for h in hosts)
    assert any(c == 1 for c in counts_by_sigla.values()), "Must include singleton siglas"
    assert any(c >= 3 for c in counts_by_sigla.values()), "Must include multi-host siglas"

    for h in hosts:
        if counts_by_sigla[h.sigla] == 1:
            assert h.host == f"CLB_SUB_{h.sigla}_VST"
        else:
            assert re.fullmatch(rf"CLB_SUB_{h.sigla}\d{{2}}_VST", h.host)
        assert 500.0 <= h.base_latency_ms <= 750.0
        assert 6.0 <= h.noise_std_ms <= 28.0


def test_items_structure_and_determinism():
    hosts_a, items_a = build_inventory(num_hosts=200, seed=99)
    hosts_b, items_b = build_inventory(num_hosts=200, seed=99)
    assert hosts_a == hosts_b
    assert items_a == items_b

    by_host = {}
    for item in items_a:
        by_host.setdefault(item.hostid, {})[item.key_] = item

    for h in hosts_a:
        host_items = by_host[h.hostid]
        assert set(host_items.keys()) == {"icmpping", "icmppingsec", "icmppingloss"}
        assert host_items["icmpping"].value_type == 3
        assert host_items["icmppingsec"].value_type == 0
        assert host_items["icmppingsec"].units == "ms"
        assert host_items["icmppingloss"].value_type == 0
        assert host_items["icmppingloss"].units == "%"
