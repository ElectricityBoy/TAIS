# Zabbix VSAT Simulator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a lightweight Python simulator that generates 7 days of 1-minute realistic ICMP telemetry (`icmpping`, `icmppingsec` in ms, `icmppingloss`) for 200 VSAT hosts (`CLB_SUB_{SIGLA}_VST`) in an indexed SQLite database and serves it through a Zabbix 6.x/7.x compatible JSON-RPC 2.0 FastAPI mock.

**Architecture:** Host-by-host vectorized NumPy generation streams 1-minute series (including host-specific baselines, AR(1) jitter, 15–45 min rain-fade ramps prior to outages, abrupt outages, and omitted timestamps for random/maintenance gaps) into SQLite `WITHOUT ROWID` tables (`history` and `history_uint`) keeping RAM below 100 MB. A FastAPI JSON-RPC 2.0 layer queries SQLite by `(itemid, clock)` and serializes responses as strings matching real Zabbix API behavior.

**Tech Stack:** Python 3.9+, `sqlite3` (stdlib), `numpy`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-22-zabbix-vsat-simulator-design.md`

## Global Constraints

- Python floor: `>=3.9` (every module must start with `from __future__ import annotations`; avoid Python 3.10+ runtime-only syntax such as `match/case` or `dataclass(slots=True)`).
- Runtime dependencies limited to prebuilt wheel packages: `numpy`, `fastapi`, `uvicorn`, `pydantic` (plus `pytest` and `httpx` for testing/examples) and stdlib `sqlite3`.
- Host naming: `CLB_SUB_{SIGLA}_VST` for 200 hosts; singleton siglas have no numeric suffix (`CLB_SUB_BVB_VST`), siglas with 2+ hosts are all zero-padded starting at `01` (`CLB_SUB_SSA01_VST`, `CLB_SUB_SSA02_VST`).
- Metrics (1-minute interval, 7 days = 10,080 slots): `icmpping` (`value_type=3`, `1` or `0`), `icmppingsec` (`value_type=0`, direct scale in `ms`, per-host baseline in `[500.0, 750.0]`, `0.0` when `icmpping=0`), `icmppingloss` (`value_type=0`, `%` in `[0.0, 100.0]`, `100.0` when `icmpping=0`).
- Collection gaps (random poller drops and maintenance windows) omit rows completely from `history` and `history_uint` — never fill missing timestamps with `0`.
- All scalar fields returned by Zabbix JSON-RPC methods (`hostid`, `itemid`, `groupid`, `clock`, `value`, `ns`, `status`, `value_type`) must be serialized as JSON strings (`str`).
- Workstation friendliness: host-by-host streaming inserts so peak generation RAM stays `< 100 MB` and full 200-host × 7-day generation finishes in `< 25s` on a regular desktop/laptop.

## Review Focus

1. **Scalar vs list ID inputs in JSON-RPC (`hostids: "10101"` vs `["10101"]`):** Real Zabbix extractors pass single strings or ints as well as lists for `hostids`, `itemids`, `groupids`, and `sortfield`; treating a string as a sequence of characters silently breaks queries. *(Tested in Task 4)*
2. **`apiinfo.version` with `"params": []` and no token:** Libraries like `pyzabbix` and `zabbix_utils` call `apiinfo.version` sending `"params": []` (empty list instead of dict) and `auth: null` or omitted before login. *(Tested in Task 4)*
3. **`history.get` default `history=3` vs `history=0` and string numeric params:** Omitting `history` must query `history_uint` (`3`) just like real Zabbix (returning empty for float `itemids`), while `time_from`, `time_till`, `history`, and `limit` passed as strings (`"0"`, `"1765843200"`, `"100"`) must be coerced cleanly. *(Tested in Task 4)*
4. **Cross-metric invariants during outages and collection gaps:** Every omitted timestamp must be absent across all 3 items of that host, and every recorded timestamp must satisfy `(icmpping == 0) <=> (icmppingsec == 0.0 and icmppingloss == 100.0)`. *(Tested in Task 2)*
5. **Missing SQLite database when starting FastAPI:** Calling JSON-RPC methods when `ZABBIX_SIM_DB_PATH` does not exist yet must return a clean JSON-RPC `-32500` error explaining how to generate the database, rather than an unhandled HTTP 500 traceback. *(Tested in Task 4)*

---

### Task 1: Project Scaffolding, Configuration & VSAT Host Inventory

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/zabbix_vsat_sim/__init__.py`
- Create: `src/zabbix_vsat_sim/config.py`
- Create: `src/zabbix_vsat_sim/catalog.py`
- Test: `tests/test_catalog.py`

**Interfaces:**
- Produces:
  - `src/zabbix_vsat_sim/config.py`: `SimConfig` dataclass (`db_path: Path`, `api_user: str`, `api_password: str`, `api_version: str = "7.0.0"`, `host: str = "127.0.0.1"`, `port: int = 8000`) and `load_config() -> SimConfig` reading `ZABBIX_SIM_DB_PATH` (default `Path("data/zabbix_sim.db")`), `ZABBIX_SIM_USER` (default `"Admin"`), `ZABBIX_SIM_PASSWORD` (default `"zabbix"`).
  - `src/zabbix_vsat_sim/catalog.py`:
    - `Locality` dataclass (`sigla: str`, `city: str`, `region: str`, `weight: float`, `climate_factor: float`)
    - `HostSpec` dataclass (`hostid: int`, `host: str`, `name: str`, `sigla: str`, `city: str`, `region: str`, `climate_factor: float`, `base_latency_ms: float`, `noise_std_ms: float`, `ar_phi: float`, `diurnal_amp_ms: float`)
    - `ItemSpec` dataclass (`itemid: int`, `hostid: int`, `name: str`, `key_: str`, `value_type: int`, `units: str`, `delay: str`)
    - `HOST_GROUP_ID: int = 50`, `HOST_GROUP_NAME: str = "VSAT / Telecom"`
    - `build_inventory(num_hosts: int = 200, seed: int = 42) -> tuple[list[HostSpec], list[ItemSpec]]`

- [ ] **Step 1: Initialize repository scaffolding and install editable package**

Create `.gitignore` (ignoring `data/*.db*`, `__pycache__/`, `.pytest_cache/`, `*.egg-info/`, `.venv/`), `pyproject.toml` (`setuptools` build backend, `requires-python = ">=3.9"`, dependencies `numpy>=1.21`, `fastapi>=0.100`, `uvicorn>=0.22`, `pydantic>=1.10`, optional `dev = ["pytest>=7.0", "httpx>=0.24"]`, console script `zabbix-vsat-sim = "zabbix_vsat_sim.cli:main"`, and `[tool.pytest.ini_options] pythonpath = [".", "src"]`), and `src/zabbix_vsat_sim/__init__.py`. Initialize `git init` if `.git` is absent and install dependencies (`pip install -e ".[dev]"`).

- [ ] **Step 2: Write failing tests for host naming rules, baselines, and items in `tests/test_catalog.py`**

```python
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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_catalog.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 4: Implement `config.py` and `catalog.py`**

Implement `load_config()` in `src/zabbix_vsat_sim/config.py`. In `src/zabbix_vsat_sim/catalog.py`, define ~45 Brazilian localities across N, NE, CO, SE, S (with `climate_factor` higher in Amazon/North `1.35–1.6` and lower in semi-arid NE `0.65–0.85`). Allocate `num_hosts` across localities deterministically using `np.random.default_rng(seed)` so both singletons (count == 1 -> `CLB_SUB_{SIGLA}_VST`) and multi-terminal hubs (count >= 2 -> `CLB_SUB_{SIGLA}{idx:02d}_VST`, 1-based) always occur when `num_hosts >= 20`. Assign `hostid` starting at `10101` and `itemid` starting at `20001` (3 items per host with `delay="1m"`).

- [ ] **Step 5: Run test to verify it passes and commit**

Run: `pytest tests/test_catalog.py -v`
Expected: PASS

```bash
git add .gitignore pyproject.toml src/zabbix_vsat_sim/__init__.py src/zabbix_vsat_sim/config.py src/zabbix_vsat_sim/catalog.py tests/test_catalog.py
git commit -m "feat: add project config and 200-host VSAT inventory catalog"
```

---

### Task 2: Vectorized VSAT Time-Series & Event Generator

**Files:**
- Create: `src/zabbix_vsat_sim/generator.py`
- Test: `tests/test_generator.py`

**Interfaces:**
- Consumes: `HostSpec` from `zabbix_vsat_sim.catalog`
- Produces:
  - `SimEvent` dataclass (`hostid: int`, `event_type: str`, `start_clock: int`, `end_clock: int`, `details: str`) where `event_type` is one of `"rain_fade_degradation"`, `"rain_fade_outage"`, `"abrupt_outage"`, `"partial_rain_fade"`, `"maintenance_gap"`, `"random_gap"`.
  - `HostSeries` dataclass (`host: HostSpec`, `clocks: np.ndarray`, `ping: np.ndarray`, `sec_ms: np.ndarray`, `loss_pct: np.ndarray`, `events: list[SimEvent]`) — `clocks` and `ping` as `int64`, `sec_ms` and `loss_pct` as `float64`, already filtered with collection-gap timestamps removed.
  - `build_clock_grid(days: int = 7, end_clock: int | None = None) -> np.ndarray` (minute-aligned Unix timestamps, length `days * 1440`).
  - `plan_regional_maintenance(regions: list[str], clocks: np.ndarray, rng: np.random.Generator) -> dict[str, list[tuple[int, int]]]` (returns `(start_idx, end_idx)` index slices of 30–120 min maintenance windows per region).
  - `generate_host_series(host: HostSpec, base_clocks: np.ndarray, rng: np.random.Generator, maintenance_slices: list[tuple[int, int]] | None = None) -> HostSeries`.

- [ ] **Step 1: Write failing tests for VSAT physics, rain-fade ramps, gaps, and invariants in `tests/test_generator.py`**

```python
from __future__ import annotations
import numpy as np
from zabbix_vsat_sim.catalog import build_inventory
from zabbix_vsat_sim.generator import (
    build_clock_grid,
    generate_host_series,
    plan_regional_maintenance,
)


def test_outage_invariants_and_aligned_collection_gaps():
    hosts, _ = build_inventory(num_hosts=30, seed=42)
    clocks = build_clock_grid(days=7, end_clock=1766448000)
    assert len(clocks) == 10080
    assert np.all(np.diff(clocks) == 60)

    rng = np.random.default_rng(42)
    maint = plan_regional_maintenance([h.region for h in hosts], clocks, rng)

    saw_rain_fade_outage = False
    saw_abrupt_outage = False
    saw_gap = False

    for h in hosts:
        series = generate_host_series(h, clocks, rng, maint[h.region])
        # Gaps must strictly reduce total samples below 10080 (omitted, not zeroed)
        if len(series.clocks) < len(clocks):
            saw_gap = True
        assert len(series.clocks) == len(series.ping) == len(series.sec_ms) == len(series.loss_pct)
        assert np.all(np.diff(series.clocks) >= 60)

        # Strict Zabbix ICMP invariants
        offline = series.ping == 0
        online = series.ping == 1
        assert np.all((series.ping == 0) | (series.ping == 1))
        assert np.all(series.sec_ms[offline] == 0.0)
        assert np.all(series.loss_pct[offline] == 100.0)
        assert np.all(series.sec_ms[online] >= 450.0)
        assert np.all((series.loss_pct[online] >= 0.0) & (series.loss_pct[online] < 100.0))

        event_types = {e.event_type for e in series.events}
        if "rain_fade_outage" in event_types:
            saw_rain_fade_outage = True
        if "abrupt_outage" in event_types:
            saw_abrupt_outage = True

    assert saw_gap and saw_rain_fade_outage and saw_abrupt_outage


def test_rain_fade_precedes_outage_by_15_to_45_minutes():
    hosts, _ = build_inventory(num_hosts=25, seed=7)
    clocks = build_clock_grid(days=7, end_clock=1766448000)
    rng = np.random.default_rng(7)

    checked_ramps = 0
    for h in hosts:
        # Pass empty maintenance slices so pre-outage ramp timestamps aren't masked out
        series = generate_host_series(h, clocks, rng, maintenance_slices=[])
        degs = [e for e in series.events if e.event_type == "rain_fade_degradation"]
        outs = [e for e in series.events if e.event_type == "rain_fade_outage"]
        assert len(degs) == len(outs)

        clock_to_idx = {int(c): i for i, c in enumerate(series.clocks)}
        for deg, out in zip(degs, outs):
            duration_min = (deg.end_clock - deg.start_clock) // 60 + 1
            assert 15 <= duration_min <= 45
            assert out.start_clock == deg.end_clock + 60

            ramp_idxs = [
                clock_to_idx[c]
                for c in range(deg.start_clock, deg.end_clock + 1, 60)
                if c in clock_to_idx
            ]
            if len(ramp_idxs) >= 12:
                first_half_sec = np.mean(series.sec_ms[ramp_idxs[: len(ramp_idxs) // 2]])
                second_half_sec = np.mean(series.sec_ms[ramp_idxs[len(ramp_idxs) // 2 :]])
                second_half_loss = np.mean(series.loss_pct[ramp_idxs[len(ramp_idxs) // 2 :]])
                assert second_half_sec > first_half_sec > h.base_latency_ms
                assert second_half_loss >= 15.0
                checked_ramps += 1

    assert checked_ramps >= 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_generator.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/zabbix_vsat_sim/generator.py`**

Implement vectorized single-host generation:
1. Base signal: `base_latency_ms` + diurnal sinusoid (`diurnal_amp_ms * sin(...)`) + stationary AR(1) noise (`e[t] = phi * e[t-1] + sqrt(1 - phi**2) * noise_std * z[t]`), clamped `>= 460.0` ms; baseline packet loss `0.0%` with `< 0.4%` random micro-loss spikes (`5.0%–25.0%` accompanied by `+20..60 ms` jitter).
2. Non-overlapping event scheduler using an occupancy boolean mask over `[0, T)`:
   - Schedule `1..5` outages scaled by `host.climate_factor`; with probability `~0.65` create a **rain-fade outage** (`15..45` min convex ramp $u^\gamma$ with $\gamma \in [1.4, 2.1]$ raising latency by `+180..550 ms` and loss to `60..95%`, recording `"rain_fade_degradation"`, immediately followed by `5..90` min `"rain_fade_outage"` with `ping=0, sec=0.0, loss=100.0`, plus `3..10` min recovery taper); otherwise create an **abrupt outage** (`10..120` min `"abrupt_outage"` with `ping=0, sec=0.0, loss=100.0`, no pre-ramp).
   - Schedule `1..3` `"partial_rain_fade"` windows (`15..45` min bell/ramp up & down, `+90..240 ms`, loss `10..55%`, `ping=1`).
3. Collection gaps mask (`keep_mask = np.ones(T, dtype=bool)`): mark regional `maintenance_slices` (`"maintenance_gap"`) and `2..5` random host poller gaps of `2..20` min (`"random_gap"`) as `False`, then slice `clocks[keep_mask]`, `ping[keep_mask]`, `np.round(sec_ms[keep_mask], 4)`, `np.round(loss_pct[keep_mask], 2)`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_generator.py -v`
Expected: PASS

```bash
git add src/zabbix_vsat_sim/generator.py tests/test_generator.py
git commit -m "feat: implement realistic VSAT telemetry and rain-fade generator"
```

---

### Task 3: Indexed SQLite Storage Layer & Streaming Pipeline

**Files:**
- Create: `src/zabbix_vsat_sim/db.py`
- Test: `tests/test_db.py`

**Interfaces:**
- Consumes: `build_inventory`, `HOST_GROUP_ID`, `HOST_GROUP_NAME` from `catalog.py`; `build_clock_grid`, `plan_regional_maintenance`, `generate_host_series` from `generator.py`
- Produces:
  - `SimulationSummary` dataclass (`db_path: Path`, `num_hosts: int`, `num_items: int`, `start_clock: int`, `end_clock: int`, `history_float_rows: int`, `history_uint_rows: int`, `event_rows: int`, `elapsed_seconds: float`)
  - `build_simulation_database(db_path: Path, num_hosts: int = 200, days: int = 7, seed: int = 42, end_clock: int | None = None, overwrite: bool = True) -> SimulationSummary`
  - `connect_readonly(db_path: Path) -> sqlite3.Connection` (raises `FileNotFoundError` if `db_path` does not exist)
  - `get_db_stats(conn: sqlite3.Connection) -> dict[str, Any]`
  - `query_hosts(conn: sqlite3.Connection, params: dict[str, Any]) -> list[dict[str, Any]] | str`
  - `query_items(conn: sqlite3.Connection, params: dict[str, Any]) -> list[dict[str, Any]] | str`
  - `query_history(conn: sqlite3.Connection, params: dict[str, Any]) -> list[dict[str, Any]] | str`

- [ ] **Step 1: Write failing tests for SQLite build, Zabbix query filters, and string serialization in `tests/test_db.py`**

```python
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
    # Collection gaps must leave total rows strictly below 12 * 2880
    assert 0 < summary.history_uint_rows < 12 * 2880

    conn = connect_readonly(db_file)
    try:
        stats = get_db_stats(conn)
        assert stats["hosts"] == 12

        hosts = query_hosts(
            conn,
            {"search": {"host": "CLB_SUB_*_VST"}, "searchWildcardsEnabled": True, "selectItems": ["itemid", "key_"]},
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

        # history=0 returns string-formatted millisecond rows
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_db.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/zabbix_vsat_sim/db.py`**

Implement:
- Schema DDL with `WITHOUT ROWID` on `history (itemid, clock)` and `history_uint (itemid, clock)`, plus `PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA temp_store=MEMORY;` during bulk build.
- Host-by-host streaming insert in `build_simulation_database` (generate one host's NumPy arrays, assign deterministic `ns` nanoseconds in `[10_000_000, 999_999_999]`, `executemany` into `history_uint` and `history`, update `items.lastvalue` / `items.lastclock` from the last available sample, discard arrays before next host).
- Zabbix-compatible normalization helper `_as_str_list(val)` so scalar `"20001"` / `20001` and list `["20001"]` work identically across `hostids`, `itemids`, `groupids`, `sortfield`, and `filter` values.
- Support `output` (`"extend"` or field list), `countOutput` (returning `str(count)`), `filter`, `search` (with `*` wildcard support when `searchWildcardsEnabled` is truthy, substring `LIKE` otherwise), `selectItems` / `selectHostGroups` / `selectGroups` on `query_hosts`, `selectHosts` on `query_items`, and `history` (`3` default -> `history_uint`, `0` -> `history`), `time_from`, `time_till`, `hostids`, `itemids`, `sortfield`, `sortorder`, `limit` on `query_history`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_db.py -v`
Expected: PASS

```bash
git add src/zabbix_vsat_sim/db.py tests/test_db.py
git commit -m "feat: add indexed SQLite storage and Zabbix query layer"
```

---

### Task 4: FastAPI Zabbix JSON-RPC 2.0 Mock Server

**Files:**
- Create: `src/zabbix_vsat_sim/api/__init__.py`
- Create: `src/zabbix_vsat_sim/api/schemas.py`
- Create: `src/zabbix_vsat_sim/api/auth.py`
- Create: `src/zabbix_vsat_sim/api/methods.py`
- Create: `src/zabbix_vsat_sim/api/app.py`
- Test: `tests/test_api_jsonrpc.py`

**Interfaces:**
- Consumes: `SimConfig`, `load_config` from `config.py`; `connect_readonly`, `get_db_stats`, `query_hosts`, `query_items`, `query_history` from `db.py`
- Produces:
  - `create_app(config: SimConfig | None = None) -> FastAPI` in `src/zabbix_vsat_sim/api/app.py`
  - `app = create_app()` module-level ASGI target for `uvicorn zabbix_vsat_sim.api.app:app`
  - Endpoints: `POST /api_jsonrpc.php`, `POST /zabbix/api_jsonrpc.php`, `GET /health`
  - JSON-RPC methods: `apiinfo.version`, `user.login`, `user.logout`, `host.get`, `item.get`, `history.get`

- [ ] **Step 1: Write failing tests covering JSON-RPC 6.x/7.x auth, all 4 required methods, and all Review Focus edge cases in `tests/test_api_jsonrpc.py`**

```python
from __future__ import annotations
from pathlib import Path
from fastapi.testclient import TestClient
from zabbix_vsat_sim.api.app import create_app
from zabbix_vsat_sim.config import SimConfig
from zabbix_vsat_sim.db import build_simulation_database


def _rpc(client: TestClient, method: str, params=None, auth=None, bearer: str | None = None, req_id: int = 1):
    payload = {"jsonrpc": "2.0", "method": method, "params": {} if params is None else params, "id": req_id}
    if auth is not None:
        payload["auth"] = auth
    headers = {"Authorization": f"Bearer {bearer}"} if bearer else {}
    return client.post("/api_jsonrpc.php", json=payload, headers=headers)


def test_apiinfo_version_accepts_empty_list_params_without_auth(tmp_path: Path):
    cfg = SimConfig(db_path=tmp_path / "sim.db", api_user="Admin", api_password="secret")
    build_simulation_database(cfg.db_path, num_hosts=5, days=1, seed=1)
    client = TestClient(create_app(cfg))

    resp = _rpc(client, "apiinfo.version", params=[])
    assert resp.status_code == 200
    assert resp.json() == {"jsonrpc": "2.0", "result": "7.0.0", "id": 1}


def test_dual_auth_6x_and_7x_and_full_extraction_flow(tmp_path: Path):
    cfg = SimConfig(db_path=tmp_path / "sim.db", api_user="Admin", api_password="secret")
    build_simulation_database(cfg.db_path, num_hosts=8, days=1, seed=10, end_clock=1766448000)
    client = TestClient(create_app(cfg))

    # Unauthorized call rejected
    unauth = _rpc(client, "host.get").json()
    assert "error" in unauth

    # Zabbix 7.x login (username + Bearer header) and Zabbix 6.x login (user + body auth)
    tok7 = _rpc(client, "user.login", {"username": "Admin", "password": "secret"}).json()["result"]
    tok6 = _rpc(client, "user.login", {"user": "Admin", "password": "secret"}).json()["result"]
    assert isinstance(tok7, str) and len(tok7) >= 16

    hosts = _rpc(client, "host.get", {"output": ["hostid", "host"]}, bearer=tok7).json()["result"]
    assert len(hosts) == 8

    # Scalar vs list IDs + alias route /zabbix/api_jsonrpc.php
    first_hostid = hosts[0]["hostid"]
    items = client.post(
        "/zabbix/api_jsonrpc.php",
        json={
            "jsonrpc": "2.0",
            "method": "item.get",
            "params": {"hostids": first_hostid, "output": ["itemid", "key_", "value_type"]},
            "auth": tok6,
            "id": 2,
        },
    ).json()["result"]
    assert {i["key_"] for i in items} == {"icmpping", "icmppingsec", "icmppingloss"}


def test_history_default_type_and_string_timestamps(tmp_path: Path):
    cfg = SimConfig(db_path=tmp_path / "sim.db", api_user="Admin", api_password="zabbix")
    build_simulation_database(cfg.db_path, num_hosts=4, days=1, seed=3, end_clock=1766448000)
    client = TestClient(create_app(cfg))
    token = _rpc(client, "user.login", {"username": "Admin", "password": "zabbix"}).json()["result"]

    items = _rpc(client, "item.get", {"output": ["itemid", "key_", "value_type"]}, bearer=token).json()["result"]
    ping_id = next(i["itemid"] for i in items if i["key_"] == "icmpping")
    sec_id = next(i["itemid"] for i in items if i["key_"] == "icmppingsec")

    # Omitted history defaults to 3 (uint): finds ping_id, ignores float sec_id
    uint_rows = _rpc(client, "history.get", {"itemids": ping_id, "limit": "5"}, bearer=token).json()["result"]
    assert len(uint_rows) == 5
    assert all(r["value"] in ("0", "1") for r in uint_rows)
    assert _rpc(client, "history.get", {"itemids": sec_id, "limit": 5}, bearer=token).json()["result"] == []

    # Explicit history="0" with string time_from/time_till returns ms floats as strings
    float_rows = _rpc(
        client,
        "history.get",
        {
            "history": "0",
            "itemids": [sec_id],
            "time_from": str(1766448000 - 1800),
            "time_till": str(1766448000),
        },
        bearer=token,
    ).json()["result"]
    assert len(float_rows) > 0
    assert all(isinstance(r["value"], str) for r in float_rows)


def test_missing_db_returns_structured_jsonrpc_error(tmp_path: Path):
    cfg = SimConfig(db_path=tmp_path / "does_not_exist.db", api_user="Admin", api_password="zabbix")
    client = TestClient(create_app(cfg))
    token = _rpc(client, "user.login", {"username": "Admin", "password": "zabbix"}).json()["result"]
    res = _rpc(client, "host.get", bearer=token).json()
    assert res["error"]["code"] == -32500
    assert "generate" in res["error"]["data"].lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api_jsonrpc.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `schemas.py`, `auth.py`, `methods.py`, and `app.py`**

- `schemas.py`: JSON-RPC error builder `jsonrpc_error(req_id, code: int, message: str, data: str) -> dict` and `ZabbixRpcError(Exception)` carrying `(code, message, data)`. Standard codes: `-32700` Parse error, `-32600` Invalid Request, `-32601` Method not found, `-32602` Invalid params, `-32500` Application/Auth error.
- `auth.py`: `TokenStore` holding active `secrets.token_hex(16)` tokens in memory, validating `username` or `user` + `password` against `SimConfig`, and extracting tokens from either `Authorization: Bearer <token>` header or JSON-RPC `"auth"` field.
- `methods.py`: Dispatch `apiinfo.version` (rejecting non-empty `auth` only if desired? No — allow `auth: None` or omitted, accept `params` as `{}` or `[]`, return `config.api_version`), `user.login`, `user.logout`, `host.get`, `item.get`, `history.get`. Catch `FileNotFoundError` on `connect_readonly(config.db_path)` and raise `ZabbixRpcError(-32500, "Application error.", f"Simulation database not found at {config.db_path}. Run 'zabbix-vsat-sim generate' first.")`.
- `app.py`: Register `POST /api_jsonrpc.php` and `POST /zabbix/api_jsonrpc.php` supporting single JSON object or batch JSON array payloads, plus `GET /health` returning `{"status": "ok", "db_exists": ..., "stats": ...}`.

- [ ] **Step 4: Run test to verify it passes and commit**

Run: `pytest tests/test_api_jsonrpc.py -v`
Expected: PASS

```bash
git add src/zabbix_vsat_sim/api/ tests/test_api_jsonrpc.py
git commit -m "feat: implement FastAPI Zabbix JSON-RPC 2.0 mock server"
```

---

### Task 5: CLI Entrypoints, Realistic Extraction Example & Full 200-Host Verification

**Files:**
- Create: `src/zabbix_vsat_sim/cli.py`
- Create: `src/zabbix_vsat_sim/__main__.py`
- Create: `examples/test_extraction.py`
- Create: `README.md`
- Test: `tests/test_cli_and_e2e.py`

**Interfaces:**
- Consumes: `build_simulation_database`, `connect_readonly`, `get_db_stats` from `db.py`; `create_app` from `api/app.py`; `load_config`, `SimConfig` from `config.py`
- Produces:
  - `main(argv: list[str] | None = None) -> int` in `src/zabbix_vsat_sim/cli.py` supporting:
    - `zabbix-vsat-sim generate [--db PATH] [--hosts 200] [--days 7] [--seed 42]`
    - `zabbix-vsat-sim serve [--db PATH] [--host 127.0.0.1] [--port 8000]`
    - `zabbix-vsat-sim inspect [--db PATH]` (prints host/item/history row counts, time range, and breakdown of `sim_events` by `event_type`)
  - `run_extraction_demo(api_url: str, username: str = "Admin", password: str = "zabbix", client: Any | None = None) -> dict[str, Any]` in `examples/test_extraction.py`

- [ ] **Step 1: Write failing end-to-end test including 200-host × 7-day generation benchmark in `tests/test_cli_and_e2e.py`**

```python
from __future__ import annotations
from pathlib import Path
from fastapi.testclient import TestClient
from zabbix_vsat_sim.api.app import create_app
from zabbix_vsat_sim.cli import main
from zabbix_vsat_sim.config import SimConfig
from examples.test_extraction import run_extraction_demo


def test_full_200_hosts_7_days_cli_and_extraction_demo(tmp_path: Path):
    db_path = tmp_path / "full_200.db"
    rc = main(["generate", "--db", str(db_path), "--hosts", "200", "--days", "7", "--seed", "42"])
    assert rc == 0
    assert db_path.exists()

    rc_inspect = main(["inspect", "--db", str(db_path)])
    assert rc_inspect == 0

    cfg = SimConfig(db_path=db_path)
    with TestClient(create_app(cfg)) as client:
        report = run_extraction_demo(
            api_url="http://testserver/api_jsonrpc.php",
            username=cfg.api_user,
            password=cfg.api_password,
            client=client,
        )
    assert report["total_hosts"] == 200
    assert report["total_items"] == 600
    assert report["sample_hosts_extracted"] >= 5
    assert report["detected_missing_minutes"] > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli_and_e2e.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `cli.py`, `__main__.py`, `examples/test_extraction.py`, and `README.md`**

- `cli.py` & `__main__.py`: `argparse`-based CLI (`generate`, `serve` calling `uvicorn.run`, `inspect` printing database stats and `sim_events` counts).
- `examples/test_extraction.py`: standalone script (using `httpx.Client` by default or an injected `TestClient`) demonstrating real Zabbix JSON-RPC extraction: `user.login` -> `host.get` (`search: {"host": "CLB_SUB_*_VST"}`) -> `item.get` (`filter: {"key_": ["icmpping", "icmppingsec", "icmppingloss"]}`) -> batched `history.get` (`history=3` for `icmpping` and `history=0` for `icmppingsec`/`icmppingloss`), identifying missing timestamps (gaps vs `ping=0` outages) and rain-fade ramps, printing a concise operational report.
- `README.md` (in Portuguese): quickstart on Windows/PowerShell and Linux, CLI commands, JSON-RPC request/response examples (`curl` / Python), metrics & realism summary, and `sim_events` ground-truth table query guide.

- [ ] **Step 4: Run the full test suite and commit**

Run: `pytest -v`
Expected: ALL PASS (including full 200-host × 7-day build under 25 seconds)

```bash
git add src/zabbix_vsat_sim/cli.py src/zabbix_vsat_sim/__main__.py examples/test_extraction.py README.md tests/test_cli_and_e2e.py
git commit -m "feat: add CLI, realistic Zabbix extraction script, and documentation"
```
