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
        if len(series.clocks) < len(clocks):
            saw_gap = True
        assert len(series.clocks) == len(series.ping) == len(series.sec_ms) == len(series.loss_pct)
        assert np.all(np.diff(series.clocks) >= 60)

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


def test_outages_span_both_train_5d_and_test_2d_windows():
    """Garante distribuição temporal adequada para o split 5d treino / 2d teste do módulo ML."""
    hosts, _ = build_inventory(num_hosts=60, seed=42)
    clocks = build_clock_grid(days=7, end_clock=1766448000)
    split_clock = int(clocks[5 * 1440])
    rng = np.random.default_rng(42)
    maint = plan_regional_maintenance([h.region for h in hosts], clocks, rng)

    train_outages = 0
    test_outages = 0
    for h in hosts:
        series = generate_host_series(h, clocks, rng, maint[h.region])
        for ev in series.events:
            if ev.event_type in ("rain_fade_outage", "abrupt_outage"):
                if ev.start_clock < split_clock:
                    train_outages += 1
                else:
                    test_outages += 1

    assert train_outages >= 40
    assert test_outages >= 15
