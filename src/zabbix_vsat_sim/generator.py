"""Motor vetorizado NumPy para simulação de séries VSAT, rain fade, quedas e buracos de coleta."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

from zabbix_vsat_sim.catalog import HostSpec


@dataclass(frozen=True)
class SimEvent:
    hostid: int
    event_type: str
    start_clock: int
    end_clock: int
    details: str


@dataclass
class HostSeries:
    host: HostSpec
    clocks: np.ndarray
    ping: np.ndarray
    sec_ms: np.ndarray
    loss_pct: np.ndarray
    events: list[SimEvent]


def build_clock_grid(days: int = 7, end_clock: int | None = None) -> np.ndarray:
    """Retorna grade de timestamps Unix alinhados ao minuto (passo de 60s)."""
    if days <= 0:
        raise ValueError("days must be positive")
    raw_end = int(time.time()) if end_clock is None else int(end_clock)
    aligned_end = (raw_end // 60) * 60
    total_minutes = days * 1440
    start_clock = aligned_end - (total_minutes - 1) * 60
    return np.arange(start_clock, aligned_end + 1, 60, dtype=np.int64)


def plan_regional_maintenance(
    regions: list[str],
    clocks: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, list[tuple[int, int]]]:
    """Agenda 1 a 2 janelas regionais de manutenção (sem coleta) ao longo do período."""
    total = len(clocks)
    unique_regions = sorted(set(regions))
    plan: dict[str, list[tuple[int, int]]] = {r: [] for r in unique_regions}
    if total < 360:
        return plan

    for region in unique_regions:
        n_windows = int(rng.integers(1, 3))
        used: list[tuple[int, int]] = []
        for _ in range(n_windows):
            dur = int(rng.integers(30, 96))
            for _attempt in range(20):
                start = int(rng.integers(120, max(121, total - dur - 60)))
                end = start + dur
                if all(end + 120 <= u_s or start >= u_e + 120 for u_s, u_e in used):
                    used.append((start, end))
                    break
        plan[region] = sorted(used)
    return plan


def _find_free_slot(
    occupied: np.ndarray,
    length: int,
    rng: np.random.Generator,
    min_start: int = 60,
    buffer_pad: int = 20,
    max_attempts: int = 30,
) -> int | None:
    total = len(occupied)
    max_start = total - length - buffer_pad
    if max_start <= min_start:
        return None
    for _ in range(max_attempts):
        cand = int(rng.integers(min_start, max_start))
        lo = max(0, cand - buffer_pad)
        hi = min(total, cand + length + buffer_pad)
        if not np.any(occupied[lo:hi]):
            occupied[lo:hi] = True
            return cand
    return None


def generate_host_series(
    host: HostSpec,
    base_clocks: np.ndarray,
    rng: np.random.Generator,
    maintenance_slices: list[tuple[int, int]] | None = None,
) -> HostSeries:
    """Gera série de 1 minuto de icmpping, icmppingsec (ms) e icmppingloss (%) de um host VSAT."""
    total = len(base_clocks)
    maint_list = list(maintenance_slices or [])

    # 1. Ruído estacionário autocorrelacionado via núcleo exponencial AR(1) + variação diurna
    lags = np.arange(24, dtype=np.float64)
    kernel = host.ar_phi ** lags
    kernel /= np.linalg.norm(kernel)
    white = rng.standard_normal(total)
    ar_noise = np.convolve(white, kernel * host.noise_std_ms, mode="same")

    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    seconds_in_day = (base_clocks % 86400).astype(np.float64)
    diurnal = host.diurnal_amp_ms * np.sin(2.0 * np.pi * seconds_in_day / 86400.0 + phase)

    sec_ms = np.maximum(460.0, host.base_latency_ms + diurnal + ar_noise)
    ping = np.ones(total, dtype=np.int64)
    loss_pct = np.zeros(total, dtype=np.float64)

    # Micro-perdas esporádicas de céu limpo (< 0.4% dos minutos)
    micro_mask = rng.random(total) < 0.0035
    n_micro = int(np.sum(micro_mask))
    if n_micro > 0:
        loss_pct[micro_mask] = rng.choice(
            np.array([5.0, 10.0, 15.0, 20.0, 25.0]), size=n_micro
        )
        sec_ms[micro_mask] += rng.uniform(18.0, 55.0, size=n_micro)

    # Máscara de ocupação para evitar sobreposição entre quedas, degradações e manutenções
    occupied = np.zeros(total, dtype=bool)
    for m_s, m_e in maint_list:
        occupied[max(0, m_s - 10) : min(total, m_e + 10)] = True

    events: list[SimEvent] = []
    days_scale = max(0.2, total / 10080.0)

    # 2. Quedas (precedidas por rain fade 15-45 min em ~68% dos casos, ou abruptas em ~32%)
    expected_outages = max(1.2, 2.8 * host.climate_factor * days_scale)
    n_outages = int(np.clip(rng.poisson(expected_outages), 1, max(2, int(7 * days_scale) + 1)))

    for _ in range(n_outages):
        is_rain_fade = bool(rng.random() < 0.68)
        if is_rain_fade and total >= 180:
            ramp_min = int(rng.integers(15, 46))  # [15, 45] minutos
            out_min = int(rng.integers(6, 76))
            rec_min = int(rng.integers(4, 13))
            block_len = ramp_min + out_min + rec_min
            slot = _find_free_slot(occupied, block_len, rng, min_start=min(45, total // 8))
            if slot is None:
                continue

            # Fase 1: Degradação progressiva pré-queda (Rain Fade)
            r0, r1 = slot, slot + ramp_min
            u = np.linspace(1.0 / ramp_min, 1.0, ramp_min)
            gamma = float(rng.uniform(1.25, 1.75))
            peak_boost = float(rng.uniform(190.0, 530.0))
            peak_loss = float(rng.uniform(62.0, 94.0))

            lat_ramp = (
                28.0 * u
                + (peak_boost - 28.0) * (u ** gamma)
                + rng.normal(0.0, 14.0, size=ramp_min) * u
            )
            loss_ramp = (
                4.0 * u
                + (peak_loss - 4.0) * (u ** (gamma * 0.95))
                + rng.normal(0.0, 3.0, size=ramp_min) * u
            )

            ping[r0:r1] = 1
            sec_ms[r0:r1] = np.maximum(
                sec_ms[r0:r1], host.base_latency_ms + np.maximum(18.0, lat_ramp)
            )
            loss_pct[r0:r1] = np.clip(np.maximum(loss_pct[r0:r1], loss_ramp), 1.5, 98.0)

            events.append(
                SimEvent(
                    hostid=host.hostid,
                    event_type="rain_fade_degradation",
                    start_clock=int(base_clocks[r0]),
                    end_clock=int(base_clocks[r1 - 1]),
                    details=f"duration_min={ramp_min};peak_boost_ms={peak_boost:.1f};peak_loss_pct={peak_loss:.1f}",
                )
            )

            # Fase 2: Perda total de sincronismo / queda (ping=0)
            o0, o1 = r1, r1 + out_min
            ping[o0:o1] = 0
            sec_ms[o0:o1] = 0.0
            loss_pct[o0:o1] = 100.0

            events.append(
                SimEvent(
                    hostid=host.hostid,
                    event_type="rain_fade_outage",
                    start_clock=int(base_clocks[o0]),
                    end_clock=int(base_clocks[o1 - 1]),
                    details=f"duration_min={out_min};preceded_by_ramp_min={ramp_min}",
                )
            )

            # Fase 3: Recuperação pós-chuva
            c0, c1 = o1, o1 + rec_min
            v = np.linspace(1.0, 0.12, rec_min)
            ping[c0:c1] = 1
            sec_ms[c0:c1] += float(rng.uniform(70.0, 180.0)) * (v ** 1.5)
            loss_pct[c0:c1] = np.clip(
                np.maximum(loss_pct[c0:c1], float(rng.uniform(14.0, 38.0)) * (v ** 1.6)),
                0.0,
                95.0,
            )
        else:
            out_min = int(rng.integers(10, min(115, max(20, total // 6))))
            slot = _find_free_slot(occupied, out_min, rng, min_start=min(45, total // 8))
            if slot is None:
                continue
            o0, o1 = slot, slot + out_min
            ping[o0:o1] = 0
            sec_ms[o0:o1] = 0.0
            loss_pct[o0:o1] = 100.0
            events.append(
                SimEvent(
                    hostid=host.hostid,
                    event_type="abrupt_outage",
                    start_clock=int(base_clocks[o0]),
                    end_clock=int(base_clocks[o1 - 1]),
                    details=f"duration_min={out_min}",
                )
            )

    # 3. Degradações parciais por chuva moderada (sem derrubar o link)
    n_partial = int(rng.integers(1, max(2, int(4 * days_scale) + 1)))
    for _ in range(n_partial):
        if total < 120:
            break
        dur_min = int(rng.integers(15, 46))
        slot = _find_free_slot(occupied, dur_min, rng, min_start=30, buffer_pad=15)
        if slot is None:
            continue
        p0, p1 = slot, slot + dur_min
        bell = np.sin(np.linspace(0.08 * np.pi, 0.92 * np.pi, dur_min))
        boost = float(rng.uniform(85.0, 235.0)) * (bell ** 1.3)
        ploss = float(rng.uniform(12.0, 52.0)) * (bell ** 1.4)
        ping[p0:p1] = 1
        sec_ms[p0:p1] = np.maximum(sec_ms[p0:p1], host.base_latency_ms + boost)
        loss_pct[p0:p1] = np.clip(np.maximum(loss_pct[p0:p1], ploss), 0.0, 92.0)
        events.append(
            SimEvent(
                hostid=host.hostid,
                event_type="partial_rain_fade",
                start_clock=int(base_clocks[p0]),
                end_clock=int(base_clocks[p1 - 1]),
                details=f"duration_min={dur_min}",
            )
        )

    # 4. Invariantes estritas antes da máscara de buracos de coleta
    offline = ping == 0
    online = ~offline
    sec_ms[offline] = 0.0
    loss_pct[offline] = 100.0
    sec_ms[online] = np.clip(np.round(sec_ms[online], 4), 455.0, 2600.0)
    loss_pct[online] = np.clip(np.round(loss_pct[online], 2), 0.0, 99.0)

    # 5. Buracos de coleta (timestamps omitidos, nunca preenchidos com zero)
    keep_mask = np.ones(total, dtype=bool)
    for m_s, m_e in maint_list:
        m_s_clamped = max(0, min(total, m_s))
        m_e_clamped = max(m_s_clamped, min(total, m_e))
        if m_e_clamped > m_s_clamped:
            keep_mask[m_s_clamped:m_e_clamped] = False
            events.append(
                SimEvent(
                    hostid=host.hostid,
                    event_type="maintenance_gap",
                    start_clock=int(base_clocks[m_s_clamped]),
                    end_clock=int(base_clocks[m_e_clamped - 1]),
                    details=f"missing_min={m_e_clamped - m_s_clamped}",
                )
            )

    n_random_gaps = int(rng.integers(2, max(3, int(6 * days_scale) + 1)))
    for _ in range(n_random_gaps):
        gap_len = int(rng.integers(2, 21))
        if total <= gap_len + 20:
            break
        for _attempt in range(15):
            g0 = int(rng.integers(10, total - gap_len - 10))
            g1 = g0 + gap_len
            if np.all(keep_mask[max(0, g0 - 5) : min(total, g1 + 5)]):
                keep_mask[g0:g1] = False
                events.append(
                    SimEvent(
                        hostid=host.hostid,
                        event_type="random_gap",
                        start_clock=int(base_clocks[g0]),
                        end_clock=int(base_clocks[g1 - 1]),
                        details=f"missing_min={gap_len}",
                    )
                )
                break

    events.sort(key=lambda e: (e.start_clock, e.event_type))

    return HostSeries(
        host=host,
        clocks=base_clocks[keep_mask],
        ping=ping[keep_mask],
        sec_ms=sec_ms[keep_mask],
        loss_pct=loss_pct[keep_mask],
        events=events,
    )
