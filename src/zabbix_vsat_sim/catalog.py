"""Catálogo de localidades e gerador determinístico de 200 hosts VSAT e itens ICMP."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

HOST_GROUP_ID: int = 50
HOST_GROUP_NAME: str = "VSAT / Telecom"


@dataclass(frozen=True)
class Locality:
    sigla: str
    city: str
    region: str
    weight: float
    climate_factor: float


@dataclass(frozen=True)
class HostSpec:
    hostid: int
    host: str
    name: str
    sigla: str
    city: str
    region: str
    climate_factor: float
    base_latency_ms: float
    noise_std_ms: float
    ar_phi: float
    diurnal_amp_ms: float


@dataclass(frozen=True)
class ItemSpec:
    itemid: int
    hostid: int
    name: str
    key_: str
    value_type: int
    units: str
    delay: str


LOCALITIES: tuple[Locality, ...] = (
    # Norte (alta incidência de rain fade convectivo amazônico)
    Locality("MAO", "Manaus", "Norte", 4.6, 1.55),
    Locality("BEL", "Belem", "Norte", 4.2, 1.50),
    Locality("PVH", "Porto Velho", "Norte", 2.6, 1.40),
    Locality("MCP", "Macapa", "Norte", 2.2, 1.45),
    Locality("STM", "Santarem", "Norte", 2.4, 1.48),
    Locality("MAB", "Maraba", "Norte", 2.0, 1.35),
    Locality("RBR", "Rio Branco", "Norte", 1.8, 1.35),
    Locality("PMW", "Palmas", "Norte", 1.6, 1.15),
    Locality("ATM", "Altamira", "Norte", 1.7, 1.45),
    Locality("TFF", "Tefe", "Norte", 0.45, 1.60),
    Locality("TBT", "Tabatinga", "Norte", 0.35, 1.58),
    Locality("SJL", "Sao Gabriel da Cachoeira", "Norte", 0.30, 1.62),
    Locality("CZS", "Cruzeiro do Sul", "Norte", 0.35, 1.45),
    Locality("BVB", "Boa Vista", "Norte", 0.40, 1.30),
    Locality("OAL", "Oriximina", "Norte", 0.30, 1.48),
    # Nordeste
    Locality("SSA", "Salvador", "Nordeste", 4.5, 1.05),
    Locality("REC", "Recife", "Nordeste", 3.4, 1.05),
    Locality("FOR", "Fortaleza", "Nordeste", 3.2, 0.90),
    Locality("SLZ", "Sao Luis", "Nordeste", 2.8, 1.25),
    Locality("NAT", "Natal", "Nordeste", 1.8, 0.90),
    Locality("MCZ", "Maceio", "Nordeste", 1.7, 1.00),
    Locality("AJU", "Aracaju", "Nordeste", 1.5, 0.95),
    Locality("JPA", "Joao Pessoa", "Nordeste", 1.4, 0.95),
    Locality("THE", "Teresina", "Nordeste", 1.6, 0.95),
    Locality("IMP", "Imperatriz", "Nordeste", 1.3, 1.20),
    Locality("IOS", "Ilheus", "Nordeste", 1.1, 1.10),
    Locality("VDC", "Vitoria da Conquista", "Nordeste", 0.9, 0.85),
    Locality("PNZ", "Petrolina", "Nordeste", 0.40, 0.68),
    Locality("JDO", "Juazeiro do Norte", "Nordeste", 0.35, 0.72),
    Locality("LEC", "Lencois", "Nordeste", 0.30, 0.88),
    Locality(" Barreiras".strip()[:3].upper() if False else "BRA", "Barreiras", "Nordeste", 0.35, 0.80),
    # Centro-Oeste
    Locality("CGB", "Cuiaba", "Centro-Oeste", 2.8, 1.18),
    Locality("BSB", "Brasilia", "Centro-Oeste", 2.6, 1.05),
    Locality("GYN", "Goiania", "Centro-Oeste", 2.4, 1.08),
    Locality("CGR", "Campo Grande", "Centro-Oeste", 2.1, 1.10),
    Locality("OPS", "Sinop", "Centro-Oeste", 1.4, 1.28),
    Locality("CMG", "Corumba", "Centro-Oeste", 0.35, 1.12),
    Locality("BPG", "Barra do Garcas", "Centro-Oeste", 0.30, 1.10),
    # Sudeste
    Locality("CNF", "Belo Horizonte", "Sudeste", 3.4, 1.05),
    Locality("GIG", "Rio de Janeiro", "Sudeste", 3.2, 1.12),
    Locality("GRU", "Sao Paulo", "Sudeste", 3.2, 1.10),
    Locality("VCP", "Campinas", "Sudeste", 2.0, 1.05),
    Locality("VIX", "Vitoria", "Sudeste", 1.8, 1.02),
    Locality("UDI", "Uberlandia", "Sudeste", 1.4, 1.02),
    Locality("RAO", "Ribeirao Preto", "Sudeste", 1.1, 1.00),
    Locality("MOC", "Montes Claros", "Sudeste", 0.40, 0.85),
    # Sul
    Locality("CWB", "Curitiba", "Sul", 2.4, 1.08),
    Locality("POA", "Porto Alegre", "Sul", 2.4, 1.05),
    Locality("FLN", "Florianopolis", "Sul", 1.5, 1.08),
    Locality("IGU", "Foz do Iguacu", "Sul", 0.45, 1.15),
    Locality("URG", "Uruguaiana", "Sul", 0.30, 0.98),
)


def _allocate_counts(num_hosts: int, rng: np.random.Generator) -> dict[str, int]:
    if num_hosts <= 0:
        raise ValueError("num_hosts must be positive")

    n_locs = len(LOCALITIES)
    weights = np.array([loc.weight for loc in LOCALITIES], dtype=np.float64)
    probs = weights / weights.sum()

    draws = rng.choice(n_locs, size=num_hosts, replace=True, p=probs)
    counts = np.bincount(draws, minlength=n_locs).astype(int)

    # Garante presença simultânea de siglas unitárias (sem sufixo numérico) e múltiplas (01..NN)
    if num_hosts >= 6:
        if not np.any(counts == 1):
            donor = int(np.argmax(counts))
            zero_candidates = np.where(counts == 0)[0]
            if len(zero_candidates) > 0 and counts[donor] > 2:
                counts[donor] -= 1
                counts[int(zero_candidates[0])] = 1
        if not np.any(counts >= 3):
            donors = np.where(counts >= 1)[0]
            target = int(donors[0])
            for idx in donors[1:]:
                if counts[target] >= 3:
                    break
                take = min(counts[int(idx)], 3 - counts[target])
                counts[int(idx)] -= take
                counts[target] += take

    return {LOCALITIES[i].sigla: int(counts[i]) for i in range(n_locs) if counts[i] > 0}


def build_inventory(
    num_hosts: int = 200,
    seed: int = 42,
) -> tuple[list[HostSpec], list[ItemSpec]]:
    """Constrói inventário determinístico de hosts VSAT e seus 3 itens ICMP."""
    rng = np.random.default_rng(seed)
    counts_by_sigla = _allocate_counts(num_hosts=num_hosts, rng=rng)
    loc_by_sigla = {loc.sigla: loc for loc in LOCALITIES}

    hosts: list[HostSpec] = []
    items: list[ItemSpec] = []

    next_hostid = 10101
    next_itemid = 20001

    for sigla in sorted(counts_by_sigla.keys()):
        count = counts_by_sigla[sigla]
        loc = loc_by_sigla[sigla]
        for idx in range(1, count + 1):
            if count == 1:
                hostname = f"CLB_SUB_{sigla}_VST"
            else:
                hostname = f"CLB_SUB_{sigla}{idx:02d}_VST"

            # Baseline geoestacionária VSAT realista entre 500ms e 750ms
            base_latency_ms = round(float(rng.uniform(500.0, 750.0)), 2)
            noise_std_ms = round(float(rng.uniform(6.0, 28.0)), 2)
            ar_phi = round(float(rng.uniform(0.45, 0.78)), 3)
            diurnal_amp_ms = round(float(rng.uniform(4.0, 16.0)), 2)

            host = HostSpec(
                hostid=next_hostid,
                host=hostname,
                name=hostname,
                sigla=sigla,
                city=loc.city,
                region=loc.region,
                climate_factor=loc.climate_factor,
                base_latency_ms=base_latency_ms,
                noise_std_ms=noise_std_ms,
                ar_phi=ar_phi,
                diurnal_amp_ms=diurnal_amp_ms,
            )
            hosts.append(host)

            items.extend(
                [
                    ItemSpec(
                        itemid=next_itemid,
                        hostid=next_hostid,
                        name="ICMP ping",
                        key_="icmpping",
                        value_type=3,
                        units="",
                        delay="1m",
                    ),
                    ItemSpec(
                        itemid=next_itemid + 1,
                        hostid=next_hostid,
                        name="ICMP response time",
                        key_="icmppingsec",
                        value_type=0,
                        units="ms",
                        delay="1m",
                    ),
                    ItemSpec(
                        itemid=next_itemid + 2,
                        hostid=next_hostid,
                        name="ICMP loss",
                        key_="icmppingloss",
                        value_type=0,
                        units="%",
                        delay="1m",
                    ),
                ]
            )

            next_hostid += 1
            next_itemid += 3

    return hosts, items
