"""Divisão temporal estrita 5d treino / 2d teste com embargo de horizonte h e validação interna."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    horizon_min: int
    start_clock: int
    val_start_clock: int
    train_end_clock: int
    end_clock: int
    subtrain_mask: np.ndarray
    val_mask: np.ndarray
    train_full_mask: np.ndarray
    test_mask: np.ndarray


def make_temporal_split(
    df: pd.DataFrame,
    horizon_min: int,
    train_days: float = 5.0,
    val_days: float = 1.0,
) -> TemporalSplit:
    """Cria máscaras temporais sem vazamento de rótulo nas fronteiras.

    - Treino completo: `[t0, t0 + 5d)` com embargo dos últimos `h` minutos (`clock < t_split - h*60`).
    - Subtreino interno: `[t0, t0 + 4d - h*60)` (com embargo de `h` min antes da validação).
    - Validação interna (último dia do treino): `[t0 + 4d, t0 + 5d - h*60)` para calibração de threshold F1.
    - Teste: `[t0 + 5d, fim]`.
    """
    if horizon_min <= 0:
        raise ValueError("horizon_min deve ser positivo")
    if val_days <= 0 or val_days >= train_days:
        raise ValueError("val_days deve estar entre 0 e train_days")

    clocks = df["clock"].to_numpy(dtype=np.int64, copy=False)
    t0 = int(clocks.min())
    t_end = int(clocks.max())

    train_end_clock = t0 + int(round(train_days * 86400))
    val_start_clock = train_end_clock - int(round(val_days * 86400))
    embargo_sec = int(horizon_min) * 60

    subtrain_mask = clocks < (val_start_clock - embargo_sec)
    val_mask = (clocks >= val_start_clock) & (clocks < (train_end_clock - embargo_sec))
    train_full_mask = clocks < (train_end_clock - embargo_sec)
    test_mask = clocks >= train_end_clock

    return TemporalSplit(
        horizon_min=int(horizon_min),
        start_clock=t0,
        val_start_clock=val_start_clock,
        train_end_clock=train_end_clock,
        end_clock=t_end,
        subtrain_mask=subtrain_mask,
        val_mask=val_mask,
        train_full_mask=train_full_mask,
        test_mask=test_mask,
    )
