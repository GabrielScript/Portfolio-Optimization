"""
composto_pernas.py - The Composite without one of its five legs, for the pre-registered leave-one-out test
(``docs/superpowers/specs/2026-12-17-composite-leave-one-out-design.md``). Research only: the live Composite
(``core.qubo_universo.composite_score`` over ``core.sinais.conservadora``) is not changed, and ``core/sinais.py`` (in
the paper guards' paths) is not edited.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from core.qubo_universo import composite_score
from core.sinais import conservadora, dividend_yield_12m, momentum_12_1, volatilidade_36m
from core.valor import NotaDoMes

PERNAS_DA_CONSERVADORA = ("baixa_vol", "dividendos", "momento")
PERNAS = (*PERNAS_DA_CONSERVADORA, "valor", "crescimento")


def conservadora_sem(retornos_mensais: pd.DataFrame, proventos: pd.DataFrame, mes: pd.Timestamp,
                     candidatos: Iterable[str], sem: str | None) -> pd.Series:
    """``core.sinais.conservadora`` without the leg ``sem`` (``None``: the Conservadora itself). The candidates are
    always the names with complete 36-month volatility and 12-1 momentum. Without ``baixa_vol``: the mean of the
    percentile ranks of dividend yield and momentum over all candidates; without ``dividendos`` or ``momento``: the
    lower-volatility-half indicator plus the percentile rank of the remaining signal inside each half."""
    if sem is None:
        return conservadora(retornos_mensais, proventos, mes, candidatos)
    if sem not in PERNAS_DA_CONSERVADORA:
        raise ValueError(f"not a Conservadora leg: {sem!r}")
    papeis = [papel for papel in candidatos if papel in retornos_mensais.columns]
    medidas = pd.DataFrame({"vol": volatilidade_36m(retornos_mensais[papeis], mes),
                            "momentum": momentum_12_1(retornos_mensais[papeis], mes)}).dropna()
    medidas["dy"] = dividend_yield_12m(proventos, mes, medidas.index)
    if sem == "baixa_vol":
        return (medidas["dy"].rank(pct=True) + medidas["momentum"].rank(pct=True)) / 2.0
    restante = "momentum" if sem == "dividendos" else "dy"
    menor_vol = medidas["vol"].rank(method="first") <= len(medidas) // 2
    postos = pd.Series(index=medidas.index, dtype=float)
    for metade in (menor_vol, ~menor_vol):
        grupo = medidas.loc[metade, restante]
        postos[grupo.index] = grupo.rank(pct=True)
    return postos + menor_vol.astype(float)


def nota_sem(perna: str, retornos_mensais: pd.DataFrame, proventos: pd.DataFrame, valor: NotaDoMes,
             crescimento: NotaDoMes) -> NotaDoMes:
    """The Composite's score without ``perna``: a Conservadora leg removed inside its component, or the value or
    profit-growth component left out of the mean."""
    if perna not in PERNAS:
        raise ValueError(f"not a Composite leg: {perna!r}")
    sem = perna if perna in PERNAS_DA_CONSERVADORA else None

    def base(mes: pd.Timestamp, candidatos: Iterable[str]) -> pd.Series:
        return conservadora_sem(retornos_mensais, proventos, mes, candidatos, sem)

    outras = {"valor": (crescimento,), "crescimento": (valor,)}.get(perna, (valor, crescimento))
    return composite_score(base, *outras)
