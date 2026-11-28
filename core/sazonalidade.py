"""
sazonalidade.py - Return seasonality (Heston and Sadka, 2008; Keloharju, Linnainmaa and Nyberg, 2016) as a score of
the month (``docs/superpowers/specs/2026-11-28-return-seasonality-design.md``). Research only.

For month M and a name: the mean of its total return in the same calendar month of the last ``ANOS_MAX`` years,
minus its mean month over the same years; only months before M are read. ``nota_sazonal`` targets M itself (the house
IC harness scores a month against that month's return); ``nota_sazonal_trimestre`` averages the same-month means of
M, M + 1 and M + 2, the calendar months a 63-session holding spans.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from core.valor import NotaDoMes

ANOS_MAX = 20            # annual lags 1..20, as Heston and Sadka
ANOS_MIN = 5             # same-calendar-month returns a name needs
MESES_MIN_BASE = 60      # months of history for the name's mean month


def _media_do_mesmo_mes(retornos: pd.DataFrame, alvo: pd.Timestamp, mes: pd.Timestamp) -> pd.Series:
    """Mean return in ``alvo``'s calendar month at annual lags, only before ``mes``; NaN with fewer than ANOS_MIN."""
    datas = [alvo - pd.DateOffset(years=anos) for anos in range(1, ANOS_MAX + 1)]
    bloco = retornos.loc[retornos.index.isin([data for data in datas if data < mes])]
    return bloco.mean().where(bloco.count() >= ANOS_MIN)


def _media_do_mes(retornos: pd.DataFrame, mes: pd.Timestamp) -> pd.Series:
    """Mean monthly return over the ANOS_MAX years before ``mes``; NaN with fewer than MESES_MIN_BASE months."""
    janela = retornos.loc[(retornos.index < mes) & (retornos.index >= mes - pd.DateOffset(years=ANOS_MAX))]
    return janela.mean().where(janela.count() >= MESES_MIN_BASE)


def _nota(retornos: pd.DataFrame, meses_alvo: int) -> NotaDoMes:
    def _do_mes(mes: pd.Timestamp, candidatos: Sequence[str]) -> pd.Series:
        nomes = [papel for papel in candidatos if papel in retornos.columns]
        painel = retornos[nomes]
        mesmo_mes = pd.concat([_media_do_mesmo_mes(painel, mes + pd.DateOffset(months=j), mes)
                               for j in range(meses_alvo)], axis=1).mean(axis=1, skipna=False)
        return (mesmo_mes - _media_do_mes(painel, mes)).dropna()
    return _do_mes


def nota_sazonal(retornos: pd.DataFrame) -> NotaDoMes:
    """Month M's seasonal score: same-calendar-month mean minus the name's mean month, before M."""
    return _nota(retornos, 1)


def nota_sazonal_trimestre(retornos: pd.DataFrame) -> NotaDoMes:
    """The mean of the same-month means of M, M + 1 and M + 2 minus the name's mean month, all before M."""
    return _nota(retornos, 3)
