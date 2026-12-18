"""
divida_ebitda.py - The app table's net debt / EBITDA at a past month, as a signal
(``docs/superpowers/specs/2026-12-17-divida-ebitda-design.md``). Research only: the app, the paper logs and the
accounts do not import this.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

from core.indicadores import multiplos
from core.risco import emissor
from core.valor import _fora_do_financeiro, fundamentos_no_mes

COLUNA = "Dív. líq./EBITDA"


def nde_no_mes(fundamentos: pd.DataFrame, setores: Mapping[str, str], mes: pd.Timestamp,
               candidatos: Iterable[str]) -> pd.Series:
    """Minus the table's net debt / EBITDA (``core.indicadores.multiplos``) from the latest statement received before
    ``mes`` (``core.valor.fundamentos_no_mes``), on each candidate of the issuer; higher is better. Left out: EBITDA
    <= 0 or missing EBIT (the table's rule) and issuers without a sector or in banking and insurance (``setores``:
    issuer -> sector, as the value leg)."""
    no_mes = _fora_do_financeiro(fundamentos_no_mes(fundamentos, mes), setores)
    sinal = -multiplos(no_mes, pd.Series(dtype=float))[COLUNA].dropna()
    papeis = [papel for papel in candidatos if emissor(papel) in sinal.index]
    return pd.Series([sinal[emissor(papel)] for papel in papeis], index=papeis, dtype=float)
