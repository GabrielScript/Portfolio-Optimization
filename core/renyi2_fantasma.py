"""
renyi2_fantasma.py - The "Rényi-2" fictitious account (the user, 2026-11-28; DECISOES 393 and 398;
docs/superpowers/specs/2026-11-28-renyi2-ghost-design.md): at each Composite record, the Composite's 15 names
(``core.composto.estrategia_por_nota``) at the weights of least Rényi-2 purity w'(C o C)w of their training-window
correlation, inside the house caps (``core.qpo_teoremas.com_pesos_renyi2``). The "Composite-R2" arm of DECISOES 393,
which failed its gate: followed forward, not a decision.

Its record (``simulador/renyi2.csv``) has the Top-5's columns and dating (``core.top5``): ``base`` is the Composite
record and ``data`` the session it trades at, the first session after the registration day on.

The simulator's screen imports this module for the two constants, so the rule is imported only when it is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from core.backtest import Estrategia
    from core.valor import NotaDoMes

CARTEIRA = "Rényi-2"
INICIO = pd.Timestamp("2026-11-30")       # registered on Saturday 28/11: Monday's close trades


def estrategia(nota: NotaDoMes, setores: Mapping[str, str]) -> Estrategia:
    """The first theorems reading's "Composite-R2" arm: the Composite's rule, then ``com_pesos_renyi2``'s defaults."""
    from core.composto import estrategia_por_nota
    from core.qpo_teoremas import com_pesos_renyi2
    return com_pesos_renyi2(estrategia_por_nota(nota, setores), setores)


def nos_nomes(nomes: Sequence[str], setores: Mapping[str, str]) -> Estrategia:
    """``nomes`` (the Composite's names as recorded) at ``com_pesos_renyi2``'s defaults, the same weights as
    ``estrategia`` gives the names it picks itself."""
    from core.qpo_teoremas import com_pesos_renyi2
    escolhidos = list(nomes)
    return com_pesos_renyi2(lambda _treino: pd.Series(1.0 / len(escolhidos), index=escolhidos), setores)


def pesos_do_dia(data: pd.Timestamp, nomes: Sequence[str]) -> pd.Series:
    """The account's portfolio on the close of ``data``: ``nomes``, the Composite's record of that day
    (``paper-v3/composto.csv``), at least-purity weights of the Composite's own training window (``scripts.paper_v3``);
    ``CarteiraRecusada`` if the fixed rules refuse it. The names come from the record, not a recomputation, so the
    account always reweights the book the Composite holds (the 2026-11-29 review)."""
    from scripts.paper_v2 import treino_do_dia
    from scripts.paper_v3 import ler_dados_do_composto
    dados = ler_dados_do_composto()
    pesos = nos_nomes(nomes, dados.lago.setores)(treino_do_dia(dados.lago, data))
    return pesos[pesos > 0]
