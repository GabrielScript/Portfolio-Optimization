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

from collections.abc import Mapping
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


def pesos_do_dia(data: pd.Timestamp) -> pd.Series:
    """The account's portfolio decided on the close of ``data`` from the lake's exports, with the Composite's own
    score and training window (``scripts.paper_v3``); ``CarteiraRecusada`` if the fixed rules refuse it."""
    from scripts.paper_v2 import treino_do_dia
    from scripts.paper_v3 import ler_dados_do_composto, nota_do_composto
    dados = ler_dados_do_composto()
    nota = nota_do_composto(dados.lago.retornos_mensais, dados.lago.proventos, dados.balancos)
    pesos = estrategia(nota, dados.lago.setores)(treino_do_dia(dados.lago, data))
    return pesos[pesos > 0]
