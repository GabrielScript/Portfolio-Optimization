"""
deep_research_fantasma.py - The "Deep Research" fictitious account (the user, 2026-12-01; DECISOES 403;
docs/superpowers/specs/2026-12-01-deep-research-ghost-design.md): the portfolio a claude.ai Research report recommended
for the Composite's aggressive investor ("Carteira Aleph Quant: diagnóstico para perfil arrojado e proposta de
rebalanceamento — dezembro/2026"), its "peso proposto" column frozen as written, bought at the first close after the
report and held. Followed forward next to the Composite; it decides nothing.

Its record (``simulador/deep_research.csv``) has the Top-5's columns (``core.top5``): ``base`` is the report's date and
``data`` the session it trades at. A later report, if the user brings one at the Composite's next record, is a new
entry in ``RELATORIOS``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from core import top5

CARTEIRA = "Deep Research"


@dataclass(frozen=True)
class Relatorio:
    """One report: its date (``base``), the session its table trades at (``data``) and the table's weights."""
    base: pd.Timestamp
    data: pd.Timestamp
    pesos: Mapping[str, float]


RELATORIOS = (
    Relatorio(base=pd.Timestamp("2026-12-01"), data=pd.Timestamp("2026-12-02"),
              pesos={"SAUD3": 0.10, "JHSF3": 0.10, "LOGG3": 0.10, "TOTS3": 0.09, "CYRE3": 0.07, "VULC3": 0.07,
                     "CEAB3": 0.07, "PETR4": 0.07, "ALLD3": 0.06, "MLAS3": 0.06, "ITSA4": 0.06, "CXSE3": 0.05,
                     "UGPA3": 0.05, "LEVE3": 0.05}),
)
INICIO = RELATORIOS[0].data


def registro() -> pd.DataFrame:
    """Every report's table as the simulator's record rows, oldest first."""
    linhas = [pd.DataFrame({"data": relatorio.data, "ticker": list(relatorio.pesos),
                            "peso": list(relatorio.pesos.values()), "base": relatorio.base})
              for relatorio in RELATORIOS]
    return pd.concat(linhas, ignore_index=True)[top5.COLUNAS]
