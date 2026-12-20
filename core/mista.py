"""
mista.py - The 12/3 ghost (the user, 2026-11-07; DECISOES 298-299): at each Composite record, the Composite's rule with
12 names (4 per sector, its own score and training window) plus the 3 US BDRs of highest 12-1 momentum among the
eligible US set (``ativos_eua``), 1/15 each. The arm that led the 2021-2026 reading of DECISOES 298 without passing its
gate: followed forward, net of the BDR tax (the simulator's ``TRIBUTADOS_15``), not a decision.

Since 2026-12-20 (the user; ``docs/superpowers/specs/2026-12-20-12-3-price-cap-500-design.md``) every asset, stock or BDR,
must cost at most ``TETO_DE_PRECO`` at the decision, by its raw close, and the US candidates are
``ativos_eua.CANDIDATAS_12_3``. Since the same day 5% goes to Bitcoin (BITH11) and the 15 names share the other 95%
(``2026-12-20-12-3-bitcoin-design.md``). The 27/10 record was decided before those rules.

Its record (``simulador/mista_12_3.csv``) has the Top-5's columns and dating (``core.top5``): ``base`` is the Composite
record and ``data`` the session it trades at, the first session after the registration day on.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pandas as pd

from core.backtest import Estrategia
from core.composto import estrategia_por_nota
from core.composto_80_20 import pesos_mistos
from core.mix_bdr import escolher_eua
from core.risco import LIMITES, Limites
from core.valor import NotaDoMes

CARTEIRA = "12/3"
NOMES_BR = 12
NOMES_EUA = 3
NOMES = NOMES_BR + NOMES_EUA
TETO_DE_PRECO = 500.0                     # R$ a share at the decision, in both sleeves (the user, 2026-12-20)
PESO_BITCOIN = 0.05                       # of the whole, in BITH11, reset at each record (the user, 2026-12-20)
# the account on the screen (the user, 2026-12-20, DECISOES 415): the Composite's own account, same orders, until the close
# of INICIO_NOVA, when it trades into the 12/3 with Bitcoin. Its first record: the Composite's 12 best names of 27/10, the
# US picks on the 18/12 data. The account "12/3" of 09/11 goes on being recorded, off the screen
CONTA_NOVA = "12/3 + Bitcoin"
INICIO_NOVA = pd.Timestamp("2026-12-21")
INICIO = pd.Timestamp("2026-11-09")       # registered on Saturday 07/11: the next session's close is the first trade
GOLD = Path("D:/b3-datalake/gold/equity_adjusted.parquet")
DIAS_DE_HISTORIA = 800                    # calendar days read for the US names: 12 months of volume and 252 sessions


def limites_br() -> Limites:
    """The whole portfolio's caps on the BR sleeve's 12/15 share (DECISOES 298's addendum)."""
    escala = NOMES / NOMES_BR
    return replace(LIMITES, teto_setor=LIMITES.teto_setor * escala, peso_maximo_acao=LIMITES.peso_maximo_acao * escala,
                   peso_maximo_emissor=LIMITES.peso_maximo_emissor * escala)


def dentro_do_teto(fechamentos: pd.DataFrame, data: pd.Timestamp, teto: float = TETO_DE_PRECO) -> set[str]:
    """The assets whose last raw close up to ``data`` is at most ``teto``; one without a close is out. Raw, never
    adjusted: a price adjusted for later splits would not be the one paid on ``data``."""
    ultimos = fechamentos.loc[:data].ffill().iloc[-1]
    return set(ultimos.index[ultimos <= teto])


def estrategia_br(nota: NotaDoMes, setores: Mapping[str, str], fechamentos: pd.DataFrame) -> Estrategia:
    """The Composite's rule with ``NOMES_BR`` names within the price cap at the decision (the training window's last
    session). ``nota`` still ranks every eligible name: a name above the cap is skipped, the other scores stay."""
    def _estrategia(treino: pd.DataFrame) -> pd.Series:
        baratos = dentro_do_teto(fechamentos, treino.index[-1])

        def nota_no_teto(mes: pd.Timestamp, candidatos: Sequence[str]) -> pd.Series:
            notas = nota(mes, candidatos)
            return notas[notas.index.isin(baratos)]

        return estrategia_por_nota(nota_no_teto, setores, nomes=NOMES_BR, limites=limites_br())(treino)
    return _estrategia


def escolher_eua_no_teto(precos: pd.DataFrame, volume: pd.DataFrame, fechamentos: pd.DataFrame,
                         data: pd.Timestamp) -> list[str]:
    """The ``NOMES_EUA`` eligible US names of highest 12-1 momentum among those within the price cap at ``data``."""
    baratos = dentro_do_teto(fechamentos, data)
    nomes = [papel for papel in precos.columns if papel in baratos]
    return escolher_eua(precos[nomes], volume[nomes], data, NOMES_EUA)


def combinar(pesos_br: pd.Series, eua: Sequence[str]) -> pd.Series:
    """Each US pick 1/15; the BR sleeve the rest, in its own proportions (12/15 when all 3 US slots fill)."""
    br = pesos_br[pesos_br > 0]
    parte_eua = len(eua) / NOMES
    return pd.concat([br / br.sum() * (1.0 - parte_eua), pd.Series(1.0 / NOMES, index=list(eua))])


def com_bitcoin(pesos: pd.Series) -> pd.Series:
    """``pesos`` scaled to 95% and BITH11 (``core.composto_80_20.ETF``) at ``PESO_BITCOIN``."""
    return pesos_mistos(pesos, PESO_BITCOIN)


def _do_lago(papeis: Collection[str], data: pd.Timestamp, campos: Sequence[str]) -> list[pd.DataFrame]:
    """Each of ``campos`` (dates x securities) from the lake's gold table, ``DIAS_DE_HISTORIA`` up to ``data``."""
    import pyarrow.parquet as pq
    tabela = pq.read_table(GOLD, columns=["date", "security", *campos],
                           filters=[("security", "in", list(papeis)),
                                    ("date", ">=", (data - timedelta(days=DIAS_DE_HISTORIA)).date()),
                                    ("date", "<=", data.date())]).to_pandas()
    tabela["date"] = pd.to_datetime(tabela["date"])
    return [tabela.pivot(index="date", columns="security", values=campo).sort_index() for campo in campos]


def pesos_do_dia(data: pd.Timestamp) -> pd.Series:
    """The 12/3 decided on the close of ``data``: the BR sleeve from the lake's exports with the Composite's own score
    and training window (``scripts.paper_v3``), the US picks and the raw closes of the price cap from the lake's gold
    table up to ``data``."""
    from ativos_eua import CANDIDATAS_12_3
    from scripts.paper_v2 import treino_do_dia
    from scripts.paper_v3 import ler_dados_do_composto, nota_do_composto
    dados = ler_dados_do_composto()
    nota = nota_do_composto(dados.lago.retornos_mensais, dados.lago.proventos, dados.balancos)
    treino = treino_do_dia(dados.lago, data)
    [fechamentos_br] = _do_lago(treino.columns, data, ["close"])
    br = estrategia_br(nota, dados.lago.setores, fechamentos_br)(treino)
    precos, volume, fechamentos = _do_lago(CANDIDATAS_12_3, data, ["tr_close", "volume_brl", "close"])
    return com_bitcoin(combinar(br, escolher_eua_no_teto(precos, volume, fechamentos, data)))
