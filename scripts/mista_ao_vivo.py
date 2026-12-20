"""
mista_ao_vivo.py - The 12/3 as it is run now (cap, candidates and Bitcoin weight of ``core.mista``) on the lake's live
exports, for the app's backtest (the user, 2026-12-20, DECISOES 417). ``scripts/curvas_ao_vivo.py`` adds it to the curves
file. Descriptive, not a trial: the rule's readings are DECISOES 413-415.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from ativos_eua import CANDIDATAS_12_3
from core.backtest import Congelamento, walk_forward_dinamico
from core.composto_80_20 import ETF
from core.mista import NOMES_EUA, PESO_BITCOIN, escolher_eua_no_teto, estrategia_br
from core.mix_bdr import curva_mista
from core.valor import NotaDoMes
from scripts.avaliar_robustez import Dados, _acoes
from scripts.avaliar_universo_dinamico import CFG_BT
from scripts.mista_btc_avaliar import com_fatia
from scripts.mista_teto_avaliar import CUSTO_BPS, INICIO_BR, INICIO_EUA, ler_gold

COLUNA = "12/3"


def curvas_da_mista(dados: Dados, nota: NotaDoMes, ultima: pd.Timestamp, fases: Iterable[int]) -> pd.DataFrame:
    """``fase``, ``date`` and the 12/3's value, each phase from its first rebalance on which BITH11 has a close."""
    (precos, volume, brutos), _ = ler_gold(CANDIDATAS_12_3, INICIO_EUA, ["tr_close", "volume_brl", "close"], ultima)
    (brutos_br,), _ = ler_gold(dados.precos.columns, INICIO_BR, ["close"], ultima)
    (tabela_etf,), _ = ler_gold([ETF], INICIO_EUA, ["tr_close"], ultima)
    etf = tabela_etf[ETF].dropna()
    quadros = []
    for fase in fases:
        br = walk_forward_dinamico(_acoes(dados.precos.loc[:ultima].iloc[fase:]), dados.universo,
                                   estrategia_br(nota, dados.setores, brutos_br), CFG_BT, COLUNA, Congelamento())
        datas = [data for data in br.pesos_alvo.index if data >= etf.index[0]]
        escolhas = {data: escolher_eua_no_teto(precos, volume, brutos, data) for data in datas}
        acoes_e_bdrs = curva_mista(br.valores.dropna(), precos, escolhas, NOMES_EUA, CUSTO_BPS)
        valores = com_fatia(acoes_e_bdrs, etf, datas, PESO_BITCOIN, CUSTO_BPS)
        quadros.append(pd.DataFrame({"fase": fase, "date": valores.index, COLUNA: valores.to_numpy()}))
    return pd.concat(quadros, ignore_index=True)
