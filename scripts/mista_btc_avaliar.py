"""
mista_btc_avaliar.py - The 12/3 with 5% and with 1% in BITH11: the one reading of
docs/superpowers/specs/2026-12-20-12-3-bitcoin-design.md (pre-registered before any number). One process a phase:

    ../Portfolio-Optimization/.venv/Scripts/python -X utf8 scripts/mista_btc_avaliar.py 0
"""

from __future__ import annotations

import sys
import time
from collections.abc import Collection
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ativos_eua import CANDIDATAS_12_3  # noqa: E402
from core import market_data  # noqa: E402
from core.backtest import Congelamento, Estrategia, walk_forward_dinamico  # noqa: E402
from core.composto import estrategia_por_nota  # noqa: E402
from core.composto_80_20 import ETF  # noqa: E402
from core.metrics import cagr  # noqa: E402
from core.mista import NOMES_EUA, escolher_eua_no_teto, estrategia_br  # noqa: E402
from core.mix_bdr import curva_mista  # noqa: E402
from scripts import avaliar_conservadora, avaliar_robustez  # noqa: E402
from scripts.avaliar_robustez import FASES, _acoes, referencias  # noqa: E402
from scripts.avaliar_universo_dinamico import ANOS_DE_CDI, CFG_BT  # noqa: E402
from scripts.mista_teto_avaliar import (CUSTO_BPS, INICIO_BR, INICIO_EUA, REPLAY_CAGR, REPLAY_TOL, ler_gold,  # noqa: E402
                                        recorte)
from scripts.qpo_avaliar import _year_table  # noqa: E402
from scripts.qpo_montar import FOLDER, LAST_SESSION, RUN_DATE  # noqa: E402
from scripts.qubo_universo_avaliar import _value_score, with_retries  # noqa: E402
from scripts.xquad_avaliar import COMPOSITE, DSR_MIN, P_MIN, metricas  # noqa: E402

MISTA = "12/3"
PESOS = {"12/3 + 1% BTC": 0.01, "12/3 + 5% BTC": 0.05}
N_DSR = 220


def com_fatia(carteira: pd.Series, etf: pd.Series, datas: Collection[pd.Timestamp], peso: float,
              custo_bps: float) -> pd.Series:
    """``carteira`` (a curve) at ``1 - peso`` and ``etf`` (its closes) at ``peso``, reset at each of ``datas`` and drifting
    in between; both legs' traded share pays ``custo_bps``. The first date buys both."""
    trocas = sorted(datas)
    dias = carteira.index[carteira.index >= trocas[0]]
    passos = pd.DataFrame({"carteira": carteira.reindex(dias), "etf": etf.reindex(dias).ffill()}).pct_change().fillna(0.0)
    pernas = {"carteira": 0.0, "etf": 0.0}
    valor, valores = 1.0, []
    for dia, passo in passos.iterrows():
        pernas = {nome: quantia * (1.0 + passo[nome]) for nome, quantia in pernas.items()}
        valor = sum(pernas.values()) or valor
        if dia in trocas:
            alvo = {"carteira": 1.0 - peso, "etf": peso}
            negociado = sum(abs(alvo[nome] * valor - pernas[nome]) for nome in alvo)
            valor -= negociado * custo_bps / 1e4
            pernas = {nome: fracao * valor for nome, fracao in alvo.items()}
        valores.append(valor)
    return pd.Series(valores, index=dias)


def main(argv: list[str]) -> int:
    fase = int(argv[0])
    if fase not in FASES:
        raise SystemExit(f"phase {fase} is not one of {FASES}")
    inicio = time.perf_counter()
    avaliar_robustez.PASTA_PRECOS = avaliar_robustez.PASTA_UNIVERSO = FOLDER
    dados = avaliar_robustez.carregar()
    nota, _ = _value_score(avaliar_conservadora.carregar_mensal(FOLDER), com_crescimento=True)
    selic = market_data.obter_selic_meta(RUN_DATE)
    cdi = with_retries(lambda: market_data.baixar_cdi_diario(ANOS_DE_CDI, hoje=RUN_DATE))
    (precos_eua, volume_eua, brutos_eua), _ = ler_gold(CANDIDATAS_12_3, INICIO_EUA, ["tr_close", "volume_brl", "close"])
    (brutos_br,), _ = ler_gold(dados.precos.columns, INICIO_BR, ["close"])
    (tabela_etf,), sha_etf = ler_gold([ETF], INICIO_EUA, ["tr_close"])
    etf = tabela_etf[ETF].dropna()
    precos = dados.precos.loc[:LAST_SESSION].iloc[fase:]

    def rodar(estrategia: Estrategia, nome: str):
        return walk_forward_dinamico(_acoes(precos), dados.universo, estrategia, CFG_BT, nome, Congelamento())

    composto = rodar(estrategia_por_nota(nota, dados.setores), COMPOSITE)
    taxa = cagr(composto.valores.dropna())
    if not abs(taxa - REPLAY_CAGR[fase]) <= REPLAY_TOL:
        raise SystemExit(f"phase {fase}: anchor failed, the Composite's replay CAGR is {taxa:.2%}")
    br = rodar(estrategia_br(nota, dados.setores, brutos_br), MISTA)
    datas = [data for data in br.pesos_alvo.index if data >= etf.index[0]]
    escolhas = {data: escolher_eua_no_teto(precos_eua, volume_eua, brutos_eua, data) for data in datas}
    mista = curva_mista(br.valores.dropna(), precos_eua, escolhas, NOMES_EUA, CUSTO_BPS)
    dias = mista.index
    curvas = {MISTA: mista, **{nome: com_fatia(mista, etf, datas, peso, CUSTO_BPS) for nome, peso in PESOS.items()},
              COMPOSITE: composto.valores, "BOVA11": referencias(precos, CFG_BT)["BOVA11"].valores, ETF: etf}
    curvas = {nome: recorte(curva, dias) for nome, curva in curvas.items()}
    so_btc = curvas.pop(ETF)
    tabela = metricas(curvas, market_data.serie_rf_diaria(dias, cdi, selic.valor), N_DSR)
    print(f"=== Phase {fase}: {dias[0]:%d/%m/%Y} to {dias[-1]:%d/%m/%Y}; anchor: Composite replay {taxa:.2%}; DSR N {N_DSR}; "
          f"{ETF} slice {sha_etf[:16]}, from {etf.index[0]:%d/%m/%Y} ===")
    print(tabela.to_string(float_format=lambda valor: f"{valor:.3f}"))
    print(f"{ETF} alone: CAGR {cagr(so_btc):.1%}, max drawdown {(so_btc / so_btc.cummax() - 1).min():.1%}")
    print(_year_table({**curvas, ETF: so_btc}).to_string(float_format=lambda valor: f"{valor:.1%}"))
    for nome in (MISTA, *PESOS):
        p, dsr = float(tabela.loc[nome, "P[> Comp]"]), float(tabela.loc[nome, "DSR"])
        print(f"Gate, phase {fase}, {nome}: P[> Composite] {p:.3f}, DSR {dsr:.3f}: "
              + ("ok" if p >= P_MIN and dsr >= DSR_MIN else "fails"))
    print(f"Done in {time.perf_counter() - inicio:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
