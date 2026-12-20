"""
mista_teto_avaliar.py - The 12/3 with the R$ 200 price cap: the one reading of
docs/superpowers/specs/2026-12-20-12-3-price-cap-design.md, then the R$ 500 cap with five more candidates
(2026-12-20-12-3-price-cap-500-design.md), each pre-registered before any number. DECISOES 298's window and method,
one process a phase (0, 21 or 42):

    ../Portfolio-Optimization/.venv/Scripts/python -X utf8 scripts/mista_teto_avaliar.py 0 > kan_run/mista_teto_0.txt
"""

from __future__ import annotations

import hashlib
import sys
import time
from collections.abc import Collection, Mapping, Sequence
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ativos_eua import ATIVOS_EUA, CANDIDATAS_12_3  # noqa: E402
from core import market_data  # noqa: E402
from core.backtest import Congelamento, Estrategia, ResultadoBacktest, walk_forward_dinamico  # noqa: E402
from core.composto import estrategia_por_nota  # noqa: E402
from core.metrics import cagr  # noqa: E402
from core.mista import (GOLD, NOMES_BR, NOMES_EUA, TETO_DE_PRECO, dentro_do_teto, escolher_eua_no_teto,  # noqa: E402
                        estrategia_br, limites_br)
from core.mix_bdr import curva_mista, escolher_eua  # noqa: E402
from scripts import avaliar_conservadora, avaliar_robustez  # noqa: E402
from scripts.avaliar_robustez import FASES, _acoes, referencias  # noqa: E402
from scripts.avaliar_universo_dinamico import ANOS_DE_CDI, CFG_BT  # noqa: E402
from scripts.qpo_avaliar import _year_table  # noqa: E402
from scripts.qpo_montar import FOLDER, LAST_SESSION, RUN_DATE  # noqa: E402
from scripts.qubo_universo_avaliar import _value_score, with_retries  # noqa: E402
from scripts.xquad_avaliar import COMPOSITE, DSR_MIN, P_MIN, metricas  # noqa: E402

LIVRE, COM_TETO, MAIS_CINCO = "12/3", f"12/3 max R$ {TETO_DE_PRECO:.0f}", f"12/3 max R$ {TETO_DE_PRECO:.0f} + 5"
INICIO_DA_LEITURA = pd.Timestamp("2021-01-04")
INICIO_EUA, INICIO_BR = date(2019, 1, 1), date(2009, 1, 1)
PRECO_RUIM = ("AVGO34", pd.Timestamp("2021-09-17"))            # DECISOES 141 and 298
N_DSR = 218
CUSTO_BPS = 10.0
REPLAY_CAGR = {0: 0.218, 21: 0.200, 42: 0.193}                 # DECISOES 405
REPLAY_TOL = 0.0015


def ler_gold(papeis: Collection[str], desde: date, campos: Sequence[str],
             ate: pd.Timestamp = LAST_SESSION) -> tuple[list[pd.DataFrame], str]:
    """Each field (dates x securities) up to ``ate`` and the slice's sha256."""
    tabela = pq.read_table(GOLD, columns=["date", "security", *campos],
                           filters=[("security", "in", list(papeis)), ("date", ">=", desde),
                                    ("date", "<=", ate.date())]).to_pandas()
    tabela["date"] = pd.to_datetime(tabela["date"])
    tabela = tabela[~((tabela["security"] == PRECO_RUIM[0]) & (tabela["date"] == PRECO_RUIM[1]))]
    tabela = tabela.sort_values(["security", "date"]).reset_index(drop=True)
    sha256 = hashlib.sha256(pd.util.hash_pandas_object(tabela, index=False).to_numpy().tobytes()).hexdigest()
    return [tabela.pivot(index="date", columns="security", values=campo).sort_index() for campo in campos], sha256


def recorte(valores: pd.Series, dias: pd.DatetimeIndex) -> pd.Series:
    serie = valores.reindex(dias).ffill()
    return serie / serie.iloc[0] * 10_000.0


def imprimir_escolhas(livres: Mapping[pd.Timestamp, list[str]], com_teto: Mapping[pd.Timestamp, list[str]],
                      precos: pd.DataFrame) -> None:
    print(f"US picks at each rebalance ({LIVRE} with its raw closes | {COM_TETO}):")
    for data, nomes in livres.items():
        ultimos = precos.loc[:data].ffill().iloc[-1]
        print(f"  {data:%d/%m/%Y}  " + ", ".join(f"{nome} {ultimos[nome]:.0f}" for nome in nomes)
              + "  |  " + ", ".join(f"{nome} {ultimos[nome]:.0f}" for nome in com_teto[data]))
    trocas = sum(len(set(livres[data]) - set(com_teto[data])) for data in livres)
    print(f"US slots changed by the cap: {trocas} of {NOMES_EUA * len(livres)}; rebalances with fewer than {NOMES_EUA} "
          f"US names within it: {sum(len(nomes) < NOMES_EUA for nomes in com_teto.values())}")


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
    (precos_eua, volume_eua, brutos_eua), sha_eua = ler_gold(CANDIDATAS_12_3, INICIO_EUA,
                                                             ["tr_close", "volume_brl", "close"])
    (brutos_br,), sha_br = ler_gold(dados.precos.columns, INICIO_BR, ["close"])
    print(f"DSR N {N_DSR}; US slice {sha_eua[:16]}, BR raw closes {sha_br[:16]}; "
          f"BR names without a raw close: {sorted(set(_acoes(dados.precos).columns) - set(brutos_br.columns))}")
    precos = dados.precos.loc[:LAST_SESSION].iloc[fase:]

    def rodar(estrategia: Estrategia, nome: str) -> ResultadoBacktest:
        return walk_forward_dinamico(_acoes(precos), dados.universo, estrategia, CFG_BT, nome, Congelamento())

    composto = rodar(estrategia_por_nota(nota, dados.setores), COMPOSITE)
    taxa = cagr(composto.valores.dropna())
    if not abs(taxa - REPLAY_CAGR[fase]) <= REPLAY_TOL:
        raise SystemExit(f"phase {fase}: anchor failed, the Composite's replay CAGR is {taxa:.2%}")
    br = {LIVRE: rodar(estrategia_por_nota(nota, dados.setores, nomes=NOMES_BR, limites=limites_br()), LIVRE),
          COM_TETO: rodar(estrategia_br(nota, dados.setores, brutos_br), COM_TETO)}
    datas = [data for data in br[LIVRE].pesos_alvo.index if data >= INICIO_DA_LEITURA]
    br[MAIS_CINCO] = br[COM_TETO]
    da_lista = [ativo["ticker"] for ativo in ATIVOS_EUA]
    precos_32, volume_32 = precos_eua[da_lista], volume_eua[da_lista]
    escolhas = {LIVRE: {data: escolher_eua(precos_32, volume_32, data, NOMES_EUA) for data in datas},
                COM_TETO: {data: escolher_eua_no_teto(precos_32, volume_32, brutos_eua, data) for data in datas},
                MAIS_CINCO: {data: escolher_eua_no_teto(precos_eua, volume_eua, brutos_eua, data) for data in datas}}
    for data in datas:                                                                     # the rule, on the outcome
        alvo = br[COM_TETO].pesos_alvo.loc[data]
        vespera = brutos_br.index[brutos_br.index < data][-1]
        if not (set(alvo.index[alvo > 0]) <= dentro_do_teto(brutos_br, vespera)
                and {*escolhas[COM_TETO][data], *escolhas[MAIS_CINCO][data]} <= dentro_do_teto(brutos_eua, data)):
            print(f"  {data:%d/%m/%Y}: a held name is above R$ {TETO_DE_PRECO:.0f} (a refused portfolio kept, or a bug)")
    curvas = {nome: curva_mista(resultado.valores.dropna(), precos_eua, escolhas[nome], NOMES_EUA, CUSTO_BPS)
              for nome, resultado in br.items()}
    dias = curvas[LIVRE].index
    curvas |= {COMPOSITE: composto.valores, "BOVA11": referencias(precos, CFG_BT)["BOVA11"].valores}
    curvas = {nome: recorte(curva, dias) for nome, curva in curvas.items()}
    rf = market_data.serie_rf_diaria(dias, cdi, selic.valor)
    tabela = metricas(curvas, rf, N_DSR)
    print(f"\n=== Phase {fase}: {dias[0]:%d/%m/%Y} to {dias[-1]:%d/%m/%Y}; anchor: Composite replay {taxa:.2%} ===")
    print(tabela.to_string(float_format=lambda valor: f"{valor:.3f}"))
    print(_year_table(curvas).to_string(float_format=lambda valor: f"{valor:.1%}"))
    diferentes = [(data, set(br[LIVRE].pesos_alvo.columns[br[LIVRE].pesos_alvo.loc[data] > 0])
                   ^ set(br[COM_TETO].pesos_alvo.columns[br[COM_TETO].pesos_alvo.loc[data] > 0])) for data in datas]
    print("BR names changed by the cap: " + ("; ".join(f"{data:%d/%m/%Y} {sorted(nomes)}" for data, nomes in diferentes
                                                        if nomes) or "none"))
    imprimir_escolhas(escolhas[LIVRE], escolhas[COM_TETO], brutos_eua)
    cinco = [(f"{data:%d/%m/%Y}", nomes) for data, nomes in escolhas[MAIS_CINCO].items()
             if nomes != escolhas[COM_TETO][data]]
    print(f"{MAIS_CINCO}, rebalances with other US picks: {cinco or 'none'}")
    for nome in (COM_TETO, MAIS_CINCO):
        p, dsr = float(tabela.loc[nome, "P[> Comp]"]), float(tabela.loc[nome, "DSR"])
        print(f"Gate, phase {fase}, {nome}: P[> Composite] {p:.3f}, DSR {dsr:.3f}: "
              + ("ok" if p >= P_MIN and dsr >= DSR_MIN else "fails"))
    print(f"Done in {time.perf_counter() - inicio:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
