"""
app.py - Dashboard Streamlit (camada fina sobre o pacote ``core``): o Aleph Quant.
Otimizador de carteiras de ações da B3 para o investidor arrojado.
Autor: Gabriel Estrela Lopes

The page (the user's UI list of 2026-12-17): what Aleph Quant is, with the four cards of the live validation; the
Composite's quotes, weights and quantities, refreshed on their own, and the headline behind the market's day; the
survivorship-free backtest and the Composite against BOVA11 and the Selic; the simulator; the MetaTrader 5 demo account; and the
market panel. The comparison tables, the options accounts, the Sentinela and the AI opinions left the page that day:
their routines and ledgers go on outside it.
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd
import streamlit as st

from ui.marca import ICONE_PADRAO, arquivo_da_logo, arquivo_do_icone  # noqa: E402  (stdlib only: safe before set_page_config)

LOGO, ICONE = arquivo_da_logo(), arquivo_do_icone()
st.set_page_config(page_title="Aleph Quant · Alocação quantitativa B3", page_icon=str(ICONE or ICONE_PADRAO),
                   layout="wide")
if LOGO is not None:     # the eagle and the gold name, top-left: the page has no sidebar (the user, 2026-11-06)
    st.logo(str(LOGO), icon_image=str(LOGO), size="large")

from assets import BENCHMARK_ACOES, get_all_tickers, get_ticker_info  # noqa: E402
from ativos_eua import get_ticker_info_eua  # noqa: E402
from ativos_tela import info_curada, info_da_tela  # noqa: E402
from core import precos_do_app  # noqa: E402
from core.conta_mt5 import INICIAL_12_3  # noqa: E402
from core.simulador import CAPITAL_ACOES, Painel  # noqa: E402
from ui import alepha, aparencia, bolsa, cotacoes, destaques, painel, servicos  # noqa: E402
from ui import conta_mt5 as ui_conta_mt5  # noqa: E402
from ui import eua as ui_eua  # noqa: E402
from ui import simulador as ui_simulador  # noqa: E402

# The US stocks screen (ui/eua.py, scraped US data) is on standby since the user's decision of 2026-11-03
# (DECISOES 240): B3 only. Code and data stay.
MOSTRAR_ACOES_EUA = False
ATUALIZACAO_DAS_COTACOES = "5m"       # the quotes' cache lives 5 minutes too (servicos.carregar_cotacoes)

SOBRE = """\
**O Aleph Quant é uma ferramenta de decisão para investir dinheiro real em ações, ETFs e BDRs da B3.** Ele monta \
carteiras com regras fixas, testadas no passado sem viés de sobrevivência (as empresas que saíram da bolsa \
continuam na conta), e acompanha cada uma ao vivo.

- **Composite** (a carteira principal): as 15 ações mais bem colocadas numa nota que junta baixa volatilidade, \
dividendos, momento, valor (preço barato frente ao lucro) e crescimento do lucro. Pesos iguais, no máximo 4 por \
setor, troca a cada 3 meses. Só compra ações.
- **12/3**: carteira em teste, só na conta simulada: as 12 primeiras ações da Composite, 3 BDRs \
americanas e 1% em Bitcoin (BITH11), só com ativos de até R\\$ 500. Parte da conta da Composite em 21/12/2026.
- **Conservadora**: a mesma regra com uma nota mais simples (baixa volatilidade, dividendos e momento). Serve de \
comparação e de base.
- **Compra: fracionário e lote.** A carteira compra números inteiros de ações, sem esperar fechar um lote. O lote \
padrão da B3 tem 100 ações; de 1 a 99, a ordem vai para o mercado fracionário, com um F no fim do código (PETR4F). Com \
R\\$ 10.000 divididos por 15 ações, cabem cerca de R\\$ 667 em cada uma: quase tudo é comprado no fracionário. Se a \
quantidade passa de 100, as centenas vão no lote padrão e o resto no fracionário.
- **Ativos**: as ações da B3 e os BDRs e ETFs listados aqui, com preços, balanços e fatos relevantes da CVM, do \
Banco Central e da B3.

Abaixo: as ações da Composite com peso e quantidade, a notícia por trás do dia da bolsa, o resultado no passado \
comparado com o BOVA11 e a Selic, a conta simulada que segue a carteira desde 03/11/2026, ao lado da 12/3, \
a conta demo no MetaTrader 5 e o painel do mercado. Informação para decidir, não promessa: passado não garante futuro."""


def main() -> None:
    nativo = aparencia.aplicar()
    # the user's eagle above the gold name, both centered (the user, 2026-11-04); the quote band right under them
    with st.container(horizontal_alignment="center", gap=None, key="aq-nome"):
        if ICONE is not None:
            st.image(str(ICONE), width=104, alt="Logo do Aleph Quant: águia dourada e azul com seta de alta na asa")
        st.image(str(aparencia.nome_dourado(nativo)), width=520, alt="Aleph Quant")
        st.title("Aleph Quant", anchor=False, text_alignment="center")       # visually hidden: for screen readers
        st.caption("Desenvolvido por Gabriel Estrela", text_alignment="center")
    faixa = st.container(key="aq-faixa")
    registrado = servicos.carregar_plano_registrado()
    simulado = servicos.carregar_simulador(date.today(), precos_do_app.versao_dos_dados())
    conta = ui_simulador.conta_da_composite(simulado)
    # every section a lit panel on the floor (the user's /goal of 2026-11-06: the whole layout, not one viewport)
    with aparencia.painel("sobre"):
        texto, numeros = st.columns([6, 5], gap="large")      # the comp's split: what it is, then the numbers
        with texto:
            st.markdown("## O que é o Aleph Quant")
            st.markdown(SOBRE)
        with numeros:
            destaques.mostrar(destaques.numeros(conta, CAPITAL_ACOES), destaques.legenda(conta))
    secao_do_dia(() if registrado is None else tuple(registrado[1].index), simulado, faixa, nativo)
    with aparencia.painel("backtest"):
        alepha.resultados(servicos.carregar_curvas_conservadora(), servicos.carregar_juros())
    with aparencia.painel("simulador"):
        ui_simulador.secao(simulado)
    with aparencia.painel("mt5"):       # the MT5 demo book next to the simulator (the user, 2026-11-17)
        livro = servicos.carregar_conta_mt5(servicos.assinatura_mt5())
        ui_conta_mt5.secao(livro, conta)
        pasta = servicos.PASTA_MT5_12_3         # the 12/3 in the same demo account (the user, 2026-12-20)
        ui_conta_mt5.secao_12_3(servicos.carregar_conta_mt5(servicos.assinatura_mt5(pasta), pasta, INICIAL_12_3),
                                None if livro is None else livro.curva)
    if MOSTRAR_ACOES_EUA:
        with aparencia.painel("eua"):
            ui_eua.secao(servicos.carregar_eua())
    with aparencia.painel("mercado"):
        secao_mercado()


@st.fragment(run_every=ATUALIZACAO_DAS_COTACOES)
def secao_do_dia(tickers: tuple[str, ...], simulado: Painel | None, faixa, nativo: str) -> None:
    """The Composite's quotes now (the user, 2026-11-05) and the headline behind the market's day (2026-12-17). A
    fragment: it renews the table, the headline and the band ``faixa`` under the name on its own, without the rest of
    the page."""
    hoje = date.today()
    fechamentos = (servicos.carregar_precos((*tickers, BENCHMARK_ACOES), 1, hoje, precos_do_app.versao_dos_dados()).precos
                   if tickers else pd.DataFrame())
    with aparencia.painel("cotacoes"):
        agora = cotacoes.secao(tickers, fechamentos, servicos.carregar_cotacoes, servicos.descartar_cotacoes,
                               _nomes_e_setores(), ui_simulador.posicoes_da_composite(simulado), faixa, nativo,
                               referencia=BENCHMARK_ACOES)
    with aparencia.painel("bolsa"):
        cotacao = agora.loc[BENCHMARK_ACOES] if BENCHMARK_ACOES in agora.index else None
        anterior = (float("nan") if cotacao is None or BENCHMARK_ACOES not in fechamentos
                    else cotacoes.fechamento_anterior(cotacao, fechamentos[BENCHMARK_ACOES]))
        bolsa.secao(cotacao, anterior, servicos.carregar_manchetes()[0], hoje)


def _nomes_e_setores() -> dict:
    """Name, sector and type of every stock, BDR and ETF of the app's daily prices (``ativos_tela``)."""
    curados = info_curada(get_ticker_info(), get_ticker_info_eua())
    return {**curados, **info_da_tela(servicos.carregar_ativos_da_tela(), curados)}


def secao_mercado() -> None:
    """The market panel (information only, DECISOES 124): news, the dollar and every stock, BDR and ETF of the
    app's daily prices (``ativos_tela``)."""
    hoje = date.today()
    diario, fatos, fundamentos = servicos.carregar_painel()
    info = _nomes_e_setores()
    tickers = tuple(dict.fromkeys((*get_all_tickers(), *info, BENCHMARK_ACOES)))
    with st.spinner("Carregando o painel do mercado…"):
        precos = servicos.carregar_precos_da_tabela(tickers, hoje, precos_do_app.versao_dos_dados())
        desempenho = servicos.carregar_desempenho(tickers, hoje, precos_do_app.versao_dos_dados(), BENCHMARK_ACOES)
        painel.secao_mercado(hoje, diario, fatos, fundamentos, *servicos.carregar_manchetes(),
                             servicos.carregar_focus(hoje), servicos.carregar_indicadores_bcb(hoje),
                             precos, info, BENCHMARK_ACOES, desempenho, servicos.carregar_ata_copom(hoje),
                             selic=_selic_de_hoje(hoje), dolar=servicos.carregar_dolar(hoje, _quarto_de_hora()))


def _quarto_de_hora() -> int:
    agora = datetime.now()
    return agora.hour * 4 + agora.minute // 15


def _selic_de_hoje(hoje: date) -> float | None:
    """The Selic target in force (BCB SGS 432, ``market_data.obter_selic_meta``); None on its fixed fallback, which
    is not today's rate."""
    selic = servicos.carregar_selic(hoje)
    return None if selic.fonte.startswith("fallback") else selic.valor


if __name__ == "__main__":
    main()
