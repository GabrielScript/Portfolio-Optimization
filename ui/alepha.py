"""
alepha.py - The past results block of the Aleph Quant page: the Composite rerun without survivorship bias up to the
last close (``scripts/curvas_ao_vivo.py``) next to BOVA11 and the Selic, and the Composite against the Selic in one
risk or return measure at a time. The tables by period, by year and by measure left on 2026-12-17 (the user).

Advice boundary (prediction-market-risk-review): backtest numbers appear as measured past; nothing is promised in R$.
UI strings are Portuguese, like the rest of the app.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from core.metrics import cagr
from core.periodos import (EXCESSO_DO_JURO, juro_por_ano, media_das_fases, medidas_por_ano, resumo_do_periodo,
                           rotulo_do_ano)
from ui import formato, graficos
from visualizations import grafico_curvas_capital

TITULO_SEM_VIES = "## Backtest sem viés de sobrevivência da Composite (BOVA11 como régua)"
TITULO_DA_COMPARACAO = "### Composite contra a Selic: risco e retorno"
SESSOES_DO_SEMAFORO = 21           # the opinion pack (ui/parecer.py) reads the CVM filings of the last 21 sessions
COMPOSITE, BOVA11, SELIC = "Composite", "BOVA11", "Selic"
NO_ARQUIVO = "Composto"            # the Composite's column in the curves file


@dataclass(frozen=True)
class Medida:
    """One measure of the picker. ``no_ano`` and ``no_periodo``: its names in ``core.periodos``; ``no_periodo`` None
    means the worst year's value. ``sobre_a_selic``: measured over the Selic, which is then zero by definition."""
    no_ano: str
    no_periodo: str | None
    ajuda: str
    percentual: bool = True
    sobre_a_selic: bool = False


MEDIDAS = {
    "Retorno": Medida("Retorno", "CAGR", "Quanto rendeu em cada ano. No período inteiro, a média composta ao ano."),
    "Volatilidade": Medida("Vol", "Vol", "Quanto o valor balança, ao ano. Quanto maior, mais risco no caminho."),
    "Queda máxima": Medida("Queda máx.", "Queda máx.", "A maior perda entre um pico e o fundo seguinte."),
    "Pior mês": Medida("Pior mês", None, "O pior retorno de um mês."),
    "Excesso sobre a Selic": Medida(EXCESSO_DO_JURO, "CAGR", "Retorno da Composite menos o da Selic.",
                                    sobre_a_selic=True),
    "Sharpe": Medida("Sharpe", "Sharpe", "Retorno acima da Selic para cada ponto de volatilidade. Abaixo de zero, "
                                         "perdeu da Selic.", percentual=False, sobre_a_selic=True),
    "Sortino": Medida("Sortino", "Sortino", "Como o Sharpe, mas só conta a volatilidade das quedas.", percentual=False,
                      sobre_a_selic=True),
}


def selic_diaria(parte: pd.DataFrame, juros: pd.DataFrame | None) -> pd.Series:
    """The Selic of each session of ``parte`` (decimal per day), from the published rates (``juros``). Without the
    file, the curves' own CDI stands in (CDI and Selic differ by about 0.1 point a year)."""
    if juros is not None and SELIC in juros:
        return juros[SELIC].dropna().reindex(parte.index, method="ffill").fillna(0.0)
    return parte["CDI"].fillna(0.0)


@st.cache_data(show_spinner=False, max_entries=4)
def _medidas(curvas: pd.DataFrame, selic: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every measure by year and for the whole period, computed once: a pick only chooses a column."""
    return medidas_por_ano(curvas, selic), resumo_do_periodo(curvas, selic)


def valores_por_ano(curvas: pd.DataFrame, selic: pd.Series, juros: pd.DataFrame | None, medida: Medida) -> pd.DataFrame:
    """Year x (``Composite``, ``Selic``) in ``medida``; the Selic's own return comes from the published rate over the
    calendar days when there is one, and is zero in a measure taken over it."""
    anos = _medidas(curvas, selic)[0][medida.no_ano].unstack()[[COMPOSITE, SELIC]].astype(float)
    if medida.sobre_a_selic:
        return anos.assign(**{SELIC: 0.0})
    if medida.no_ano == "Retorno" and juros is not None and SELIC in juros:
        anos[SELIC] = juro_por_ano(juros[SELIC].dropna(), curvas.index).reindex(anos.index)
    return anos


def valores_do_periodo(curvas: pd.DataFrame, selic: pd.Series, anos: pd.DataFrame, medida: Medida) -> pd.Series:
    """The whole period's value of ``medida`` for the Composite and the Selic."""
    if medida.no_periodo is None:
        return anos.min()
    periodo = _medidas(curvas, selic)[1].loc[[COMPOSITE, SELIC], medida.no_periodo].astype(float)
    if medida.no_ano == EXCESSO_DO_JURO:
        periodo = periodo - periodo[SELIC]
    elif medida.sobre_a_selic:
        periodo[SELIC] = 0.0
    return periodo


@st.fragment
def comparacao_com_selic(curvas: pd.DataFrame, selic: pd.Series, juros: pd.DataFrame | None) -> None:
    """The picker, the whole period's two numbers and the chart by year; a pick redraws only this block."""
    st.markdown(TITULO_DA_COMPARACAO)
    escolha, da_composite, da_selic = st.columns([2, 1, 1], gap="medium", vertical_alignment="bottom")
    nome = escolha.selectbox("Medida", list(MEDIDAS), key="medida_contra_selic")
    medida = MEDIDAS[nome]
    anos = valores_por_ano(curvas, selic, juros, medida)
    periodo = valores_do_periodo(curvas, selic, anos, medida)
    escrever = formato.percentual if medida.percentual else formato.decimal
    da_composite.metric("Composite no período inteiro", escrever(periodo[COMPOSITE]), border=True)
    da_selic.metric("Selic no período inteiro", escrever(periodo[SELIC]), border=True)
    st.altair_chart(graficos.composite_contra_selic(anos, nome, medida.percentual, medida.sobre_a_selic),
                    alt=f"{nome} da Composite e da Selic em cada ano, de {anos.index[0]} a {anos.index[-1]}")
    parciais = [rotulo for ano in (anos.index[0], anos.index[-1])
                if (rotulo := rotulo_do_ano(ano, curvas.index)) != str(ano)]
    st.caption(" ".join([medida.ajuda,
                         *(["A Selic é a base desta medida e por isso vale zero."] if medida.sobre_a_selic else []),
                         *([f"Anos incompletos: {' e '.join(parciais)}."] if parciais else [])]))


def resultados(quadro: pd.DataFrame | None, juros: pd.DataFrame | None = None) -> None:
    """The capital curves and the comparison with the Selic. Every number is the mean of the three rebalance phases
    (``core.periodos.media_das_fases``; the user, 2026-11-29), so no single rebalance date's luck sets it. ``juros``:
    the Selic of each published day (``scripts/juros_diarios.py``), the risk-free rate."""
    st.markdown(TITULO_SEM_VIES)
    if quadro is None:
        st.caption("Sem as curvas do backtest.")
        return
    parte = media_das_fases(quadro, (NO_ARQUIVO,)).rename(columns={NO_ARQUIVO: COMPOSITE})
    selic = selic_diaria(parte, juros)
    curvas = parte[[COMPOSITE, BOVA11]].assign(**{SELIC: (1.0 + selic).cumprod()})
    st.plotly_chart(grafico_curvas_capital({nome: curvas[nome].dropna() for nome in curvas}, destaque=COMPOSITE,
                                           titulo="Curva de capital (base 100), depois de custos e antes do Imposto de Renda"),
                    width="stretch", alt="Curva de capital da Composite, do BOVA11 e da Selic, base 100")
    ao_ano = {nome: f"{cagr(curvas[nome].dropna()):.1%}".replace(".", ",") for nome in curvas}
    st.caption(
        f"Simulação no passado sem viés de sobrevivência (as empresas que saíram da bolsa continuam na conta), "
        f"depois de custos (0,10% por lado) e antes do Imposto de Renda, de {curvas.index[0]:%d/%m/%Y} até "
        f"{curvas.index[-1]:%d/%m/%Y}. A Composite é a média de três datas de troca da carteira, com 21 pregões de "
        f"distância, para que a sorte de uma data não decida o número. Ao ano no período inteiro: Composite "
        f"{ao_ano[COMPOSITE]}, BOVA11 {ao_ano[BOVA11]} e Selic {ao_ano[SELIC]}. Passado não garante futuro.")
    comparacao_com_selic(curvas, selic, juros)
