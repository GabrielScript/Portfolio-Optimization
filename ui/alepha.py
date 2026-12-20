"""
alepha.py - The past results block of the Aleph Quant page: the Composite rerun without survivorship bias up to the
last close (``scripts/curvas_ao_vivo.py``) next to BOVA11 and the Selic, as curves, in two tables (return by window, risk
over the whole period) and in one measure at a time by year (the user, 2026-12-17).

Advice boundary (prediction-market-risk-review): backtest numbers appear as measured past; nothing is promised in R$.
UI strings are Portuguese, like the rest of the app.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from core.metrics import cagr
from core.mista import PESO_BITCOIN
from core.periodos import (EXCESSO_DO_JURO, juro_por_ano, media_das_fases, medidas_por_ano, resumo_do_periodo,
                           rotulo_do_ano)
from ui import formato, graficos
from visualizations import grafico_curvas_capital

TITULO_SEM_VIES = "## Backtest sem viés de sobrevivência da Composite (BOVA11 como régua)"
TITULO_DA_COMPARACAO = "### Composite, BOVA11 e Selic: risco e retorno"
SESSOES_DO_SEMAFORO = 21           # the opinion pack (ui/parecer.py) reads the CVM filings of the last 21 sessions
COMPOSITE, BOVA11, SELIC = "Composite", "BOVA11", "Selic"
CURVAS = [COMPOSITE, BOVA11, SELIC]
NO_ARQUIVO = "Composto"            # the Composite's column in the curves file
MISTA = "12/3"                     # on the screen and in the file, which has it from 2021 on (the user, 2026-12-20)
TITULO_DA_MISTA = "## Composite e 12/3 no mesmo período"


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
    "Excesso sobre a Selic": Medida(EXCESSO_DO_JURO, "CAGR", "Retorno acima do da Selic.",
                                    sobre_a_selic=True),
    "Sharpe": Medida("Sharpe", "Sharpe", "Retorno acima da Selic para cada ponto de volatilidade. Abaixo de zero, "
                                         "perdeu da Selic.", percentual=False, sobre_a_selic=True),
    "Sortino": Medida("Sortino", "Sortino", "Como o Sharpe, mas só conta a volatilidade das quedas.", percentual=False,
                      sobre_a_selic=True),
}


@dataclass(frozen=True)
class MedidaDeRisco:
    """One row of the risk table: its name in ``core.periodos.resumo_do_periodo``, how it is written and what it says."""
    no_periodo: str
    escrever: Callable[[object], str]
    ajuda: str


RISCO = {
    "Volatilidade ao ano": MedidaDeRisco("Vol", formato.percentual, MEDIDAS["Volatilidade"].ajuda),
    "Queda máxima": MedidaDeRisco("Queda máx.", formato.percentual, MEDIDAS["Queda máxima"].ajuda),
    "Pior ano": MedidaDeRisco("Pior ano", formato.percentual, "O pior retorno de um ano do calendário, contando os incompletos."),
    "Perda média nos 5% piores dias": MedidaDeRisco("CVaR 95% diário", formato.percentual,
                                                    "O tamanho típico de um dia muito ruim (CVaR de 95%)."),
    "Sharpe": MedidaDeRisco("Sharpe", formato.decimal, MEDIDAS["Sharpe"].ajuda),
    "Sortino": MedidaDeRisco("Sortino", formato.decimal, MEDIDAS["Sortino"].ajuda),
    "Calmar": MedidaDeRisco("Calmar", formato.decimal, "Retorno ao ano dividido pela queda máxima."),
    "Beta": MedidaDeRisco("Beta (BOVA11)", formato.decimal, "Quanto acompanha o BOVA11: com 0,70, uma alta de 1% do "
                                                             "BOVA11 costuma vir com 0,70%."),
    "Alfa ao ano": MedidaDeRisco("Alfa a.a. (BOVA11)", formato.percentual,
                                 "O retorno que sobra depois de descontar o que o BOVA11 explica."),
    "Anos acima do BOVA11": MedidaDeRisco("Anos acima do BOVA11", str, "Em quantos anos rendeu mais que o BOVA11, "
                                                                       "contando os incompletos."),
}
JANELAS = {"Últimos 12 meses": 1, "Últimos 3 anos": 3, "Últimos 5 anos": 5}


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
    """Year x curve in ``medida``; the Selic's own return comes from the published rate over the
    calendar days when there is one, and is zero in a measure taken over it."""
    anos = _medidas(curvas, selic)[0][medida.no_ano].unstack()[list(curvas)].astype(float)
    if medida.sobre_a_selic:
        return anos.assign(**{SELIC: 0.0})
    if medida.no_ano == "Retorno" and juros is not None and SELIC in juros:
        anos[SELIC] = juro_por_ano(juros[SELIC].dropna(), curvas.index).reindex(anos.index)
    return anos


def valores_do_periodo(curvas: pd.DataFrame, selic: pd.Series, anos: pd.DataFrame, medida: Medida) -> pd.Series:
    """The whole period's value of ``medida`` for each curve."""
    if medida.no_periodo is None:
        return anos.min()
    periodo = _medidas(curvas, selic)[1].loc[list(curvas), medida.no_periodo].astype(float)
    if medida.no_ano == EXCESSO_DO_JURO:
        periodo = periodo - periodo[SELIC]
    elif medida.sobre_a_selic:
        periodo[SELIC] = 0.0
    return periodo


def retornos_por_janela(curvas: pd.DataFrame) -> pd.DataFrame:
    """The yearly compound return of each curve over each of ``JANELAS`` the curves cover, from the last close on or
    before its start, and over the whole period."""
    fim = curvas.index[-1]
    inicios = {nome: curvas.index[curvas.index <= fim - pd.DateOffset(years=anos)] for nome, anos in JANELAS.items()}
    trechos = {nome: curvas.loc[datas[-1]:] for nome, datas in inicios.items() if len(datas)}
    trechos[f"Desde {curvas.index[0]:%d/%m/%Y}"] = curvas
    return pd.DataFrame({nome: trecho.apply(lambda curva: cagr(curva.dropna())) for nome, trecho in trechos.items()}).T


def risco_do_periodo(curvas: pd.DataFrame, selic: pd.Series) -> pd.DataFrame:
    """``RISCO`` x curve over the whole period, written in pt-BR. The Selic is the base of Sharpe and Sortino (zero,
    as in the picker) and never has a losing day; BOVA11 is not counted against itself."""
    resumo = _medidas(curvas, selic)[1].loc[list(curvas)].copy()
    resumo.loc[SELIC, ["Sharpe", "Sortino"]] = 0.0
    resumo["CVaR 95% diário"] = resumo["CVaR 95% diário"].astype(float).clip(lower=0.0)
    resumo.loc[BOVA11, "Anos acima do BOVA11"] = formato.TRACO
    return pd.DataFrame({nome: resumo[medida.no_periodo].map(medida.escrever) for nome, medida in RISCO.items()}).T


def _nomes(curvas: pd.DataFrame) -> str:
    """The curves' names in a sentence: "Composite, BOVA11 e Selic"."""
    *primeiros, ultimo = curvas
    return f"{', '.join(primeiros)} e {ultimo}"


def _cores_de_sempre(quadro: pd.DataFrame) -> pd.DataFrame:
    """``quadro`` with the 12/3 last: the theme colors by position, and BOVA11 and the Selic keep theirs."""
    return quadro if MISTA not in quadro else quadro[[*quadro.columns.drop(MISTA), MISTA]]


def tabelas_de_medidas(curvas: pd.DataFrame, selic: pd.Series) -> None:
    """Return by window and risk over the whole period, the curves side by side. Static tables: each row has its own
    unit, so there is nothing to sort."""
    st.markdown("**Retorno ao ano**")
    st.table(retornos_por_janela(curvas).map(formato.percentual), border="horizontal",
             alt=f"Retorno ao ano de {_nomes(curvas)} em 12 meses, 3 anos, 5 anos e no período inteiro")
    st.markdown(f"**Risco, desde {curvas.index[0]:%d/%m/%Y}**")
    st.table(risco_do_periodo(curvas, selic), border="horizontal",
             alt=f"Medidas de risco de {_nomes(curvas)} no período inteiro")
    with st.expander("O que cada medida quer dizer"):
        st.markdown("\n".join(f"- **{nome}**: {medida.ajuda}" for nome, medida in RISCO.items()))


@st.fragment
def comparacao(curvas: pd.DataFrame, selic: pd.Series, juros: pd.DataFrame | None,
               chave: str = "medida_da_comparacao") -> None:
    """The picker, the whole period's number of each curve and the chart by year; a pick redraws only this block."""
    st.markdown("**Ano a ano, uma medida por vez**")
    escolha, *cartoes = st.columns([1.4, *[1] * len(curvas.columns)], gap="medium", vertical_alignment="bottom")
    nome = escolha.selectbox("Medida", list(MEDIDAS), key=chave)
    medida = MEDIDAS[nome]
    anos = valores_por_ano(curvas, selic, juros, medida)
    periodo = valores_do_periodo(curvas, selic, anos, medida)
    escrever = formato.percentual if medida.percentual else formato.decimal
    for cartao, curva in zip(cartoes, curvas, strict=True):
        cartao.metric(curva, escrever(periodo[curva]), border=True)
    st.altair_chart(graficos.medida_por_ano(_cores_de_sempre(anos), nome, medida.percentual, medida.sobre_a_selic),
                    alt=f"{nome} de {_nomes(curvas)} em cada ano, de {anos.index[0]} a {anos.index[-1]}")
    parciais = [rotulo for ano in (anos.index[0], anos.index[-1])
                if (rotulo := rotulo_do_ano(ano, curvas.index)) != str(ano)]
    st.caption(" ".join([medida.ajuda, "Cartões: o período inteiro. Barras: cada ano.",
                         *(["A Selic é a base desta medida e por isso vale zero."] if medida.sobre_a_selic else []),
                         *([f"Anos incompletos: {' e '.join(parciais)}."] if parciais else [])]))


def curvas_com_a_mista(quadro: pd.DataFrame, juros: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.Series]:
    """The Composite, the 12/3, BOVA11 and the Selic over the sessions the 12/3 has in the three phases, and the Selic of
    each of them."""
    parte = media_das_fases(quadro[quadro[MISTA].notna()], (NO_ARQUIVO, MISTA)).rename(columns={NO_ARQUIVO: COMPOSITE})
    selic = selic_diaria(parte, juros)
    return parte[[COMPOSITE, MISTA, BOVA11]].assign(**{SELIC: (1.0 + selic).cumprod()}), selic


def resultados_da_mista(quadro: pd.DataFrame, juros: pd.DataFrame | None) -> None:
    """The 12/3 beside the Composite on the same days (the user, 2026-12-20): its BDRs and Bitcoin exist only from 2021."""
    curvas, selic = curvas_com_a_mista(quadro, juros)
    st.markdown(TITULO_DA_MISTA)
    figura = grafico_curvas_capital({nome: curva for nome, curva in _cores_de_sempre(curvas).items()}, destaque=COMPOSITE,
                                    titulo="Curva de capital (base 100)<br><sup>depois de custos e antes do Imposto de Renda</sup>")
    st.plotly_chart(figura, width="stretch", key="curva_da_12_3",
                    alt=f"Curva de capital de {_nomes(curvas)} no mesmo período, base 100")
    ao_ano = ", ".join(f"{nome} {formato.percentual(cagr(curvas[nome]), 1)}" for nome in curvas)
    st.caption(
        f"A {MISTA} tem 12 ações da Composite, 3 BDRs americanas e {PESO_BITCOIN:.0%} em Bitcoin, e só dá para testar desde "
        f"{curvas.index[0]:%d/%m/%Y}, quando o ETF de Bitcoin já existia. Por isso todas aparecem só a partir dessa data. Ao "
        f"ano: {ao_ano}. Cuidado ao comparar: as regras da {MISTA} foram escolhidas depois de ver estes anos, um período "
        f"curto e de forte alta da tecnologia americana, e ela não passou no critério de aprovação. O ganho com BDRs e com o "
        f"ETF de Bitcoin paga 15% de Imposto de Renda, que não está descontado aqui.")
    tabelas_de_medidas(curvas, selic)
    comparacao(curvas, selic, juros, chave="medida_da_comparacao_12_3")


def resultados(quadro: pd.DataFrame | None, juros: pd.DataFrame | None = None) -> None:
    """The capital curves and the comparison by measure. Every number is the mean of the three rebalance phases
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
                                           titulo="Curva de capital (base 100)<br><sup>depois de custos e antes do Imposto de Renda</sup>"),
                    width="stretch", alt="Curva de capital da Composite, do BOVA11 e da Selic, base 100")
    ao_ano = {nome: f"{cagr(curvas[nome].dropna()):.1%}".replace(".", ",") for nome in curvas}
    st.caption(
        f"Simulação no passado sem viés de sobrevivência (as empresas que saíram da bolsa continuam na conta), "
        f"depois de custos (0,10% por lado) e antes do Imposto de Renda, de {curvas.index[0]:%d/%m/%Y} até "
        f"{curvas.index[-1]:%d/%m/%Y}. A Composite é a média de três datas de troca da carteira, com 21 pregões de "
        f"distância, para que a sorte de uma data não decida o número. Ao ano no período inteiro: Composite "
        f"{ao_ano[COMPOSITE]}, BOVA11 {ao_ano[BOVA11]} e Selic {ao_ano[SELIC]}. Passado não garante futuro.")
    st.markdown(TITULO_DA_COMPARACAO)
    tabelas_de_medidas(curvas, selic)
    comparacao(curvas, selic, juros)
    if MISTA in quadro and quadro[MISTA].notna().any():
        resultados_da_mista(quadro, juros)
