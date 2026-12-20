"""
simulador.py - Screen of the fictitious account (``core.simulador``): the Composite and the 12/3 (the user,
2026-12-20) next to the same money in BOVA11 and in the Selic; the other portfolios of the ledger go on being recorded,
off the screen (2026-12-17). UI strings are Portuguese, like the rest of the app. It shows a measured past and promises
nothing: a few weeks of returns are noise.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.mista import CONTA_NOVA, INICIO_NOVA
from core.simulador import CAPITAL_ACOES, INICIO, JURO, Painel, quedas, retornos_recentes
from ui import formato, graficos
from ui.filtros import filtrar

CARTEIRA_PRINCIPAL = "Composto"     # the Composite's name in the ledger
NOME = "Composite"                  # and on the screen
MISTA = "12/3"                      # the screen's name of core.mista.CONTA_NOVA
BOVA11 = "BOVA11"
SOBRE = (f"Conta fictícia: R\\$ {formato.inteiro(CAPITAL_ACOES)} em ações da Composite desde {INICIO:%d/%m/%Y}, com "
         f"custos, ao lado dos mesmos R\\$ {formato.inteiro(CAPITAL_ACOES)} no BOVA11 e na Selic. A "
         f"{MISTA} é uma carteira em teste que parte dessa mesma conta: 12 ações da Composite, 3 BDRs e 5% em Bitcoin. "
         "A oficial é a Composite.")
# fixed pt-BR decimals through a Styler (the finish review: "localized" dropped trailing zeros)
REAIS_DAS_POSICOES = ["Fechamento na troca (R$)", "Valor (R$)"]
PERCENTUAIS_DAS_POSICOES = ["Desde a troca", "Peso"]
COLUNAS_DAS_POSICOES = {"Qtd.": st.column_config.NumberColumn(format="%d")}


def _reais(valor: float) -> str:
    return "R$ " + formato.decimal(valor)


def _variacao(valor: float) -> str:
    """A metric's delta keeps the hyphen: Streamlit reads the fall from it."""
    return f"{valor:+.2%}".replace(".", ",")


def curvas_da_tela(curvas: pd.DataFrame) -> pd.DataFrame:
    """The screen's curves in reading order; the 12/3 only once its account exists."""
    nomes = [nome for nome in (CARTEIRA_PRINCIPAL, CONTA_NOVA, BOVA11, JURO) if nome != CONTA_NOVA or nome in curvas]
    return curvas[nomes].rename(columns={CARTEIRA_PRINCIPAL: NOME, CONTA_NOVA: MISTA})


def _ultimo_fechamento_comum(dias: pd.DatetimeIndex) -> pd.Timestamp:
    """The last close before the 12/3's own first trade: until then it is the Composite's account."""
    return dias[dias < INICIO_NOVA][-1]


def para_o_grafico(curvas: pd.DataFrame) -> pd.DataFrame:
    """The 12/3 drawn from where it leaves the Composite (the same line before it) and placed last: the theme colors a
    chart's curves by position, so BOVA11 and the Selic keep the colors they have in the backtest's charts."""
    if MISTA not in curvas:
        return curvas
    proprio = curvas[MISTA].where(curvas.index >= _ultimo_fechamento_comum(curvas.index))
    return curvas.drop(columns=MISTA).assign(**{MISTA: proprio})


def aviso_da_mista(curvas: pd.DataFrame) -> str | None:
    """When the 12/3 leaves the Composite's account and, after that, every curve's return since the last close the two
    shared (the cost of the change included)."""
    if MISTA not in curvas:
        return None
    if curvas.index[-1] < INICIO_NOVA:
        return (f"A {MISTA} parte da conta da Composite, com o mesmo dinheiro e as mesmas ações, e troca de carteira no "
                f"fechamento de {INICIO_NOVA:%d/%m/%Y}. Até lá, as duas são iguais.")
    comuns = curvas.loc[_ultimo_fechamento_comum(curvas.index):]
    desde = comuns.iloc[-1] / comuns.iloc[0] - 1.0
    return (f"A {MISTA} saiu da conta da Composite no fechamento de {INICIO_NOVA:%d/%m/%Y}. Desde o último dia em que "
            f"eram iguais, {comuns.index[0]:%d/%m/%Y}: "
            + ", ".join(f"{nome} {_variacao(desde[nome])}" for nome in (MISTA, *curvas.columns.drop(MISTA))) + ".")


def retornos(curvas: pd.DataFrame) -> pd.DataFrame:
    """``core.simulador.retornos_recentes`` with the whole period measured from the money invested, so the first buy's
    costs count and the number is the one on the headline card."""
    return retornos_recentes(curvas).assign(**{"Desde o início": curvas.iloc[-1] / CAPITAL_ACOES - 1.0})


def conta_da_composite(painel: Painel | None) -> pd.Series | None:
    """The Composite account's balance per session, or None before its first buy."""
    if painel is None or CARTEIRA_PRINCIPAL not in painel.curvas:
        return None
    return painel.curvas[CARTEIRA_PRINCIPAL]


def posicoes_da_composite(painel: Painel | None) -> pd.DataFrame | None:
    return None if painel is None else painel.posicoes.get(CARTEIRA_PRINCIPAL)


def _tabela_de_posicoes(posicoes: pd.DataFrame, nome: str, chave: str) -> None:
    st.markdown(f"**Posições da {nome}**")
    estilo, config = formato.br(filtrar(posicoes.rename_axis("Ativo"), chave),
                                {**dict.fromkeys(REAIS_DAS_POSICOES, formato.decimal),
                                 **dict.fromkeys(PERCENTUAIS_DAS_POSICOES, formato.percentual)})
    st.dataframe(estilo, width="stretch", column_config={**config, **COLUNAS_DAS_POSICOES}, placeholder=formato.TRACO,
                 alt=f"Ativos e caixa da {nome} no último fechamento")


def secao(painel: Painel | None) -> None:
    st.markdown(f"## Simulador: Composite, {MISTA}, BOVA11 e Selic")
    st.caption(SOBRE)
    if conta_da_composite(painel) is None:
        st.caption(f"Começa no fechamento de {INICIO:%d/%m/%Y}.")
        return
    if not painel.com_cdi:
        st.warning("Série da Selic indisponível agora: o caixa e a linha da Selic aparecem sem rendimento.")
    curvas = curvas_da_tela(painel.curvas)
    tabela = retornos(curvas)
    for coluna, nome in zip(st.columns(len(curvas.columns)), curvas, strict=True):
        coluna.metric(f"Patrimônio: {nome}", _reais(curvas[nome].iloc[-1]),
                      f"{_variacao(tabela.loc[nome, 'Desde o início'])} desde o início", border=True, height="stretch")
    estilo, config = formato.br(filtrar(tabela.rename_axis("Carteira"), "retornos_simulador"),
                                dict.fromkeys(tabela.columns, formato.percentual))
    st.dataframe(estilo, width="stretch", column_config=config, placeholder=formato.TRACO,
                 alt="Retorno do dia, da semana, do mês e desde o início, e "
                     "queda máxima da Composite, da 12/3, do BOVA11 e da Selic")
    if (aviso := aviso_da_mista(curvas)) is not None:
        st.caption(aviso)
    grafico, queda = st.columns(2)
    grafico.altair_chart(graficos.curvas_em_reais(para_o_grafico(curvas)),
                         alt="Patrimônio da Composite, da 12/3, do BOVA11 e da Selic, em reais, dia a dia")
    queda.altair_chart(graficos.quedas_em_percentual(para_o_grafico(quedas(curvas))),
                       alt="Queda da Composite, da 12/3, do BOVA11 e da Selic desde o pico")
    _tabela_de_posicoes(posicoes_da_composite(painel), NOME, "posicoes_composite")
    if CONTA_NOVA in painel.posicoes and curvas.index[-1] >= INICIO_NOVA:
        _tabela_de_posicoes(painel.posicoes[CONTA_NOVA], MISTA, "posicoes_12_3")
    st.markdown(f"**Posição no BOVA11:** {_reais(curvas[BOVA11].iloc[-1])}, o valor inteiro no ETF do Ibovespa, sem custos.")
    st.markdown(f"**Posição na Selic:** {_reais(curvas[JURO].iloc[-1])}, o valor inteiro rendendo a taxa diária.")
    st.caption(f"Último fechamento: {pd.Timestamp(curvas.index[-1]):%d/%m/%Y}.")
