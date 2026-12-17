"""
simulador.py - Screen of the fictitious account (``core.simulador``): the Composite next to the same money in the Selic
(the user, 2026-12-17; the other portfolios of the ledger go on being recorded, off the screen). UI strings are
Portuguese, like the rest of the app. It shows a measured past and promises nothing: a few weeks of returns are noise.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.simulador import CAPITAL_ACOES, INICIO, JURO, Painel, quedas, retornos_recentes
from ui import formato, graficos
from ui.filtros import filtrar

CARTEIRA_PRINCIPAL = "Composto"     # the Composite's name in the ledger
NOME = "Composite"                  # and on the screen
SOBRE = (f"Conta fictícia: R\\$ {formato.inteiro(CAPITAL_ACOES)} em ações da Composite desde {INICIO:%d/%m/%Y}, com "
         f"custos, ao lado dos mesmos R\\$ {formato.inteiro(CAPITAL_ACOES)} rendendo a Selic.")
# fixed pt-BR decimals through a Styler (the finish review: "localized" dropped trailing zeros)
REAIS_DAS_POSICOES = ["Fechamento na troca (R$)", "Valor (R$)"]
PERCENTUAIS_DAS_POSICOES = ["Desde a troca", "Peso"]
COLUNAS_DAS_POSICOES = {"Qtd.": st.column_config.NumberColumn(format="%d")}


def _reais(valor: float) -> str:
    return "R$ " + formato.decimal(valor)


def _variacao(valor: float) -> str:
    """A metric's delta keeps the hyphen: Streamlit reads the fall from it."""
    return f"{valor:+.2%}".replace(".", ",")


def composite_e_selic(curvas: pd.DataFrame) -> pd.DataFrame:
    return curvas[[CARTEIRA_PRINCIPAL, JURO]].rename(columns={CARTEIRA_PRINCIPAL: NOME})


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


def secao(painel: Painel | None) -> None:
    st.markdown("## Simulador: Composite e Selic")
    st.caption(SOBRE)
    if conta_da_composite(painel) is None:
        st.caption(f"Começa no fechamento de {INICIO:%d/%m/%Y}.")
        return
    if not painel.com_cdi:
        st.warning("Série da Selic indisponível agora: o caixa e a linha da Selic aparecem sem rendimento.")
    curvas = composite_e_selic(painel.curvas)
    tabela = retornos(curvas)
    colunas = st.columns(4)
    for coluna, nome in zip(colunas, (NOME, JURO)):
        coluna.metric(f"Patrimônio da {nome}", _reais(curvas[nome].iloc[-1]),
                      f"{_variacao(tabela.loc[nome, 'Desde o início'])} desde o início", border=True, height="stretch")
    for coluna, periodo in zip(colunas[2:], ("Dia", "Mês")):
        coluna.metric(f"Composite no {periodo.lower()}", formato.percentual_com_sinal(tabela.loc[NOME, periodo]),
                      f"Selic {formato.percentual_com_sinal(tabela.loc[JURO, periodo])}", delta_color="off", delta_arrow="off", border=True,
                      height="stretch")
    texto = graficos.percentuais_em_texto(tabela)
    st.dataframe(filtrar(texto.rename_axis("Carteira"), "retornos_simulador"), width="stretch",
                 column_config=graficos.colunas_de_texto(texto),
                 alt="Retorno do dia, da semana, do mês e desde o início, e queda máxima da Composite e da Selic")
    grafico, queda = st.columns(2)
    grafico.altair_chart(graficos.curvas_em_reais(curvas), alt="Patrimônio da Composite e da Selic, em reais, dia a dia")
    queda.altair_chart(graficos.quedas_em_percentual(quedas(curvas)), alt="Queda da Composite e da Selic desde o pico")
    st.markdown("**Posições da Composite**")
    visivel = filtrar(posicoes_da_composite(painel).rename_axis("Ativo"), "posicoes_composite")
    estilo, config = formato.br(visivel, {**dict.fromkeys(REAIS_DAS_POSICOES, formato.decimal),
                                          **dict.fromkeys(PERCENTUAIS_DAS_POSICOES, formato.percentual)})
    st.dataframe(estilo, width="stretch", column_config={**config, **COLUNAS_DAS_POSICOES},
                 alt="Ações e caixa da Composite no último fechamento")
    st.markdown(f"**Posição na Selic:** {_reais(curvas[JURO].iloc[-1])}, o valor inteiro rendendo a taxa diária.")
    st.caption(f"Último fechamento: {pd.Timestamp(curvas.index[-1]):%d/%m/%Y}.")
