"""
destaques.py - The four headline cards beside "O que é o Aleph Quant" (the user, 2026-12-17): the Composite's gain in
its live validation, how long it has run, the starting and the current balance. All four read the same curve, the
fictitious account the simulator section shows, so they always agree; without it no card is drawn. UI strings are
Portuguese.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from dateutil.relativedelta import relativedelta

from ui import formato


@dataclass(frozen=True)
class Numero:
    rotulo: str
    texto: str
    ajuda: str
    detalhe: str = ""        # a second line under the value


def duracao(inicio: pd.Timestamp, fim: pd.Timestamp) -> str:
    """Calendar time between two dates, years only once there is one: "01m 13d", "01a 02m 13d"."""
    passado = relativedelta(fim, inicio)
    anos = f"{passado.years:02d}a " if passado.years else ""
    return f"{anos}{passado.months:02d}m {passado.days:02d}d"


def numeros(conta: pd.Series | None, capital: float) -> list[Numero]:
    """``conta``: the Composite account's balance per session in R$; ``capital``: the money it started with, before the
    first buy's costs."""
    if conta is None or conta.empty:
        return []
    inicio, fim, atual = conta.index[0], conta.index[-1], float(conta.iloc[-1])
    return [Numero("Valorização", formato.percentual_com_sinal(atual / capital - 1),
                   "Valorização da estratégia Composite no período da validação: patrimônio atual dividido pelo inicial, já "
                   "com os custos de compra."),
            Numero("Tempo de validação", duracao(inicio, fim),
                   f"Anos, meses e dias entre {inicio:%d/%m/%Y} e {fim:%d/%m/%Y}, e os pregões da B3 nesse período.",
                   f"{len(conta)} {'pregão' if len(conta) == 1 else 'pregões'}"),
            Numero("Patrimônio inicial (R$)", formato.decimal(capital), f"Dinheiro fictício investido em {inicio:%d/%m/%Y}."),
            Numero("Patrimônio atual (R$)", formato.decimal(atual), f"Ações e caixa no fechamento de {fim:%d/%m/%Y}.")]


def legenda(conta: pd.Series | None) -> str:
    """The cards' period and terms, on screen (a real-money tool's first viewport keeps them visible)."""
    if conta is None or conta.empty:
        return "A conta de validação da Composite está indisponível agora."
    return (f"Validação ao vivo da Composite em conta fictícia, de {conta.index[0]:%d/%m/%Y} a "
            f"{conta.index[-1]:%d/%m/%Y}, com custos e antes do Imposto de Renda. Período curto: ainda não prova a "
            "estratégia.")


def mostrar(itens: list[Numero], nota: str = "") -> None:
    """Two by two cards, the explanation in each card's help, the period and terms under them."""
    import streamlit as st

    with st.container(key="aq-destaques"):          # the value's size follows the card's width (ui/aparencia.py)
        for linha in range(0, len(itens), 2):
            colunas = st.columns(2)
            for coluna, numero in zip(colunas, itens[linha:linha + 2]):
                coluna.metric(numero.rotulo, numero.texto, numero.detalhe or None, delta_color="off", delta_arrow="off",
                              help=numero.ajuda, border=True, height="stretch")
    if nota:
        st.caption(nota)
