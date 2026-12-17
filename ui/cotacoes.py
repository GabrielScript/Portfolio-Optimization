"""
cotacoes.py - The Composite's quotes now (the user, 2026-11-05): B3's last trade of the session (~15 min late,
``core.cotacao_b3``), or the official close once the session ended, next to the previous close and the day's change,
with each stock's weight and number of shares in the validation account (the user, 2026-12-17).

Information only (DECISOES 124): no order here. UI strings are Portuguese, like the rest of the app.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.simulador import CAPITAL_ACOES, INICIO
from ui import aparencia, formato
from ui.filtros import filtrar

TITULO = "## Cotações de agora: as ações da Composite"
PREGOES_PARA_FECHAMENTO = 10      # the window the last and the previous close come from
PESO, QUANTIDADE = "Peso na carteira", "Quantidade de ações"
CHAVE_DO_MOVIMENTO = "faixa_em_movimento"


def fechamento_anterior(cotacao: pd.Series, fechamentos: pd.Series) -> float:
    """The last close before the quote's session; NaN without a quote time or an earlier close."""
    if pd.isna(cotacao["horario"]):
        return float("nan")
    sessao = pd.Timestamp(cotacao["horario"]).tz_localize(None).normalize()
    antes = fechamentos.dropna().loc[lambda serie: serie.index < sessao]
    return float(antes.iloc[-1]) if len(antes) else float("nan")


def tabela_de_cotacoes(cotacoes: pd.DataFrame, fechamentos: pd.DataFrame, info: dict,
                       posicoes: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per ticker of ``cotacoes`` (``preco``, ``horario``): name and sector from ``info``, weight and shares
    from ``posicoes`` (``core.simulador.posicoes``: ``Peso`` and ``Qtd.`` by ticker without ".SA"), the quote, the close
    of the session before the quote's and the change between them. ``fechamentos``: dates x tickers."""
    linhas = []
    for ticker, cotacao in cotacoes.iterrows():
        papel = ticker.removesuffix(".SA")
        posicao = posicoes.loc[papel] if posicoes is not None and papel in posicoes.index else None
        anterior = fechamento_anterior(cotacao, fechamentos.get(ticker, pd.Series(dtype=float)))
        preco = float(cotacao["preco"])
        linhas.append({"Ticker": papel, "Empresa": info.get(ticker, {}).get("nome", ""),
                       "Setor": info.get(ticker, {}).get("setor", ""),
                       PESO: float("nan") if posicao is None else float(posicao["Peso"]),
                       QUANTIDADE: float("nan") if posicao is None else float(posicao["Qtd."]),
                       "Cotação (R$)": preco, "Fechamento anterior (R$)": anterior,
                       "Variação no dia": preco / anterior - 1,
                       "Horário": pd.Timestamp(cotacao["horario"]) if pd.notna(cotacao["horario"]) else pd.NaT})
    return pd.DataFrame(linhas)


def _faixa(lugar, tabela: pd.DataFrame, nativo: str) -> None:
    """The quote band and the switch that stops it, in the place kept for them under the name."""
    with lugar:
        if band := aparencia.fita(tabela, nativo, movendo=st.session_state.get(CHAVE_DO_MOVIMENTO, True)):
            st.html(band)
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.toggle("Faixa em movimento", value=True, key=CHAVE_DO_MOVIMENTO)


def secao(tickers: tuple[str, ...], fechamentos: pd.DataFrame, carregar, descartar, info: dict,
          posicoes: pd.DataFrame | None = None, faixa=None, nativo: str = "dark",
          referencia: str | None = None) -> pd.DataFrame:
    """The section: ``carregar(tickers, janela)`` and ``descartar(tickers, janela)`` are ``ui.servicos``'s cached quote
    loader and its per-portfolio clear; ``faixa``, a container higher on the page, gets the quote band. Returns the
    quotes, with ``referencia`` (the market's ETF) asked in the same request and left out of the table."""
    st.markdown(TITULO)
    if not tickers:
        st.caption("Sem a Composite registrada.")
        return pd.DataFrame(columns=["preco", "horario"])
    janela = fechamentos.tail(PREGOES_PARA_FECHAMENTO)
    pedidos = tickers if referencia is None else (*tickers, referencia)
    if st.button("Atualizar cotações", icon=":material/refresh:", key="atualizar_cotacoes"):
        descartar(pedidos, janela)
    with st.spinner("Buscando as cotações do dia…"):
        cotacoes = carregar(pedidos, janela)
    tabela = tabela_de_cotacoes(cotacoes.drop(index=[referencia], errors="ignore"), janela, info, posicoes)
    if faixa is not None:
        _faixa(faixa, tabela, nativo)
    estilo, config = formato.br(filtrar(tabela, "cotacoes"), {
        PESO: formato.percentual, QUANTIDADE: formato.inteiro, "Cotação (R$)": formato.decimal,
        "Fechamento anterior (R$)": formato.decimal, "Variação no dia": formato.percentual})
    st.dataframe(estilo, width="stretch", hide_index=True,
                 column_config={**config, "Horário": st.column_config.DatetimeColumn(format="DD/MM HH:mm")},
                 alt="Peso, quantidade, cotação de agora, fechamento anterior e variação no dia de cada ação da Composite")
    st.caption("Último negócio na B3 com atraso de cerca de 15 minutos; depois do pregão, o fechamento oficial. "
               f"Variação contra o fechamento do pregão anterior. Peso e quantidade: conta fictícia de "
               f"R$ {formato.inteiro(CAPITAL_ACOES)} que segue a Composite desde {INICIO:%d/%m/%Y}, com o peso no último "
               "fechamento (na compra, pesos iguais).")
    return cotacoes
