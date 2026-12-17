"""
bolsa.py - Why the Brazilian market rose or fell (the user, 2026-12-17): BOVA11's move in the last session next to the
day's main headline (``core.noticia_do_dia``). The screen says when the headline itself explains the index and when it
is only the strongest news in the same direction. Information only. UI strings are Portuguese.
"""

from __future__ import annotations

import re
from datetime import date
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from core.noticia_do_dia import NoticiaDoDia, direcao, principal
from ui import formato

SEM_NOTICIA = "Nenhuma manchete do dia acompanha o movimento da bolsa até agora."
ESTABILIDADE = "Sem movimento relevante para explicar: a variação ficou abaixo de 0,10%."


def titulo(sessao: date, variacao: float, hoje: date, explica: bool) -> str:
    """The section's heading for the day's direction, in the present while the session is today's. "Por que" only over a
    headline that speaks of the index itself (``explica``)."""
    sentido, e_hoje = direcao(variacao), sessao == hoje
    quando = "hoje" if e_hoje else f"em {sessao:%d/%m}"
    if sentido == 0:
        return f"## A bolsa {'está' if e_hoje else 'ficou'} perto da estabilidade {quando}"
    verbo = {(1, True): "sobe", (1, False): "subiu", (-1, True): "cai", (-1, False): "caiu"}[(sentido, e_hoje)]
    return f"## Por que a bolsa {verbo} {quando}" if explica else f"## A bolsa {verbo} {quando}"


def _escapar(texto: str) -> str:
    """A headline as plain text inside Markdown: no link, colour, icon or math syntax of its own."""
    return re.sub(r"([\\`*_\[\]()#$<>~|:])", r"\\\1", " ".join(texto.split()))


def _link(endereco: str) -> str:
    return endereco.replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def _site(noticia: NoticiaDoDia) -> str:
    """The article's site; the collector's own name for the source when there is no link."""
    return urlsplit(noticia.link).netloc.removeprefix("www.") if noticia.link else noticia.fonte


def manchete(noticia: NoticiaDoDia) -> str:
    texto = _escapar(noticia.titulo)
    return f"### [{texto}]({_link(noticia.link)})" if noticia.link else f"### {texto}"


def procedencia(noticia: NoticiaDoDia) -> str:
    origem = f"{_site(noticia)}, coletada em {noticia.quando:%d/%m às %H:%M}. "
    if noticia.explica:
        return origem + "Principal manchete sobre a bolsa no mesmo sentido do pregão, escolhida automaticamente."
    return (origem + f"Ainda não há manchete que explique o pregão; esta é a notícia de maior peso do dia no mesmo "
            f"sentido (tema: {noticia.tema.lower()}). Não prova a causa.")


def secao(cotacao: pd.Series | None, anterior: float, manchetes: pd.DataFrame | None, hoje: date) -> None:
    """``cotacao``: BOVA11's ``preco`` and ``horario`` (``core.cotacao_b3``); ``anterior``: the close before it."""
    if cotacao is None or pd.isna(cotacao["horario"]) or pd.isna(anterior):
        st.markdown("## O dia da bolsa")
        st.caption("Cotação do BOVA11 indisponível agora.")
        return
    sessao = pd.Timestamp(cotacao["horario"]).date()
    variacao = float(cotacao["preco"]) / anterior - 1
    noticia = principal(manchetes, sessao, variacao)
    st.markdown(titulo(sessao, variacao, hoje, noticia is not None and noticia.explica))
    numero, texto = st.columns([1, 3], gap="large", vertical_alignment="center")
    numero.metric("BOVA11 (ETF do Ibovespa)", f"R$ {formato.decimal(cotacao['preco'])}",
                  f"{variacao:+.2%}".replace(".", ","), border=True)
    with texto:
        if noticia is not None:
            st.markdown(manchete(noticia))
            st.caption(procedencia(noticia))
        else:
            st.markdown(ESTABILIDADE if direcao(variacao) == 0 else SEM_NOTICIA)
