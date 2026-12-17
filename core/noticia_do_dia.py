"""
noticia_do_dia.py - The main headline behind the day's move of the Brazilian market (the user, 2026-12-17), picked from
the scored headlines of ``core.sentimento.manchetes`` with fixed rules and no model call.

Two steps, the more direct first: (1) a headline of the session whose own text says the Ibovespa rose or fell in the
day's direction, one that also names a cause ("com", "após", "puxada por") before one that does not; (2) the macro
headline of the day with the strongest tone in the same direction. Step 2 is a coincidence of direction, not a proven
cause, and ``explica`` tells the screen which of the two it got. Information only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import pandas as pd

ESTAVEL = 0.001                 # a move under 0.10% has no direction to explain
ABERTURA = 10                   # B3's opening hour: an earlier headline still speaks of the session before
TOM_DO_INDICE = 0.3             # the least |tone| of a headline about the index
TOM_DA_MACRO = 0.5              # and of a macro headline, which only hints at the cause
TEMAS_MACRO = ("Juros e inflação", "Fiscal", "Câmbio", "Eleição e política", "Commodities e exterior")

_INDICE = r"\b(?:ibovespa|bolsa(?! de\b| fam))\b[^,;:]*?\b"
_SOBE = re.compile(_INDICE + r"(?:sob(?:e|em|iu)|alta|avan[çc]\w*|salt\w+|dispar\w+|ganh\w+|recuper\w+|valoriz\w+)\b", re.I)
_CAI = re.compile(_INDICE + r"(?:ca(?:i|em|iu)|queda|recu\w+|tomb\w+|despenc\w+|perde\w*|baixa|derret\w+|desab\w+)\b",
                  re.I)
_CAUSA = re.compile(r"\b(?:com|ap[óo]s|por|puxad\w+|pressionad\w+|diante|apoio|sob)\b", re.I)
# live pages, trade calls and questions do not say why the market moved; the index in dollars is another market, and a
# week's or month's return another window
_FORA = re.compile(r"ao vivo|day trade|mini.?[íi]ndice|confira|ibovespa em d[óo]lar|\?|% n[ao] (?:semana|m[êe]s|ano)\b", re.I)


@dataclass(frozen=True)
class NoticiaDoDia:
    titulo: str
    link: str | None
    fonte: str
    quando: pd.Timestamp        # when the headline was collected (Brasília)
    tema: str
    explica: bool               # True: the headline itself speaks of the index's move


def direcao(variacao: float) -> int:
    """+1 up, -1 down, 0 for a move under ``ESTAVEL`` or an unknown one."""
    if pd.isna(variacao) or abs(variacao) < ESTAVEL:
        return 0
    return 1 if variacao > 0 else -1


def principal(manchetes: pd.DataFrame | None, sessao: date, variacao: float) -> NoticiaDoDia | None:
    """The headline that best explains the move ``variacao`` of the session ``sessao``; None when the market barely
    moved or no headline of that day goes its way. ``manchetes``: ``core.manchetes_online.COLUNAS``."""
    sentido = direcao(variacao)
    if sentido == 0 or manchetes is None or manchetes.empty:
        return None
    do_dia = manchetes[(manchetes["quando"].dt.date == sessao) & manchetes["titulo"].notna()]
    do_dia = do_dia[~do_dia["titulo"].str.contains(_FORA)]
    do_dia = do_dia.assign(forca=do_dia["tom"].astype(float) * sentido)
    return _sobre_o_indice(do_dia, sentido) or _da_macro(do_dia)


def _sobre_o_indice(do_dia: pd.DataFrame, sentido: int) -> NoticiaDoDia | None:
    movimento = _SOBE if sentido > 0 else _CAI
    achados = [movimento.search(titulo) for titulo in do_dia["titulo"]]
    causas = [bool(achado and _CAUSA.search(titulo, achado.end()))
              for achado, titulo in zip(achados, do_dia["titulo"], strict=True)]
    fala_do_indice = pd.Series([achado is not None for achado in achados], index=do_dia.index, dtype=bool)
    candidatas = do_dia.assign(causa=causas)[fala_do_indice]
    candidatas = candidatas[(candidatas["forca"] >= TOM_DO_INDICE) & (candidatas["quando"].dt.hour >= ABERTURA)]
    return _primeira(candidatas, ["causa", "quando", "forca"], explica=True)


def _da_macro(do_dia: pd.DataFrame) -> NoticiaDoDia | None:
    candidatas = do_dia[do_dia["tema"].isin(TEMAS_MACRO) & (do_dia["forca"] >= TOM_DA_MACRO)]
    return _primeira(candidatas, ["forca", "quando"], explica=False)


def _primeira(candidatas: pd.DataFrame, ordem: list[str], explica: bool) -> NoticiaDoDia | None:
    if candidatas.empty:
        return None
    linha = candidatas.sort_values(ordem, ascending=False, kind="stable").iloc[0]
    link = linha["link"] if isinstance(linha["link"], str) and linha["link"] else None
    return NoticiaDoDia(linha["titulo"], link, str(linha["fonte"]), linha["quando"], linha["tema"], explica)
