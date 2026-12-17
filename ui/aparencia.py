"""
aparencia.py - The page's one appearance, "Royal cromado" (the user's design request of 2026-11-06; the only one since
2026-12-17, when the graphite and Streamlit-default options and their picker left): royal blue and silver with a lit
chrome edge, the name in gold, a slow flow and subtle floating light.

Streamlit has no API that sets the native theme, so the native light/dark (``.streamlit/config.toml``, switched in the
menu > Settings) stays underneath and writes the text, widgets and dataframes; this module repaints only the grounds,
the panels, the hairlines and the nameplate on top of it, in a light and a dark variant that follow the native type.
The quote band (``fita``) is the page's signature: the Composite's prices drifting back and forth under the nameplate.

UI strings are Portuguese, like the rest of the app.
"""

from __future__ import annotations

import html
import math
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# one emphasis ramp for numbers (the brief's magnitude ramp): headline figure, price, ticker, change and labels
RAMPA = ("2rem", "1.25rem", "1rem", "0.8125rem")

ALTA = {"dark": "#5BD69A", "light": "#0E6B3F"}
BAIXA = {"dark": "#FF8A7A", "light": "#A3301F"}
# the band's keyboard focus ring: at least 3:1 on every ground of its native type
FOCO_DA_FITA = {"dark": "#8FA8FF", "light": "#2A4FC8"}


@dataclass(frozen=True)
class Paleta:
    """The appearance in one native type. ``fundo``: the ground's gradient stops; ``painel``: the panel color (opaque,
    as tested; drawn with ``alfa``); ``fio``: the 1px hairline."""
    fundo: tuple[str, ...]
    painel: str
    alfa: float
    aurora: tuple[str, str]
    fio: str
    texto_secundario: str
    foco: str
    selecao: str
    alta: str
    baixa: str


# the brief's zone ramp: one silver ramp of seven steps per native type, lightest to darkest; every neutral of the
# page (secondary text, hairline, lit edge) is one of its steps
PRATA = {"dark": ("#EEF2FA", "#DCE3F0", "#C9D1E0", "#B7C2DA", "#8E9BB8", "#5A6A90", "#2A3556"),
         "light": ("#E3E8F1", "#C3CAD8", "#8A94A8", "#5A6478", "#44506B", "#26324F", "#0E1A3A")}

PALETAS: dict[str, Paleta] = {
    "dark": Paleta(("#060E27", "#0A1A4D", "#0B1F5C", "#071233"), "#0E1E56", 0.62,
                            ("rgba(58,95,217,0.30)", "rgba(150,170,220,0.14)"), "rgba(201,209,224,0.18)",
                            "#B7C2DA", "#8FA8FF", "rgba(58,95,217,0.45)", ALTA["dark"], BAIXA["dark"]),
    "light": Paleta(("#F4F7FC", "#EEF2F9", "#DCE4F3", "#E8EDF7"), "#FFFFFF", 0.78,
                             ("rgba(58,95,217,0.14)", "rgba(120,140,190,0.12)"), "rgba(14,26,58,0.14)",
                             "#44506B", "#2A4FC8", "rgba(58,95,217,0.22)", ALTA["light"],
                             BAIXA["light"]),
}


# the gold wordmark, produced by scripts/nome_dourado.py (the finish review: CSS gradient text read as a grey fade)
PASTA_DA_MARCA = Path(__file__).resolve().parents[1] / "marca"
NOME_DOURADO = {"dark": "nome-dourado-escuro.webp", "light": "nome-dourado-claro.webp"}


def tipo(valor: str | None) -> str:
    """The native theme type from ``st.context.theme.type``: ``"light"`` or ``"dark"`` (unknown reads as dark)."""
    return "light" if valor == "light" else "dark"


def paleta(tipo_nativo: str) -> Paleta:
    return PALETAS[tipo(tipo_nativo)]


def nome_dourado(tipo_nativo: str) -> Path:
    """The gold wordmark drawn for the native type's grounds."""
    return PASTA_DA_MARCA / NOME_DOURADO[tipo(tipo_nativo)]


def _rgba(cor: str, alfa: float) -> str:
    r, g, b = (int(cor.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alfa})"


def css(tipo_nativo: str) -> str:
    """The page's stylesheet over the native ``tipo_nativo``."""
    p = paleta(tipo_nativo)
    painel = _rgba(p.painel, p.alfa)
    paradas = ", ".join(f"{cor} {int(i * 100 / (len(p.fundo) - 1))}%" for i, cor in enumerate(p.fundo))
    sombra = "rgba(2,6,23,0.40)" if tipo(tipo_nativo) == "dark" else "rgba(14,26,58,0.08)"
    # the table canvas is painted in the native ground: blending it with the panel gives the table the panel's tone
    mistura = "lighten" if tipo(tipo_nativo) == "dark" else "darken"
    borda_acesa = _rgba(p.texto_secundario, 0.42)          # the lit silver edge of a panel: a hairline, never a stripe
    return f"""
.stApp {{ background: linear-gradient(160deg, {paradas}) fixed; }}
.stApp::before {{
  content: ""; position: fixed; inset: -20%; pointer-events: none; z-index: 0;
  background: radial-gradient(40% 35% at 30% 20%, {p.aurora[0]}, transparent 70%),
              radial-gradient(35% 30% at 78% 62%, {p.aurora[1]}, transparent 70%);
  animation: aq-aurora 38s ease-in-out infinite;
}}
@keyframes aq-aurora {{
  0%, 100% {{ transform: translate(-4%, -2%) scale(1); }}
  50% {{ transform: translate(4%, 3%) scale(1.08); }}
}}
[data-testid="stAppViewContainer"], [data-testid="stBottomBlockContainer"] {{ background: transparent; }}
[data-testid="stHeader"] {{ background: {p.fundo[0]}; border-bottom: 1px solid {p.fio}; z-index: 999990; }}
[data-testid="stMain"] {{ position: relative; z-index: 1; }}
[class*="st-key-aq-secao-"] {{
  background: {painel}; border: 1px solid {p.fio} !important; border-top-color: {borda_acesa} !important;
  border-radius: 18px; padding: clamp(18px, 2.4vw, 32px) !important; margin-top: 1.25rem;
  box-shadow: 0 14px 36px {sombra};
}}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ max-width: 78ch; }}
.st-key-aq-nome h1 {{
  position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap;
}}
.st-key-aq-nome img {{ max-width: min(520px, 86vw); height: auto; }}
.st-key-aq-nome > [data-testid="stElementContainer"]:first-child {{ margin-bottom: 14px; }}
[data-testid="stMetricValue"] {{ font-size: {RAMPA[0]}; font-weight: 700; font-variant-numeric: tabular-nums; }}
.st-key-aq-destaques [data-testid="stMetric"] {{ container-type: inline-size; }}
.st-key-aq-destaques [data-testid="stMetricValue"] {{ font-size: min({RAMPA[0]}, 11.5cqw); }}
[data-testid="stMetricLabel"], [data-testid="stMetricDelta"] {{ font-size: {RAMPA[3]}; }}
[data-testid="stMetricDelta"] {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
.st-key-aq-nome [data-testid="stCaptionContainer"] {{ color: {p.texto_secundario}; }}
[data-testid="stMarkdownContainer"] hr {{
  border: none; height: 1px; margin: 2.2rem 0;
  background: linear-gradient(90deg, transparent, {p.fio} 12%, {p.fio} 88%, transparent);
}}
[data-testid="stExpander"] details, [data-testid="stMetric"], [data-testid="stPlotlyChart"],
[data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {{
  background: transparent; border: 1px solid {p.fio}; border-radius: 14px;
}}
[data-testid="stMetric"] {{ padding: 10px 12px; }}
[data-testid="stPlotlyChart"] {{ padding: 10px 0; }}   /* drawn at the full width: side padding hid the last years */
[data-testid="stVegaLiteChart"] svg, [data-testid="stArrowVegaLiteChart"] svg {{ background-color: transparent !important; }}
[data-testid="stDataFrame"] {{ border: 1px solid {p.fio}; border-radius: 12px; overflow: hidden; }}
[data-testid="stDataFrame"] canvas {{ mix-blend-mode: {mistura}; }}
/* static tables: equal columns, so two tables line up, and figures to the right (Streamlit sets text to the left inline) */
[data-testid="stTable"] table {{ table-layout: fixed; width: 100%; font-variant-numeric: tabular-nums; }}
[data-testid="stTable"] :is(td, th[scope="col"]) {{ text-align: right !important; }}
[data-testid="stTable"] th[scope="col"] {{ font-size: {RAMPA[3]}; }}
[data-testid="stTable"] th:first-child {{ width: 27%; }}
[data-testid="stTable"] :is(td, th) {{ padding-inline: 6px; }}
@media (min-width: 640px) {{
  [data-testid="stTable"] th:first-child {{ width: 40%; }}
  [data-testid="stTable"] :is(td, th) {{ padding-inline: 8px; }}
}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ color: {p.texto_secundario}; opacity: 1; }}
[data-testid="stCaptionContainer"] a {{ color: {p.foco}; }}
::selection {{ background: {p.selecao}; }}
html, .stApp, [data-testid="stMain"] {{ scrollbar-color: {p.fio} transparent; }}
.stApp :focus-visible {{ outline: 2px solid {p.foco}; outline-offset: 2px; }}
@media (prefers-reduced-motion: reduce) {{
  .stApp::before {{ animation: none; }}
}}
"""


def _numero(valor: float, casas: int = 2) -> str:
    """Brazilian format: 1234.5 -> '1.234,50'."""
    return f"{valor:,.{casas}f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _item(ticker: str, preco: float, variacao: float, tipo_nativo: str) -> str:
    partes = [f'<b class="aq-t">{html.escape(ticker)}</b>', f'<span class="aq-p">R$ {_numero(preco)}</span>']
    if not math.isnan(variacao):
        pontos = round(variacao * 100, 2)            # a move that rounds to zero has no sign and no colour
        sinal, estilo = (("", "") if pontos == 0 else ("+", f' style="color:{ALTA[tipo_nativo]}"') if pontos > 0
                         else ("−", f' style="color:{BAIXA[tipo_nativo]}"'))
        partes.append(f'<span class="aq-v"{estilo}>{sinal}{_numero(abs(pontos))}%</span>')
    return f'<span class="aq-q">{"".join(partes)}</span>'


SEGUNDOS_POR_PAPEL = 6           # the band's pace: about 30 px a second on average, slow enough to read every quote
IDA_MINIMA = 40                  # seconds of one crossing, however few the quotes


def fita(tabela: pd.DataFrame, tipo_nativo: str, agora: float | None = None) -> str:
    """The quote band: each ``Ticker`` with its ``Cotação (R$)`` and ``Variação no dia``, drifting to the last quote and
    back, slowly and easing at both ends (the user, 2026-12-17). Paused on hover or focus; with the system's
    animations off it stands still and scrolls by hand. ``agora`` (seconds) sets the point of the cycle, so a redraw with new prices goes on from where the band was. Empty table, no
    band."""
    if tabela.empty:
        return ""
    t = tipo(tipo_nativo)
    itens = "".join(_item(ticker, preco, variacao, t) for ticker, preco, variacao in
                    zip(tabela["Ticker"], tabela["Cotação (R$)"].astype(float), tabela["Variação no dia"].astype(float),
                        strict=True))
    fio = PALETAS[t].fio                             # the one hairline alpha of the page
    fundo = "rgba(255,255,255,0.03)" if t == "dark" else "rgba(14,26,58,0.035)"
    ida = max(IDA_MINIMA, SEGUNDOS_POR_PAPEL * len(tabela))
    decorrido = (time.time() if agora is None else agora) % (2 * ida)
    return f"""<style>
.aq-fita {{ container-type: inline-size; overflow: hidden; border-top: 1px solid {fio}; border-bottom: 1px solid {fio};
  background: {fundo};
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent);
          mask-image: linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent); }}
.aq-trilho {{ display: flex; width: max-content; padding: 0 4cqw; will-change: transform;
  animation: aq-vaivem {ida}s ease-in-out -{decorrido:.1f}s infinite alternate; }}
.aq-fita:hover .aq-trilho, .aq-fita:focus-within .aq-trilho, .aq-fita:focus .aq-trilho {{ animation-play-state: paused; }}
.aq-fita:focus-visible {{ outline: 2px solid {FOCO_DA_FITA[t]}; outline-offset: -2px; }}
.aq-q {{ display: inline-flex; align-items: baseline; gap: 10px; padding: 12px 24px; border-right: 1px solid {fio};
  font-variant-numeric: tabular-nums; white-space: nowrap; }}
.aq-q:last-child {{ border-right: none; }}
.aq-t {{ font-family: Manrope, Inter, sans-serif; font-weight: 700; font-size: {RAMPA[2]}; }}
.aq-p {{ font-size: {RAMPA[1]}; font-weight: 500; }}
.aq-v {{ font-weight: 600; font-size: {RAMPA[3]}; }}
@keyframes aq-vaivem {{ from {{ transform: translateX(0); }} to {{ transform: translateX(min(0px, calc(100cqw - 100%))); }} }}
@media (prefers-reduced-motion: reduce) {{
  .aq-fita {{ overflow-x: auto; }} .aq-trilho {{ animation: none; }}
}}
</style>
<div class="aq-fita" role="region" tabindex="0" aria-label="Cotações das ações da Composite"><div class="aq-trilho">{itens}</div></div>"""


def chave_da_secao(nome: str) -> str:
    return f"aq-secao-{nome}"


def painel(nome: str):
    """A section of the page as a lit panel (styled by ``css``)."""
    import streamlit as st

    return st.container(border=True, key=chave_da_secao(nome))


def aplicar() -> str:
    """Injects the page's stylesheet over the native theme; returns the native type it was drawn for."""
    import streamlit as st

    nativo = tipo(st.context.theme.type)
    st.html(f"<style>{css(nativo)}</style>")
    return nativo
