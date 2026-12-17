"""The page's one appearance, Royal cromado with the name in gold (the user, 2026-12-17): a slow flow and perfect contrast
over Streamlit's own light and dark. Contrast is held to WCAG 2.1 AA."""

import pandas as pd
import pytest

from tests.test_tema import contraste, tema_nativo
from ui import aparencia


@pytest.mark.parametrize("tipo", ["dark", "light"])
def test_every_palette_keeps_the_native_text_readable_on_its_ground_and_panels(tipo):
    # the CSS repaints grounds and panels only; Streamlit still writes the text, so both must agree
    paleta = aparencia.paleta(tipo)
    texto = tema_nativo(tipo)["textColor"]
    for fundo in (*paleta.fundo, paleta.painel):
        assert contraste(texto, fundo) >= 4.5, (fundo, texto)
        assert contraste(paleta.texto_secundario, fundo) >= 4.5, (fundo, paleta.texto_secundario)
        assert contraste(paleta.alta, fundo) >= 4.5 and contraste(paleta.baixa, fundo) >= 4.5, fundo


@pytest.mark.parametrize("tipo", ["dark", "light"])
def test_chart_colors_stay_visible_on_every_ground_of_the_palette(tipo):
    paleta = aparencia.paleta(tipo)
    for cor in tema_nativo(tipo)["chartCategoricalColors"]:
        for fundo in (*paleta.fundo, paleta.painel):
            assert contraste(cor, fundo) >= 3.0, (cor, fundo)


def test_the_css_moves_slowly_and_stops_for_reduced_motion():
    css = aparencia.css("dark")
    assert "@keyframes" in css and "prefers-reduced-motion: reduce" in css
    assert "::selection" in css and ":focus-visible" in css and "scrollbar-color" in css
    assert aparencia.css("light") != css       # the light variant has its own ground


def test_an_unknown_or_missing_theme_type_falls_back_to_dark():
    assert aparencia.tipo(None) == "dark" and aparencia.tipo("light") == "light" and aparencia.tipo("x") == "dark"


def test_the_quote_band_escapes_the_ticker():
    tabela = pd.DataFrame({"Ticker": ["<b>"], "Cotação (R$)": [1.0], "Variação no dia": [0.0]})
    assert "<b>" not in aparencia.fita(tabela, "dark")


def test_an_empty_quote_table_draws_no_band():
    assert aparencia.fita(pd.DataFrame(columns=["Ticker", "Cotação (R$)", "Variação no dia"]), "dark") == ""


def test_the_equity_chart_follows_the_theme_with_the_highlight_first_and_a_clear_ground():
    # no hard-coded black: Streamlit's theme gives the colorway (config.toml), the appearance shows through
    from visualizations import grafico_curvas_capital
    dias = pd.bdate_range("2024-01-01", periods=5)
    curvas = {"BOVA11": pd.Series([1, 2, 3, 4, 5.0], index=dias), "Composite": pd.Series([1, 1.1, 1.3, 1.2, 1.5], index=dias)}
    fig = grafico_curvas_capital(curvas, destaque="Composite")
    assert fig.data[0].name == "Composite" and fig.data[0].line.width > fig.data[1].line.width
    assert all(trace.line.color is None for trace in fig.data)
    assert fig.layout.paper_bgcolor == fig.layout.plot_bgcolor == "rgba(0,0,0,0)"
    import plotly.graph_objects as go
    assert fig.layout.template == go.Figure().layout.template             # the default: no plotly_dark under it


def test_the_top_bar_keeps_a_ground_so_the_page_does_not_scroll_under_the_logo():
    css = aparencia.css("dark")
    barra = css[css.index('[data-testid="stHeader"] {'):]
    assert f"background: {aparencia.paleta('dark').fundo[0]};" in barra.split("}")[0]   # opaque


def test_every_section_is_a_lit_panel_with_a_silver_top_edge_that_never_moves():
    # the whole page, not just the first viewport (the user's /goal, 2026-11-06): each section a panel on the floor
    css = aparencia.css("dark")
    assert '[class*="st-key-aq-secao-"]' in css and 'st-key-aq-secao-"]::before' not in css   # no stripe
    assert '[data-testid="stHeader"] { z-index: 999990' in css or "z-index: 999990" in css   # the bar stays on top
    assert "translate" not in css.split("@keyframes aq-aurora")[0]        # hover feedback never shifts layout
    assert "max-width: 78ch" in css                                       # readable measure for the prose


def test_the_band_pauses_on_keyboard_focus_too():
    tabela = pd.DataFrame({"Ticker": ["JHSF3"], "Cotação (R$)": [9.91], "Variação no dia": [0.05]})
    html = aparencia.fita(tabela, "dark")
    assert 'tabindex="0"' in html and ":focus-within" in html


def test_the_panel_helper_keys_each_section():
    import streamlit as st
    assert aparencia.chave_da_secao("mercado") == "aq-secao-mercado"
    assert callable(aparencia.painel) and st is not None


def test_native_charts_drop_their_black_ground_and_keep_their_width():
    # Streamlit paints the Vega svg with the native background (a black block on the royal panel, seen 2026-11-06);
    # padding on the chart box pushed the chart past the panel's right edge
    css = aparencia.css("dark")
    assert '[data-testid="stVegaLiteChart"] svg' in css and "background-color: transparent !important" in css
    regras = [r.split("{", 1) for r in css.split("}") if "{" in r]
    assert not [sel for sel, corpo in regras if "VegaLiteChart" in sel and "padding" in corpo]


def test_finish_review_the_nameplate_is_solid_type_and_the_grid_has_one_alpha():
    # the finish review (2026-11-06): the gradient "chrome" read as a grey fade, not metal; hover on panels taller
    # than the screen signals nothing and broke the one-alpha hairline grid
    for tipo in ("dark", "light"):
        css = aparencia.css(tipo)
        assert "background-clip: text" not in css and ":hover" not in css
    escuro = aparencia.paleta("dark").fio
    tabela = pd.DataFrame({"Ticker": ["JHSF3"], "Cotação (R$)": [9.91], "Variação no dia": [0.05]})
    assert escuro in aparencia.fita(tabela, "dark")


def test_numbers_follow_one_four_step_magnitude_ramp():
    assert aparencia.RAMPA == ("2rem", "1.25rem", "1rem", "0.8125rem")
    css = aparencia.css("dark")
    assert '[data-testid="stMetricValue"]' in css and "2rem" in css and '[data-testid="stMetricDelta"]' in css


@pytest.mark.parametrize("tipo", ["dark", "light"])
def test_the_band_focus_ring_is_visible_on_every_ground(tipo):
    # a focus indicator needs 3:1 against what is around it (the documenter found #6F8EF5 at 2.8:1 on platinum)
    tabela = pd.DataFrame({"Ticker": ["JHSF3"], "Cotação (R$)": [9.91], "Variação no dia": [0.05]})
    anel = aparencia.FOCO_DA_FITA[tipo]
    assert f"outline: 2px solid {anel}" in aparencia.fita(tabela, tipo)
    for fundo in aparencia.paleta(tipo).fundo:
        assert contraste(anel, fundo) >= 3.0, (anel, fundo)


@pytest.mark.parametrize("tipo", ["dark", "light"])
def test_neutrals_snap_to_one_seven_step_silver_ramp(tipo):
    # the brief's zone ramp: every neutral of an appearance is a step of one silver ramp per native type
    from tests.test_tema import _luminancia
    rampa = aparencia.PRATA[tipo]
    assert len(rampa) == 7 and len(set(rampa)) == 7
    brilhos = [_luminancia(cor) for cor in rampa]
    assert brilhos == sorted(brilhos, reverse=True)                       # lightest to darkest
    p = aparencia.paleta(tipo)
    assert p.texto_secundario in rampa
    r, g, b = (int(x) for x in p.fio.removeprefix("rgba(").split(",")[:3])
    assert f"#{r:02X}{g:02X}{b:02X}" in rampa                              # the hairline is a ramp step at one alpha


def test_no_black_and_gold_chart_code_is_left_behind():
    # the old world's palette (premium black, gold) lived on in unused chart builders (the documenter, 2026-11-06)
    from pathlib import Path
    import visualizations
    fonte = Path(visualizations.__file__).read_text(encoding="utf-8")
    assert not hasattr(visualizations, "CORES")
    assert "plotly_dark" not in fonte and "#0B0B0E" not in fonte and "#D4AF37" not in fonte


def test_the_eagle_keeps_clear_space_above_the_wordmark():
    # the second finish review: the eagle's tail touched the top of "Quant"
    css = aparencia.css("dark")
    # each image sits in its own element container: the eagle is the container's first child
    assert '.st-key-aq-nome > [data-testid="stElementContainer"]:first-child {{ margin-bottom: 14px; }}'.replace(
        "{{", "{").replace("}}", "}") in css


@pytest.mark.parametrize(("tipo", "modo"), [("dark", "lighten"), ("light", "darken")])
def test_tables_take_the_panel_tone_through_blending_their_canvas(tipo, modo):
    # dataframes are drawn on a canvas in the native ground color, which CSS cannot repaint; blending the canvas with
    # the panel behind it (lighten on night grounds, darken on platinum) gives the table the panel's tone while the
    # native text, lighter (dark) or darker (light) than the ground, stays as it is
    css = aparencia.css(tipo)
    assert f'[data-testid="stDataFrame"] canvas {{ mix-blend-mode: {modo}; }}' in css


def _tabela(**colunas) -> pd.DataFrame:
    return pd.DataFrame({"Ticker": ["JHSF3", "UGPA3", "XPTO3", "MLAS3"], "Cotação (R$)": [9.91, 29.95, 1234.5, 2.18],
                         "Variação no dia": [0.0498, -0.0212, float("nan"), -0.00001]} | colunas)


def test_the_quote_band_shows_each_ticker_price_and_change_in_brazilian_format():
    html = aparencia.fita(_tabela(), "dark")
    assert "JHSF3" in html and "R$ 9,91" in html and "+4,98%" in html
    assert "−2,12%" in html                                 # a real minus sign, not a hyphen
    assert "R$ 1.234,50" in html and html.count("XPTO3") == 1     # no change, no badge; one set, nothing repeated
    assert ">0,00%<" in html                                      # a move that rounds to zero has no sign
    assert aparencia.paleta("dark").alta in html


def test_the_band_drifts_to_the_last_quote_and_back_slowly_and_obeys_the_systems_animation_setting():
    # the user, 2026-12-17: back and forth, slow and progressive; it had stood still only because the owner's Windows had
    # animations off, so the system's setting rules again
    html = aparencia.fita(_tabela(), "dark", agora=0.0)
    assert "infinite alternate" in html and "ease-in-out" in html and "calc(100cqw - 100%)" in html
    parado = html[html.index("prefers-reduced-motion: reduce"):]
    assert "animation: none" in parado and "overflow-x: auto" in parado
    assert f"aq-vaivem {aparencia.IDA_MINIMA}s" in html
    quinze = pd.concat([_tabela()] * 4).head(15)
    assert "aq-vaivem 90s" in aparencia.fita(quinze, "dark")


def test_a_redraw_goes_on_from_where_the_band_was():
    assert "-5.0s" in aparencia.fita(_tabela(), "dark", agora=2 * aparencia.IDA_MINIMA * 7 + 5)


@pytest.mark.parametrize("tipo", ["dark", "light"])
def test_the_name_is_a_gold_raster_wordmark_with_the_text_kept_for_screen_readers(tipo):
    # the user, 2026-12-17: the big name in gold; the finish review: a produced asset (scripts/nome_dourado.py)
    import numpy as np
    from PIL import Image
    imagem = Image.open(aparencia.nome_dourado(tipo))
    assert imagem.mode == "RGBA" and imagem.height >= 120                     # @2x of a ~64 px nameplate
    assert 4 < imagem.width / imagem.height < 9                                # one line: "Aleph Quant"
    pixels = np.asarray(imagem).reshape(-1, 4).astype(float)
    r, g, b = np.median(pixels[pixels[:, 3] > 250][:, :3], axis=0)
    assert r > g > b and r - b > 60                                            # gold, not silver
    assert "clip: rect(0 0 0 0)" in aparencia.css(tipo)                        # the h1 stays, visually hidden


def test_there_is_one_appearance_and_no_picker():
    assert not [nome for nome in ("OPCOES", "GRAFITE", "PADRAO", "escolher") if hasattr(aparencia, nome)]


def test_the_plotly_frame_has_no_side_padding_because_the_chart_is_drawn_at_the_full_width():
    # seen on a phone, 2026-12-17: 12 px a side cut the curve's last two years
    assert '[data-testid="stPlotlyChart"] { padding: 10px 0; }' in aparencia.css("dark")


def test_captions_keep_their_full_contrast():
    # Streamlit draws captions at 60% opacity, which took the silver under 4.5:1 on the royal ground (seen 2026-12-17)
    css = aparencia.css("dark")
    assert "opacity: 1" in css[css.index('[data-testid="stCaptionContainer"], '):].split("}")[0]
