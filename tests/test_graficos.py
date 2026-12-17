"""The live accounts' charts and return tables in Brazilian format (the finish review of 2026-11-06): R$ axes that do
not start at zero, dd/mm dates, drawdowns in percent, and a dash where an account is too young for the window."""

from pathlib import Path

import pandas as pd

from ui import graficos


def _curvas() -> pd.DataFrame:
    dias = pd.bdate_range("2026-11-03", periods=4)
    return pd.DataFrame({"Composto": [10000, 10020, 10050, 10067.6], "Selic": [10000, 10004, 10008, 10012]}, index=dias)


def test_the_money_chart_zooms_on_the_curves_with_brazilian_numbers_and_dates():
    spec = graficos.curvas_em_reais(_curvas()).to_dict()
    y, x = spec["encoding"]["y"], spec["encoding"]["x"]
    assert y["scale"]["zero"] is False and "R$" in y["title"]
    assert x["axis"]["format"] == "%d/%m" and x["axis"]["tickCount"] == {"interval": "day", "step": 1}   # one tick a day
    assert spec["config"]["locale"]["number"]["decimal"] == ","
    assert spec["config"]["locale"]["number"]["thousands"] == "."


def test_the_drawdown_chart_reads_in_percent():
    quedas = _curvas() / _curvas().cummax() - 1
    spec = graficos.quedas_em_percentual(quedas).to_dict()
    assert spec["encoding"]["y"]["axis"]["format"] == ".1%"
    assert "(%)" in spec["encoding"]["y"]["title"]


def test_return_tables_show_a_dash_for_a_window_the_account_has_not_lived():
    retornos = pd.DataFrame({"Dia": [0.0046, -0.0109], "Semana": [0.0089, None]}, index=["Composto", "Controle"])
    texto = graficos.percentuais_em_texto(retornos)
    assert texto.loc["Composto", "Dia"] == "0,46%" and texto.loc["Controle", "Dia"] == "\u22121,09%"
    assert texto.loc["Controle", "Semana"] == "\u2014"
    assert "None" not in texto.to_string()


def test_the_news_tone_chart_reads_in_brazilian_numbers_and_dates():
    # the whole-page review: st.line_chart wrote "-0.14" and "Fri 23 ... November"
    dias = pd.date_range("2026-11-02", periods=3)
    spec = graficos.tom_por_dia(pd.Series([-0.14, 0.45, 0.1], index=dias)).to_dict()
    assert spec["config"]["locale"]["number"]["decimal"] == ","
    assert spec["encoding"]["x"]["axis"]["format"] == "%d/%m"
    assert spec["encoding"]["y"]["axis"]["format"] == "+.2f" and "Tom" in spec["encoding"]["y"]["title"]


def test_a_measure_is_one_bar_per_curve_and_year_or_a_zero_line_for_the_selic():
    anos = pd.DataFrame({"Composite": [0.3, -0.1], "BOVA11": [0.05, 0.2], "Selic": [0.1, 0.12]}, index=[2024, 2025])
    pares = graficos.medida_por_ano(anos, "Retorno", True, False).to_dict()
    barras = pares["layer"][0]
    assert barras["encoding"]["y"]["axis"]["format"] == ".0%" and barras["encoding"]["y"]["title"] == "Retorno"
    assert barras["encoding"]["xOffset"]["field"] == "Curva"
    assert pares["config"]["locale"]["number"]["decimal"] == ","
    assert "range" not in barras["encoding"]["color"]["scale"]                 # the theme gives the colours
    sobre_a_selic = graficos.medida_por_ano(anos.assign(Selic=0.0), "Sharpe", False, True)
    assert set(sobre_a_selic.layer[0].data["Curva"]) == {"Composite", "BOVA11"}          # the Selic is the line, not empty bars
    assert sobre_a_selic.layer[1].data["Curva"].tolist() == ["Selic"]


def test_each_curve_keeps_its_colour_across_the_page_in_the_order_of_the_columns():
    # seen on the page, 2026-12-17: in alphabetical order BOVA11 took the Composite's blue in the simulator
    curvas = _curvas().rename(columns={"Composto": "Composite"}).assign(BOVA11=10000.0)[["Composite", "BOVA11", "Selic"]]
    for grafico in (graficos.curvas_em_reais(curvas), graficos.quedas_em_percentual(curvas / curvas.cummax() - 1)):
        cor = grafico.to_dict()["encoding"]["color"]
        assert cor["scale"] == {"domain": ["Composite", "BOVA11", "Selic"]}


def test_the_metatrader_chart_draws_the_composite_first():
    nomes = ["MetaTrader 5", "Composite (simulador)"]
    assert sorted(nomes)[0] == "Composite (simulador)"
    fonte = (Path(__file__).resolve().parents[1] / "ui" / "conta_mt5.py").read_text(encoding="utf-8")
    assert "curvas_em_reais(curvas[sorted(curvas)])" in fonte
