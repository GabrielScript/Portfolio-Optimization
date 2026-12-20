"""ui/alepha.py: the Composite's past results block, measured on the mean of the live curves' three rebalance phases
(the user, 2026-11-29)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.metrics import cagr
from core.periodos import media_das_fases
from ui import alepha, formato

TIMEOUT_S = 60


def _quadro() -> pd.DataFrame:
    """Three phases of one rule, 21 sessions apart, whose Composite grows 30%, 10% and 20% a year."""
    datas = pd.bdate_range("2020-01-01", "2023-12-29")
    anos = np.arange(len(datas)) / 252
    cripto = np.where(datas >= "2021-08-05", 50.0, np.nan)
    return pd.concat([pd.DataFrame({"fase": fase, "date": datas, "Conservadora": 1.15 ** anos,
                                    "Composto": (1 + taxa) ** anos, "BOVA11": 1.05 ** anos, "BITH11": cripto,
                                    "QBTC11": cripto, "CDI": 0.0004}).iloc[fase:]
                      for fase, taxa in ((0, 0.30), (21, 0.10), (42, 0.20))], ignore_index=True)


def _bloco(quadro):          # AppTest runs this function's source alone: no annotations from this module
    from ui.alepha import resultados
    resultados(quadro)


def _ao_ano(valor: float) -> str:
    return f"{valor:.1%}".replace(".", ",")


def test_the_composite_blocks_caption_quotes_the_mean_of_the_three_phases():
    quadro = _quadro()
    tela = AppTest.from_function(_bloco, args=(quadro,), default_timeout=TIMEOUT_S).run()
    legenda = next(texto.value for texto in tela.caption if "Ao ano no período inteiro" in texto.value)
    media = cagr(media_das_fases(quadro, ["Conservadora", "Composto"])["Composto"])
    assert f"Composite {_ao_ano(media)}" in legenda


def _curvas_e_selic() -> tuple[pd.DataFrame, pd.Series]:
    parte = media_das_fases(_quadro(), ("Composto",)).rename(columns={"Composto": "Composite"})
    parte["Composite"] *= 1 + 0.01 * np.sin(np.arange(len(parte)) / 7)         # some falls, for the downside measures
    selic = alepha.selic_diaria(parte, None)
    return parte[["Composite", "BOVA11"]].assign(Selic=(1 + selic).cumprod()), selic


def test_every_measure_of_the_picker_has_the_composite_bova11_and_the_selic_by_year_and_for_the_whole_period():
    # the user, 2026-12-17: charts comparing the risk and portfolio measures of the Selic, the Composite and BOVA11
    curvas, selic = _curvas_e_selic()
    assert list(alepha.MEDIDAS) == ["Retorno", "Volatilidade", "Queda máxima", "Pior mês", "Excesso sobre a Selic",
                                    "Sharpe", "Sortino"]
    for nome, medida in alepha.MEDIDAS.items():
        anos = alepha.valores_por_ano(curvas, selic, None, medida)
        periodo = alepha.valores_do_periodo(curvas, selic, anos, medida)
        assert list(anos.columns) == alepha.CURVAS and anos.index.tolist() == [2020, 2021, 2022, 2023], nome
        assert anos.notna().all().all() and periodo[alepha.CURVAS].notna().all(), nome


def test_the_selic_is_zero_in_the_measures_taken_over_it_and_the_excess_is_the_difference_of_the_returns():
    curvas, selic = _curvas_e_selic()
    por_ano = {nome: alepha.valores_por_ano(curvas, selic, None, medida) for nome, medida in alepha.MEDIDAS.items()}
    for nome in ("Excesso sobre a Selic", "Sharpe", "Sortino"):
        assert (por_ano[nome]["Selic"] == 0).all(), nome
    retorno = alepha.valores_do_periodo(curvas, selic, por_ano["Retorno"], alepha.MEDIDAS["Retorno"])
    excesso = alepha.valores_do_periodo(curvas, selic, por_ano["Excesso sobre a Selic"],
                                        alepha.MEDIDAS["Excesso sobre a Selic"])
    assert excesso["Composite"] == pytest.approx(retorno["Composite"] - retorno["Selic"])
    assert retorno["Composite"] == pytest.approx(cagr(curvas["Composite"]))


def test_the_selics_own_return_comes_from_the_published_rate_over_the_calendar_days():
    curvas, selic = _curvas_e_selic()
    juros = pd.DataFrame({"Selic": 0.00041}, index=pd.date_range("2019-12-01", "2023-12-31", freq="D"))
    anos = alepha.valores_por_ano(curvas, alepha.selic_diaria(curvas, juros), juros, alepha.MEDIDAS["Retorno"])
    assert anos.loc[2021, "Selic"] == pytest.approx(1.00041 ** 365 - 1, rel=2e-3)


def test_the_picker_redraws_the_three_numbers_in_the_measure_picked():
    tela = AppTest.from_function(_bloco, args=(_quadro(),), default_timeout=TIMEOUT_S).run()
    assert not tela.exception and len(tela.metric) == 3 and tela.metric[0].value.endswith("%")
    tela.selectbox(key="medida_da_comparacao").set_value("Sharpe").run()
    assert not tela.exception
    assert [m.label for m in tela.metric] == alepha.CURVAS and tela.metric[2].value == "0,00"
    assert not tela.metric[0].value.endswith("%")
    assert any("A Selic é a base desta medida" in texto.value for texto in tela.caption)


def test_the_return_table_has_each_window_the_curves_cover_and_the_whole_period():
    # the user, 2026-12-17: "está faltando as métricas de risco e retornos da composite", next to BOVA11 and the Selic
    curvas, _ = _curvas_e_selic()
    retornos = alepha.retornos_por_janela(curvas)
    assert list(retornos.columns) == alepha.CURVAS
    assert list(retornos.index) == ["Últimos 12 meses", "Últimos 3 anos", f"Desde {curvas.index[0]:%d/%m/%Y}"]     # 4 years: no 5
    fim = curvas.index[-1]
    ano = curvas["Composite"].loc[curvas.loc[:fim - pd.DateOffset(years=1)].index[-1]:]       # from the close a year before
    assert retornos.loc["Últimos 12 meses", "Composite"] == pytest.approx((ano.iloc[-1] / ano.iloc[0]) ** (252 / (len(ano) - 1)) - 1)
    assert retornos.iloc[-1]["Composite"] == pytest.approx(cagr(curvas["Composite"]))


def test_the_risk_table_agrees_with_the_picker_and_has_no_number_without_meaning():
    curvas, selic = _curvas_e_selic()
    risco = alepha.risco_do_periodo(curvas, selic)
    assert list(risco.columns) == alepha.CURVAS and list(risco.index) == list(alepha.RISCO)
    for nome, linha in (("Volatilidade", "Volatilidade ao ano"), ("Sharpe", "Sharpe"), ("Sortino", "Sortino"),
                        ("Queda máxima", "Queda máxima")):
        medida = alepha.MEDIDAS[nome]
        valores = alepha.valores_do_periodo(curvas, selic, alepha.valores_por_ano(curvas, selic, None, medida), medida)
        escrever = formato.percentual if medida.percentual else formato.decimal
        assert risco.loc[linha].tolist() == [escrever(valores[curva]) for curva in alepha.CURVAS], nome
    assert risco.loc["Beta", "BOVA11"] == "1,00" and risco.loc["Beta", "Selic"] == "0,00"
    assert risco.loc["Perda média nos 5% piores dias", "Selic"] == "0,00%"           # it never has a losing day
    assert risco.loc["Anos acima do BOVA11"].tolist() == ["4 de 4", formato.TRACO, "4 de 4"]


def test_the_block_shows_both_tables_and_explains_every_measure():
    tela = AppTest.from_function(_bloco, args=(_quadro(),), default_timeout=TIMEOUT_S).run()
    assert not tela.exception and len(tela.table) == 2
    assert [list(t.value.columns) for t in tela.table] == [alepha.CURVAS] * 2
    explicacao = tela.expander[0].markdown[0].value
    assert all(f"**{nome}**" in explicacao for nome in alepha.RISCO)


def test_without_the_curves_file_the_block_says_so():
    tela = AppTest.from_function(_bloco, args=(None,), default_timeout=TIMEOUT_S).run()
    assert not tela.exception and any("Sem as curvas" in texto.value for texto in tela.caption)


def _quadro_com_a_mista() -> pd.DataFrame:
    """The 12/3 exists from mid-2021 in each phase (Bitcoin's ETF), 25%, 15% and 35% a year."""
    quadro = _quadro()
    anos = quadro.groupby("fase").cumcount() / 252
    taxa = quadro["fase"].map({0: 0.25, 21: 0.15, 42: 0.35})
    inicio = quadro["fase"].map({0: pd.Timestamp("2021-10-27"), 21: pd.Timestamp("2021-08-26"),
                                 42: pd.Timestamp("2021-09-27")})
    return quadro.assign(**{"12/3": ((1 + taxa) ** anos).where(quadro["date"] >= inicio)})


def test_the_12_3_is_compared_with_the_others_only_over_the_years_it_has():
    # the user, 2026-12-20: the 12/3 in the backtest and the measures, on the same period as the Composite
    curvas, selic = alepha.curvas_com_a_mista(_quadro_com_a_mista(), None)
    assert list(curvas.columns) == ["Composite", "12/3", "BOVA11", "Selic"]
    assert curvas.index[0] == pd.Timestamp("2021-10-27") and curvas.notna().all().all()      # the latest phase's start
    assert cagr(curvas["12/3"]) == pytest.approx(0.25, abs=0.01) and cagr(curvas["BOVA11"]) == pytest.approx(0.05)
    assert selic.index.equals(curvas.index)
    risco = alepha.risco_do_periodo(curvas, selic)
    assert list(risco.columns) == list(curvas.columns) and risco.loc["Anos acima do BOVA11", "12/3"] == "3 de 3"


def test_the_block_of_the_12_3_has_its_own_curve_tables_and_picker_and_says_what_it_is_worth():
    tela = AppTest.from_function(_bloco, args=(_quadro_com_a_mista(),), default_timeout=TIMEOUT_S).run()
    assert not tela.exception and len(tela.table) == 4 and len(tela.get("plotly_chart")) == 2
    assert [list(t.value.columns) for t in tela.table][2:] == [["Composite", "12/3", "BOVA11", "Selic"]] * 2
    assert alepha.TITULO_DA_MISTA in [m.value for m in tela.markdown]
    aviso = next(c.value for c in tela.caption if "não passou" in c.value)
    assert "27/10/2021" in aviso and "15%" in aviso and "1% em Bitcoin" in aviso
    tela.selectbox(key="medida_da_comparacao_12_3").set_value("Sharpe").run()
    assert not tela.exception and [m.label for m in tela.metric][3:] == ["Composite", "12/3", "BOVA11", "Selic"]
    assert tela.metric[0].value.endswith("%") and not tela.metric[3].value.endswith("%")


def test_without_the_12_3_in_the_file_its_block_stays_out():
    tela = AppTest.from_function(_bloco, args=(_quadro(),), default_timeout=TIMEOUT_S).run()
    assert alepha.TITULO_DA_MISTA not in [m.value for m in tela.markdown] and len(tela.table) == 2
