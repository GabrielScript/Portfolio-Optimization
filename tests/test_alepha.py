"""ui/alepha.py: the Composite's past results block, measured on the mean of the live curves' three rebalance phases
(the user, 2026-11-29)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from core.metrics import cagr
from core.periodos import media_das_fases
from ui import alepha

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


def test_every_measure_of_the_picker_has_the_composite_and_the_selic_by_year_and_for_the_whole_period():
    # the user, 2026-12-17: charts comparing the risk and portfolio measures of the Selic and the Composite
    curvas, selic = _curvas_e_selic()
    assert list(alepha.MEDIDAS) == ["Retorno", "Volatilidade", "Queda máxima", "Pior mês", "Excesso sobre a Selic",
                                    "Sharpe", "Sortino"]
    for nome, medida in alepha.MEDIDAS.items():
        anos = alepha.valores_por_ano(curvas, selic, None, medida)
        periodo = alepha.valores_do_periodo(curvas, selic, anos, medida)
        assert list(anos.columns) == ["Composite", "Selic"] and anos.index.tolist() == [2020, 2021, 2022, 2023], nome
        assert anos.notna().all().all() and periodo[["Composite", "Selic"]].notna().all(), nome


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


def test_the_picker_redraws_the_two_numbers_in_the_measure_picked():
    tela = AppTest.from_function(_bloco, args=(_quadro(),), default_timeout=TIMEOUT_S).run()
    assert not tela.exception and len(tela.metric) == 2 and tela.metric[0].value.endswith("%")
    tela.selectbox(key="medida_contra_selic").set_value("Sharpe").run()
    assert not tela.exception
    assert tela.metric[1].label == "Selic no período inteiro" and tela.metric[1].value == "0,00"
    assert not tela.metric[0].value.endswith("%")
    assert any("A Selic é a base desta medida" in texto.value for texto in tela.caption)


def test_without_the_curves_file_the_block_says_so():
    tela = AppTest.from_function(_bloco, args=(None,), default_timeout=TIMEOUT_S).run()
    assert not tela.exception and any("Sem as curvas" in texto.value for texto in tela.caption)
