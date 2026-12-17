"""The simulator's screen keeps the Composite, BOVA11 and the Selic only (the user, 2026-12-17)."""

import pandas as pd
import pytest

from core.simulador import Painel
from ui import simulador


def _painel() -> Painel:
    dias = pd.to_datetime(["2026-11-03", "2026-11-04"])
    curvas = pd.DataFrame({"Composto": [9978.53, 10050.0], "DeepSeek": [1.0, 1.0], "BOVA11": [10000.0, 9900.0],
                           "Selic": [10000.0, 10005.0]}, index=dias)
    return Painel(curvas, {"Composto": pd.DataFrame({"Qtd.": [73.0]}, index=["JHSF3"])}, True)


def test_only_the_composite_bova11_and_the_selic_reach_the_screen():
    assert list(simulador.curvas_da_tela(_painel().curvas).columns) == ["Composite", "BOVA11", "Selic"]


def test_the_return_since_the_start_counts_the_first_buys_costs_like_the_headline_card():
    tabela = simulador.retornos(simulador.curvas_da_tela(_painel().curvas))
    assert tabela.loc["Composite", "Desde o início"] == pytest.approx(0.005)       # 10,050 over the 10,000 invested
    assert tabela.loc["Selic", "Desde o início"] == pytest.approx(0.0005)


def test_before_the_first_buy_there_is_no_account():
    assert simulador.conta_da_composite(None) is None and simulador.posicoes_da_composite(None) is None
    assert simulador.conta_da_composite(_painel()).iloc[-1] == 10050.0
