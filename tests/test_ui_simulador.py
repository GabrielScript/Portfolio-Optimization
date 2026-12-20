"""The simulator's screen: the Composite, the 12/3 (the user, 2026-12-20), BOVA11 and the Selic only (2026-12-17)."""

import pandas as pd
import pytest

from core.simulador import Painel
from ui import graficos, simulador


def _painel(dias: tuple[str, ...] = ("2026-11-03", "2026-12-18", "2026-12-21", "2026-12-22")) -> Painel:
    """The 12/3 is the Composite's account until the 21/12 close, its first own trade."""
    curvas = pd.DataFrame({"Composto": [9978.53, 10000.0, 10100.0, 10050.0], "12/3": [None, 1.0, 1.0, 1.0],
                           "12/3 + Bitcoin": [9978.53, 10000.0, 10090.0, 10600.0], "DeepSeek": [1.0] * 4,
                           "BOVA11": [10000.0, 10000.0, 9950.0, 9900.0], "Selic": [10000.0, 10002.0, 10003.0, 10005.0]},
                          index=pd.to_datetime(["2026-11-03", "2026-12-18", "2026-12-21", "2026-12-22"]))
    return Painel(curvas.loc[pd.to_datetime(list(dias))],
                  {"Composto": pd.DataFrame({"Qtd.": [73.0]}, index=["JHSF3"]),
                   "12/3 + Bitcoin": pd.DataFrame({"Qtd.": [14.0]}, index=["S1TX34"])}, True)


def test_only_the_composite_the_12_3_bova11_and_the_selic_reach_the_screen():
    assert list(simulador.curvas_da_tela(_painel().curvas).columns) == ["Composite", "12/3", "BOVA11", "Selic"]


def test_without_the_12_3_account_the_screen_still_shows_the_others():
    curvas = _painel().curvas.drop(columns="12/3 + Bitcoin")
    assert list(simulador.curvas_da_tela(curvas).columns) == ["Composite", "BOVA11", "Selic"]


def test_after_its_first_trade_the_12_3_is_compared_from_the_last_close_both_accounts_shared():
    texto = simulador.aviso_da_mista(simulador.curvas_da_tela(_painel().curvas))
    assert "18/12/2026" in texto and "12/3 +6,00%" in texto       # 10,600 over 10,000, its trade's costs included
    assert "Composite +0,50%" in texto and "BOVA11 -1,00%" in texto and "Selic +0,03%" in texto


def test_before_its_first_trade_the_screen_says_the_12_3_is_still_the_composites_account():
    curvas = simulador.curvas_da_tela(_painel(("2026-11-03", "2026-12-18")).curvas)
    texto = simulador.aviso_da_mista(curvas)
    assert "21/12/2026" in texto and "%" not in texto
    assert simulador.aviso_da_mista(curvas.drop(columns="12/3")) is None


def test_the_charts_draw_the_12_3_only_from_where_it_leaves_the_composite():
    curvas = simulador.curvas_da_tela(_painel().curvas)
    braco = simulador.para_o_grafico(curvas)["12/3"].dropna()
    assert braco.index[0] == pd.Timestamp("2026-12-18") and len(braco) == 3
    assert curvas["12/3"].notna().all()


def test_the_charts_keep_the_colors_bova11_and_the_selic_have_in_the_backtest():
    curvas = simulador.curvas_da_tela(_painel().curvas)
    assert list(simulador.para_o_grafico(curvas).columns) == ["Composite", "BOVA11", "Selic", "12/3"]


def test_the_return_since_the_start_counts_the_first_buys_costs_like_the_headline_card():
    tabela = simulador.retornos(simulador.curvas_da_tela(_painel().curvas))
    assert tabela.loc["Composite", "Desde o início"] == pytest.approx(0.005)       # 10,050 over the 10,000 invested
    assert tabela.loc["Selic", "Desde o início"] == pytest.approx(0.0005)


def test_before_the_first_buy_there_is_no_account():
    assert simulador.conta_da_composite(None) is None and simulador.posicoes_da_composite(None) is None
    assert simulador.conta_da_composite(_painel()).iloc[-1] == 10050.0


def test_a_fourth_curve_wraps_the_legend_so_a_phone_shows_every_name():
    curvas = simulador.curvas_da_tela(_painel().curvas)
    legenda = lambda quadro: graficos.curvas_em_reais(quadro).to_dict()["encoding"]["color"]["legend"]   # noqa: E731
    assert legenda(curvas)["columns"] == 2 and "columns" not in legenda(curvas.drop(columns="12/3"))
