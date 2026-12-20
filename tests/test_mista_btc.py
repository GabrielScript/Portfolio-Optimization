"""The 5% Bitcoin slice's research curve (scripts/mista_btc_avaliar.com_fatia)."""

import pandas as pd
import pytest

from scripts.mista_btc_avaliar import com_fatia

DIAS = pd.bdate_range("2026-01-05", periods=4)


def test_the_slice_drifts_and_goes_back_to_its_weight_at_each_rebalance():
    carteira = pd.Series([100.0, 110.0, 110.0, 121.0], index=DIAS)
    etf = pd.Series([10.0, 20.0, 20.0, 10.0], index=DIAS)
    valores = com_fatia(carteira, etf, [DIAS[0], DIAS[2]], peso=0.05, custo_bps=0.0)
    antes = 0.95 * 1.1 + 0.05 * 2.0
    assert valores.tolist() == pytest.approx([1.0, antes, antes, antes * (0.95 * 1.1 + 0.05 * 0.5)])


def test_the_first_buy_pays_for_everything_and_the_reset_only_for_what_moves():
    parado = pd.Series(1.0, index=DIAS)
    etf = pd.Series([10.0, 10.0, 20.0, 20.0], index=DIAS)
    valores = com_fatia(parado, etf, [DIAS[0], DIAS[2]], peso=0.05, custo_bps=10.0)
    assert valores.iloc[1] == pytest.approx(0.999)
    cheio = 0.999 * 1.05
    assert valores.iloc[2] == pytest.approx(cheio - 2 * (0.999 * 0.10 - 0.05 * cheio) * 0.001)
