"""The Composite without one leg at a time (docs/superpowers/specs/2026-12-17-composite-leave-one-out-design.md)."""

import numpy as np
import pandas as pd
import pytest

from core.composto_pernas import PERNAS, conservadora_sem, nota_sem
from core.qubo_universo import composite_score
from core.sinais import conservadora, momentum_12_1

MESES = pd.date_range("2020-01-01", periods=40, freq="MS")
MES = MESES[-1]
PAPEIS = list("ABCDEFGH")


def _painel_de_8_papeis() -> tuple[pd.DataFrame, pd.DataFrame]:
    """tests/test_sinais.py's panel: A-D low vol (+-1%), E-H high vol (+-8%); drift 0 to 3% a month from A to D and
    from E to H; dividend yield A-D = 8%, 2%, 6%, 0%, none for E-H."""
    sinal_do_mes = np.where(np.arange(len(MESES)) % 2 == 0, 1.0, -1.0)
    colunas = {}
    for papeis, amplitude in (("ABCD", 0.01), ("EFGH", 0.08)):
        for deriva, papel in zip((0.0, 0.01, 0.02, 0.03), papeis):
            colunas[papel] = deriva + amplitude * sinal_do_mes
    proventos = pd.DataFrame({"security": ["A", "B", "C"], "ex_date": [pd.Timestamp("2022-12-01").date()] * 3,
                              "yield": [0.08, 0.02, 0.06]})
    return pd.DataFrame(colunas, index=MESES), proventos


def _painel_aleatorio(semente: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    gerador = np.random.default_rng(semente)
    papeis = [f"P{i:02d}" for i in range(30)]
    retornos = pd.DataFrame(gerador.normal(0.01, gerador.uniform(0.02, 0.15, 30), (len(MESES), 30)), index=MESES,
                            columns=papeis)
    retornos.iloc[5, 3] = np.nan                                  # one name without the 36 months: not a candidate
    pagam = gerador.choice(papeis, 18)
    proventos = pd.DataFrame({"security": pagam, "yield": gerador.uniform(0.0, 0.05, 18),
                              "ex_date": [(MES - pd.DateOffset(days=int(d))).date()
                                          for d in gerador.integers(1, 360, 18)]})
    return retornos, proventos


@pytest.mark.parametrize("semente", [0, 1, 2])
def test_with_no_leg_removed_it_is_the_conservadora(semente):
    retornos, proventos = _painel_aleatorio(semente)
    pd.testing.assert_series_equal(conservadora_sem(retornos, proventos, MES, retornos.columns, None),
                                   conservadora(retornos, proventos, MES, retornos.columns))


def test_without_dividends_the_low_vol_half_plus_the_momentum_rank_inside_it():
    retornos, proventos = _painel_de_8_papeis()
    nota = conservadora_sem(retornos, proventos, MES, PAPEIS, "dividendos")
    assert nota.to_dict() == pytest.approx({"A": 1.25, "B": 1.5, "C": 1.75, "D": 2.0,
                                            "E": 0.25, "F": 0.5, "G": 0.75, "H": 1.0})


def test_without_momentum_the_low_vol_half_plus_the_dividend_rank_inside_it():
    # E-H pay nothing: tied at the mean rank
    retornos, proventos = _painel_de_8_papeis()
    nota = conservadora_sem(retornos, proventos, MES, PAPEIS, "momento")
    assert nota.to_dict() == pytest.approx({"A": 2.0, "B": 1.5, "C": 1.75, "D": 1.25,
                                            "E": 0.625, "F": 0.625, "G": 0.625, "H": 0.625})


def test_without_low_vol_the_mean_of_the_dividend_and_momentum_ranks_over_all_candidates():
    # dividend yield over the eight: D and E-H tie at 0 (mean rank 3 of 8), B 6, C 7, A 8
    retornos, proventos = _painel_de_8_papeis()
    posto_momento = momentum_12_1(retornos, MES)[PAPEIS].rank(pct=True)
    posto_dy = pd.Series({"A": 1.0, "B": 0.75, "C": 0.875, "D": 0.375, "E": 0.375, "F": 0.375, "G": 0.375,
                          "H": 0.375})
    nota = conservadora_sem(retornos, proventos, MES, PAPEIS, "baixa_vol")
    assert nota.to_dict() == pytest.approx(((posto_dy + posto_momento) / 2.0).to_dict())


def test_an_unknown_leg_is_refused():
    retornos, proventos = _painel_de_8_papeis()
    with pytest.raises(ValueError):
        conservadora_sem(retornos, proventos, MES, PAPEIS, "qualidade")
    with pytest.raises(ValueError):
        nota_sem("qualidade", retornos, proventos, lambda m, c: pd.Series(dtype=float),
                 lambda m, c: pd.Series(dtype=float))


def _sinais_fixos(semente: int):
    gerador = np.random.default_rng(semente)
    valores = pd.Series(gerador.normal(size=8), index=PAPEIS)
    return lambda mes, candidatos: valores.reindex(candidatos)


def test_without_value_the_score_ignores_the_value_signal_and_keeps_growth():
    retornos, proventos = _painel_de_8_papeis()
    crescimento = _sinais_fixos(1)
    com_um = nota_sem("valor", retornos, proventos, _sinais_fixos(2), crescimento)(MES, PAPEIS)
    com_outro = nota_sem("valor", retornos, proventos, _sinais_fixos(3), crescimento)(MES, PAPEIS)
    esperado = composite_score(lambda m, c: conservadora(retornos, proventos, m, c), crescimento)(MES, PAPEIS)
    pd.testing.assert_series_equal(com_um, com_outro)
    pd.testing.assert_series_equal(com_um, esperado)


def test_without_growth_the_score_ignores_the_growth_signal_and_keeps_value():
    retornos, proventos = _painel_de_8_papeis()
    valor = _sinais_fixos(2)
    com_um = nota_sem("crescimento", retornos, proventos, valor, _sinais_fixos(1))(MES, PAPEIS)
    esperado = composite_score(lambda m, c: conservadora(retornos, proventos, m, c), valor)(MES, PAPEIS)
    pd.testing.assert_series_equal(com_um, esperado)


@pytest.mark.parametrize("perna", ["baixa_vol", "dividendos", "momento"])
def test_a_conservadora_leg_removed_keeps_value_and_growth(perna):
    retornos, proventos = _painel_de_8_papeis()
    valor, crescimento = _sinais_fixos(2), _sinais_fixos(1)
    nota = nota_sem(perna, retornos, proventos, valor, crescimento)(MES, PAPEIS)
    esperado = composite_score(lambda m, c: conservadora_sem(retornos, proventos, m, c, perna), valor,
                               crescimento)(MES, PAPEIS)
    pd.testing.assert_series_equal(nota, esperado)


def test_the_five_legs():
    assert PERNAS == ("baixa_vol", "dividendos", "momento", "valor", "crescimento")
