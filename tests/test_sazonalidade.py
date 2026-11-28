"""Return seasonality (docs/superpowers/specs/2026-11-28-return-seasonality-design.md)."""

import numpy as np
import pandas as pd
import pytest

MESES = pd.date_range("2000-01-01", "2012-12-01", freq="MS")


def _retornos(junho: float = 0.05) -> pd.DataFrame:
    """AAAA3 earns ``junho`` every June and 0 otherwise; BBBB3 earns 0.01 every month; CCCC3 starts in 2009."""
    a = pd.Series(np.where(MESES.month == 6, junho, 0.0), index=MESES)
    c = pd.Series(0.0, index=MESES).where(MESES >= "2009-01-01")
    return pd.DataFrame({"AAAA3": a, "BBBB3": 0.01, "CCCC3": c})


def test_the_monthly_score_is_the_same_month_mean_minus_the_names_mean_month_before_the_month():
    from core.sazonalidade import nota_sazonal
    nota = nota_sazonal(_retornos())(pd.Timestamp("2012-06-01"), ["AAAA3", "BBBB3", "CCCC3"])
    # 12 Junes of 0.05 among the 144 months before 06/2012 that the window holds (2000-01 to 2012-05)
    base = 12 * 0.05 / 149
    assert nota["AAAA3"] == pytest.approx(0.05 - base)
    assert nota["BBBB3"] == pytest.approx(0.0)
    assert "CCCC3" not in nota.index                       # 3 Junes < 5: no score


def test_the_score_never_reads_the_month_itself_or_later():
    from core.sazonalidade import nota_sazonal
    retornos = _retornos()
    alterado = retornos.copy()
    alterado.loc["2012-06-01":, "AAAA3"] = 9.0
    mes = pd.Timestamp("2012-06-01")
    assert nota_sazonal(alterado)(mes, ["AAAA3"]).equals(nota_sazonal(retornos)(mes, ["AAAA3"]))


def test_the_quarter_score_averages_the_next_three_calendar_months_same_month_means():
    from core.sazonalidade import nota_sazonal_trimestre
    nota = nota_sazonal_trimestre(_retornos())(pd.Timestamp("2012-04-01"), ["AAAA3", "BBBB3"])
    base = 12 * 0.05 / 147                                  # Junes before 04/2012 over the 147 months held
    assert nota["AAAA3"] == pytest.approx(0.05 / 3 - base)   # April, May, June: one June in three
    assert nota["BBBB3"] == pytest.approx(0.0)
    fora = nota_sazonal_trimestre(_retornos())(pd.Timestamp("2012-07-01"), ["AAAA3"])
    assert fora["AAAA3"] == pytest.approx(0.0 - 13 * 0.05 / 150)   # July to September holds no June
