"""Flow-induced trading of equity funds (docs/superpowers/specs/2026-11-28-fluxo-fundos-design.md)."""

import pandas as pd
import pytest

M = pd.Timestamp("2015-06-01")                      # the signal month


def _cotas() -> pd.DataFrame:
    linhas = [  # cnpj, subclass, month, inflow, outflow
        ("F1", "", "2015-02-01", 100.0, 0.0),        # m - 4: in
        ("F1", "", "2015-03-01", 0.0, 30.0),         # m - 3: in
        ("F1", "A", "2015-04-01", 50.0, 0.0),        # m - 2, two subclasses: both in
        ("F1", "B", "2015-04-01", 0.0, 20.0),
        ("F1", "", "2015-05-01", 1e9, 0.0),          # m - 1: never read
        ("F1", "", "2015-01-01", 1e9, 0.0),          # m - 5: out of the window
        ("F2", "", "2015-03-01", 0.0, 500.0),
        ("F3", "", "2015-05-01", 10.0, 0.0)]         # only m - 1: not a flow fund at m
    return pd.DataFrame(linhas, columns=["cnpj", "subclass", "month", "inflow", "outflow"]).assign(
        month=lambda d: pd.to_datetime(d["month"]))


def test_the_net_flow_sums_months_m4_to_m2_over_subclasses_and_leaves_out_funds_without_rows():
    from core.fluxos import fluxo_liquido
    fluxo = fluxo_liquido(_cotas(), M)
    assert fluxo.to_dict() == {"F1": pytest.approx(100.0 - 30.0 + 50.0 - 20.0), "F2": pytest.approx(-500.0)}


def _posicoes() -> pd.DataFrame:
    t = pd.Timestamp("2015-01-31")
    linhas = [  # cnpj, month, ticker, value
        ("F1", t, "AAAA3", 40.0), ("F1", t, "AAAA4", 20.0), ("F1", t, "BBBB3", 30.0),   # stocks 90 of nav 100
        ("F2", t, "BBBB3", 80.0), ("F2", t, "ZZZZ3", 10.0),                            # ZZZZ outside the universe
        ("F3", t, "AAAA3", 90.0),                                                      # equity, but no flows
        ("F4", t, "AAAA3", 10.0)]                                                      # 10% stocks: not equity
    return pd.DataFrame(linhas, columns=["cnpj", "month", "ticker", "value"]).assign(confid_until=pd.NaT)


def _navs() -> pd.DataFrame:
    t = pd.Timestamp("2015-01-31")
    return pd.DataFrame({"cnpj": ["F1", "F2", "F3", "F4"], "month": t, "nav": [100e6, 100e6, 100e6, 100e6]})


def _escalar(posicoes: pd.DataFrame) -> pd.DataFrame:
    return posicoes.assign(value=posicoes["value"] * 1e6)


def test_fit_is_each_flow_funds_exposure_times_its_net_flow_over_the_market_cap():
    from core.fluxos import painel_de_fluxos
    from core.melhores_ideias import publico_a_partir
    posicoes = _escalar(_posicoes())
    cotas = pd.concat([_cotas(), pd.DataFrame({"cnpj": ["F4"], "subclass": [""], "month": [pd.Timestamp("2015-03-01")],
                                            "inflow": [1e9], "outflow": [0.0]})], ignore_index=True)
    universo = pd.DataFrame({"month": M, "security": ["AAAA3", "AAAA4", "BBBB3", "CCCC3"]})
    caps = pd.DataFrame({"issuer": ["AAAA", "BBBB", "CCCC"], "month": M, "market_cap": [1e3, 2e3, 5e2]})
    painel = painel_de_fluxos(posicoes, _navs(), cotas, publico_a_partir(posicoes), caps, universo, [M],
                              corte=pd.Timestamp("2026-04-30")).set_index("issuer")
    f1, f2 = 100.0, -500.0
    assert painel.loc["AAAA", "fit"] == pytest.approx((40 + 20) / 100 * f1 / 1e3)       # classes summed
    assert painel.loc["BBBB", "fit"] == pytest.approx((30 / 100 * f1 + 80 / 100 * f2) / 2e3)
    assert painel.loc["CCCC", "fit"] == 0.0                                            # in the universe, not held
    assert "ZZZZ" not in painel.index
    # ownership counts every equity fund with a usable portfolio, flows or not (F3), never the non-equity F4
    assert painel.loc["AAAA", "ownership"] == pytest.approx((60e6 + 90e6) / 1e3)
    assert set(painel["flow_funds"]) == {2}


def test_a_portfolio_not_public_by_the_signal_month_is_not_used():
    from core.fluxos import painel_de_fluxos
    from core.melhores_ideias import publico_a_partir
    posicoes = _escalar(_posicoes())
    posicoes.loc[posicoes["cnpj"] == "F1", "confid_until"] = pd.Timestamp("2015-06-15")   # public only from 2015-07
    universo = pd.DataFrame({"month": M, "security": ["AAAA3", "BBBB3"]})
    caps = pd.DataFrame({"issuer": ["AAAA", "BBBB"], "month": M, "market_cap": [1e3, 2e3]})
    painel = painel_de_fluxos(posicoes, _navs(), _cotas(), publico_a_partir(posicoes), caps, universo, [M],
                              corte=pd.Timestamp("2026-04-30")).set_index("issuer")
    assert painel.loc["AAAA", "fit"] == 0.0
    assert painel.loc["BBBB", "fit"] == pytest.approx(80 / 100 * -500.0 / 2e3)
    assert set(painel["flow_funds"]) == {1}


def test_the_newey_west_t_of_the_mean_matches_statsmodels():
    import numpy as np
    import statsmodels.api as sm

    from core.fluxos import t_newey_west
    serie = pd.Series(np.random.default_rng(5).normal(0.01, 0.05, 150)).rolling(3, min_periods=1).mean()
    ajuste = sm.OLS(serie.to_numpy(), np.ones(len(serie))).fit(cov_type="HAC", cov_kwds={"maxlags": 6,
                                                                                        "use_correction": False})
    assert t_newey_west(serie, 6) == pytest.approx(float(ajuste.tvalues[0]), rel=1e-9)


def test_the_gate_is_two_sided_and_returns_the_sign_of_the_mean_ic():
    import numpy as np

    from core.fluxos import aprova_ic
    ruido = pd.Series(np.random.default_rng(7).normal(0.0, 0.08, 189))
    ruido = ruido - ruido.mean()
    assert aprova_ic(ruido - 0.03) == (True, -1)            # IC -0.03, t about -5: passes, buy the sold names
    assert aprova_ic(ruido + 0.03) == (True, 1)
    assert aprova_ic(ruido * 0.2 + 0.015) == (False, 1)     # t about 13 but |IC| under 0.02
    assert aprova_ic(ruido * 4.0 + 0.025) == (False, 1)     # |IC| above 0.02 but t under 2.24


def test_reading_the_holdings_in_chunks_gives_the_same_panel_as_reading_them_whole():
    from core.fluxos import agregar_em_lotes, painel_de_fluxos
    from core.melhores_ideias import publico_a_partir
    posicoes = _escalar(_posicoes())
    posicoes.loc[posicoes["cnpj"] == "F2", "confid_until"] = pd.Timestamp("2015-01-20")
    lotes = [posicoes.iloc[:2], posicoes.iloc[2:5], posicoes.iloc[5:]]       # F1 and F2 split across chunks
    agregado, publico = agregar_em_lotes(lambda i, colunas: lotes[i][colunas], len(lotes), _navs())
    assert set(agregado["cnpj"]) == {"F1", "F2", "F3"}                        # F4 is not an equity fund
    pd.testing.assert_series_equal(publico.sort_index(), publico_a_partir(posicoes).sort_index())
    universo = pd.DataFrame({"month": M, "security": ["AAAA3", "AAAA4", "BBBB3", "CCCC3"]})
    caps = pd.DataFrame({"issuer": ["AAAA", "BBBB", "CCCC"], "month": M, "market_cap": [1e3, 2e3, 5e2]})
    corte = pd.Timestamp("2026-04-30")
    inteiro = painel_de_fluxos(posicoes, _navs(), _cotas(), publico_a_partir(posicoes), caps, universo, [M], corte)
    em_lotes = painel_de_fluxos(agregado, _navs(), _cotas(), publico, caps, universo, [M], corte)
    pd.testing.assert_frame_equal(em_lotes, inteiro)
