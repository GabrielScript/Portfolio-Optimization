"""Net debt / EBITDA at a past month (docs/superpowers/specs/2026-12-17-divida-ebitda-design.md)."""

import numpy as np
import pandas as pd
import pytest

from core.divida_ebitda import nde_no_mes

MES = pd.Timestamp("2024-06-01")
SETORES = {"AAAA": "Utilidade Pública", "BBBB": "Consumo Cíclico", "CCCC": "Materiais Básicos",
           "BANC": "Financeiro", "DDDD": "Saúde"}


def _balanco(emissor: str, contas: dict[str, float], recebido: str = "2024-05-10",
             fim: str = "2024-03-31") -> list[dict]:
    return [{"issuer": emissor, "account": conta, "dt_refer": pd.Timestamp(fim), "value": valor,
             "available_from": pd.Timestamp(recebido)} for conta, valor in contas.items()]


def _fundamentos(*balancos: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([linha for balanco in balancos for linha in balanco])


def test_minus_net_debt_over_ebitda_on_every_class_of_the_issuer():
    # net debt 100 + 50 - 20 - 10 = 120; EBITDA 30 + |-10| = 40; signal -3
    fundamentos = _fundamentos(_balanco("AAAA", {"short_term_debt": 100.0, "long_term_debt": 50.0, "cash": 20.0,
                                                 "short_term_investments": 10.0, "ebit": 30.0, "depreciation": -10.0}))
    sinal = nde_no_mes(fundamentos, SETORES, MES, ["AAAA3", "AAAA4"])
    assert sinal.to_dict() == pytest.approx({"AAAA3": -3.0, "AAAA4": -3.0})


def test_net_cash_ranks_above_net_debt():
    fundamentos = _fundamentos(_balanco("AAAA", {"long_term_debt": 80.0, "ebit": 40.0}),
                               _balanco("BBBB", {"long_term_debt": 10.0, "cash": 50.0, "ebit": 20.0}))
    sinal = nde_no_mes(fundamentos, SETORES, MES, ["AAAA3", "BBBB3"])
    assert sinal["BBBB3"] == pytest.approx(2.0) and sinal["AAAA3"] == pytest.approx(-2.0)


def test_no_value_without_a_positive_ebitda():
    fundamentos = _fundamentos(_balanco("AAAA", {"long_term_debt": 80.0, "ebit": -40.0, "depreciation": -10.0}),
                               _balanco("BBBB", {"long_term_debt": 80.0, "depreciation": -10.0}))
    assert nde_no_mes(fundamentos, SETORES, MES, ["AAAA3", "BBBB3"]).empty


def test_banks_insurers_and_issuers_without_a_sector_have_no_value():
    contas = {"long_term_debt": 80.0, "ebit": 40.0}
    fundamentos = _fundamentos(_balanco("BANC", contas), _balanco("XXXX", contas), _balanco("CCCC", contas))
    sinal = nde_no_mes(fundamentos, SETORES, MES, ["BANC4", "XXXX3", "CCCC3"])
    assert list(sinal.index) == ["CCCC3"]


def test_only_statements_received_before_the_month():
    # the March statement arrives on the first day of the month: the December one is still the latest known
    antigo = _balanco("AAAA", {"long_term_debt": 10.0, "ebit": 10.0}, recebido="2024-02-20", fim="2023-12-31")
    novo = _balanco("AAAA", {"long_term_debt": 90.0, "ebit": 10.0}, recebido="2024-06-01", fim="2024-03-31")
    sinal = nde_no_mes(_fundamentos(antigo, novo), SETORES, MES, ["AAAA3"])
    assert sinal["AAAA3"] == pytest.approx(-1.0)


def test_a_candidate_without_a_statement_is_left_out():
    fundamentos = _fundamentos(_balanco("AAAA", {"long_term_debt": 10.0, "ebit": 10.0}))
    sinal = nde_no_mes(fundamentos, SETORES, MES, ["AAAA3", "DDDD3"])
    assert list(sinal.index) == ["AAAA3"] and not np.isnan(sinal["AAAA3"])
