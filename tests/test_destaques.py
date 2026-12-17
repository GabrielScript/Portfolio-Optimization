"""The four headline cards beside "O que é o Aleph Quant" (the user, 2026-12-17): the Composite's live validation, all
four from the simulator's account."""

import pandas as pd
import pytest

from ui import destaques


def _conta(valores=(9978.53, 10453.08, 10536.40)) -> pd.Series:
    return pd.Series(list(valores), index=pd.to_datetime(["2026-11-03", "2026-12-15", "2026-12-16"]))


def test_the_four_cards_are_the_gain_the_duration_and_the_two_balances_in_that_order():
    cartoes = destaques.numeros(_conta(), 10_000.0)
    assert [c.rotulo for c in cartoes] == ["Valorização", "Tempo de validação", "Patrimônio inicial (R$)",
                                           "Patrimônio atual (R$)"]
    # the gain is the current over the starting balance, costs included: the cards agree with each other
    assert [c.texto for c in cartoes] == ["+5,36%", "01m 13d", "10.000,00", "10.536,40"]
    assert [c.detalhe for c in cartoes] == ["", "3 pregões", "", ""]      # the sessions, on the duration's own card


def test_a_loss_reads_with_a_true_minus():
    assert destaques.numeros(_conta((9978.53, 9800.0, 9750.0)), 10_000.0)[0].texto == "−2,50%"


@pytest.mark.parametrize(("inicio", "fim", "texto"), [
    ("2026-11-03", "2026-11-03", "00m 00d"), ("2026-11-03", "2027-11-03", "01a 00m 00d"),
    ("2026-11-03", "2039-01-05", "12a 02m 02d"), ("2027-01-31", "2027-02-28", "01m 00d")])
def test_the_duration_reads_in_calendar_years_months_and_days(inicio, fim, texto):
    assert destaques.duracao(pd.Timestamp(inicio), pd.Timestamp(fim)) == texto


def test_one_session_is_singular():
    assert destaques.numeros(_conta().iloc[:1], 10_000.0)[1].detalhe == "1 pregão"


def test_without_the_account_no_card_is_invented():
    assert destaques.numeros(None, 10_000.0) == []
    assert "indisponível" in destaques.legenda(None)


def test_the_cards_say_their_period_and_terms_on_screen():
    legenda = destaques.legenda(_conta())
    assert "03/11/2026" in legenda and "16/12/2026" in legenda
    assert "conta fictícia" in legenda and "com custos" in legenda and "antes do Imposto de Renda" in legenda


def test_the_backtest_section_says_after_costs_like_the_engine_that_made_its_curves():
    # the finish review's data check (2026-11-06): the live curves charge 10 bps a side
    from pathlib import Path
    from scripts.avaliar_universo_dinamico import CFG_BT
    fonte = (Path(__file__).resolve().parents[1] / "ui" / "alepha.py").read_text(encoding="utf-8")
    assert CFG_BT.custo_bps > 0
    assert "antes de custos" not in fonte and fonte.count("depois de custos") >= 2
