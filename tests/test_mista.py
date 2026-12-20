"""The 12/3 ghost (core/mista.py): the Composite with 12 names plus the 3 US BDRs of highest 12-1 momentum (the user,
2026-11-07; DECISOES 298-299)."""

import pandas as pd
import pytest

from core import mista, top5
from core.composto import estrategia_por_nota
from core.risco import LIMITES

SETORES = {f"{letra}.SA": setor for letra, setor in zip("ABCDEFGHIJKLMNOP", ["Bancos", "Bancos", "Bancos", "Bancos",
                                                                              "Energia", "Energia", "Energia", "Saúde",
                                                                              "Varejo", "Varejo", "Mineração", "Telecom",
                                                                              "Saneamento", "Seguros", "Papel", "Logística"])}
NOTAS = pd.Series({ticker: float(16 - posicao) for posicao, ticker in enumerate(SETORES)})


def _treino() -> pd.DataFrame:
    datas = pd.bdate_range("2024-01-01", periods=300)
    passo = pd.Series(range(300), index=datas)
    return pd.DataFrame({ticker: 0.001 * ((passo + posicao) % 7 - 3) for posicao, ticker in enumerate(NOTAS.index)},
                        index=datas)


def _fechamentos(**caros: float) -> pd.DataFrame:
    """Raw closes of R$ 50 on the training sessions, except ``caros``."""
    return pd.DataFrame({ticker: caros.get(ticker.removesuffix(".SA"), 50.0) for ticker in NOTAS.index},
                        index=_treino().index)


def test_the_br_sleeve_is_the_composite_with_12_names_under_the_whole_portfolios_caps():
    # 4 banks in 12 names are 33% of the sleeve but 4/15 = 26.7% of the whole (DECISOES 298's addendum)
    assert (mista.NOMES_BR, mista.NOMES_EUA) == (12, 3)
    assert mista.limites_br().teto_setor == pytest.approx(LIMITES.teto_setor * 15 / 12)
    nota = lambda mes, candidatos: NOTAS.reindex(candidatos)       # noqa: E731
    pesos = mista.estrategia_br(nota, SETORES, _fechamentos())(_treino())
    esperado = estrategia_por_nota(nota, SETORES, nomes=12, limites=mista.limites_br())(_treino())
    pd.testing.assert_series_equal(pesos, esperado)
    assert (pesos > 0).sum() == 12 and sum(pesos[[f"{letra}.SA" for letra in "ABCD"]] > 0) == 4


def test_the_portfolio_is_one_fifteenth_per_name():
    br = pd.Series(1 / 12, index=[f"P{i}.SA" for i in range(12)])
    pesos = mista.combinar(br, ["MUTC34", "W1DC34", "ITLC34"])
    assert len(pesos) == 15 and pesos.to_numpy() == pytest.approx([1 / 15] * 15)
    assert pesos.sum() == pytest.approx(1.0)


def test_fewer_eligible_us_names_give_their_slots_to_the_br_sleeve():
    br = pd.Series(1 / 12, index=[f"P{i}.SA" for i in range(12)])
    pesos = mista.combinar(br, ["MUTC34"])
    assert pesos["MUTC34"] == pytest.approx(1 / 15)
    assert pesos.drop("MUTC34").to_numpy() == pytest.approx([(14 / 15) / 12] * 12)


def test_its_record_trades_from_the_first_session_after_the_registration():
    composto = pd.DataFrame({"data": pd.to_datetime(["2026-10-27"] * 2), "ticker": ["X", "Y"], "peso": 0.5})
    pesos = pd.Series(1 / 15, index=[*(f"P{i}.SA" for i in range(12)), "MUTC34", "W1DC34", "ITLC34"])
    registro = top5.registros_devidos(composto, top5.vazio(), lambda _data: pesos, mista.INICIO)
    assert mista.INICIO == pd.Timestamp("2026-11-09")
    assert set(registro["data"]) == {mista.INICIO} and set(registro["base"]) == {pd.Timestamp("2026-10-27")}
    assert "P0" in set(registro["ticker"]) and "MUTC34" in set(registro["ticker"])


def test_the_email_says_what_the_12_3_is():
    from core import alerta_email, simulador
    assert set(simulador.CARTEIRAS) <= set(alerta_email.CARTEIRAS)          # every account has a name in the email
    nome, descricao = alerta_email.CARTEIRAS["12/3"]
    assert "BDR" in descricao and "Imposto de Renda" in descricao


def test_the_price_cap_is_500_reais_on_the_last_raw_close_up_to_the_decision():
    assert mista.TETO_DE_PRECO == 500.0
    dias = pd.to_datetime(["2026-10-26", "2026-10-27", "2026-10-28"])
    fechamentos = pd.DataFrame({"NO_TETO": [600.0, 500.0, 600.0], "ACIMA": [100.0, 500.01, 100.0],
                                "SEM_NEGOCIO_NO_DIA": [150.0, None, 900.0], "SEM_PRECO": [None, None, 10.0]}, index=dias)
    assert mista.dentro_do_teto(fechamentos, dias[1]) == {"NO_TETO", "SEM_NEGOCIO_NO_DIA"}


def test_a_stock_above_the_cap_gives_its_slot_to_the_next_score_and_the_scores_do_not_change():
    vistos = []

    def nota(_mes, candidatos):
        vistos.append(set(candidatos))
        return NOTAS.reindex(candidatos)

    livre = mista.estrategia_br(nota, SETORES, _fechamentos())(_treino())
    com_teto = mista.estrategia_br(nota, SETORES, _fechamentos(E=550.0))(_treino())
    assert "E.SA" in livre.index and "E.SA" not in com_teto.index
    assert len(com_teto) == 12 and set(com_teto.index) - set(livre.index) == {"M.SA"}
    assert vistos == [set(NOTAS.index)] * 2         # the score still ranks every eligible name


def test_the_us_names_are_the_highest_momentum_within_the_cap():
    dias = pd.bdate_range("2025-06-02", "2026-10-27")
    passo = pd.Series(range(len(dias)), index=dias, dtype=float)
    precos = pd.DataFrame({nome: 1.0 + forca * passo for nome, forca in
                           {"CARO": 0.05, "A": 0.04, "B": 0.03, "C": 0.02, "D": 0.01}.items()})
    volume = pd.DataFrame(5e6, index=dias, columns=precos.columns)
    fechamentos = pd.DataFrame(50.0, index=dias, columns=precos.columns).assign(CARO=830.0)
    assert mista.escolher_eua_no_teto(precos, volume, fechamentos, dias[-1]) == ["A", "B", "C"]
    assert mista.escolher_eua_no_teto(precos, volume, fechamentos.assign(CARO=500.0), dias[-1]) == ["CARO", "A", "B"]


def test_the_email_states_the_cap():
    from core import alerta_email
    assert "R$ 500" in alerta_email.CARTEIRAS["12/3"][1]


def test_the_users_five_bdrs_are_candidates_and_pay_the_bdr_tax_but_stay_out_of_the_optimizer():
    from ativos_eua import CANDIDATAS_12_3, get_tickers_eua
    from core.simulador import TRIBUTADOS_15
    cinco = {"M1RN34", "P2AN34", "BIHA39", "Z1TA34", "M1PC34"}
    assert cinco <= set(CANDIDATAS_12_3) and len(CANDIDATAS_12_3) == len(set(CANDIDATAS_12_3)) == 37
    assert cinco <= TRIBUTADOS_15
    assert not {f"{papel}.SA" for papel in cinco} & set(get_tickers_eua())


def test_bitcoin_gets_five_percent_and_the_fifteen_names_share_the_rest():
    quinze = pd.Series(1 / 15, index=[*(f"P{i}.SA" for i in range(12)), "S1TX34", "ITLC34", "A1MD34"])
    pesos = mista.com_bitcoin(quinze)
    assert pesos["BITH11"] == pytest.approx(0.05) and len(pesos) == 16
    assert pesos.drop("BITH11").to_numpy() == pytest.approx([0.95 / 15] * 15)


def test_the_email_states_the_bitcoin_slice():
    from core import alerta_email
    assert "5% em Bitcoin" in alerta_email.CARTEIRAS["12/3"][1]


def test_the_new_account_is_the_composites_account_until_its_own_first_record():
    # the user, 2026-12-20: the new 12/3 arm starts from the Composite's current account, same money and same stocks
    from pathlib import Path

    from core import simulador
    raiz = Path(__file__).resolve().parents[1]
    ordens = simulador.ler_ordens(raiz / "simulador" / "ordens.csv")
    antes = ordens[ordens["data"] < mista.INICIO_NOVA].drop(columns="carteira")
    de = {nome: antes[ordens["carteira"] == nome].reset_index(drop=True) for nome in ("Composto", mista.CONTA_NOVA)}
    assert len(de["Composto"]) >= 15
    pd.testing.assert_frame_equal(de[mista.CONTA_NOVA], de["Composto"])
    registro = top5.ler(raiz / "simulador" / "mista_12_3_bitcoin.csv")
    primeiro = registro[registro["data"] == mista.INICIO_NOVA].set_index("ticker")["peso"]
    assert len(primeiro) == 16 and primeiro.sum() == pytest.approx(1.0) and primeiro["BITH11"] == pytest.approx(0.05)
    assert mista.CONTA_NOVA in simulador.CARTEIRAS_COM_IR
