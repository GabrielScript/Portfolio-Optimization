"""The "Deep Research" fictitious account (docs/superpowers/specs/2026-12-01-deep-research-ghost-design.md): its frozen
record and its names in the simulator, the email and the screen."""

from datetime import date

import pandas as pd
import pytest

from core import top5

# the report's "peso proposto" column, as registered
PESOS_DO_RELATORIO = {"SAUD3": 0.10, "JHSF3": 0.10, "LOGG3": 0.10, "TOTS3": 0.09, "CYRE3": 0.07, "VULC3": 0.07,
                      "CEAB3": 0.07, "PETR4": 0.07, "ALLD3": 0.06, "MLAS3": 0.06, "ITSA4": 0.06, "CXSE3": 0.05,
                      "UGPA3": 0.05, "LEVE3": 0.05}


def test_the_record_is_the_reports_table_trading_at_the_first_session_after_it():
    from core import deep_research_fantasma as fantasma
    registro = fantasma.registro()
    assert fantasma.CARTEIRA == "Deep Research"
    assert list(registro.columns) == top5.COLUNAS
    assert set(registro["data"]) == {pd.Timestamp("2026-12-02")} == {fantasma.INICIO}
    assert set(registro["base"]) == {pd.Timestamp("2026-12-01")}
    assert dict(zip(registro["ticker"], registro["peso"])) == pytest.approx(PESOS_DO_RELATORIO)
    assert registro["peso"].sum() == pytest.approx(1.0)


def test_the_committed_record_file_matches_the_module():
    from core import deep_research_fantasma as fantasma
    from scripts.manutencao import ARQUIVO_DEEP_RESEARCH
    gravado = top5.ler(ARQUIVO_DEEP_RESEARCH)
    pd.testing.assert_frame_equal(gravado.reset_index(drop=True), fantasma.registro().reset_index(drop=True))


def test_the_simulator_the_email_and_the_screen_know_the_account():
    from core import alerta_email, simulador
    from core import deep_research_fantasma as fantasma
    from ui import simulador as tela
    assert fantasma.CARTEIRA in simulador.CARTEIRAS and fantasma.CARTEIRA not in simulador.CARTEIRAS_COM_IR
    assert set(simulador.CARTEIRAS) <= set(alerta_email.CARTEIRAS)
    _, descricao = alerta_email.CARTEIRAS[fantasma.CARTEIRA]
    assert "relatório" in descricao and "14 ações" in descricao
    assert "Deep Research" in tela.SOBRE_AS_CARTEIRAS and "02/12/2026" in tela.SOBRE_AS_CARTEIRAS


def test_the_simulator_buys_the_record_at_its_close(tmp_path, monkeypatch):
    from core import deep_research_fantasma as fantasma
    from core.simulador import ler_ordens
    from scripts import manutencao as m
    (tmp_path / "lago").mkdir()
    (tmp_path / "paper-v3").mkdir()
    (tmp_path / "simulador").mkdir()
    papeis = list(PESOS_DO_RELATORIO)
    dias = pd.bdate_range("2026-11-30", periods=3)
    pd.DataFrame({"date": dias, **dict.fromkeys(papeis, 10.0), "BOVA11": 100.0}).to_parquet(
        tmp_path / m.ARQUIVO_CALENDARIO, index=False)
    for nome in ("composto", "conservadora"):
        pd.DataFrame({"data": "2026-10-27", "ticker": ["PETR4"], "peso": 1.0, "preco": 9.0}).to_csv(
            tmp_path / "paper-v3" / f"{nome}.csv", index=False)
    top5.acrescentar(tmp_path / m.ARQUIVO_DEEP_RESEARCH, fantasma.registro())
    monkeypatch.setattr("core.cdi_lago.daily_selic", lambda _anos, _hoje: pd.Series(dtype=float))
    novas = m.ordens_do_simulador(tmp_path, date(2026, 12, 2), ler_ordens(tmp_path / m.ARQUIVO_SIMULADOR))
    compradas = novas[novas["carteira"] == fantasma.CARTEIRA]
    assert set(compradas["data"]) == {fantasma.INICIO}
    assert set(compradas["ticker"]) == set(papeis) and (compradas["ordem"] > 0).all()
