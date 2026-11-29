"""The "Rényi-2" fictitious account (docs/superpowers/specs/2026-11-28-renyi2-ghost-design.md): its rule, its record
and its names in the simulator, the email and the screen."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from core import top5


def _treino(nomes: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    comum = rng.normal(0, 0.01, size=(300, 1))
    return pd.DataFrame(comum + rng.normal(0, 0.015, size=(300, len(nomes))), columns=nomes,
                        index=pd.bdate_range("2020-01-01", periods=300))


def _nota(mes, candidatos):
    return pd.Series(np.linspace(1, -1, len(candidatos)), index=candidatos)


def test_the_rule_is_the_composites_names_at_the_least_purity_weights():
    from core import renyi2_fantasma as fantasma
    from core.composto import estrategia_por_nota
    from core.qpo_teoremas import com_pesos_renyi2
    assert fantasma.CARTEIRA == "Rényi-2"
    nomes = [f"A{i:03d}3" for i in range(40)]
    setores = {nome: f"s{i % 8}" for i, nome in enumerate(nomes)}
    treino = _treino(nomes)
    pesos = fantasma.estrategia(_nota, setores)(treino)
    esperado = com_pesos_renyi2(estrategia_por_nota(_nota, setores), setores)(treino)
    pd.testing.assert_series_equal(pesos, esperado)
    assert set(pesos.index) == set(estrategia_por_nota(_nota, setores)(treino).index) and len(pesos) == 15
    assert pesos.sum() == pytest.approx(1.0) and pesos.max() <= 0.20 + 1e-9
    assert pesos.groupby([setores[p] for p in pesos.index]).sum().max() <= 0.30 + 1e-9


def test_its_record_trades_from_the_first_session_after_the_registration():
    from core import renyi2_fantasma as fantasma
    composto = pd.DataFrame({"data": pd.to_datetime(["2026-10-27"] * 2), "ticker": ["X", "Y"], "peso": 0.5})
    pesos = pd.Series(np.linspace(0.04, 0.0933333, 15), index=[f"P{i}.SA" for i in range(15)])
    registro = top5.registros_devidos(composto, top5.vazio(), lambda _data: pesos / pesos.sum(), fantasma.INICIO)
    assert fantasma.INICIO == pd.Timestamp("2026-11-30")
    assert set(registro["data"]) == {fantasma.INICIO} and set(registro["base"]) == {pd.Timestamp("2026-10-27")}
    assert len(registro) == 15 and registro["peso"].sum() == pytest.approx(1.0)


def test_the_simulator_the_email_and_the_screen_know_the_account():
    from core import alerta_email, simulador
    from core import renyi2_fantasma as fantasma
    from ui import simulador as tela
    assert fantasma.CARTEIRA in simulador.CARTEIRAS and fantasma.CARTEIRA not in simulador.CARTEIRAS_COM_IR
    assert set(simulador.CARTEIRAS) <= set(alerta_email.CARTEIRAS)
    nome, descricao = alerta_email.CARTEIRAS[fantasma.CARTEIRA]
    assert "15 ações da Composite" in descricao and "correla" in descricao
    assert "Rényi-2" in tela.SOBRE_AS_CARTEIRAS and "30/11/2026" in tela.SOBRE_AS_CARTEIRAS


def test_the_modules_the_app_imports_do_not_need_pyscipopt():
    # the Streamlit app's requirements.txt has no PySCIPOpt: the screen imports the account's module
    codigo = ("import sys; sys.modules['pyscipopt'] = None\n"
              "import core.renyi2_fantasma, core.qpo_teoremas, ui.simulador\n")
    feito = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
    assert feito.returncode == 0, feito.stderr[-400:]


def test_renyi2_weights_the_names_recorded_for_the_base_date():
    """The account reweights the Composite's names as recorded in paper-v3/composto.csv, not a recomputation that
    could differ after a code or data change (the 2026-11-29 review)."""
    from core import renyi2_fantasma as fantasma
    nomes = [f"A{i:03d}3" for i in range(40)]
    setores = {nome: f"s{i % 8}" for i, nome in enumerate(nomes)}
    gravados = nomes[20:35]                  # 15 names the rule's own score (_nota, highest first) would not pick
    pesos = fantasma.nos_nomes(gravados, setores)(_treino(nomes))
    assert set(pesos.index) == set(gravados)


def test_the_upkeep_hands_the_rule_the_composites_names_recorded_on_the_base_date(tmp_path, monkeypatch):
    from core import renyi2_fantasma
    from scripts import manutencao
    (tmp_path / "paper-v3").mkdir()
    pd.DataFrame({"data": ["2026-07-27", "2026-07-27", "2026-10-27", "2026-10-27"],
                  "ticker": ["X3", "Y3", "PETR4", "VALE3"], "peso": 0.5, "preco": 1.0}).to_csv(
        tmp_path / "paper-v3" / "composto.csv", index=False)
    monkeypatch.setattr(manutencao, "RAIZ", tmp_path)
    monkeypatch.setattr(renyi2_fantasma, "pesos_do_dia", lambda data, nomes: pd.Series(0.5, index=list(nomes)))
    assert manutencao._pesos_da_renyi2(pd.Timestamp("2026-10-27")).index.tolist() == ["PETR4", "VALE3"]
