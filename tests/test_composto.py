"""The Conservadora's portfolio rule ordered by another score (docs/superpowers/specs/2026-10-28-composto-crescimento-design.md)."""

import numpy as np
import pandas as pd
import pytest

NOMES = ["AAAA3", "BBBB3", "CCCC3", "DDDD3", "EEEE3", "FFFF3", "GGGG3"]


def _treino(nomes: list[str], fim: str = "2021-02-26", pregoes: int = 300, escala: float = 0.01) -> pd.DataFrame:
    gerador = np.random.default_rng(0)
    datas = pd.bdate_range(end=fim, periods=pregoes)
    return pd.DataFrame(gerador.normal(0.0, escala, (pregoes, len(nomes))), index=datas, columns=nomes)


def test_the_strategy_takes_the_top_names_of_the_months_score_among_the_engines_eligible_names_equal_weights():
    from core.composto import estrategia_por_nota
    vistos = []

    def nota(mes, candidatos):
        vistos.append((mes, list(candidatos)))
        return pd.Series(dict(zip(NOMES, [6.0, 1.0, 5.0, 4.0, 3.0, 2.0, 9.0]))).reindex(list(candidatos))

    setores = dict(zip(NOMES, ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]))
    pesos = estrategia_por_nota(nota, setores, nomes=5, por_setor=1)(_treino(NOMES[:6]))     # GGGG3 not eligible
    assert vistos == [(pd.Timestamp("2021-02-01"), NOMES[:6])]
    assert pesos.to_dict() == {nome: pytest.approx(0.2) for nome in ["AAAA3", "CCCC3", "DDDD3", "EEEE3", "FFFF3"]}


def test_a_portfolio_breaking_a_fixed_rule_is_refused_so_the_engine_keeps_the_current_one():
    from core.backtest import CarteiraRecusada
    from core.composto import estrategia_por_nota
    nota = lambda mes, candidatos: pd.Series(range(len(candidatos)), index=list(candidatos), dtype=float)  # noqa: E731
    setores = dict(zip(NOMES, ["S1", "S2", "S3", "S4", "S5", "S6", "S7"]))
    volateis = _treino(NOMES[:5], escala=0.2)                                   # ~300% a year each: vol cap 40%
    with pytest.raises(CarteiraRecusada):
        estrategia_por_nota(nota, setores, nomes=5, por_setor=1)(volateis)


def test_every_sector_with_a_scored_name_gets_its_best_name_then_the_rest_fill_by_score_with_two_a_sector_at_most():
    from core.composto import carteira_cobrindo_setores
    nota = pd.Series({"AAAA3": 9.0, "BBBB3": 8.0, "CCCC3": 7.0, "DDDD3": 6.0, "EEEE3": 5.0, "FFFF3": 1.0, "GGGG3": 0.5})
    setores = {"AAAA3": "S1", "BBBB3": "S1", "CCCC3": "S1", "DDDD3": "S2", "EEEE3": "S2", "FFFF3": "S3", "GGGG3": "S4"}
    pesos = carteira_cobrindo_setores(nota, setores, nomes=5, por_setor=2)
    # coverage AAAA3 (S1), DDDD3 (S2), FFFF3 (S3), GGGG3 (S4); fill BBBB3 (S1's 2nd); CCCC3 is S1's 3rd, EEEE3 not reached
    assert pesos.to_dict() == {nome: pytest.approx(0.2) for nome in ["AAAA3", "DDDD3", "FFFF3", "GGGG3", "BBBB3"]}


def test_the_strategy_covering_sectors_holds_a_weak_sector_the_plain_rule_leaves_out():
    from core.composto import estrategia_por_nota
    nomes = [f"{letra * 4}3" for letra in "ABCDEFGHIJK"]
    notas = dict(zip(nomes, [9.0, 8.0, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5, 4.0, 0.1, 3.0]))
    setores = dict(zip(nomes, ["S1"] * 3 + ["S2"] * 3 + ["S3"] * 3 + ["S4", "S5"]))
    nota = lambda mes, candidatos: pd.Series(notas).reindex(list(candidatos))      # noqa: E731
    cobrindo = estrategia_por_nota(nota, setores, nomes=7, por_setor=2, cobrir_setores=True)(_treino(nomes))
    simples = estrategia_por_nota(nota, setores, nomes=7, por_setor=2)(_treino(nomes))
    assert sorted(cobrindo.index) == ["AAAA3", "BBBB3", "DDDD3", "EEEE3", "GGGG3", "JJJJ3", "KKKK3"]
    assert sorted(simples.index) == ["AAAA3", "BBBB3", "DDDD3", "EEEE3", "GGGG3", "HHHH3", "KKKK3"]
