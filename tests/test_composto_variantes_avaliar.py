"""The report of scripts/composto_variantes_avaliar.py (docs/superpowers/specs/2026-11-28-composite-every-sector-design.md)."""

import pandas as pd
import pytest


def test_the_profile_counts_the_sectors_held_and_the_sectors_with_an_eligible_name_per_decision():
    from scripts.composto_variantes_avaliar import profile, recording
    setores = {"AAAA3": "S1", "BBBB3": "S1", "CCCC3": "S2", "DDDD3": "S3"}
    pesos = {"2021-01-29": ["AAAA3", "BBBB3"], "2021-04-30": ["AAAA3", "CCCC3"]}
    estrategia = lambda treino: pd.Series(0.5, index=pesos[f"{treino.index[-1]:%Y-%m-%d}"])  # noqa: E731
    registro: dict = {}
    gravando = recording(estrategia, registro, setores)
    for fim in pesos:
        gravando(pd.DataFrame(0.0, index=pd.bdate_range(end=fim, periods=5), columns=list(setores)))
    resultado = type("R", (), {"turnover_anual_medio": 1.0, "recusas": {}})()
    perfil = profile(registro, registro, resultado)
    assert perfil["sectors held"] == pytest.approx(1.5) and perfil["sectors held min"] == 1.0
    assert perfil["sectors eligible"] == pytest.approx(3.0)
