"""The anchors and the stage 2 rule of scripts/divida_ebitda_ic.py (docs/superpowers/specs/2026-12-17-divida-ebitda-design.md)."""

import pytest


def test_anchors_within_their_tolerances_pass():
    from scripts.divida_ebitda_ic import conferir_ancoras
    conferir_ancoras({"Conservadora": 0.0874, "value": 0.0605, "profit growth": 0.0425})


@pytest.mark.parametrize("ics", [{"Conservadora": 0.0885, "value": 0.070, "profit growth": 0.033},
                                 {"Conservadora": 0.085, "value": 0.0585, "profit growth": 0.033},
                                 {"Conservadora": 0.085, "value": 0.070, "profit growth": 0.0435}])
def test_an_anchor_off_its_tolerance_stops_the_reading(ics):
    from scripts.divida_ebitda_ic import conferir_ancoras
    with pytest.raises(SystemExit):
        conferir_ancoras(ics)


@pytest.mark.parametrize(("passa_o_portao", "ic_residual", "t_residual", "esperado"),
                         [(True, 0.01, 2.0, True), (False, 0.01, 3.0, False), (True, 0.0, 3.0, False),
                          (True, 0.01, 1.99, False)])
def test_stage_2_needs_the_gate_and_a_positive_residual_with_t_2(passa_o_portao, ic_residual, t_residual, esperado):
    from scripts.divida_ebitda_ic import vai_para_o_estagio_2
    assert vai_para_o_estagio_2(passa_o_portao, ic_residual, t_residual) is esperado
