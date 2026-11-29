"""ui/alepha.py: the Composite's past results block, measured on the mean of the live curves' three rebalance phases
(the user, 2026-11-29)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from core.metrics import cagr
from core.periodos import media_das_fases

TIMEOUT_S = 60


def _quadro() -> pd.DataFrame:
    """Three phases of one rule, 21 sessions apart, whose Composite grows 30%, 10% and 20% a year."""
    datas = pd.bdate_range("2020-01-01", "2023-12-29")
    anos = np.arange(len(datas)) / 252
    cripto = np.where(datas >= "2021-08-05", 50.0, np.nan)
    return pd.concat([pd.DataFrame({"fase": fase, "date": datas, "Conservadora": 1.15 ** anos,
                                    "Composto": (1 + taxa) ** anos, "BOVA11": 1.05 ** anos, "BITH11": cripto,
                                    "QBTC11": cripto, "CDI": 0.0004}).iloc[fase:]
                      for fase, taxa in ((0, 0.30), (21, 0.10), (42, 0.20))], ignore_index=True)


def _bloco(quadro):          # AppTest runs this function's source alone: no annotations from this module
    from ui.alepha import resultados_da_conservadora
    resultados_da_conservadora(quadro)


def _ao_ano(valor: float) -> str:
    return f"{valor:.1%}".replace(".", ",")


def test_the_composite_blocks_caption_quotes_the_mean_of_the_three_phases():
    quadro = _quadro()
    tela = AppTest.from_function(_bloco, args=(quadro,), default_timeout=TIMEOUT_S).run()
    legenda = next(texto.value for texto in tela.caption if "Ao ano no período inteiro" in texto.value)
    media = cagr(media_das_fases(quadro, ["Conservadora", "Composto"])["Composto"])
    assert f"Composite {_ao_ano(media)}" in legenda
