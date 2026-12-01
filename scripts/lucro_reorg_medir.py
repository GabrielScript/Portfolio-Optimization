"""
The one measurement of the two statement fixes (``docs/superpowers/specs/2026-12-01-parent-income-reorg-design.md``,
committed before this ran): the Composite with ``core.valor.documentos_conhecidos`` before and after its two new steps
(zero parent income as unknown; statements before ``REORGANIZACOES`` left out).

    ../Portfolio-Optimization/.venv/Scripts/python -X utf8 scripts/lucro_reorg_medir.py [lake exports folder] > docs/lucro-reorg-2026-12-01.txt

1. The Composite's replay in the three phases on the frozen exports (``scripts.qpo_montar.FOLDER``, as DECISOES 349):
   decisions whose names change, CAGR before and after.
2. The Composite's portfolio on the record in force (27/10/2026) from the lake's current exports, before and after.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import valor  # noqa: E402
from core.backtest import Congelamento, walk_forward_dinamico  # noqa: E402
from core.composto import estrategia_por_nota  # noqa: E402
from core.metrics import cagr  # noqa: E402
from scripts import avaliar_conservadora, avaliar_robustez, paper_v3  # noqa: E402
from scripts.avaliar_robustez import FASES, _acoes  # noqa: E402
from scripts.avaliar_universo_dinamico import CFG_BT  # noqa: E402
from scripts.composto_variantes_avaliar import recording  # noqa: E402
from scripts.paper_v2 import treino_do_dia  # noqa: E402
from scripts.qpo_montar import FOLDER, LAST_SESSION  # noqa: E402
from scripts.qubo_universo_avaliar import _value_score  # noqa: E402
from scripts.xquad_avaliar import COMPOSITE  # noqa: E402

RECORD = pd.Timestamp("2026-10-27")
LAKE = Path(__file__).resolve().parent.parent.parent / "Portfolio-Optimization" / "data" / "b3lake"
NEW_STEPS = ("_depois_das_reorganizacoes", "_sem_lucro_zero_dos_controladores")


@contextmanager
def reading(fixed: bool) -> Iterator[None]:
    """The reader as committed (``fixed``) or with its two new steps as the identity (the reader before the fix)."""
    saved = {name: getattr(valor, name) for name in NEW_STEPS}
    if not fixed:
        for name in NEW_STEPS:
            setattr(valor, name, lambda conhecidos, *_mes: conhecidos)
    try:
        yield
    finally:
        for name, function in saved.items():
            setattr(valor, name, function)


def backtest() -> None:
    avaliar_robustez.PASTA_PRECOS = avaliar_robustez.PASTA_UNIVERSO = FOLDER
    dados = avaliar_robustez.carregar()
    nota = _value_score(avaliar_conservadora.carregar_mensal(FOLDER), com_crescimento=True)[0]
    precos = dados.precos.loc[:LAST_SESSION]
    print(f"1. The Composite's replay on the frozen exports, data to {LAST_SESSION:%d/%m/%Y}")
    for fase in FASES:
        curvas, nomes = {}, {}
        for rotulo, fixed in (("before", False), ("after", True)):
            registro: dict = {}
            with reading(fixed):
                curvas[rotulo] = walk_forward_dinamico(
                    _acoes(precos.iloc[fase:]), dados.universo,
                    recording(estrategia_por_nota(nota, dados.setores), registro), CFG_BT, COMPOSITE,
                    Congelamento()).valores
            nomes[rotulo] = registro
        mudadas = [data for data, antes in nomes["before"].items() if antes[1] != nomes["after"][data][1]]
        print(f"  phase {fase}: decisions with other names {len(mudadas)} of {len(nomes['after'])}; "
              f"CAGR before {cagr(curvas['before']):.4%}, after {cagr(curvas['after']):.4%}", flush=True)
        for data in mudadas:
            antes, depois = nomes["before"][data][1], nomes["after"][data][1]
            print(f"    {data:%d/%m/%Y}: out {sorted(antes - depois)}, in {sorted(depois - antes)}")


def record_in_force(lake: Path) -> None:
    dados = paper_v3.ler_dados_do_composto(lake)
    carteiras = {}
    for rotulo, fixed in (("before", False), ("after", True)):
        with reading(fixed):
            nota = paper_v3.nota_do_composto(dados.lago.retornos_mensais, dados.lago.proventos, dados.balancos)
            pesos = estrategia_por_nota(nota, dados.lago.setores)(treino_do_dia(dados.lago, RECORD))
        carteiras[rotulo] = set(pesos[pesos > 0].index)
    print(f"2. The Composite on {RECORD:%d/%m/%Y} from {lake}: {len(carteiras['after'])} names; "
          f"out {sorted(carteiras['before'] - carteiras['after'])}, in {sorted(carteiras['after'] - carteiras['before'])}")
    print(f"   before: {sorted(carteiras['before'])}")
    print(f"   after:  {sorted(carteiras['after'])}")


def main(argv: list[str]) -> int:
    backtest()
    record_in_force(Path(argv[0]) if argv else LAKE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
