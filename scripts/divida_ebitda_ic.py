"""
Stage 1 of ``docs/superpowers/specs/2026-12-17-divida-ebitda-design.md`` (committed in ``cefbc37`` before any number):
the monthly IC of minus the app table's net debt / EBITDA, raw and after the Composite's three components, read once.

    python -X utf8 scripts/divida_ebitda_ic.py > docs/divida-ebitda-ic-2026-12-17.txt

The harness of DECISOES 358 (``scripts/indicadores_risco_ic.py``): monthly Spearman IC of the month's signal against
the month's total return in the month's universe, 2012-01 to 2026-09; gate IC >= 0.02 and t >= 2. Anchors first. No
network.
"""
from __future__ import annotations

import sys
import time
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.crescimento_lucro import nota_de_crescimento  # noqa: E402
from core.divida_ebitda import nde_no_mes  # noqa: E402
from core.indicadores_no_tempo import residuo  # noqa: E402
from core.poder import ic_por_mes  # noqa: E402
from core.sinais import conservadora  # noqa: E402
from core.valor import NotaDoMes  # noqa: E402
from core.views import nota_media_dos_escores  # noqa: E402
from scripts import avaliar_conservadora, avaliar_robustez, avaliar_valor  # noqa: E402
from scripts.avaliar_conservadora import resumo_do_ic, retornos_no_universo  # noqa: E402
from scripts.indicadores_risco_ic import _painel  # noqa: E402
from scripts.qpo_montar import FOLDER  # noqa: E402

PASTA_CVM = FOLDER.parent / "2026-10-24-cvm"
PASTA_DE_SAIDA = FOLDER.parent / "2026-12-17-divida-ebitda"
SINAL = "NDE"
# published IC and tolerance: the Conservadora reads prices and dividends only; value and growth read the statements,
# whose reader changed after those readings (DECISOES 349, 405)
ANCORAS = {"Conservadora": (0.085, 0.003), "value": (0.070, 0.010), "profit growth": (0.033, 0.010)}


def conferir_ancoras(ics: Mapping[str, float]) -> None:
    """Stops the reading unless each component's mean IC is within its tolerance of the published one."""
    for nome, (publicado, tolerancia) in ANCORAS.items():
        print(f"  anchor {nome}: IC {ics[nome]:.4f}; published {publicado:.3f} (tolerance {tolerancia:.3f})")
        if abs(ics[nome] - publicado) > tolerancia + 1e-12:
            raise SystemExit(f"Anchor {nome} is off by more than {tolerancia}: the signal was not read.")


def vai_para_o_estagio_2(passa_o_portao: bool, ic_residual: float, t_residual: float) -> bool:
    """The registered rule: the house gate on the raw IC and a positive residual IC with t >= 2."""
    return passa_o_portao and ic_residual > 0 and t_residual >= avaliar_valor.PORTAO.t_minimo


def main() -> int:
    inicio = time.perf_counter()
    avaliar_robustez.PASTA_PRECOS = avaliar_robustez.PASTA_UNIVERSO = avaliar_valor.PASTA_UNIVERSO = FOLDER
    dados = avaliar_robustez.carregar()
    mensal = avaliar_conservadora.carregar_mensal(FOLDER)
    balancos, sha256_cvm = avaliar_valor.carregar_balancos(PASTA_CVM)
    print(f"Files (sha256): {dados.sha256 | mensal.sha256 | sha256_cvm}")

    componentes: dict[str, NotaDoMes] = {
        "Conservadora": lambda mes, candidatos: conservadora(mensal.retornos, mensal.proventos, mes, candidatos),
        "value": nota_media_dos_escores(*avaliar_valor.notas(balancos, mensal).values()),
        "profit growth": nota_de_crescimento(balancos.fundamentos)}
    meses = pd.date_range(*avaliar_valor.PERIODO_DO_IC, freq="MS")
    colunas = mensal.retornos.columns
    elegiveis = dados.universo["security"].groupby(pd.to_datetime(dados.universo["month"])).apply(list)
    do_sinal, do_residuo, candidatos_no_mes = {}, {}, {}
    dos_componentes: dict[str, dict] = {nome: {} for nome in componentes}
    for mes in meses:
        candidatos = elegiveis.get(mes, [])
        candidatos_no_mes[mes] = len(candidatos)
        notas = pd.DataFrame({nome: nota(mes, candidatos) for nome, nota in componentes.items()})
        for nome in componentes:
            dos_componentes[nome][mes] = notas[nome]
        sinal = nde_no_mes(balancos.fundamentos, balancos.setores, mes, candidatos)
        do_sinal[mes] = sinal
        do_residuo[mes] = residuo(sinal, notas.reindex(sinal.index))
    painel, painel_residuo = _painel(do_sinal, colunas), _painel(do_residuo, colunas)
    paineis_dos_componentes = {nome: _painel(linhas, colunas) for nome, linhas in dos_componentes.items()}
    retornos = retornos_no_universo(mensal.retornos, dados.universo, meses)
    print(f"\n=== Anchors ({meses[0]:%Y-%m} to {meses[-1]:%Y-%m}, {len(meses)} months; panels built in "
          f"{time.perf_counter() - inicio:.0f} s)")
    conferir_ancoras({nome: resumo_do_ic(ic_por_mes(p, retornos))["IC médio"]
                      for nome, p in paineis_dos_componentes.items()})

    ics, ics_residuo = ic_por_mes(painel, retornos).dropna(), ic_por_mes(painel_residuo, retornos).dropna()
    bruto, sobra = resumo_do_ic(ics), resumo_do_ic(ics_residuo)
    passou = avaliar_valor.PORTAO.aprova(ics)
    com_valor = painel.notna().sum(axis=1)
    linha = {"months": bruto["meses"], "names": float(com_valor.median()),
             "share of candidates": float((com_valor / pd.Series(candidatos_no_mes)).median()),
             "IC": bruto["IC médio"], "t": bruto["t"], "IC>0": bruto["meses com IC > 0"],
             **{rotulo: float(ics.loc[de:ate].mean()) for rotulo, (de, ate) in avaliar_valor.SUBPERIODOS_DO_IC.items()},
             "resid IC": sobra["IC médio"], "resid t": sobra["t"],
             **{f"rc {nome}": float(ic_por_mes(painel, p).mean()) for nome, p in paineis_dos_componentes.items()},
             "gate": "PASS" if passou else "fail"}
    segue = vai_para_o_estagio_2(passou, sobra["IC médio"], sobra["t"])
    print(f"\n=== {SINAL} = minus net debt / EBITDA (higher is better): monthly Spearman IC, raw and after the three "
          f"components; gate {avaliar_valor.PORTAO.nome}; stage 2 needs the gate and a residual IC > 0 with t >= 2")
    print(pd.Series(linha).to_string(float_format=lambda x: f"{x:.3f}"))
    PASTA_DE_SAIDA.mkdir(exist_ok=True)
    pd.DataFrame({SINAL: ics, f"{SINAL} resid": ics_residuo}).rename_axis("month").to_csv(
        PASTA_DE_SAIDA / "ics.csv", float_format="%.6f")
    print(f"\nStage 2: {'RUN (one arm, Comp+NDE-w)' if segue else 'not run'}")
    print(f"(total {time.perf_counter() - inicio:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
