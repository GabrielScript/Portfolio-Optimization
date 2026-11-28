"""
Stage A of the flow-induced trading pre-registration (`docs/superpowers/specs/2026-11-28-fluxo-fundos-design.md`,
`b667313`). Run once, after `scripts/fluxos_painel.py` froze the panel:

    python -X utf8 scripts/fluxos_ic.py > docs/fluxos-ic-2026-11-28.txt

Monthly Spearman IC of FIT (equity funds' flows of months m-4..m-2 times their exposures, over the market cap) against
the month's total return in the month's universe, 2011-01 to 2026-09, months with at least 30 flow funds. Two-sided
gate: |mean IC| >= 0.02 and |Newey-West t, 6 lags| >= 2.24. No network.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.fluxos import IC_MINIMO, LAGS, T_MINIMO, aprova_ic, t_newey_west  # noqa: E402
from core.poder import ic_por_mes  # noqa: E402
from core.valor import painel_da_nota  # noqa: E402
from scripts import avaliar_conservadora, avaliar_robustez  # noqa: E402
from scripts.avaliar_conservadora import resumo_do_ic, retornos_no_universo  # noqa: E402
from scripts.avaliar_robustez import conferir_hashes  # noqa: E402
from scripts.cda_ic import nota_do_painel  # noqa: E402
from scripts.fluxos_painel import MESES, PAINEL, SAIDA  # noqa: E402
from scripts.qpo_montar import FOLDER  # noqa: E402
from scripts.qubo_universo_avaliar import _value_score  # noqa: E402

PERIODO = (pd.Timestamp("2011-01-01"), pd.Timestamp("2026-09-01"))
FUNDOS_MINIMOS = 30
SUBPERIODOS = {"2011-2015": ("2011-01-01", "2015-12-01"), "2016-2020": ("2016-01-01", "2020-12-01"),
               "2021-2026": ("2021-01-01", "2026-09-01")}


def main() -> int:
    inicio = time.perf_counter()
    avaliar_robustez.PASTA_PRECOS = avaliar_robustez.PASTA_UNIVERSO = FOLDER
    dados = avaliar_robustez.carregar()
    mensal = avaliar_conservadora.carregar_mensal(FOLDER)
    sha256_painel = conferir_hashes(SAIDA, [PAINEL.name])
    painel = pd.read_parquet(PAINEL)
    print(f"Files (sha256): {dados.sha256 | mensal.sha256 | sha256_painel}")

    fundos = painel.groupby("month")["flow_funds"].first().loc[PERIODO[0]:PERIODO[1]]
    meses = pd.DatetimeIndex(fundos.index[fundos >= FUNDOS_MINIMOS])
    print(f"Months read: {len(meses)} of {len(MESES)} (dropped with < {FUNDOS_MINIMOS} flow funds: "
          f"{len(MESES) - len(meses)})")
    colunas = mensal.retornos.columns
    retornos = retornos_no_universo(mensal.retornos, dados.universo, meses)
    notas = {"FIT (gate)": nota_do_painel(painel, "fit"), "Fund ownership (reported)": nota_do_painel(painel, "ownership")}
    paineis = {nome: painel_da_nota(nota, dados.universo, meses, colunas) for nome, nota in notas.items()}
    periodos = {"2011-01 to 2026-09 (gate)": PERIODO,
                **{rotulo: tuple(map(pd.Timestamp, datas)) for rotulo, datas in SUBPERIODOS.items()}}
    ics = {}
    for nome, quadro in paineis.items():
        ics[nome] = ic_por_mes(quadro, retornos)
        tabela = {rotulo: pd.concat([resumo_do_ic(ics[nome].loc[de:ate]),
                                     pd.Series({f"NW t ({LAGS} lags)": t_newey_west(ics[nome].loc[de:ate], LAGS)})])
                  for rotulo, (de, ate) in periodos.items()}
        print(f"\n{nome}: monthly Spearman IC, signal of the month x total return of the month, universe of the month")
        print(pd.DataFrame(tabela).T.to_string(float_format=lambda x: f"{x:.3f}"))

    lidos = painel[painel["month"].isin(meses)]
    por_mes = lidos.groupby("month").agg(fundos=("flow_funds", "first"), com_fit=("fit", lambda s: (s != 0).sum()))
    print(f"\nFlow funds per month: median {por_mes['fundos'].median():.0f} (min {por_mes['fundos'].min()}, "
          f"max {por_mes['fundos'].max()}); issuers with FIT not 0: median {por_mes['com_fit'].median():.0f}")
    composto = painel_da_nota(_value_score(mensal, com_crescimento=True)[0], dados.universo, meses, colunas)
    correlacao = ic_por_mes(paineis["FIT (gate)"], composto).dropna()
    print(f"Rank correlation with the Composite score: mean {correlacao.mean():.3f} over {len(correlacao)} months")

    passou, sinal = aprova_ic(ics["FIT (gate)"].loc[PERIODO[0]:PERIODO[1]].dropna())
    print(f"\nGate (|IC| >= {IC_MINIMO} and |NW t| >= {T_MINIMO}, 2011-01 to 2026-09): "
          f"{'PASSED' if passou else 'NOT passed'}; sign s = {sinal:+d}. "
          + ("Next: stage B (Comp+Fluxo-0.25) after its own commit adding the trial row (N 209 -> 210)." if passou
             else "Stop: no trial row, N stays 209; the line is closed."))
    print(f"(total {time.perf_counter() - inicio:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
