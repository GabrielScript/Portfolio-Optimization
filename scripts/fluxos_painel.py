"""
Builds the frozen flow-induced trading panel of `docs/superpowers/specs/2026-11-28-fluxo-fundos-design.md` (pre-registered
in `b667313`) from the lake's CDA and daily-report exports, the frozen market caps and the frozen universe. Run once:

    python -X utf8 scripts/fluxos_painel.py

Writes docs/dados/2026-11-28-fluxos/fit_panel.parquet and its SHA256SUMS line. Prints only coverage (funds, matched
cnpjs, issuers with FIT not 0), never a return or an IC.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.fluxos import carteiras_de_acoes, painel_de_fluxos  # noqa: E402
from core.melhores_ideias import publico_a_partir  # noqa: E402
from scripts.avaliar_robustez import conferir_hashes  # noqa: E402
from scripts.cda_painel import (  # noqa: E402
    CORTE,
    EXPORTS,
    PASTA_CAPS,
    PRIMEIRA_CARTEIRA,
    conferir_export,
)
from scripts.qpo_montar import FOLDER  # noqa: E402

ESPERADOS = {"fund_stock_holdings.parquet": "cd997a5d06f1b41b4988ef0da06518c1a032768380bd2ebee350af5e78b14feb",
             "fund_nav.parquet": "e12d47008b06a5a7eca999c0e00c3554bda862dfaceeacbb6f8893a4896121ee",
             "fund_monthly_quota.parquet": "296fd03dcb36e250bcf12664ce77085414bbfa91b2a0903aad2e801a711dfbab"}
SAIDA = FOLDER.parent / "2026-11-28-fluxos"
PAINEL = SAIDA / "fit_panel.parquet"
MESES = pd.date_range("2011-01-01", "2026-09-01", freq="MS")
PRIMEIRO_FLUXO = pd.Timestamp("2010-09-01")      # m - 4 of the first signal month


def main() -> int:
    inicio = time.perf_counter()
    sha256 = conferir_export(EXPORTS, ESPERADOS) | conferir_hashes(PASTA_CAPS, ["market_caps.parquet"]) \
        | conferir_hashes(FOLDER, ["universe_monthly.parquet"])
    print(f"Files (sha256): {sha256}")
    posicoes = pd.read_parquet(EXPORTS / "fund_stock_holdings.parquet")
    posicoes = posicoes.assign(month=pd.to_datetime(posicoes["month"]),
                               confid_until=pd.to_datetime(posicoes["confid_until"]))
    posicoes = posicoes[(posicoes["month"] >= PRIMEIRA_CARTEIRA) & (posicoes["month"] <= CORTE)]
    navs = pd.read_parquet(EXPORTS / "fund_nav.parquet")
    navs = navs.assign(month=pd.to_datetime(navs["month"]))
    cotas = pd.read_parquet(EXPORTS / "fund_monthly_quota.parquet", columns=["cnpj", "month", "inflow", "outflow"])
    cotas = cotas.assign(month=pd.to_datetime(cotas["month"]))
    cotas = cotas[cotas["month"] >= PRIMEIRO_FLUXO]
    caps = pd.read_parquet(PASTA_CAPS / "market_caps.parquet", columns=["issuer", "month", "market_cap"])
    universo = pd.read_parquet(FOLDER / "universe_monthly.parquet")
    print(f"Positions {len(posicoes):,} of {posicoes['cnpj'].nunique():,} funds; daily-report fund-months "
          f"{len(cotas):,} of {cotas['cnpj'].nunique():,} cnpjs", flush=True)

    acoes = carteiras_de_acoes(posicoes, navs)
    fundos_de_acoes = set(acoes["cnpj"])
    print(f"Equity-fund portfolios {acoes[['cnpj', 'month']].drop_duplicates().shape[0]:,} of {len(fundos_de_acoes):,} "
          f"cnpjs; of those with a daily-report row from {PRIMEIRO_FLUXO:%Y-%m}: "
          f"{len(fundos_de_acoes & set(cotas['cnpj'])):,} ({time.perf_counter() - inicio:.0f} s)", flush=True)
    painel = painel_de_fluxos(posicoes, navs, cotas, publico_a_partir(posicoes), caps, universo, MESES, CORTE)

    SAIDA.mkdir(parents=True, exist_ok=True)
    painel.to_parquet(PAINEL, index=False)
    hash_painel = hashlib.sha256(PAINEL.read_bytes()).hexdigest()
    (SAIDA / "SHA256SUMS").write_text(f"{hash_painel} *{PAINEL.name}\n", encoding="ascii", newline="\n")
    por_mes = painel.groupby("month").agg(fundos=("flow_funds", "first"), com_fit=("fit", lambda s: (s != 0).sum()),
                                          emissores=("issuer", "size"))
    print(f"Panel {len(painel):,} rows, sha256 {hash_painel}")
    print(f"Flow funds per month: min {por_mes['fundos'].min()}, median {por_mes['fundos'].median():.0f}, "
          f"max {por_mes['fundos'].max()}; months under 30: {(por_mes['fundos'] < 30).sum()}")
    print(f"Issuers per month: median {por_mes['emissores'].median():.0f}; with FIT not 0: median "
          f"{por_mes['com_fit'].median():.0f}")
    print(f"(total {time.perf_counter() - inicio:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
