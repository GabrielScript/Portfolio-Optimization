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
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core.fluxos import agregar_em_lotes, painel_de_fluxos  # noqa: E402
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
    navs = pd.read_parquet(EXPORTS / "fund_nav.parquet")
    navs = navs.assign(month=pd.to_datetime(navs["month"]))
    arquivo = pq.ParquetFile(EXPORTS / "fund_stock_holdings.parquet")

    def ler_lote(i: int, colunas: list[str]) -> pd.DataFrame:      # one row group: never all positions at once
        lote = arquivo.read_row_group(i, columns=colunas).to_pandas()
        for coluna in ("month", "confid_until"):
            if coluna in lote:
                lote[coluna] = pd.to_datetime(lote[coluna])
        return lote[(lote["month"] >= PRIMEIRA_CARTEIRA) & (lote["month"] <= CORTE)]

    agregado, publico = agregar_em_lotes(ler_lote, arquivo.num_row_groups, navs)
    fundos_de_acoes = set(agregado["cnpj"])
    print(f"Portfolios {len(publico):,}; equity-fund portfolios {agregado[['cnpj', 'month']].drop_duplicates().shape[0]:,} "
          f"of {len(fundos_de_acoes):,} cnpjs, {len(agregado):,} issuer rows ({time.perf_counter() - inicio:.0f} s)",
          flush=True)
    quotas = pq.ParquetFile(EXPORTS / "fund_monthly_quota.parquet")
    cotas = []
    for i in range(quotas.num_row_groups):
        lote = quotas.read_row_group(i, columns=["cnpj", "month", "inflow", "outflow"]).to_pandas()
        lote["month"] = pd.to_datetime(lote["month"])
        cotas.append(lote[lote["cnpj"].isin(fundos_de_acoes) & (lote["month"] >= PRIMEIRO_FLUXO)])
    cotas = pd.concat(cotas, ignore_index=True)
    caps = pd.read_parquet(PASTA_CAPS / "market_caps.parquet", columns=["issuer", "month", "market_cap"])
    universo = pd.read_parquet(FOLDER / "universe_monthly.parquet")
    print(f"Daily-report fund-months of equity funds from {PRIMEIRO_FLUXO:%Y-%m}: {len(cotas):,} of "
          f"{cotas['cnpj'].nunique():,} cnpjs ({len(fundos_de_acoes & set(cotas['cnpj'])):,} of the equity cnpjs)",
          flush=True)
    painel = painel_de_fluxos(agregado, navs, cotas, publico, caps, universo, MESES, CORTE)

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
