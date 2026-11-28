# Composite holding every sector, at most 2 names a sector

Date: 2026-11-28. Branch `feat/composto-todos-setores`. The user: "Se nossa carteira da composite tivesse todos os
setores e no máximo 2 por setor, já testamos esse braço?" and then "Pode testar esse braço com todos os setores".
**Pre-registration: committed before any number of this arm exists.**

## What is already known

- DECISOES 387 (18/11): the Composite with at most 2 names a sector fails: 18.5 / 19.3 / 16.8% against
  21.8 / 20.3 / 19.2%, P[> Composite] 0.04 / 0.28 / 0.09 (N 202). That arm held at least 8 sectors but never had to
  hold all of them.
- DECISOES 347 and 387: the uncapped arm fails too. The 4-per-sector cap stays.
- No arm in DECISOES forces sector coverage. This is the one new row: N 202 -> 203.

## Sectors

The engine's sectors: the lake's `sectors.parquet` of the frozen export (`docs/dados/2026-10-22`), CVM's
`SETOR_ATIV` mapped to the app's B3 economic sectors. Ten labels: Bens Industriais, Consumo Cíclico, Consumo não
Cíclico, Financeiro, Materiais Básicos, Petróleo Gás e Biocombustíveis, Saúde, Tecnologia da Informação,
Telecomunicações (B3's Comunicações), Utilidade Pública. B3's "Outros" has no label here: issuers without a sector
are already outside the engine (the fixed rule SEM_SETOR), so "every sector" means these ten.

## Arm (one new row)

**Composite-todos-setores:** at each Composite decision, over the engine's eligible names with a Composite score
(attempt 51's score, unchanged):

1. Coverage: for every sector with at least one eligible scored name, its best-scored name (the issuer's
   higher-scored class only).
2. Fill: the remaining slots up to 15 by descending score, skipping a second class of a held issuer and a sector that
   already holds 2.
3. Equal weights on the names held (15, or fewer only if the eligible names cannot fill 15 under the rule; reported).

The house limits are unchanged (2/15 = 13.3% a sector, below the 30% rule; 1/15 a name, below 20%). Same frozen
export, phases 0 / 21 / 42, engine, 63-session rebalance and 10 bps costs as attempt 51
(`scripts/composto_variantes_avaliar.py todos`). Reference: the Composite (`por_setor = 4`) replayed in the same run;
the anchor is that replay's CAGR against the current baseline (21.8 / 20.3 / 19.2%, DECISOES 360) within 0.15 point,
as family `setor2`. DECISOES 387's 2-per-sector arm is re-read on the same table (not a new row) to isolate what the
coverage adds.

## Gate

Candidate only if P[arm > Composite] >= 0.95 and DSR >= 0.95 in all three phases. The sector cap is a fixed risk rule
of the real-money plan: a pass is at most a forward fictitious account, never a change without the user's decision.

## Reported

CAGR, Sharpe, max drawdown, calendar years, alpha and beta against the Composite, P[> Composite], DSR, turnover,
names shared with the Composite, decisions changed, names held (mean and minimum), sectors held (mean and minimum)
and sectors with an eligible name.

## Expectation (registered)

Below DECISOES 387's 2-per-sector arm or level with it: CAGR 1.5 to 4 points a year below the Composite in every
phase (coverage forces the best name of weak sectors in, e.g. Saúde, Tecnologia da Informação, Telecomunicações),
max drawdown within 3 points of the Composite's, P[> Composite] below 0.20 in every phase. Fails.
