# The 12/3 with a R$ 200 price cap per asset - design and pre-registration

_2026-12-20. Written and committed before any return of this arm was computed. The user: "Pode modificar essa composite
12/3, para adicionar uma regra: qualquer ativo que tiver na nossa carteira tem que custar no máximo R$ 200,00. E depois
faça as simulações novamente". Reason: in a R$ 10,000 account a slot is R$ 667, so MUTC34 (R$ 830) and W1DC34
(R$ 2,022) do not fit. Branch `feat/mista-teto-200`._

## 1. The rule

- **Cap:** at each decision, an asset is a candidate only if its last traded close up to that day is at most
  **R$ 200.00**, in both sleeves. The close is the **raw** price of the day (the lake's `close`), never the adjusted
  one: a price adjusted for later splits would tell the past what it could not know and would let in names that cost
  more than R$ 200 then. An asset without a raw close is out.
- **Ranking unchanged:** the Composite's score is computed over every eligible name as before; names above the cap are
  skipped when the 12 are picked. The US sleeve takes the 3 highest 12-1 momenta among the eligible names within the cap.
  With fewer than 3, the slots go to the BR sleeve, as before.
- **When:** at the rebalances only (63 sessions). A name that rises above R$ 200 in between stays until the next one.
- Everything else is DECISOES 298-299: 12 + 3 names at 1/15, 4 per BR sector, caps scaled by 15/12, 10 bps.

## 2. Simulations

1. **Backtest** (`scripts/mista_teto_avaliar.py`): DECISOES 298's method and window (first rebalance on or after
   2021-01-04 to 16/10/2026; frozen `docs/dados/2026-10-22/`; phases 0/21/42; pre-tax; no BDR dividends; the US set of
   `ativos_eua`, chosen on 2026-10-23, so with hindsight in both arms). Arms: `12/3` (re-read of BDR-3 on today's code)
   and `12/3 max R$ 200`, against the Composite, BOVA11 and the CDI. Anchor: the Composite's full replay must give
   21.8 / 20.0 / 19.3% a year (DECISOES 405).
2. **From 03/11/2026 to 18/12/2026** in the app's own simulator (`core/simulador.py`), R$ 10,000 and whole shares: the
   27/10/2026 decision (BR names from the committed record), bought at the 03/11 close like the Composite's account.

**Gate, every phase:** P[> Composite] >= 0.95 and DSR >= 0.95. One new trial: **N = 216**.

**Prior, written now:** the capped arm returns less than the plain 12/3 (the momentum leaders are often the expensive
BDRs), still above the Composite in at least two phases, and does not pass the gate. Few or no BR names are affected.

## 3. The live account

The user asked for the rule, so it enters `core/mista.py` whatever the reading says. It acts from the next Composite
record on. The 27/10 record and its orders are history and are not rewritten: the account keeps its one MUTC34 until
that rebalance. The accounts "12/3 + Sentinela" and "12/3 (base)" follow the same record. The Composite, the MT5 book
and real money do not change.
