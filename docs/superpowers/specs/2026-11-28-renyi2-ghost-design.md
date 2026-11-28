# A fictitious account for the Composite with Rényi-2 weights

Date: 2026-11-28. Branch `feat/renyi2-ghost`. The user, after DECISOES 397, on the recommendation "a ghost account of the
Composite with Rényi-2 weights, the most even challenger so far": "Sim, por favor". **Rule fixed here, before any live
number.**

## What it is and what it is not

DECISOES 393 read "Composite-R2": the Composite's 15 names with the weights of least Rényi-2 purity w'(C o C)w of their
training-window correlation (Theorem 3 of `docs/teoremas-qpo-2026-11-28.md`), inside the house caps. CAGR 23.3 / 21.0 /
20.4% against the Composite's 21.8 / 20.3 / 19.2%, P[> Composite] 0.90 / 0.70 / 0.84: it failed the gate. It is the most
even challenger read so far and one of three correlated arms of that run, so its backtest flatters it. This account
follows it forward next to the Composite, like the Fermiônica (DECISOES 348): not a decision, no trial row (N stays
209), no change to the Composite, its record, the MT5 book or any real order.

## Rule (frozen)

At each Composite record (the Composite's own decision dates), on the lake's exports with the Composite's own score and
training window (`scripts.paper_v3`, `scripts.paper_v2.treino_do_dia`):

- names: the Composite's rule, `core.composto.estrategia_por_nota` (15 names, at most 4 per sector, one class per
  issuer), the same names as the Composite's record;
- weights: `core.qpo_teoremas.com_pesos_renyi2` with its defaults: `renyi2_weights` of the Ledoit-Wolf correlation of
  the names' training returns (`core.diversidade.shrunk_correlation`), 0 <= w_i <= 20%, each sector's sum <= 30%, then
  the house rules. The "Composite-R2" arm of DECISOES 393, unchanged.

A refused portfolio keeps the previous one, as in every account.

## Live

Fictitious R$ 10,000 account "Rényi-2" in the simulator, same costs and liquidity rule as the others, no 15% tax (stocks
only). Record `simulador/renyi2.csv` (the Top-5's columns and dating, `core.top5`), written and committed by the upkeep
before the simulator step. Registered on Saturday 28/11/2026: the Composite record in force (27/10) trades at the close
of Monday 30/11/2026 (`INICIO`).

## Reading (fixed now)

Compared with the "Composto" account on the same days. No claim before 252 sessions; after that, P[> Composto] on the
live daily returns with `core.robustez.psr_da_diferenca`. A lead before that is not evidence. Expected size: about +1 to
+1.5 points a year with a tracking error near 5% a year (IR 0.13-0.31), so a year of live data cannot separate it from the Composite
(t near 0.1-0.3); the account is a check that the backtest's pattern holds, not a test that can pass in a year.

## Engineering constraint

The Streamlit app's requirements do not include PySCIPOpt; the screen imports the account's module for its two
constants, so the rule (`core.qpo_teoremas`) is imported only when the record is computed, and a test imports the
modules the app needs with PySCIPOpt blocked.
