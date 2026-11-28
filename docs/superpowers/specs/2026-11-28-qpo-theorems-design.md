# Arms derived from the five QPO results, and the corrected QUBO (review findings QPO-1 to QPO-3)

Date: 2026-11-28. Branch `feat/qpo-teoremas`, worktree `../po-teoremas`. The user's goal: new approaches and proofs
in quantum finance portfolio optimization, check that our arms are right, and keep going until something beats the
Composite. **Pre-registration: committed before any number of these arms exists.** The results are proved in
`docs/teoremas-qpo-2026-11-28.md` and checked in `tests/test_qpo_teoremas.py`.

## Why these arms

- Theorem 2 splits the Fermiônica's objective into a separable term sum [2 theta z_i + log(1 - R_i^2)] and a
  collective term Gamma(S) that returns ~22% of the single-name penalty. If the Fermiônica's lead (+1.3 / -0.1 / +1.4
  points) is the low-correlation tilt, the separable term alone should keep it, with less estimation noise
  (no 15 x 15 determinant, no swap search).
- Theorem 3 turns the EIC idea into a strictly convex program with a unique solution (Rényi-2 instead of von
  Neumann). EIC is the only construction with the same sign in all three phases (P 0.91 / 0.72 / 0.85).
- Theorem 4 shows the QUBO's alpha is below the right scale under any decay profile; attempt 46 and the app's
  "Quântica (QUBO)" row read a mostly minimum-variance selection. The review also found no selection baseline with
  the same post-processing (QPO-2).

## Common setup

Frozen exports `docs/dados/2026-10-22` (data to 16/10/2026), engine `walk_forward_dinamico` with `Congelamento()`,
`CFG_BT` (1,260-session training window, rebalance every 63 sessions, 10 bps a side), phases 0 / 21 / 42, the
Composite score of attempt 51 (`_value_score(mensal, com_crescimento=True)`), house rules (`checar_carteira`, 20% a
name, 30% a sector, 4 names a sector, one class per issuer, no name without a sector). C = `shrunk_correlation`
(Ledoit-Wolf on standardized returns) of the training window, as the Fermiônica.

## Run A: family `teoremas` (three new rows, N 203 -> 206)

1. **Campo-medio-15 (Theorem 2, K = 1).** Candidates as the Fermiônica (`core.qpo.candidates` over every scored
   eligible name). z = the Composite score's z-score among the candidates (ddof 0). (l1, v1) = the top eigenpair of
   C; R_i^2 = l1 v1_i^2 (at most C_ii = 1; clipped to 1 - 1e-9). Adjusted score a_i = z_i + log(1 - R_i^2), which is
   the Fermiônica's single-name term at its theta = 0.5. Picks: `carteira_da_nota(a, ...)` (top 15 under the caps),
   equal weights. When the caps leave no choice, the Composite's portfolio (as the Fermiônica).
2. **Composite-R2 (Theorem 3).** The Composite's 15 names at the weights of least w'(C o C)w, C the names' shrunk
   correlation, 0 <= w_i <= 20%, each sector's sum <= 30%; SLSQP from equal weights.
3. **Campo-medio-15-R2.** Arm 1's names at arm 2's weights.

Re-read on the same table, not new rows: the Composite (anchor), the Fermiônica rule (`core.fermionica_fantasma`,
LogDet-15 theta 0.5), Composite-EIC (`com_pesos_eic` on the Composite).

Anchors (the run stops if one fails): the Composite replay's CAGR is 21.8 / 20.3 / 19.2% within 0.15 point
(DECISOES 360); the Fermiônica re-read is 23.1 / 20.3 / 20.6% within 0.15 point (DECISOES 382).

## Run B: family `qubo46c` (one new row, N 206 -> 207), after run A (one heavy job at a time)

4. **QUBO-46c.** Attempt 46 (`selection_then_max_sharpe` over `qubo_selector(..., FULL_UNIVERSE, K,
   anneal_solver(sectors, SECTOR_CAP))`, Conservadora score, maximum Sharpe at rf = CDI) with alpha multiplied by
   sqrt(12) (Theorem 4, the no-decay end; the Conservadora's legs are 12-month signals).

Control, not a row: **Top15-Cons-MaxSharpe** (QPO-2), the same post-processing on the plain ranking (the top 15
Conservadora names under the caps of `carteira_da_nota`). Anchor: the Composite replay as in run A.

## Gate (the house's)

Candidate only if P[arm > Composite] >= 0.95 and DSR >= 0.95 in all three phases. A pass is at most a forward
fictitious account, never a change to the live Composite, paper-v3, MT5 or the 19/12 ticket without the user.

## Reported

CAGR, Sharpe, max drawdown, calendar years, alpha and beta against the Composite and BOVA11, P[> Composite], DSR,
turnover, names shared with the Composite, decisions changed, names held. For arm 1 also its names shared with the
Fermiônica; for run B the QUBO-46c picks shared with attempt 46's uncorrected selection is not computed (attempt 46 is
not re-run: it costs ~40 minutes a phase).

## Expectation (registered)

- Campo-medio-15: CAGR within 1.0 point of the Fermiônica re-read in every phase, P[> Composite] 0.3 to 0.9. Fails.
- Composite-R2: within 0.8 point of Composite-EIC in every phase, P 0.6 to 0.9. Fails.
- Campo-medio-15-R2: the best of the three; still P < 0.95 in phase 21. Fails.
- QUBO-46c: CAGR 15 to 18%, P < 0.05; the control within 1 point of it (the QUBO adds nothing over the ranking with
  the same post-processing). Fails.

## Code (tests first, each seen failing)

- `core/qpo_teoremas.py`: `factor_r2` (one-factor R^2 from C's top eigenpair), `mean_field_score`,
  `estrategia_campo_medio`, `renyi2_weights`, `com_pesos_renyi2`.
- `core/qpo.py`: `qubo_alphas`, `qubo_instance` and `qubo_selector` take an alpha scale (default 1: every past
  reading reproduces); `IC_ANNUAL_SCALE = sqrt(12)`.
- `scripts/composto_variantes_avaliar.py`: families `teoremas` and `qubo46c`.
- `ui/comparacao.py` (QPO-3): the legend says the quantum row ranks on the Conservadora score with attempt 46's alpha.
