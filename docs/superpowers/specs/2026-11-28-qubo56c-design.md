# The corrected QUBO on the Composite score (attempt 56 with Theorem 4's alpha)

Date: 2026-11-28. Branch `feat/qpo-teoremas`. Part of the user's goal of 28/11. **Pre-registration: committed while
run B (`qubo46c`) had printed only its phase 0 table, before its phases 21 and 42 and before any number of these
arms.**

## Why (and the caveat)

Run B's phase 0 (`docs/qubo46c-2026-11-28.txt`): attempt 46's QUBO on the Conservadora score with the alpha scaled by
sqrt(12) gives 21.4% against the Composite's 21.8%, and its same-post-processing control (QPO-2) 19.1%; the
uncorrected full-universe Conservadora QUBO read 18.5% in phase 0 (DECISOES 156, older data). The scale defect of
Theorem 4 looks like it crippled every QUBO reading. The same defect sat in attempt 56 (ledger row 56,
"QUBO-universo-crescimento": the QUBO on the score that is today the Composite's, then maximum Sharpe), which lost
1.3-3.4 points to the Composite (DECISOES 342). Caveat, stated now: this hypothesis comes from one phase of a reading
on the same 2010-2026 data it will be tested on; the DSR's N carries that, nothing else does.

## Arms (family `qubo56c`, two new rows, N 207 -> 209)

Common: `qubo_selector(sectors, FULL_UNIVERSE, K = 15, anneal_solver(sectors, SECTOR_CAP = 4))` over every scored
eligible name, the score = attempt 51's Composite score, Ledoit-Wolf Sigma of the training window, lambda 1,
`alpha_scale = IC_ANNUAL_SCALE` (sqrt(12)); frozen export, phases 0 / 21 / 42, 63 sessions, 10 bps, house rules.

1. **QUBO-56c:** then attempt 56's post-processing, maximum Sharpe at the registration's Selic with Jorion means, 20%
   a name, 30% a sector (`selection_then_max_sharpe` with the Composite score).
2. **QUBO-56c-EW:** the same picks at equal weights (the Composite's construction), house rules.

Re-read, not a row: **QUBO-56**, attempt 56 as recorded (`alpha_scale` 1), to measure the correction on today's code.
Anchor: the Composite replay at 21.8 / 20.3 / 19.2% within 0.15 point.

## Gate (the house's)

P[arm > Composite] >= 0.95 and DSR >= 0.95 in every phase. A pass is at most a forward fictitious account.

## Expectation (registered)

The correction adds 1 to 3 points a year over QUBO-56 in every phase. Both arms within 1.5 points of the Composite,
P[> Composite] 0.2 to 0.8; QUBO-56c-EW at least as good as QUBO-56c (maximum Sharpe on the Composite's own names cost
1 to 2 points in DECISOES 318's descriptive run). Both fail.
