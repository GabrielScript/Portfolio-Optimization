# Return seasonality as a fourth leg of the Composite

Date: 2026-11-28. Branch `feat/qpo-teoremas` (worktree `../po-teoremas`), the user's goal of 28/11 (keep going until
something beats the Composite). **Pre-registration: committed before any number of this signal exists.**

## Why

Proposition 6 (`docs/teoremas-qpo-2026-11-28.md`) and DECISOES 377 say the same thing from two sides: every
functional of the return correlation we tried moves the Composite by a tilt worth an information ratio of 0.1-0.3, and
every public characteristic tried saturates the B3 IC at 0.12-0.13. A challenger needs information the Composite does
not have. Return seasonality is the one documented price signal never read here (DECISOES has no "seasonal" entry):
a stock's return in a calendar month predicts its return in the same month of later years (Heston and Sadka, 2008,
annual lags 1-20; Keloharju, Linnainmaa and Nyberg, 2016, across asset classes and countries). It needs only the
monthly total returns already frozen (`docs/dados/2026-10-22`, from 1994-07).

## The score (`core/sazonalidade.py`, tests in `tests/test_sazonalidade.py`)

For month M and a name, only months before M: the mean of its total return in M's calendar month at annual lags 1 to
20 (at least 5 such returns), minus its mean month over the 20 years before M (at least 60 months). `nota_sazonal`
targets M; `nota_sazonal_trimestre` averages the same-month means of M, M + 1 and M + 2 (each with at least 5) minus
the same mean month: the calendar months a 63-session holding spans.

## Stage 1: does it predict the month's return? (one reading, no N)

House harness (`avaliar_valor.ics_e_cobertura`, DECISOES 79 / 161 / 389): monthly Spearman IC of `nota_sazonal`
against the month's total return in the month's universe, 2012-01 to 2026-09; months with fewer than 20 scored names
dropped first. **Gate: `avaliar_valor.PORTAO` (IC >= 0.02 and t >= 2).** Described, not gated: coverage, the halves
2012-2018 and 2019-2026, and the rank correlation with the Composite score. The quarter score gets no IC reading of
its own (one score, one gate). Script `scripts/sazonalidade_ic.py`, output `docs/sazonalidade-ic-2026-11-28.txt`.
If the gate is not passed the line stops here.

## Stage 2: one arm (only if stage 1 passes; one new row, N 207 -> 208)

**Comp+Saz-4:** the Composite's score with `nota_sazonal_trimestre` as a fourth leg, built exactly as attempts 48-51
built theirs (`core.qubo_universo.composite_score`: over the names with a Conservadora score, the mean of the normal
scores of the legs a name has). Nothing is fitted. Top 15 under the house caps, equal weights, house rules, 63
sessions, 10 bps, phases 0 / 21 / 42, frozen export; `scripts/composto_variantes_avaliar.py` family `sazonal`, anchor
the Composite replay at 21.8 / 20.3 / 19.2% within 0.15 point.

**Gate (the house's):** P[arm > Composite] >= 0.95 and DSR >= 0.95 in every phase. A pass is at most a forward
fictitious account; the app, the MT5 demo and the real book change only by the user's decision.

## Prior, stated before the data

Seasonality is documented mostly in large, liquid markets; the B3 panel is short in names before 2005 and noisy.
Most likely: IC 0.01 to 0.03 with t near 2, a coin flip on the stage 1 gate. If it passes, the arm follows the other
legs that passed an IC gate and failed as arms (patents, convexity, insiders, risk columns: DECISOES 352, 354, 357):
CAGR within 1 point of the Composite, P below 0.9 in at least one phase. Fails.
