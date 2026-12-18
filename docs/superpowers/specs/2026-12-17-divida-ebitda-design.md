# Net debt / EBITDA as a point-in-time signal for the Composite

Date: 2026-12-17. Branch `feat/divida-ebitda` (worktree `../po-divida`, from `feat/composto-pernas` with
`feat/indicadores-risco` merged for its harness). The user: "As duas métricas para avaliar uma excelente ação, que é a
ROE, e a dívida líquida sobre EBITDA ... Verifique se já testamos essas duas" and then "Sim, pode rodar o teste da
dívida líquida/EBITDA". **Pre-registration: committed before any number of this signal exists.**

## What is already known

- ROE was read in DECISOES 358 (IC 0.051, t 4.15 alone; residual after the Composite's three components -0.001,
  t -0.07: no stage 2) and inside the 29-feature panel of 377 (no gain). Not repeated here.
- Net debt / EBITDA was never read on the B3. The nearest: 377's gross debt / total assets ("alavancagem", IC 0.030,
  t 2.83 alone), inside a panel that added nothing. The Composite already touches debt indirectly: Trending Value's
  EBITDA/EV puts net debt in the firm value, and the Magic Formula's EBIT/EV too.
- DECISOES 411 (today): every Composite leg earns its place; the 15-name Composite stays.

## The signal (one, as the app table shows it)

`NDE` at month m, per candidate: minus the app table's "Dív. líq./EBITDA" (`core.indicadores.multiplos`) computed on
`core.valor.fundamentos_no_mes(fundamentos, m)`: the latest statement received at the CVM before the first day of m,
period end at most 18 months old; net debt = short- plus long-term loans minus cash and short-term investments (a
missing account counts 0); EBITDA = 12-month EBIT + |12-month depreciation and amortization|. Higher is better (less
debt per unit of EBITDA; net cash is the best). Empty when EBITDA <= 0 or EBIT is missing (the table's rule), and for
banks and insurers (sector "Financeiro", outside the value leg too: `core.valor._fora_do_financeiro`, another chart of
accounts). Each ticker takes its issuer's value. Frozen inputs: `docs/dados/2026-10-22` and the CVM folder
`docs/dados/2026-10-24-cvm`, as DECISOES 358 (with today's statement reader: DECISOES 349 and 405 fixes).

## Stage 1: IC reading (read once)

Harness of DECISOES 358 (`core.poder.ic_por_mes`): monthly Spearman IC of the month's signal against the month's
total return in the month's point-in-time universe, 2012-01 to 2026-09. Reported: IC, Newey-West t, share of months
with IC > 0, the three subperiods, median names with a value, the residual IC after an OLS of the signal's normal
score on the normal scores of the Composite's three components (`core.indicadores_no_tempo.residuo`), and the mean
monthly rank correlation with each component.

Anchors before the signal is read: the Conservadora's IC within 0.003 of 0.085 (prices and dividends only, untouched
by the statement fixes); value and profit growth printed against 0.070 and 0.033 and the run stops if either is off by
more than 0.010 (the reader changed in DECISOES 349 and 405 after those readings).

Stage 2 runs only if: the house gate passes (IC >= 0.02 and t >= 2) **and** the residual IC is > 0 with t >= 2. One
signal, so no multiple-testing adjustment.

## Stage 2 (only if stage 1 sends it): one arm, N 215 -> 216

**Comp+NDE-w:** z(Composite) + lambda x z(NDE), the earned-weight rule of DECISOES 354/358 (`core.informados`:
lambda = clip(mean past IC of NDE / mean past IC of the Composite, 0, 1) over the months before the decision, 0 with
fewer than 36 months); a name without NDE adds nothing. 15 names, at most 4 a sector, equal weights, house rules, every
63 sessions, 10 bps; phases 0 / 21 / 42 of the frozen export (`scripts/composto_variantes_avaliar.py divida`). Anchor:
the Composite's replay CAGR 21.8 / 20.0 / 19.3% within 0.15 point (DECISOES 411). Gate: P[> Composite] >= 0.95 and DSR
>= 0.95 (N 216) in every phase; a pass is at most a forward fictitious account, never a change without the user.

## Expectation (registered)

- Stage 1: the raw IC small and positive, 0.01 to 0.04, near the gross-leverage reading of 377 (0.030); about 25-35%
  of the candidates without a value (financials, EBITDA <= 0); rank correlation highest with the value leg (0.2-0.4)
  and with the Conservadora's low-volatility side; the residual IC within 0.01 of zero, t below 2: **no stage 2**.
- If stage 2 runs anyway: the arm within 1 point a year of the Composite, no pass.
