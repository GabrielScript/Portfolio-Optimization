# The Composite without one leg at a time (leave-one-out)

Date: 2026-12-17. Branch `feat/composto-pernas` (worktree `../po-pernas`). The user asked whether every combination of
the Composite's five legs had been tested (low volatility, dividends, momentum, value, profit growth), then: "Sim, pode
rodar o teste 'tira um de cada vez' com os 5 braços". **Pre-registration: committed before any number of these arms
exists.**

## What is already known

- The Conservadora (low volatility + dividends + momentum, DECISOES 2026-10-20) and the value strategies alone (Magic
  Formula, Trending Value) were run as portfolios; the Composite (attempt 51 = the three Conservadora legs + value +
  profit growth) is the house strategy. Conservadora + value was run only inside the full-universe QUBO (attempt 48),
  never under the Composite's simple rule. No leg was ever removed from the Composite under its own rule.
- Signal strength on the B3 (descriptive, DECISOES 161, 375, 376): momentum 12-1 IC 0.082, value leg 0.071, profit
  growth 0.033. The low-volatility half carries most of the Conservadora's ordering (its docstring).
- The Composite on today's code and the frozen export (data to 16/10/2026): CAGR 21.77 / 19.99 / 19.27% in phases
  0 / 21 / 42 (DECISOES 405's replay, `docs/lucro-reorg-2026-12-01.txt`).

## The score being taken apart

The Composite's score (`core.qubo_universo.composite_score`, unchanged) is the mean of three normal scores: the
Conservadora's score, the value leg (Magic Formula + Trending Value, `core.views.nota_media_dos_escores`) and profit
growth (`core.crescimento_lucro.nota_de_crescimento`), each over the names with a Conservadora score, averaging the
components a name has. The Conservadora's score (`core.sinais.conservadora`) is 1 for the lower-volatility half
(36-month volatility) plus, inside each half, the mean of the percentile ranks of the 12-month dividend yield and the
12-1 momentum.

## Arms (five new rows, N 210 -> 215)

Each arm removes one leg and keeps everything else: the candidate set (names with complete 36-month volatility and
12-1 momentum, as today), the other legs, equal weights, 15 names, at most 4 a sector, one class per issuer, the house
limits, the 63-session rebalance, 10 bps a side, the same frozen export and phases 0 / 21 / 42
(`scripts/composto_variantes_avaliar.py pernas`).

1. **Composite-sem-baixa-vol:** the Conservadora component is the mean of the percentile ranks of dividend yield and
   momentum over all candidates (no volatility halves, no +1).
2. **Composite-sem-dividendos:** the Conservadora component is the low-volatility indicator plus the percentile rank
   of momentum inside each half.
3. **Composite-sem-momento:** the Conservadora component is the low-volatility indicator plus the percentile rank of
   dividend yield inside each half. Momentum still decides who is a candidate (unchanged candidate set), not the order.
4. **Composite-sem-valor:** the score is the mean of the normal scores of the Conservadora and profit growth.
5. **Composite-sem-crescimento:** the score is the mean of the normal scores of the Conservadora and value (attempt
   48's score, here under the Composite's simple rule).

Code: `core/composto_pernas.py` builds the reduced Conservadora (a new module; `core/sinais.py` is not edited) and the
five scores; with no leg removed its Conservadora must equal `core.sinais.conservadora` exactly (a test).

## Reference and anchor

The Composite replayed in the same run; its CAGR must match 21.8 / 20.0 / 19.3% within 0.15 point (today's code), or
the run stops before any arm is read.

## Gate

Unchanged: an arm is a candidate only if P[arm > Composite] >= 0.95 and DSR >= 0.95 (N 215) in all three phases. A
candidate is at most a forward fictitious account; the Composite and the real-money plan change only by the user's
decision.

## What the test answers (the main reading)

Whether each leg earns its place: per arm, the CAGR, Sharpe and max drawdown difference against the Composite in each
phase, alpha and its t against the Composite, P[> Composite], names shared, turnover, calendar years. A leg "earns its
place" if removing it lowers the CAGR in all three phases; "unclear" if the sign changes across phases; "costs
return" if removing it raises the CAGR in all three phases (then the gate decides whether that matters).

## Expectation (registered)

- Without momentum and without value: the largest losses, 1 to 4 points a year in every phase (the two strongest
  signals).
- Without profit growth: 0 to 1.5 points lower (attempt 49 against 48 gained about that much).
- Without low volatility: CAGR within 2 points of the Composite either way, deeper max drawdown (2 to 8 points) and
  higher volatility.
- Without dividends: within 1 point either way.
- No arm passes the gate.
