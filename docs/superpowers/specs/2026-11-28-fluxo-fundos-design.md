# Flow-induced trading of Brazilian equity funds — design and pre-registration (IC test, then one arm)

_2026-11-28. Branch `feat/fluxo-fundos`. Written and committed before any code of the signal, any panel or any IC
exists; only the export hashes were read. The user, on the recommendation after DECISOES 397 ("one last test with new
data: the pressure of fund flows"): "Sim, por favor"._

## 1. Evidence and the idea

When a fund takes in or pays out money it buys or sells its holdings roughly in proportion. Lou (2012, RFS, "A
flow-based explanation for return predictability") aggregates that mechanical demand per stock ("flow-induced
trading") and finds it moves prices and predicts returns: positively over the next quarter (flows persist), negatively
over the following years (the pressure reverts). Coval and Stafford (2007, JFE) find the same reversal after funds'
forced sales. DECISOES 175-177, 183 and 186 used the CVM CDA for what managers choose (best ideas, top funds); nothing
here has used the flows (DECISOES 182 put the CVM daily report, with each fund's inflows and outflows, in the lake and
no test read it). This is new information for the house: not a score of the stock, but money that must move.

## 2. Data (fixed now)

The lake's exports (`D:/b3-datalake/exports`, written 29/10/2026), refused unless their sha256 match:

- `fund_stock_holdings.parquet` (CVM CDA block 4: cnpj, portfolio month-end, ticker, value, confid_until)
  `cd997a5d06f1b41b4988ef0da06518c1a032768380bd2ebee350af5e78b14feb`;
- `fund_nav.parquet` (cnpj, month-end, nav) `e12d47008b06a5a7eca999c0e00c3554bda862dfaceeacbb6f8893a4896121ee`;
- `fund_monthly_quota.parquet` (CVM daily report kept monthly: cnpj, subclass, month, inflow, outflow, ...)
  `296fd03dcb36e250bcf12664ce77085414bbfa91b2a0903aad2e801a711dfbab`.

Market caps `docs/dados/2026-10-29-cvm/market_caps.parquet`; universe, sectors and monthly total returns
`docs/dados/2026-10-22/` (hashes checked by `conferir_hashes`). The issuer of a ticker is `core.risco.emissor`.

**Point in time.** Holdings: the best-ideas rules unchanged (`core.melhores_ideias.publico_a_partir` and
`carteira_usada`): a portfolio is usable at signal month m only when all its positions are public by the 1st day of m,
its month-end is no older than m - 12 months and no later than 30/04/2026. Flows: a fund's daily report reaches the CVM
up to a business day late, so the flows of month m - 1 are not all known at its last close. The signal of month m
therefore uses the **three complete months m - 4, m - 3, m - 2**; no flow of month m - 1 or later is read.

## 3. The signal

For signal month m and each fund f with a usable portfolio t (its latest):

- **Equity fund:** nav_t >= R$ 10 million and stock value_t >= 0.67 x nav_t (the CVM rule). No active-share, size of
  portfolio or index filter: an index fund's flows move prices too. Funds of funds hold quotas, not stocks, and fall
  out; their money reaches the master fund's own flows.
- **Exposure:** a_f(i) = f's value in issuer i at t (classes summed) / nav_t, for the issuers of month m's universe with
  a market cap in row m.
- **Net flow:** F_f = the sum over months m - 4 to m - 2 and over the cnpj's subclasses of inflow - outflow (R$). A fund
  with no daily-report row in those months is not a flow fund (F_f is not set to zero; it is left out and counted).
- **Flow-induced trading:** FIT(i, m) = sum over flow funds f of a_f(i) x F_f, over the market cap of i in row m (the
  last close of m - 1): the R$ the funds had to trade in i if they scaled their portfolios, as a share of the company.
  An issuer of the universe no flow fund holds has FIT 0. A security takes its issuer's.

The builder writes `docs/dados/2026-11-28-fluxos/fit_panel.parquet` (month, issuer, fit, ownership = sum of a_f(i) x
nav_f over market cap, flow funds) with a `SHA256SUMS` line, and prints only coverage (funds, matched cnpjs, issuers
with FIT not 0), never a return or an IC. The IC and the arm read only that frozen panel.

## 4. Stage A: IC test (read once)

Monthly Spearman IC (`core.poder.ic_por_mes`) of FIT against the month's total return in the month's universe
(`scripts.avaliar_conservadora.retornos_no_universo`), **2011-01 to 2026-09**, months with at least 30 flow funds
(dropped months counted).

- **The sign is not fixed in advance**, because the two published effects point both ways at this horizon (Lou's
  persistence: positive; Coval-Stafford's reversal: negative). So the gate is two-sided and stricter than the S2 gate:
  **|mean IC| >= 0.02 and |t| >= 2.24** (2.5% each side), t with the Newey-West variance at **6 lags** (the three-month
  windows overlap and the holdings persist). The sign of the mean IC, s, fixes the arm's direction.
- Reported, not gated: the plain t, IC by subperiod (2011-15, 2016-20, 2021-26), months with IC of sign s, flow funds
  per month, issuers with FIT not 0, the IC of `ownership` alone (to show FIT is not just fund ownership), and the mean
  monthly rank correlation of FIT with the Composite's score.
- **Fail:** stop. No trial row, N stays 209; the line is closed.
- **Pass:** stage B after its own commit adding the trial row (N 209 -> 210).

## 5. Stage B: one arm (read once, only after stage A passes)

`Comp+Fluxo-0.25`: score = z(Composite) + 0.25 x s x z(FIT), z the month's normal scores over the candidates, as the
combined tilt of DECISOES 362; then the Composite's rule (15 names, at most 4 per sector, one class per issuer, equal
weights, house rules; a refusal keeps the portfolio). The FIT of a decision is the panel row of its portfolio month;
in a month with no panel row or under 30 flow funds, z(FIT) = 0 (the Composite's own order). Engine, phases, data cut,
anchor (the Composite's replay at 21.8 / 20.3 / 19.2% within 0.15 point) and gate exactly as
`scripts/composto_variantes_avaliar.py`: P[> Composite] >= 0.95 and DSR >= 0.95 (N 210) in phases 0, 21 and 42.

- **Pass:** a candidate only: a forward ghost account and the advisor's review before anything real.
- **Fail:** the line is closed.

## 6. Expectation, written before

The holdings are 2-7 months old by the confidentiality rule, the skipped month removes the freshest flows, and the
liquidity universe is where the big funds already sit. Expected: |IC| between 0.005 and 0.02 and |t| under 2.24, so
stage A fails more often than not (about two in three); if it passes, the arm fails like the four IC-passing signals
before it (DECISOES 352, 354, 357 and 362), because an IC near 0.02 moves one or two of the 15 names.
