# The 12/3 with 5% in Bitcoin - design and pre-registration

_2026-12-20, before any number of this arm. The user: "Tem como adicionarmos 5% de peso para o BTC ou bitcoin?", about the
12/3. Branch `feat/mista-btc-tela`._

- **Rule:** at each record of the 12/3 (DECISOES 414: cap R$ 500, 37 US candidates), its 15 names share 95%
  (6.33% each) and **BITH11** gets **5%**: the Bitcoin-only ETF already chosen for the 80/20 (DECISOES 361). Reset to 95/5
  at each record only (63 sessions). BITH11 pays 15% on gains, as already in the simulator.
- **Backtest** (`scripts/mista_btc_avaliar.py`): the method of `2026-12-20-12-3-price-cap-500-design.md`; arms `12/3` (that
  spec's 37-candidate arm, re-read) and `12/3 + 5% BTC`, against the Composite and BOVA11, phases 0/21/42. Window: from the
  first rebalance on which BITH11 has a close (listed in 08/2021) to 16/10/2026, the same for every curve. 10 bps a side on
  the traded share. Pre-tax. One new trial: **N = 219**. Gate as before: P[> Composite] and DSR >= 0.95 in every phase.
- **Reported, no gate:** 03/11 to 18/12/2026 in the app's simulator with R$ 10,000.
- **Prior:** within 1 point a year of the plain 12/3, slightly more volatility, does not pass. Every Bitcoin mix of the
  Composite failed before (DECISOES 361), and this is one short window with few Bitcoin cycles.
- **Live:** the user's request, so it enters `core/mista.py` from the next Composite record on whatever the reading says;
  the 27/10 record stays. Composite, MT5 and real money unchanged.

## Addendum (2026-12-20, before any number)

The user, while the script was being tested: "Compare também com 1% de bitcoin". Arm `12/3 + 1% BTC`, same rule with 1%;
one more trial, **N = 220** for both. The live rule stays the 5% the user asked about; 1% is the comparison. Prior: within
0.3 point of the plain 12/3.

## Addendum 2 (2026-12-20, after the reading): the account that carries the rule

The user: "Início esse novo braço do 12/3 com o mesmo patrimônio e conta composite atual". Account `12/3 + Bitcoin`
("12/3" on the screen): the Composite's own ledger (same orders, R$ 10,554.00 on 18/12/2026) until the close of
**21/12/2026**, when it trades into `simulador/mista_12_3_bitcoin.csv`, written before that session: the first 12 names of
the Composite's 27/10 record (what the account already holds), the three US picks of the rule on the 18/12 data (A1MD34,
D1EL34, S1TX34), 6.33% each, and BITH11 5%. It pays the costs of the change. Later records follow the Composite's. The
account "12/3" of 09/11 goes on being recorded, off the screen; it takes the same rule from the next record.

## Addendum 3 (2026-12-20, after the reading, before the account's first own trade)

The user, shown both readings: "Pode mudar o Bitcoin para 1% então". The live weight goes from 5% to **1%** (the 15 names
6.60% each), in the rule and in the record that trades at the 21/12 close. No new trial: the 1% arm is in the reading.
