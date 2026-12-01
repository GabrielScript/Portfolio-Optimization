# Two statement fixes: zero parent income and the Bradsaúde reorganization (pre-registration, 2026-12-01)

**Request (the user, 2026-12-01):** fix the two data problems found by the deep-research pilot and the user's report
(DECISOES 402-403). Written and committed before the measurement below runs.

## Fix A: parent income reported as zero

- **Problem:** `fundamentals.parquet` has `net_income_parent = 0` while the same document's `net_income` is not zero
  in 689 rows of about 50 issuers (33-57 a quarter; MLAS 2Q26-3Q26, KLBN, SBSP, TIMS, VAMO...). The readers
  (`core.valor.rendimentos_de_valor`, `core.indicadores`) fall back to `net_income` only when the parent figure is
  missing, so the zero passes: the Trending Value earnings yield is 0 and the panel's ROE is 0 for those issuers.
- **Rule:** in `core.valor.documentos_conhecidos`, a `net_income_parent` row of value 0 whose document (issuer,
  period end) has a non-zero `net_income` becomes unknown (NaN), so the readers use that same period's `net_income`.
  Deleting the row instead would hand the readers an older quarter's parent figure; that is why it stays, as NaN.

## Fix B: a reorganization that changed the company

- **Problem:** ODPV3 (Odontoprev) became SAUD3 (Bradsaúde) on 05/05/2026, absorbing Bradesco Saúde, Mediservice,
  Atlântica and Orizon. The lake keeps one issuer `SAUD` with Odontoprev's statements, so the profit-growth leg
  compares the merged company with Odontoprev alone: 12-month net income R$ 565 m (1Q26) -> R$ 2.09 bn (3Q26).
- **Rule:** a registry `REORGANIZACOES` in `core.valor` (issuer -> date); `documentos_conhecidos` leaves out that
  issuer's statements with a period end before the date. One entry: `SAUD`, 2026-05-05. The growth leg then has no
  year-ago figure for SAUD until one exists after the date (the first, 2Q27, still mixes pre-merger quarters inside
  the 12-month flows: accepted and stated). The value leg uses the latest period, which is after the date. Prices
  are untouched: the share's price history is the security's real history.
- New entries need the same evidence (a filing that the business changed) and their own DECISOES line.

## Measurement (once)

Like DECISOES 349 (`scripts/duplicados_medir.py`): the Composite's replay in the three phases with the reader
before and after, decisions whose names change and CAGR before/after; and the Composite's portfolio for the record
in force (27/10/2026) from the lake's current exports, before and after.

## What does not change

- N of the DSR: a data fix, not an arm.
- The 27/10/2026 record is not rewritten; the fix acts from the Composite's next decision. paper-v3's reading will
  list `core/valor.py` as changed since its tag, as it already does since DECISOES 349.

## Expected, stated in advance

Fix A moves the value score of ~50 issuers a quarter, so a few of the 66 decisions per phase may change; the CAGR
moves by less than 0.5 point a year. Fix B can change decisions only from 08/2026 on (SAUD's first merged statement),
so in the backtest it touches at most the last decisions; SAUD3 may leave the 27/10/2026 portfolio.
