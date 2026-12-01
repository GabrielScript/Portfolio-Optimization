# Tender-offer and control-sale filter on the Composite (pre-registration, 2026-12-01)

**Request (the user, 2026-12-01, after a deep-research report):** the Composite of 27/10/2026 holds FIQE3 (tender
offer to delist, Fato Relevante 02/10/2026) and MILS3 (control sold to Loxam, 25/05/2026). After such an announcement
the price is pinned near the offer: volatility collapses, the low-volatility leg of the score rises, and the upside is
capped near the CDI. Question: does excluding these names improve the Composite?

Written and committed before any return, count of exclusions or backtest number is computed. Only the field
vocabulary of the filings file was read (categories and subject wording, DECISOES 404).

## Data

`D:/b3-datalake/sentiment/ipe/ipe.parquet` (CVM IPE, 2003-01 to 2026-11, columns `codigo_cvm`, `categoria`,
`assunto`, `tipo`, `especie`, `data_entrega`), joined to issuers by `codigo_cvm` as in Test A (DECISOES 384). The
Composite's data and engine are unchanged (lake exports, `scripts/curvas_ao_vivo.py`'s loop, 3 phases 0 / 21 / 42,
every 63 sessions, 10 bps, 2010-2026).

## Event flag (frozen)

An issuer is **flagged** at a decision date `t` when it delivered, in the 365 days before `t` (delivery date < `t`):

1. any document of category `OPA - Edital de Oferta Pública de Ações`; or
2. a `Fato Relevante` or `Comunicado ao Mercado` whose subject matches, case-insensitive, accents optional:
   `oferta p[uú]blica de aquisi` | `\bOPA\b` | `aliena[cç][aã]o (do|de) controle` | `aquisi[cç][aã]o (do|de) controle` |
   `venda (do|de) controle` | `fechamento de capital` | `cancelamento de registro` | `sa[ií]da do novo mercado`.

Known noise, accepted and reported, not tuned: a bidder's own filing about buying another company also matches, and a
failed or withdrawn offer keeps the flag for the rest of the 365 days.

## Arm (one, N 209 -> 210)

**Composite-OPA:** the Composite's rule unchanged (score, 15 names, at most 4 per sector, equal weights), with flagged
issuers removed from the candidates before ranking; the next names fill in.

## Gate (the house gate)

Adopted only if P[Composite-OPA > Composite] (log, paired, after costs) >= 0.95 in all three phases, with DSR at N 210.

## Also reported (descriptive, decides nothing)

- Flags per year; how many Composite picks each phase loses to the filter; whether FIQE3 and MILS3 are flagged at
  27/10/2026.
- The flagged names the Composite would have held: their mean excess return over the eligible universe in the next 63
  sessions, with the count.

## Expected, stated in advance

Few events touch the Composite's picks, so the gate will most likely fail on power, not on sign. If it fails with a
non-negative effect in every phase, the user may still choose the filter as data hygiene (a capped name cannot carry
the score's thesis); that choice would be recorded as a decision, not as a passed test.
