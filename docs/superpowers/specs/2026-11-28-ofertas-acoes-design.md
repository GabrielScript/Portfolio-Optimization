# Follow-on stock offerings: the "new issues puzzle" as a veto on the Composite

Date: 2026-11-28. Branch `feat/ofertas-acoes`, worktree `../po-ofertas`. The user's goal of 28/11 (keep going until
something beats the Composite; DECISOES 393-396 closed every correlation functional and seasonality).
**Pre-registration: committed before any return-based number of these events exists.** Only the files' structure
(columns, row counts by rite and year) was read.

## Why

Proposition 6 (`docs/teoremas-qpo-2026-11-28.md`) asks for an information ratio of 0.40 against the Composite in every
phase. A veto changes one name now and then, so its tracking error is small: a modest but steady gain can reach that
ratio where a tilt cannot. The information has to be new. Firms that issue equity after listing underperform for
years (Loughran and Ritter, 1995, "The new issues puzzle"; Spiess and Affleck-Graves, 1995; the evidence survives in
calendar time and outside the US). DECISOES has no entry on offerings; the CVM publishes every offering with dates.

## Data (frozen before stage A)

CVM open data, downloaded 28/11/2026 to `D:/cvm_ofertas/raw_2026-11-28` (sha256: `oferta_distribuicao.csv`
d27ae965...a2, `oferta_resolucao_160.csv` 3c1f3960...f2, zip 47d18301...d6). The filtered events go to
`docs/dados/2026-11-28-ofertas/eventos.parquet` with `SHA256SUMS` and a `LEIAME.md`.

- **Rows kept.** `oferta_distribuicao.csv`: `Tipo_Ativo` in AÇÕES ORDINÁRIAS, AÇÔES PREFERENCIAIS, CERTIFICADO DE
  DEPÓSITO DE AÇÕES; `Tipo_Oferta` Primária or Mista (new shares; a purely secondary sale is out); `Oferta_Inicial`
  not S. `oferta_resolucao_160.csv`: `Valor_Mobiliario` Ações or Units; `Tipo_requerimento` an OPD (distribution;
  tender offers out); `Tipo_Oferta` PRIMARIA or MISTA; `Oferta_inicial` not S. Every announced offering is kept
  whatever its later outcome (that outcome is not known at the information date).
- **Information date.** ICVM 400 registered: `Data_Registro_Oferta`; ICVM 400 dispensed: `Data_Dispensa_Oferta`;
  ICVM 476: `Data_Inicio_Oferta`; RCVM 160: `Data_Registro`.
- **Issuer.** `CNPJ_Emissor`'s root (8 digits) -> `code_cvm` through the frozen `issuer_roots.parquet` (sha256
  38e0f3a3...9f, DECISOES 388) -> issuer through the frozen `sectors.parquet` of `docs/dados/2026-10-22`. Unmapped
  rows are counted and left out.
- **Entry.** The first session strictly after the information date. An event counts only if the issuer has a class
  with a price 252 sessions before its entry (listed for a year: this also removes IPOs the flags miss). Per issuer,
  an event whose entry is within 63 sessions of the previous kept event's entry is dropped (ON and PN rows, several
  filings of one deal).

## Stage A: do issuers underperform after an offering? (event study, read once, no N)

For each event with entry e from 2006-01-02 and e + 252 sessions on or before 16/10/2026: the mean return of the
issuer's classes in the universe of e's month from the close of e to the close of e + 252, minus the equal-weighted
mean of every name of that month's universe with a price at e (a price that stops is carried forward), as
`core.recompra.retornos_anormais` of DECISOES 315 (branch `feat/pead-eventos`, copied into `core/ofertas.py`) with a
252-session window. **Monthly portfolio:** the mean abnormal
return of the events entering in each calendar month. **Gate: mean <= -3.0% and Newey-West t (Bartlett, 12 lags,
for the overlapping one-year windows) <= -2.** Reported, not gated: events (rows, mapped, kept), months, the
63-session window, the share of negative events, the median, the subperiods 2006-2012, 2013-2019 and 2020-2026.
Script `scripts/ofertas_etapa_a.py`, output `docs/ofertas-etapa-a-2026-11-28.txt`. If the gate fails the line stops.

## Stage B: two arms (only if stage A passes; two new rows, N 209 -> 211)

1. **Comp-veto-oferta:** at decision session d, the names whose issuer has an event with entry in the 252 sessions
   ending at d are removed from the candidates; then the Composite rule (attempt 51's score, top 15, 4 a sector, equal
   weights, house rules) on the rest.
2. **Comp-R2-veto-oferta:** arm 1's names at the Rényi-2 weights (`core.qpo_teoremas.com_pesos_renyi2`, DECISOES 393).

Rows enter `docs/tentativas.csv` only if stage B runs (as DECISOES 388). Frozen export, phases 0 / 21 / 42, 63 sessions,
10 bps, `scripts/composto_variantes_avaliar.py` family `ofertas`,
anchor the Composite replay at 21.8 / 20.3 / 19.2% within 0.15 point. Reported also: names vetoed per decision.

**Gate (the house's):** P[arm > Composite] >= 0.95 and DSR >= 0.95 in every phase. A pass is at most a forward
fictitious account; the app, the MT5 demo and the real book change only by the user's decision.

## Prior, stated before the data

Brazilian follow-ons cluster in hot markets (2006-2008, 2010-2011, 2019-2021) and the panel is small: stage A passes
with about 40%. If it does, the veto touches 0 to 2 of the 15 names per decision; arm 1 within 0.5 point of the
Composite, P 0.4 to 0.9; arm 2 near Composite-R2 (P 0.90 / 0.70 / 0.84). Both fail.
