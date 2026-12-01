# Deep-research pilot: red-flag dossiers on 3 Composite names (2026-12-01)

**What this is:** a pilot of the "red-flag dossier" idea: qualitative research on the Composite's names, read by the
investor, display only. It changes no weight, order or rule. Investor profile: extremely aggressive. Only a
**permanent loss of capital** (fraud, insolvency, value destruction) counts as a red flag; volatility and drawdowns
do not.

**How it ran:** Claude in a Claude Code session (no paid deep-research API, no extra cost). Sources: the lake's
official files (CVM statements in `data/b3lake/fundamentals.parquet`, CVM filings in `lago/fatos_relevantes.parquet`,
the Sentinela log), then web search (mostly secondary Brazilian financial press; numbers to be checked against the
companies' IR releases before any decision). Composite record of 27/10/2026 (`paper-v3/composto.csv`).

**Names picked for contrast:** MLAS3 (small cap, consumer electronics), JHSF3 (real estate / luxury, debt-heavy),
PETR4 (state-controlled giant).

| Name | Permanent-loss flag | One line |
|---|---|---|
| MLAS3 | 🟢 none found | Net cash, profit recovering on margins while revenue shrinks; Casas Bahia credit exposure is small. |
| JHSF3 | 🟡 watch | Record profit leans on a R$ 5.2 bn inventory sale to a fund run by the company's own asset manager. |
| PETR4 | 🟡 watch | Balance sheet fine; the risk is state control: capex up 12% in the new plan while Brent fell ~21% in November. |

---

## MLAS3 — Grupo Multi (Multilaser)

**Numbers (3Q26):** net profit R$ 101.9 m (+55.3% y/y), 9M R$ 367.5 m (+145%); net revenue R$ 911.9 m (−14.7% y/y);
gross margin 31.1% (+6.0 p.p.); EBITDA margin 12.9%, best since 1Q22. Gross debt R$ 317.8 m (−36.6% y/y), cash
R$ 970.7 m, net debt / EBITDA −1.76x (net cash). Novo Mercado. [1][2]

**Permanent-loss checks**
- *Solvency:* net cash ~R$ 650 m; no refinancing risk. 🟢
- *Governance:* Novo Mercado; buyback of up to 12.27 m shares (3.22% of the float) running 22/06/2026–21/12/2027,
  from profit reserves. Nothing found on a controller delisting offer or disputes. 🟢 [3]
- *Customer credit:* a R$ 20 m provision for losses with Grupo Casas Bahia in 3Q26. Small against net cash, but the
  retail channel is fragile. 🟡 [1]
- *Business:* revenue keeps shrinking; the profit comes from margin repair. Management guides "cautious" for year-end
  and 2027 (high rates, squeezed consumer). That is a return risk, not a permanent-loss one. [3]

**Data finding (our side, not the company's):** the lake has `net_income_parent = 0` for MLAS3 in 2Q26 and 3Q26
while `net_income` is R$ 303–339 m (TTM), so the app's panel shows ROE 0 and no P/L. Across the lake, **689
statement rows of ~50 issuers** have the same zero (33–57 per quarter, e.g. KLBN, SBSP, TIMS, VAMO). `core/valor.py`
line 107 takes `net_income_parent` and falls back to `net_income` only when it is *missing*, so a zero passes through
and sets the Trending Value earnings yield to 0 for those names. Not fixed here: it touches the Composite's score,
so it needs a test-first fix and a before/after measurement, as DECISOES 349 and 401 did.

---

## JHSF3 — JHSF Participações

**Numbers (3Q26):** net profit R$ 391.5 m (+28.6% y/y); gross revenue R$ 918 m (+63%); EBITDA R$ 470 m (+79%);
9M profit R$ 1.2 bn (+36%). Net margin 45.8% (58.9% in 3Q25, which held R$ 190.9 m of property revaluation vs
R$ 77.1 m now). Gross debt R$ 6.49 bn; net cash R$ 741 m (R$ 1.19 bn in June); cost of debt CDI + 0.81%; cash covers
5.8 years of maturities. JHSF Capital AUM R$ 12.9 bn. [4][5][6]

**Permanent-loss checks**
- *Related-party sale:* the development inventory (ready and under construction) was sold for **R$ 5.235 bn to a real
  estate fund (FII) managed by JHSF Capital, the company's own asset manager**, anchored by XP, Bradesco and Itaú.
  Two thirds were paid up front, one third within a year. The price was set between parties with a shared manager;
  no independent critique of the price or the conflict was found. 🟡 [7][8]
- *Earnings quality:* the incorporation line's revenue (+160% y/y) is that sale; part of the shopping-mall season's
  profit came from stake sales (Brazil Journal via X). Our lake's P/L of 2.8 and net margin of 48% reflect these
  one-offs, so **the Composite's value score likely overrates JHSF's cheapness**. 🟡 [5][9]
- *Debt:* large gross debt (R$ 6.5 bn) and a consolidated financial result of −R$ 330 m over 12 months, but net cash
  and long maturities. 🟢 for solvency. [10]
- *Filings (CVM, last 3 months):* openings (Loro Piana, CJ Fashion), a private airport (Fasano Las Piedras), a
  "FIDC JHSF Capital", 3Q26 presentation; none scored bad by the d1 judge.

**Watch:** the receipt of the last third of the R$ 5.2 bn; whether recurring income (malls, hospitality, airport)
carries the profit once the one-offs fade.

---

## PETR4 — Petrobras

**Numbers:** net debt / EBITDA 1.03, P/L 5.2, ROE 27.8%, dividend yield 8.2% over 12 months (lake, 3Q26). The
2027–2031 plan, approved 23/11/2026: capex US$ 122 bn (+12%), ordinary dividends US$ 55–60 bn, 45%-of-free-cash-flow
rule kept, gross debt ceiling US$ 75 bn, Brent assumption US$ 74 (2027) and 70 (2028–31). Extraordinary dividend of
R$ 15.6 bn (R$ 1.21 a share) payable 23/12/2026. [11][12]

**Permanent-loss checks**
- *Solvency:* not a concern. 🟢
- *State control:* the stock fell ~25% in November (R$ 204 bn of market value in 20 days; from a R$ 59.79 high in
  October to ~R$ 42), the worst among global oil majors. Causes cited: Brent −21% in November, the post-election
  mood, an extended export tax, and the bigger capex. One independent estimate puts the plan's break-even Brent at
  ~US$ 80, above its own 2027 assumption. A ministry ordinance opened R$ 2.2 bn of supplementary credit for Petrobras
  "for mineral fuels" (to be checked: what it funds). 🟡 [13][14][15][12]
- *Sentinela (01/12 10:06):* `atencao`: −20.3% in 21 sessions with the stock-lending rate at 11.2x its prior median
  (short pressure); no item pointed to fraud or default.

**Watch:** ex-date of the extraordinary dividend, fuel pricing after the election, capex execution against Brent
below the plan's assumption.

---

## What the pilot shows

- **Useful:** it turned up two things the quantitative score cannot see: JHSF's related-party sale behind its "cheap"
  P/L, and a lake data bug that has been biasing the value score for ~50 issuers. Both came from comparing official
  data with the press, not from the press alone.
- **Limits:** the web side is secondary press, sometimes contradictory (MLAS3 revenue R$ 757 m vs R$ 911.9 m in two
  sources). Nothing here predicts returns, and no flag was red. A red flag would still need an official source
  (DECISOES 193) before any action.
- **Next, if the format is kept:** one dossier per name entering the Composite at each rebalance (~end of January
  2027), plus the lake bug fix.

## Sources

1. [Multilaser (MLAS3) registra lucro de R$ 101,9 mi no 3T26 — Visno Invest](https://visnoinvest.com.br/news/16452/multilaser-mlas3-registra-lucro-de-r-1019-mi-no-3t26)
2. [Grupo Multilaser registra margens mais fortes no 3º tri de 2026 — Investing.com](https://br.investing.com/news/transcripts/grupo-multilaser-registra-margens-mais-fortes-no-3o-tri-de-2026-93CH-2125039)
3. [Multilaser aprova recompra de até 12,3 milhões de ações — EuQueroInvestir](https://euqueroinvestir.com/acoes/multilaser-aprova-recompra-de-ate-123-milhoes-de-acoes)
4. [JHSF registra lucro de R$ 391,5 milhões no 3T26 — Visno Invest](https://visnoinvest.com.br/news/16489/jhsf-jhsf3-registra-lucro-liquido-de-r-3915-mi-no-3t26)
5. [JHSF alcança lucro bilionário em nove meses — Forbes Brasil](https://forbes.com.br/forbes-money/forbes-real-estate/2026/11/resultados-jhsf-receita-recorde-3t26/)
6. [JHSF informa alta de 28,6% no lucro líquido do 3T26 — EuQueroInvestir](https://euqueroinvestir.com/acoes/jhsf-reporta-lucro-liquido-de-r-3915-milhoes-avanco-de-286)
7. [JHSF levanta R$ 5,2 bilhões com venda de estoque imobiliário — Exame](https://exame.com/mercado-imobiliario/jhsf-levanta-r-52-bilhoes-com-venda-de-estoque-imobiliario/)
8. [JHSF vende R$ 5,2 bi em imóveis residenciais para fundo imobiliário — Vitória News](https://vitorianews.com.br/jhsf-vende-r-52-bi-em-imoveis-residenciais-para-fundo-imobiliario/)
9. [Filipe Villegas on X (Brazil Journal summary)](https://x.com/FilipeVillegas/status/2121203175134986662)
10. [JHSF3 3T26 — InvesTalk (BB)](https://investalk.bb.com.br/noticias/mercado/JHSF3-3T26)
11. [Petrobras aprova Plano de Negócios 2027-2031 — Atlas Público](https://atlaspublico.com.br/cvm/noticias/petrobras-aprova-plano-de-negocios-2027-2031-com-us-122-104359)
12. [Plano Petrobras 2027 — Monte Bravo](https://www.montebravo.com.br/blog/analise/analise-de-empresas/plano-petrobras-2027/)
13. [Petrobras perde R$ 204 bilhões em valor de mercado em 20 dias — Forbes Brasil](https://forbes.com.br/forbes-money/2026/11/petrobras-petr4-perde-valor-mercado/)
14. [Petrobras perde 25% do valor de mercado em novembro — ADVFN](https://br.advfn.com/jornal/2026/11/petrobras-perde-25-do-valor-de-mercado-em-novembro-e-registra-pior-desempenho-entre-petroleiras-globais)
15. [Petrobras (PETR4) cai quase 30% — O Petróleo](https://opetroleo.com.br/petrobras-petr4-cai-quase-30-oportunidade-de-compra-ou-sinal-de-alerta/)
16. [Plano da Petrobras aposta em diesel, gasolina e etanol — Sindepac](https://www.sindepac.com.br/petrobras-plano-2027-2031-diesel-gasolina-etanol/)
