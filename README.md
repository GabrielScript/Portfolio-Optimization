# Aleph Quant — quantitative allocation in B3 stocks, BDRs and ETFs

> **Author:** Gabriel Estrela Lopes · **Live app:** <https://portfolio-optimization-b3.streamlit.app/>

Aleph Quant is a personal **decision tool for investing real money** on the B3. It builds portfolios with fixed
rules, tests them on the past without survivorship bias (companies that left the exchange stay in the account), and
follows each one live, in fictitious accounts and on a broker's demo account, before and while money goes in.

It is not a fund offered to third parties and not investment advice (CVM Resolutions 175/2022 and 20/2021). Past
results do not promise future ones.

---

## The strategy

**The Composite** is the portfolio that real money follows. At each rebalance:

1. Take the lake's point-in-time universe: B3 stocks and units traded on at least 90% of the last 12 months'
   sessions, with median daily volume of at least R$ 1 million (IPCA-corrected), one ticker per issuer.
2. Score every name by the mean of three scores, each of which passed its own information-coefficient test:
   - **Conservadora score** (Blitz & van Vliet, 2018): low 36-month volatility, high 12-month dividend yield,
     12-1 momentum;
   - **value**: Greenblatt's Magic Formula + O'Shaughnessy's Trending Value, from CVM statements as known on the
     date (delivery date, latest refiling);
   - **profit growth**, only for issuers with at least 18 months of statements.
3. Buy the **15 best names, equal weights, at most 4 per sector**. Hold for 63 sessions (about 3 months).
   No leverage, no shorting, no derivatives.

**The Conservadora** is the same rule with the first score alone. It was the first strategy to pass the
pre-registered final proof (after costs and income tax) and now serves as the Composite's control.

### Backtest (descriptive live rerun, 02/2010 – 30/11/2026)

Same engine, costs (10 bps a side) and universe for every line; three rebalance phases (start offsets of 0, 21 and
42 sessions) to remove date luck. Source: `docs/curvas-ao-vivo.txt`, refreshed by the upkeep.

| Phase 0 / 21 / 42 | CAGR | Max drawdown | Sharpe | DSR (N 209) |
|---|---|---|---|---|
| **Composite** | **20.5 / 19.2 / 18.5%** | −42 / −42 / −43% | 0.57 / 0.52 / 0.48 | 0.95 / 0.95 / 0.97 |
| Conservadora | 16.6 / 15.5 / 15.9% | −41 / −42 / −40% | 0.41 / 0.36 / 0.37 | 0.77 / 0.78 / 0.90 |
| BOVA11 | 6.3 / 5.9 / 5.8% | −50% | — | — |

Before income tax. The Composite has bad years too (2026 to 30/11: −4.1% against BOVA11's +11.4% in phase 0), and
its edge over the Conservadora is probable, not proven: P[> Conservadora] 0.97 / 0.97 / 0.91. That is why it is
also being recorded forward (below).

### How a challenger is judged

Every idea is **pre-registered** (spec in `docs/superpowers/specs/`, committed before any number) and read once on
the full point-in-time universe, never inside another strategy's picks. To replace the Composite it must beat it
with P ≥ 0.95 in all three phases, with the Deflated Sharpe Ratio counting every trial so far
(`docs/tentativas.csv`, **N = 209**). Signals first pass an IC gate (mean monthly IC ≥ 0.02, t ≥ 2).

Over 200 trials have run. None has beaten the Composite: classic factor strategies (Piotroski, Magic Formula,
Acquirer's Multiple), every formulation of Palomar's book (HRP, HERC, risk parity, CVaR/CDaR, Kelly, robust
Markowitz, Black-Litterman), quantum and quantum-inspired selection (QUBO/QAOA, fermionic/determinantal, von Neumann
and Rényi entropies), QML, deep RL (PPO/A2C/DDPG/TD3/SAC, MARS), KAN, tree ensembles, LLM filing vetoes, insiders,
patents, debentures, options signals, fund-holding copies, sector caps, holding bands and sizes from 5 to 30 names.
The lesson recorded across them: on the B3 the IC saturates near 0.12–0.13, and **the signal, not the optimizer, is
the bottleneck**. The full log is in `DECISOES.md` (local) and the `docs/*.txt` outputs.

---

## What the app shows

One page, top to bottom (`app.py`):

| Section | What it holds |
|---|---|
| **What Aleph Quant is** | The rules in plain words and the headline numbers (backtest mean of the three phases, live account, names held). |
| **Quotes** | The Composite's 15 names with B3's own ~15-minute-delayed quotes (official close after the auction) and the weight by sector. |
| **Backtest** | The Composite against the Conservadora, BOVA11 and crypto ETFs, by year and by measure (return, excess over BOVA11 or the CDI, volatility, drawdown, Sharpe, Sortino, Calmar, beta, alpha with its t, CVaR), per phase. |
| **Comparison and formulas** | The formulations tested against the Composite and the math of each. |
| **Simulator** | Fictitious R$ 10,000 accounts that follow each rule from 03/11/2026 (table below), plus the DeepSeek portfolio. |
| **MT5 demo** | The Composite traded by itself on XP's MetaTrader 5 demo account (R$ 100,000), next to the simulator's Composite. |
| **Options accounts** | Two fictitious option-buying accounts (near-the-money and deep OTM puts and calls), loss capped at the premiums. |
| **Sentinela** | The hourly DeepSeek watch agent: what it read, what it flagged, and its own fictitious account. |
| **Market panel** | Selic, dollar, Focus survey, BCB indicators and the last Copom minutes; CVM material filings with their tone; headlines; and every stock, BDR and ETF traded on the B3 (~1,500) with risk, multiples and dividend yield. Information only. |
| **DeepSeek adviser** | One opinion on the Composite's names per click (access code required). Every claim must quote its evidence, and the code drops any claim whose quote or numbers are not in that evidence. Information only. |

Nothing in the market panel, the adviser or the Sentinela changes the Composite's weights or orders.

### Forward records

| Record | Since | What it tests | Reading |
|---|---|---|---|
| **paper-v3** (`paper-v3/`) | 27/10/2026 | Composite vs a same-day Conservadora control, every 63 sessions, with input hashes | 252 sessions (~10/2027): Composite exit after costs and IR ≥ control |
| **paper-v2** (`paper-v2/`) | 19/10/2026 | Conservadora vs BOVA11 | 126 and 252 sessions |
| **Simulator** (`simulador/`) | 03/11/2026 | Composite, Conservadora, DeepSeek, Controle, Top-5, 12/3, Fermiônica, Composto 80/20 (20% BITH11), Rényi-2 | Ghosts: no claim before 252 sessions |
| **Composite + Sentinela** | 06/11/2026 | Whether the agent's sales add alpha over "Composite (base)" | First session on or after 08/01/2027 (Brier / log score) |
| **MT5 demo** (`paper-mt5/`) | 12/11/2026 | Real execution: closing-call orders, fills, cash | Ongoing; a file `paper-mt5/PARAR` stops it |

The real buy is placed by the user in the closing call (17:55–18:00); `scripts/aporte_real.py` prints the ticket.

---

## Daily operations

Windows Task Scheduler runs everything through the base-Python launcher `scripts/com_python_base.py`. A 12:00
watchdog warns (Windows notification) when any routine did not run or failed.

| Task | When (weekdays) | What it does |
|---|---|---|
| `paper trading`, `paper v2`, `paper v3` | 08:30, 08:45, 10:30 | Record the portfolios on their due days (63 sessions) |
| `alepha sentinela` | hourly 08:20–19:20 | Polls CVM, B3, BCB, IBGE and Tesouro; calls DeepSeek only on new items (caps: 40 scans, 6 decisions a day) |
| `paper manutencao` | 10:00, 16:00, 22:30, 23:30 | Readings, liquidity, recent prices, market panel, simulator and option marks, live curves; commits and pushes `main` (fast-forward only) |
| `aleph mt5` | 17:50 | Sends the Composite's orders to the MT5 demo for the closing call |
| `aleph resultado` | 21:00 | Emails the day's result of the simulator's Composite and the MT5 book |
| `paper vigia` | 12:00 | Watchdog |
| `b3lake docker`, `b3lake daily` | 21:25, 21:45 (retries to 23:45) | Open Docker, then bring the day into the data lake behind automatic gates |

The deployed app on Streamlit Cloud reads only committed files: the upkeep's pushes are what update it. If the
Cloud keeps stale modules after a push, touch a comment line in `requirements.txt` and push again.

---

## Data

- **B3 data lake** (sibling project `b3-datalake`, ClickHouse + Parquet): total-return prices from the official
  COTAHIST since 1994 with splits, bonuses, spin-offs and net JCP, **delisted names included** (ticker changes keep
  one series); point-in-time universe, sectors (CVM `SETOR_ATIV`), dividends, market caps, liquidity, options and
  derivatives, index compositions, B3 lending. The nightly run publishes only when every gate passes.
- **CVM:** quarterly and annual statements point-in-time (delivery date), material filings (Fato Relevante,
  Comunicado ao Mercado; PDFs read by the Sentinela), fund holdings (CDA) and daily fund reports.
- **Banco Central (SGS):** CDI, Selic target, PTAX, IBC-Br, credit and fiscal series; Focus survey; Copom minutes.
- **B3:** registry of every listed stock, BDR and ETF; the delayed quote service (`core/cotacao_b3.py`).
- **IBGE SIDRA, Tesouro:** macro series for the Sentinela and the panel.
- Yahoo is not a source (DECISOES 224).

---

## Repository layout

```
Portfolio-Optimization/
├── app.py                 # Streamlit page (thin layer over core/ and ui/)
├── assets.py, ativos_*.py # Curated universe, US BDRs (standby), the panel's full list
├── core/                  # Pure logic, no Streamlit
│   ├── composto.py, sinais.py, valor.py, crescimento_lucro.py   # The Composite and its scores
│   ├── backtest.py, metrics.py, robustez.py, periodos.py        # Walk-forward engine, PSR/DSR, MinTRL
│   ├── execucao.py, impostos.py, rebalanceio.py, risco.py       # Costs, income tax, orders, fixed risk rules
│   ├── simulador.py, simulador_opcoes.py, *_fantasma.py         # Fictitious accounts
│   ├── conta_mt5.py, mt5_corretora.py, mt5_book.py              # MT5 demo
│   ├── sentinela/, assessor.py                                  # DeepSeek watch agent and adviser
│   └── lago.py, precos_do_app.py, cotacao_b3.py, bcb.py, ...    # Data access
├── ui/                    # One module per page section
├── scripts/               # Scheduled routines (paper_v*.py, manutencao.py, sentinela.py, mt5_executor.py, ...)
│                          # and every pre-registered evaluation (*_avaliar.py, avaliar_*.py)
├── paper/, paper-v2/, paper-v3/, paper-mt5/, simulador/  # Append-only forward records
├── lago/                  # Small Parquet exports the deployed app reads (prices, filings, liquidity, panel)
├── docs/                  # Evaluation outputs, specs and plans (superpowers/), ROTEIRO, README history
├── marca/                 # Logo
└── tests/                 # pytest suite (CI: .github/workflows)
```

Never edit `core/market_data.py`, `core/paper.py`, `core/bcb.py`, `core/__init__.py` or `assets.py` without a new
pre-registration: they are hashed by the paper routines, and a change stops them.

---

## Running locally

Python 3.12 (3.11 works, untested).

```bash
git clone https://github.com/GabrielScript/Portfolio-Optimization.git
cd Portfolio-Optimization
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py            # http://localhost:8501
```

Tests:

```bash
pip install -r requirements-dev.txt
python -X utf8 -m pytest -q
```

Secrets go in `.streamlit/secrets.toml` (git-ignored) or environment variables. Without them the page still runs;
only the matching section says it is unavailable.

```toml
[deepseek]
api_key = "sk-..."       # adviser (env DEEPSEEK_API_KEY)
codigo = "..."           # access code for the adviser button
[manchetes]
token = "github_pat_..." # read-only token for the private headlines repository
[firecrawl]
api_key = "fc-..."       # optional adviser tool
[scrapecreators]
api_key = "..."          # optional adviser tool
```

Research scripts that need heavier stacks use separate environments: `requirements-qpo.txt` (torch, PennyLane) and
`requirements-skfolio.txt` (test-only oracle).

---

## Limitations

- **One history.** 17 years and about 200 rebalances. Proving alpha against the Conservadora at t ≥ 2 needs an
  information ratio of ~0.4–0.5; the forward records add evidence slowly, and one year cannot separate skill from luck.
- **Sectors of delisted names are today's** (CVM's field has no validity date); share-class migrations (PCAR4 → PCAR3)
  start without the old class's history.
- **Costs are modeled, not measured**, except on the MT5 demo: 10 bps a side in the backtest; B3 fees, half spread
  and square-root impact in the execution proof.
- **Income tax** is modeled in the execution proof and the accounts (15%, R$ 20,000 monthly stock-sale exemption;
  BDRs and ETFs without it), not in the descriptive backtest above.
- **The lake has had focused audits, not a full review**; known gaps are listed in its own README.

---

## History

How the app got here (v1.0 on 2026-10-23 through the session notes of 2026-11-28) is kept verbatim in
[`docs/README-history.md`](docs/README-history.md). The open roadmap is in [`docs/ROTEIRO.md`](docs/ROTEIRO.md).

---

> ⚠️ **Not investment advice.** A decision-support tool for its author. Past returns do not guarantee future
> returns.

© 2026 Gabriel Estrela Lopes
