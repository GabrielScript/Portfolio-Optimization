# The "Deep Research" fictitious account (pre-registration, 2026-12-01)

**Request (the user, 2026-12-01):** simulate the portfolio recommended by a deep-research report on the Composite
(claude.ai Research, "Carteira Aleph Quant: diagnóstico para perfil arrojado e proposta de rebalanceamento —
dezembro/2026", public information to 01/12/2026), next to the Composite, before any real money follows it.

**What it is:** a ghost account, like the DeepSeek, Top-5 and Rényi-2 accounts. It decides nothing. It cannot be
backtested (the model read the past it would be tested on), so it is measured forward only.

## Rule (frozen)

- R$ 10,000 fictitious, the simulator's costs (B3 fees + half spread + square-root impact, 10 bps reserve), Selic on
  idle cash, the simulator's whole-share rounding.
- Buys at the close of **02/12/2026** (`INICIO`), the first session after the report, the report's 14 names at its
  "peso proposto" column exactly:

  | Ticker | Weight | Ticker | Weight |
  |---|---|---|---|
  | SAUD3 | 10% | ALLD3 | 6% |
  | JHSF3 | 10% | MLAS3 | 6% |
  | LOGG3 | 10% | ITSA4 | 6% |
  | TOTS3 | 9% | CXSE3 | 5% |
  | CYRE3 | 7% | UGPA3 | 5% |
  | VULC3 | 7% | LEVE3 | 5% |
  | CEAB3 | 7% | PETR4 | 7% |

- Held unchanged (weights drift) until the Composite's next record. At that record the user may bring a new report
  made with the same request; its table is appended as a new record dated the first session after it. Without one,
  the account keeps holding.
- Record file `simulador/deep_research.csv` (`core.top5` columns: `data`, `ticker`, `peso`, `base`; `base` = the
  report's date, 01/12/2026).

## Reading

- Compared with the Composite, the Controle and BOVA11 on the simulator's screen and in the daily email.
- **No claim before 252 sessions** (~12/2027). A month or a quarter ahead or behind is noise: one decision, 14 names.
- N of the DSR does not move: a ghost account is not a backtest trial.

## Known in advance

- It is a macro bet (rate cuts help cyclicals and small caps) plus a sector fill-in; the report itself did not check
  the four new names' multiples.
- Two of its premises were wrong when checked (DECISOES 403): the Composite has no optimizer (equal weights) and the
  simulator bought on 03/11, after the election shock. Its OPA and SAUD3 findings were right.
