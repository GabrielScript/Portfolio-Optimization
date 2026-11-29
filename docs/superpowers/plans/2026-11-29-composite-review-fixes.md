# Composite review fixes (2026-11-29) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task
> (inline: the user allows no subagent without an explicit OK). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the live Composite run the rule that was measured, make the screen's numbers honest (mean of the 3
rebalance phases, correct yearly measures, DSR with the running N), and check the one data issue that could move the
backtest (old dividend rows).

**Architecture:** Small, independent fixes from the 29/11 `/code-review max` of `main` (3edfc97). Each task is one
behavior with one test written and seen failing first. Lake work (dividends) is read-only here; a fix, if needed,
gets its own plan in a `b3-datalake` worktree.

**Tech Stack:** Python 3.12, pandas 3.0.6 (venv pin), pytest, Streamlit.

**Spec:** the review's findings (session of 2026-11-29; summarized in DECISOES 400) and the user's OK: "Sigo suas
recomendações e aceito sua sugestão sobre a média das 3 fases".

## Global Constraints

- Never edit `core/market_data.py`, `core/paper.py`, `core/bcb.py`, `assets.py` (paper guards).
- One test at a time: write it, run it, see it fail for the stated reason, minimal code, run, next.
- Test names say exactly what they check; no hacks in tests (no positional `iloc` mutation, no widget by index).
- Code, comments, commits and docs in US English; UI strings in Portuguese.
- The venv python cannot write outside the project folders: pytest runs with `--basetemp=pytest-of-gabri/<name>`.
- Daily tasks run from the main checkout Mon-Fri (sentinela 08:20, paper v3 10:30, mt5 17:50): merge before Monday.
- No tests while the lake nightly runs (21:45-23:45).

## Review Focus

- The MT5 executor still imports `MetaTrader5` (from `.venv-mt5`) under the reordered `sys.path`: smoke-run its
  import path through the launcher (Task 1, step 6).
- A year ending on Saturday/Sunday: B3 closes the last weekday of the year (29/12/2023, 30/12/2022) (Task 2).
- A curve whose first year starts mid-year (the bitcoin ETFs): the worst month must still use the first price as the
  first month's base (Task 4, second test).
- Phases with different start dates and the crypto columns that are NaN before 2021 in the mean of phases (Task 5).
- The Rényi-2 ghost's first record is due on Monday 30/11: its names must come from `paper-v3/composto.csv` (Task 7).

---

### Task 1: The launcher loads the venv's packages ahead of the base install

**Files:** Modify `scripts/com_python_base.py`; Test `tests/test_com_python_base.py` (new).

**Interfaces:** Produces `venv_na_frente(pacotes: Path) -> None`, `conferir_pandas(carregada: str, fixada: str) -> None`
(raises `SystemExit` naming both versions), `versao_fixada(requisitos: Path, pacote: str) -> str`, `main() -> None`.
Module-level code moves into `main()` under `if __name__ == "__main__":`.

- [ ] Step 1: test `test_a_script_run_by_the_launcher_imports_the_venvs_pandas`: run the base `python.exe -X utf8
  scripts/com_python_base.py <tmp probe.py>` (probe prints `pandas.__version__`); assert stdout is `3.0.6`.
  Skip if the base interpreter is missing.
- [ ] Step 2: run; expect FAIL with `2.3.3`.
- [ ] Step 3: `venv_na_frente`: `site.addsitedir` (keeps the .pth files), then move the new entries ahead of the old.
- [ ] Step 4: run; PASS.
- [ ] Step 5: test `test_the_launcher_refuses_a_pandas_other_than_the_pinned_one`: `conferir_pandas("2.3.3", "3.0.6")`
  raises `SystemExit` whose message has both versions; see it fail (no function), implement, pass. `main()` calls it
  with `versao_fixada(RAIZ / "requirements.txt", "pandas")` after `import pandas`.
- [ ] Step 6: smoke: through the launcher, import `scripts.paper_v3`, `scripts.manutencao`, `scripts.sentinela`,
  `scripts.resultado_diario`, `scripts.mt5_executor` and `MetaTrader5` (with `.venv-mt5` inserted as the executor
  does); all import.
- [ ] Step 7: commit.

### Task 2: The portfolio month uses B3's holidays

**Files:** Modify `core/sentinela/calendario.py` (`feriados`), `scripts/paper_v2.py` (`mes_da_carteira`; drop
`SEM_PREGAO`); Test `tests/test_sentinela_calendario.py`, `tests/test_paper_v2.py`.

- [ ] Step 1: test `test_the_last_weekday_of_a_year_ending_on_a_weekend_has_no_session`: `pregao(date(2023, 12, 29))`
  and `pregao(date(2022, 12, 30))` are False; fail; add the last weekday on or before 31/12 to `feriados`; pass.
- [ ] Step 2: test `test_portfolio_month_is_the_month_of_the_next_b3_session`, the reviewer's dates:
  28/03/2024 -> 2024-04-01, 30/05/2018 -> 2018-06-01, 25/02/2022 -> 2022-03-01, 28/12/2023 -> 2024-01-01; fail.
- [ ] Step 3: `mes_da_carteira`: next day with `calendario.pregao` true; pass.
- [ ] Step 4: check against the lake's session index 2010-2026: month of the next real session == `mes_da_carteira`
  on every session (0 mismatches; the reviewer found 14 before).
- [ ] Step 5: commit (paper-v2's guard will list `mes_da_carteira` and `SEM_PREGAO`: a fidelity fix, DECISOES 400).

### Task 3: The screen reloads the curves and rates when the files change

**Files:** Modify `ui/servicos.py` (`carregar_curvas_conservadora`, `carregar_juros`); Test `tests/test_servicos.py`.

**Interfaces:** Public loaders keep their signatures; they call a cached reader keyed on `(path, mtime_ns, size)`.

- [ ] Step 1: test `test_curves_loader_returns_the_new_file_after_it_changes`: write a 1-row parquet, load, write a
  2-row one, load; assert 2 rows. Fail (stale cache).
- [ ] Step 2: implement `_ler_parquet(arquivo: Path, versao: tuple[int, int]) -> pd.DataFrame` cached; pass.
- [ ] Step 3: same test for `carregar_juros`; commit.

### Task 4: Yearly and period measures

**Files:** Modify `core/periodos.py`; Test `tests/test_periodos.py`.

- [ ] Step 1: test `test_worst_month_of_a_year_where_every_month_gains_is_the_smallest_gain`: curve from 31/12/2020
  growing 2%/month through 2021 (and 1% in June): "Pior mês" 2021 == 0.01. Fail (0.0); fix the grouping (base
  value only as the first month's start; remove the dead `meses` code); pass.
- [ ] Step 2: test `test_worst_month_of_a_column_starting_mid_year_uses_its_first_price`: guards the first-year path.
- [ ] Step 3: test `test_yearly_sharpe_is_core_metrics_sharpe_of_the_years_excess`: a year with a changing CDI;
  equals `core.metrics.sharpe(excess)`. Fail; divide by the excess std; pass.
- [ ] Step 4: test `test_last_3_years_start_at_the_close_on_or_before_three_years_back`: "Início" of "Últimos 3 anos"
  == the last session on or before `fim - 3 years`. Fail; fix; pass.
- [ ] Step 5: commit.

### Task 5: The Composite block shows the mean of the 3 phases

**Files:** Modify `core/periodos.py` (new function), `ui/alepha.py` (`resultados_da_conservadora`, caption, docstring);
Test `tests/test_periodos.py`, `tests/test_alepha.py` (or the existing app test of the block).

**Interfaces:** Produces `media_das_fases(quadro: pd.DataFrame, estrategias: Sequence[str]) -> pd.DataFrame`: dates
from the latest phase start; each strategy column = mean over phases of the column divided by its value on that date;
other columns from the first phase on the same dates.

- [ ] Step 1: test `test_mean_of_phases_starts_at_the_latest_phase_start`; fail; implement; pass.
- [ ] Step 2: test `test_mean_of_phases_averages_each_phase_rebased_to_one`; run (passes only if Step 1's code does
  it; otherwise fix).
- [ ] Step 3: test that the block's caption quotes the mean curve's CAGR (19,0% on today's file), not phase 0's;
  fail; switch `parte` to `media_das_fases(quadro, ("Conservadora", "Composto"))`; caption says it is the mean of
  three rebalance dates 21 sessions apart; pass.
- [ ] Step 4: commit.

### Task 6: DSR with the running trial count and a variance floor

**Files:** Modify `scripts/avaliar_robustez.py` (`contar_tentativas`, `tabela_do_periodo`), `scripts/composto_variantes_avaliar.py`
(drop its own `RUNNING_N` max); Test `tests/test_avaliar_robustez.py`.

**Interfaces:** `N_CORRENTE = 209` (DECISOES 399) and `V_PISO` (variance of the daily IR vs BOVA11 of the saved B3 arm
curves, phase 0, 90 curves: 0.0070**2, DECISOES 400) in `scripts/avaliar_robustez.py`.

- [ ] Step 1: test `test_trial_count_is_never_below_the_running_count`: `contar_tentativas() >= 209`; fail (117); fix.
- [ ] Step 2: test `test_dsr_of_two_near_identical_curves_is_deflated_by_the_variance_floor`: two curves 1e-6 apart,
  n 209: DSR == `sharpe_probabilistico(m, sharpe_referencia_deflacionado(V_PISO, 209))`. Fail (no deflation); use
  `max(V_tabela, V_PISO)`; pass.
- [ ] Step 3: commit.

### Task 7: The Rényi-2 ghost reweights the Composite's recorded names

**Files:** Modify `core/renyi2_fantasma.py` (`pesos_do_dia`), its caller in `scripts/manutencao.py`; Test
`tests/test_renyi2_fantasma.py`.

- [ ] Step 1: test `test_renyi2_weights_the_names_recorded_for_the_base_date`: with a record whose names differ from
  what the rule would pick, the weights' index == the recorded names. Fail; take the names from the Composite record
  (`paper-v3/composto.csv` rows with `data == base`) and apply `com_pesos_renyi2` to them; pass.
- [ ] Step 2: commit.

### Task 8: Profit growth finds the year-ago quarter across Feb 29

**Files:** Modify `core/crescimento_lucro.py` (`variacao_anual`); Test `tests/test_crescimento_lucro.py`.

- [ ] Step 1: test `test_a_quarter_ending_feb_28_matches_the_year_ago_quarter_ending_feb_29`; fail; match the
  year-ago period by (issuer, year - 1, month); pass.
- [ ] Step 2: commit (paper-v3's guard already lists this module, DECISOES 360).

### Task 9: Old dividend rows (read-only check)

- [ ] Step 1: in `dividends.parquet`, the rows approved > 400 days before the ex-date: sample 10 (ALOS3 2019-08-06,
  APTI4 2015-07-27, AXIA5 2025-12-01, ...) and check each against the lake's raw source and its relink code
  (`b3-datalake` gold relink / dated_cash), read-only.
- [ ] Step 2: write the verdict in DECISOES 401: real (no change) or artifact (fix plan in a lake worktree, then a
  descriptive rerun to see the Composite's change).

### Task 10: Integrate

- [ ] Full suite green vs the baseline; `graphify update .`; paper guards listed in DECISOES 400.
- [ ] Merge into `main`, push; touch the `requirements.txt` comment so Streamlit Cloud restarts; check the block on
  the live app (Playwright).
- [ ] DECISOES 400-401, session_state checkpoint, memory.
