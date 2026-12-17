"""
periodos.py - The Conservadora's frozen backtest results by period (whole run, last 5 and 3 years) and by calendar
year, from the saved daily value curves of the pre-registered rerun (`scripts/curvas_conservadora.py`). Descriptive
only: the same configuration as the registered run, so N does not change (DECISOES 122).

Kept out of `core/metrics.py` and `core/lago.py`, which are in the paper guards' paths.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from core.metrics import cagr, comparar_benchmark, cvar_historico, drawdown, sharpe, sortino
from core.volatilidade import volatilidades


EXCESSO_DO_JURO = "Excesso sobre a Selic"     # the risk-free rate is the Selic on the screen (the user, 2026-11-04)

ULTIMO_PREGAO = (12, 27)        # B3's last session of a year falls on 28, 29 or 30 December


def desde_inicio_comum(precos: pd.DataFrame) -> pd.DataFrame:
    """``precos`` (dates x securities) from the first session where every column has a price, each column divided by
    its price on that session (all start at 1); a missing day later keeps the last price."""
    inicio = precos.dropna().index[0]
    curvas = precos.loc[inicio:].ffill()
    return curvas / curvas.iloc[0]


def media_das_fases(quadro: pd.DataFrame, estrategias: Sequence[str]) -> pd.DataFrame:
    """The live curves' three rebalance phases (``fase`` 0, 21 and 42: the same rule rebalancing every 63 sessions,
    started 21 sessions apart) as one table indexed by date, from the latest phase's start: each of ``estrategias`` is
    the mean over the phases of its curve divided by its value on that date, so no single rebalance date's luck sets
    the number (the user, 2026-11-29). The other columns are the first phase's on the same dates."""
    fases = {fase: tabela.set_index("date").drop(columns="fase") for fase, tabela in quadro.groupby("fase")}
    inicio = max(tabela.index[0] for tabela in fases.values())
    nomes = list(estrategias)
    rebaseadas = [tabela.loc[inicio:, nomes] / tabela.loc[inicio, nomes] for tabela in fases.values()]
    media = sum(rebaseadas) / len(rebaseadas)
    return fases[min(fases)].loc[inicio:].assign(**{nome: media[nome] for nome in nomes})


def retornos_por_ano(curvas: pd.DataFrame) -> pd.DataFrame:
    """Each calendar year's simple return of every column: last session of the year over the last session of the
    year before (the first year starts at the curve's first value)."""
    fechamentos = curvas.groupby(curvas.index.year).last()
    anteriores = fechamentos.shift(1)
    anteriores.iloc[0] = curvas.iloc[0]
    return fechamentos / anteriores - 1


FOLGA_DOS_JUROS = pd.Timedelta(days=7)


def juro_por_ano(taxa: pd.Series, datas: pd.DatetimeIndex) -> pd.Series:
    """Year of ``datas`` -> ``taxa`` (decimal per day, one row per published day) compounded over the window of that
    year's return in ``retornos_por_ano``: after the last date of the year before (or the first date) up to the year's
    last date. A year the rates stop more than ``FOLGA_DOS_JUROS`` before is NaN: a short return would look like a low one."""
    juros = {}
    for ano in sorted(set(datas.year)):
        anteriores = datas[datas.year < ano]
        do_ano = datas[datas.year == ano]
        inicio = anteriores[-1] if len(anteriores) else do_ano[0]
        trecho = taxa[(taxa.index > inicio) & (taxa.index <= do_ano[-1])]
        chega = len(taxa) and taxa.index[-1] >= do_ano[-1] - FOLGA_DOS_JUROS
        juros[ano] = float((1.0 + trecho).prod() - 1.0) if chega else float("nan")
    return pd.Series(juros, name=taxa.name, dtype=float)


def rotulo_do_ano(ano: int, datas: pd.DatetimeIndex) -> str:
    """The calendar year, saying so when ``datas`` cover only part of it at either end."""
    do_ano = datas[datas.year == ano]
    if ano == datas[0].year and do_ano[0].month > 1:
        return f"{ano} (desde {do_ano[0]:%d/%m})"
    if ano == datas[-1].year and (do_ano[-1].month, do_ano[-1].day) < ULTIMO_PREGAO:
        return f"{ano} (até {do_ano[-1]:%d/%m})"
    return str(ano)


def anos_em_reais(estrategias: pd.DataFrame, bova11: pd.Series, juros: pd.DataFrame) -> pd.DataFrame:
    """One row per year of ``bova11`` up to the last date of ``estrategias``: each strategy's return in its full years
    (from the last value of the year before, so its first, partial year stays blank), BOVA11's, and the CDI and Selic
    compounded on the same dates. ``estrategias``: values in reais; ``juros``: decimal per day, columns CDI and Selic."""
    sessoes = bova11.dropna().loc[:estrategias.index[-1]]
    anos = pd.Index(sorted(set(sessoes.index.year)), name="Ano")
    fechamentos = estrategias.groupby(estrategias.index.year).last()
    tabela = fechamentos.pct_change().reindex(anos)
    tabela["BOVA11"] = retornos_por_ano(sessoes.to_frame("BOVA11"))["BOVA11"]
    for nome in ("CDI", "Selic"):
        tabela[nome] = juro_por_ano(juros[nome].dropna(), sessoes.index)
    return tabela.reset_index().assign(Ano=lambda t: [rotulo_do_ano(ano, sessoes.index) for ano in t["Ano"]])


def _medidas(curvas: pd.DataFrame) -> dict[tuple[str, str], float]:
    medidas = {}
    for nome in curvas.columns:
        valores = curvas[nome].dropna()
        medidas[(nome, "CAGR")] = cagr(valores)
        medidas[(nome, "Vol anual")] = volatilidades(valores).anual
        medidas[(nome, "MDD")] = drawdown(valores)[1]
    return medidas


def medidas_por_periodo(curvas: pd.DataFrame, anos: tuple[int, ...] = (5, 3)) -> pd.DataFrame:
    """CAGR, annualized volatility and maximum drawdown of every column over the whole curve and over the last
    ``anos`` years (from the last session on or before the last date minus n years, whose close is the base), one
    row per period."""
    fim = curvas.index[-1]

    def desde(n: int) -> pd.DataFrame:
        antes = curvas.index[curvas.index <= fim - pd.DateOffset(years=n)]
        return curvas.loc[antes[-1]:] if len(antes) else curvas

    trechos = {"Período inteiro": curvas, **{f"Últimos {n} anos": desde(n) for n in anos}}
    linhas = {rotulo: {("Início", ""): trecho.index[0], ("Fim", ""): trecho.index[-1], **_medidas(trecho)}
              for rotulo, trecho in trechos.items()}
    tabela = pd.DataFrame(linhas).T
    tabela.columns = pd.MultiIndex.from_tuples(tabela.columns)
    return tabela


DIAS_POR_ANO = 252


def _medidas_do_ano(valores: pd.Series, cdi: pd.Series, referencia: pd.Series) -> dict[str, float]:
    """One column's year: ``valores`` = its base value (the year before's last close, or its first price) followed
    by the year's sessions; ``cdi`` and ``referencia`` (the benchmark's daily returns) on the same sessions."""
    diarios = valores.pct_change().iloc[1:]
    excesso = diarios - cdi.reindex(diarios.index).fillna(0.0)
    retorno = float(valores.iloc[-1] / valores.iloc[0] - 1)
    vol = float(diarios.std(ddof=1) * DIAS_POR_ANO ** 0.5)
    queda = float((excesso.clip(upper=0.0) ** 2).mean() ** 0.5 * DIAS_POR_ANO ** 0.5)
    pior_queda = float((valores / valores.cummax() - 1).min())
    do_ano = valores.iloc[1:] if valores.index[0].year < valores.index[-1].year else valores
    fechamentos = do_ano.groupby(do_ano.index.to_period("M")).last()    # the base starts the first month only
    mensais = fechamentos / pd.Series([valores.iloc[0], *fechamentos.iloc[:-1]], index=fechamentos.index) - 1
    alinhado = pd.concat([diarios, referencia.reindex(diarios.index)], axis=1).dropna()
    beta = float(alinhado.cov().iloc[0, 1] / alinhado.iloc[:, 1].var()) if len(alinhado) > 1 else float("nan")
    return {"Retorno": retorno,
            EXCESSO_DO_JURO: retorno - float((1 + cdi.reindex(diarios.index).fillna(0.0)).prod() - 1),
            "Vol": vol,
            "Sharpe": sharpe(excesso),                 # over the excess's own volatility, as the period's
            "Sortino": float(excesso.mean() * DIAS_POR_ANO / queda) if queda > 0 else float("nan"),
            "Queda máx.": pior_queda,
            "Calmar": retorno / abs(pior_queda) if pior_queda < 0 else float("nan"),
            "Pior mês": float(mensais.min()),
            "Beta (BOVA11)": beta,
            "Sessões": len(diarios)}


def medidas_por_ano(curvas: pd.DataFrame, cdi: pd.Series, referencia: str = "BOVA11") -> pd.DataFrame:
    """(year, column) -> return, excess over the CDI, annualized vol, Sharpe and Sortino (daily returns over the
    day's CDI, x252), maximum drawdown, Calmar (return / |drawdown|), worst month, beta to ``referencia`` and the
    sessions measured. Each year starts at the column's last value of the year before (or at its first price, for a
    column that starts that year). ``cdi``: decimal per day, indexed by date."""
    retornos_ref = curvas[referencia].pct_change()
    linhas = {}
    for nome in curvas.columns:
        serie = curvas[nome].dropna()
        for ano in sorted(set(serie.index.year)):
            antes = serie.loc[serie.index.year < ano]
            do_ano = serie.loc[serie.index.year == ano]
            valores = pd.concat([antes.iloc[-1:], do_ano]) if len(antes) else do_ano
            if len(valores) > 1:
                linhas[(ano, nome)] = _medidas_do_ano(valores, cdi, retornos_ref)
    tabela = pd.DataFrame(linhas).T
    tabela.index.names = ["Ano", "Estratégia"]
    return tabela


def resumo_do_periodo(curvas: pd.DataFrame, cdi: pd.Series, referencia: str = "BOVA11") -> pd.DataFrame:
    """One row per column, from its own first value to the end: CAGR, vol, Sharpe and Sortino over the CDI, maximum
    drawdown, Calmar (CAGR / |drawdown|), the CAPM against ``referencia`` (beta, Jensen's annual alpha with its
    Newey-West t, information ratio, ``core.metrics.comparar_benchmark``), the daily 95% CVaR, the best and worst
    calendar year and the years above ``referencia`` (``medidas_por_ano``). ``cdi``: decimal per day."""
    anos = medidas_por_ano(curvas, cdi, referencia)["Retorno"].unstack()
    linhas = {}
    for nome in curvas.columns:
        valores = curvas[nome].dropna()
        diarios = valores.pct_change().dropna()
        excesso = diarios - cdi.reindex(diarios.index).fillna(0.0)
        crescimento, queda = cagr(valores), drawdown(valores)[1]
        capm = comparar_benchmark(valores, curvas[referencia].dropna(), cdi)
        ambos = pd.DataFrame({"x": anos[nome], "ref": anos[referencia]}).dropna()
        linhas[nome] = {"Desde": valores.index[0], "CAGR": crescimento, "Vol": volatilidades(valores).anual,
                        "Sharpe": sharpe(excesso), "Sortino": sortino(excesso), "Queda máx.": queda,
                        "Calmar": crescimento / abs(queda) if queda < 0 else float("nan"),
                        "Beta (BOVA11)": capm.beta, "Alfa a.a. (BOVA11)": capm.alfa_anual,
                        "t do alfa": capm.t_stat_alfa, "Information Ratio": capm.information_ratio,
                        "CVaR 95% diário": cvar_historico(diarios),
                        "Melhor ano": float(anos[nome].max()), "Pior ano": float(anos[nome].min()),
                        "Anos acima do BOVA11": f"{int((ambos['x'] > ambos['ref']).sum())} de {len(ambos)}"}
    return pd.DataFrame(linhas).T
