"""
fluxos.py - Flow-induced trading of Brazilian equity funds (docs/superpowers/specs/2026-11-28-fluxo-fundos-design.md).
Research only: no paper log, account or screen reads this.

Lou (2012): when a fund takes in or pays out money it trades its holdings roughly in proportion. For signal month m:
each equity fund's latest portfolio entirely public by m (``core.melhores_ideias``' point-in-time rules), its exposure
a_f(i) = value in issuer i / nav, its net flow over the complete months m - 4 to m - 2 (the CVM daily report reaches the
CVM up to a business day late, so month m - 1 is never read), and FIT(i, m) = sum_f a_f(i) x flow_f / market cap(i).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd

from core.melhores_ideias import (
    NAV_MINIMO,
    PARTE_EM_ACOES,
    carteira_usada,
    publico_a_partir,
)
from core.risco import emissor

MESES_DO_FLUXO = (4, 3, 2)      # months m - 4, m - 3 and m - 2 of signal month m
COLUNAS = ["month", "issuer", "fit", "ownership", "flow_funds"]
LAGS = 6                        # Newey-West lags of the gate: the 3-month windows overlap, the holdings persist
IC_MINIMO, T_MINIMO = 0.02, 2.24    # two-sided: 2.5% each side


def fluxo_liquido(cotas: pd.DataFrame, mes: pd.Timestamp) -> pd.Series:
    """cnpj -> inflow - outflow (R$) summed over months m - 4 to m - 2 and the cnpj's subclasses; a cnpj with no row in
    those months is left out. ``cotas``: cnpj, month (any day of the month), inflow, outflow (missing counts 0)."""
    periodos = {mes.to_period("M") - k for k in MESES_DO_FLUXO}
    janela = cotas[cotas["month"].dt.to_period("M").isin(periodos)]
    liquido = janela["inflow"].fillna(0.0) - janela["outflow"].fillna(0.0)
    return liquido.groupby(janela["cnpj"]).sum()


def carteiras_de_acoes(posicoes: pd.DataFrame, navs: pd.DataFrame) -> pd.DataFrame:
    """(cnpj, month, issuer, a, nav) of the equity-fund portfolios: nav >= R$ 10 million and stock value >= 0.67 x nav;
    a = the issuer's value (classes summed, positive only) / nav."""
    total = posicoes.groupby(["cnpj", "month"])["value"].sum().rename("acoes")
    resumo = total.to_frame().join(navs.set_index(["cnpj", "month"])["nav"], how="inner")
    acoes = resumo[(resumo["nav"] >= NAV_MINIMO) & (resumo["acoes"] >= PARTE_EM_ACOES * resumo["nav"])]
    emissores = {ticker: emissor(ticker) for ticker in posicoes["ticker"].unique()}
    por_emissor = (posicoes.assign(issuer=posicoes["ticker"].map(emissores))
                   .groupby(["cnpj", "month", "issuer"], as_index=False)["value"].sum())
    por_emissor = por_emissor[por_emissor["value"] > 0].merge(acoes["nav"].reset_index(), on=["cnpj", "month"])
    por_emissor["a"] = por_emissor["value"] / por_emissor["nav"]
    return por_emissor[["cnpj", "month", "issuer", "a", "nav"]]


def agregar_em_lotes(ler_lote: Callable[[int, list[str]], pd.DataFrame], lotes: int,
                     navs: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """The holdings read chunk by chunk, in two passes, so the 10 million positions never sit in memory at once.
    ``ler_lote(i, columns)``: chunk i's positions (cnpj, month, ticker, value, confid_until) in those columns. Returns
    (the equity-fund portfolios' value per issuer, with the issuer code in ``ticker`` (``emissor`` of an issuer code
    is itself), and ``publico_a_partir`` of every portfolio): ``painel_de_fluxos`` gives the same panel on them as on
    the raw positions."""
    publicos, totais = [], []
    for i in range(lotes):
        lote = ler_lote(i, ["cnpj", "month", "value", "confid_until"])
        publicos.append(publico_a_partir(lote))
        totais.append(lote.groupby(["cnpj", "month"])["value"].sum())
    publico = pd.concat(publicos).groupby(level=[0, 1]).max()
    total = pd.concat(totais).groupby(level=[0, 1]).sum().rename("acoes")
    resumo = total.to_frame().join(navs.set_index(["cnpj", "month"])["nav"], how="inner")
    acoes = resumo.index[(resumo["nav"] >= NAV_MINIMO) & (resumo["acoes"] >= PARTE_EM_ACOES * resumo["nav"])]
    partes = []
    for i in range(lotes):
        lote = ler_lote(i, ["cnpj", "month", "ticker", "value"])
        lote = lote[pd.MultiIndex.from_frame(lote[["cnpj", "month"]]).isin(acoes)]
        emissores = {ticker: emissor(ticker) for ticker in lote["ticker"].unique()}
        partes.append(lote.assign(ticker=lote["ticker"].map(emissores))
                      .groupby(["cnpj", "month", "ticker"])["value"].sum())
    agregado = pd.concat(partes).groupby(level=[0, 1, 2]).sum().reset_index()
    return agregado[["cnpj", "month", "ticker", "value"]], publico


def painel_de_fluxos(posicoes: pd.DataFrame, navs: pd.DataFrame, cotas: pd.DataFrame, publico: pd.Series,
                     caps: pd.DataFrame, universo: pd.DataFrame, meses: Iterable[pd.Timestamp],
                     corte: pd.Timestamp) -> pd.DataFrame:
    """(month, issuer, fit, ownership, flow_funds) for the issuers of each month's universe with a market cap in row m:
    fit = sum over flow funds of a x net flow / market cap (0 if no flow fund holds it); ownership = sum over every
    equity fund with a usable portfolio of a x nav / market cap; flow_funds = the equity funds with a usable portfolio
    and a net flow. ``publico``: ``core.melhores_ideias.publico_a_partir`` of ``posicoes``; ``caps``: issuer, month
    (1st day), market_cap; ``universo``: month, security."""
    carteiras = carteiras_de_acoes(posicoes, navs)
    caps = caps.assign(month=pd.to_datetime(caps["month"]))
    caps = caps[caps["market_cap"] > 0]
    universo = universo.assign(month=pd.to_datetime(universo["month"]))
    partes = []
    for mes in meses:
        no_universo = set(universo.loc[universo["month"] == mes, "security"].map(emissor))
        cap = caps[(caps["month"] == mes) & caps["issuer"].isin(no_universo)].set_index("issuer")["market_cap"]
        usadas = carteira_usada(publico, mes, corte).rename("month").reset_index()
        linhas = carteiras.merge(usadas, on=["cnpj", "month"])
        fluxo = fluxo_liquido(cotas, mes)
        com_fluxo = linhas[linhas["cnpj"].isin(fluxo.index)]
        dentro = linhas[linhas["issuer"].isin(cap.index)]
        dentro_com_fluxo = com_fluxo[com_fluxo["issuer"].isin(cap.index)]
        demanda = (dentro_com_fluxo["a"] * dentro_com_fluxo["cnpj"].map(fluxo)).groupby(
            dentro_com_fluxo["issuer"]).sum()
        posse = (dentro["a"] * dentro["nav"]).groupby(dentro["issuer"]).sum()
        partes.append(pd.DataFrame({
            "month": mes, "issuer": cap.index,
            "fit": demanda.reindex(cap.index).fillna(0.0).to_numpy() / cap.to_numpy(),
            "ownership": posse.reindex(cap.index).fillna(0.0).to_numpy() / cap.to_numpy(),
            "flow_funds": com_fluxo["cnpj"].nunique()}))
    return pd.concat(partes, ignore_index=True)[COLUNAS] if partes else pd.DataFrame(columns=COLUNAS)


def t_newey_west(serie: pd.Series, lags: int) -> float:
    """t of the mean with the Newey-West (Bartlett) variance of ``lags`` lags, no small-sample correction."""
    x = np.asarray(pd.Series(serie).dropna(), dtype=float)
    n, desvio = len(x), x - x.mean()
    variancia = desvio @ desvio / n
    for lag in range(1, lags + 1):
        variancia += 2.0 * (1.0 - lag / (lags + 1.0)) * (desvio[lag:] @ desvio[:-lag]) / n
    return float(x.mean() / np.sqrt(variancia / n))


def aprova_ic(ics: pd.Series) -> tuple[bool, int]:
    """The pre-registered two-sided gate on the monthly ICs (|mean| >= 0.02 and |Newey-West t, 6 lags| >= 2.24) and
    the sign s of the mean IC, which fixes the arm's direction."""
    media = float(pd.Series(ics).dropna().mean())
    return bool(abs(media) >= IC_MINIMO and abs(t_newey_west(ics, LAGS)) >= T_MINIMO), int(np.sign(media))
