"""
ofertas.py - Follow-on stock offerings from the CVM's open data as events, the stage A event study and the Composite
veto (``docs/superpowers/specs/2026-11-28-ofertas-acoes-design.md``). Research only: no paper log, account or screen
reads this.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from core.backtest import CarteiraRecusada, Estrategia
from core.estimation import estimar_momentos
from core.risco import LIMITES, Limites, checar_carteira, emissor
from core.sinais import NOMES, POR_SETOR, carteira_da_nota
from core.valor import NotaDoMes

JANELA = 252             # sessions: the event study's window and the veto's look-back
LISTADO = 252            # sessions of listing an issuer needs before its entry (removes IPOs the flags miss)
INTERVALO = 63           # sessions: one deal per issuer inside it

ATIVOS_400 = ("AÇÕES ORDINÁRIAS", "AÇÔES PREFERENCIAIS", "CERTIFICADO DE DEPÓSITO DE AÇÕES")
DATA_POR_RITO = {"ICVM 400 (com registro)": "Data_Registro_Oferta",
                 "ICVM 400 (dispensada de registro)": "Data_Dispensa_Oferta", "ICVM 476": "Data_Inicio_Oferta"}


def _raiz(cnpj: pd.Series) -> pd.Series:
    return cnpj.fillna("").str.replace(r"\D", "", regex=True).str[:8]


def _emissores(raizes: pd.DataFrame, emissores: pd.DataFrame) -> pd.Series:
    """CNPJ root -> issuer (4 letters), through ``code_cvm``."""
    mapa = raizes.astype({"code_cvm": str}).merge(emissores.astype({"code_cvm": str}), on="code_cvm")
    return mapa.drop_duplicates("cnpj_root").set_index("cnpj_root")["issuer"]


def eventos_de_ofertas(distrib: pd.DataFrame, r160: pd.DataFrame, raizes: pd.DataFrame,
                       emissores: pd.DataFrame) -> pd.DataFrame:
    """(issuer, informacao) of every new-share stock offering of a listed issuer, by its information date, sorted.
    ``distrib`` = ``oferta_distribuicao.csv`` and ``r160`` = ``oferta_resolucao_160.csv`` as read (strings)."""
    velhas = distrib[distrib["Tipo_Ativo"].isin(ATIVOS_400) & distrib["Tipo_Oferta"].isin(["Primária", "Mista"])
                     & (distrib["Oferta_Inicial"].fillna("") != "S") & distrib["Rito_Oferta"].isin(DATA_POR_RITO)]
    data_velhas = pd.Series([linha[DATA_POR_RITO[linha["Rito_Oferta"]]] for _, linha in velhas.iterrows()],
                            index=velhas.index, dtype=object)
    novas = r160[r160["Valor_Mobiliario"].fillna("").str.match(r"Ações|Certificado de depósito de ações")
                 & r160["Tipo_requerimento"].fillna("").str.startswith("OPD")
                 & r160["Tipo_Oferta"].isin(["PRIMARIA", "MISTA"]) & (r160["Oferta_inicial"].fillna("") != "S")]
    linhas = pd.concat([pd.DataFrame({"raiz": _raiz(velhas["CNPJ_Emissor"]), "informacao": data_velhas}),
                        pd.DataFrame({"raiz": _raiz(novas["CNPJ_Emissor"]), "informacao": novas["Data_Registro"]})])
    linhas["informacao"] = pd.to_datetime(linhas["informacao"], errors="coerce")
    linhas["issuer"] = linhas["raiz"].map(_emissores(raizes, emissores))
    saida = linhas.dropna(subset=["issuer", "informacao"])[["issuer", "informacao"]]
    return saida.drop_duplicates().sort_values(["informacao", "issuer"], kind="stable").reset_index(drop=True)


def com_entrada(eventos: pd.DataFrame, precos: pd.DataFrame) -> pd.DataFrame:
    """(issuer, entrada): the first session after the information date; kept when the issuer has a class with a price
    ``LISTADO`` sessions before the entry, and per issuer only when ``INTERVALO`` sessions past the last kept entry."""
    sessoes = precos.index
    classes = {nome: [papel for papel in precos.columns if emissor(papel) == nome] for nome in eventos["issuer"].unique()}
    guardados: list[dict] = []
    ultima: dict[str, int] = {}
    for evento in eventos.sort_values("informacao", kind="stable").itertuples(index=False):
        posicao = int(sessoes.searchsorted(evento.informacao, side="right"))
        if posicao >= len(sessoes) or posicao < LISTADO or not classes[evento.issuer]:
            continue
        if not precos[classes[evento.issuer]].iloc[posicao - LISTADO].notna().any():
            continue
        if evento.issuer in ultima and posicao - ultima[evento.issuer] < INTERVALO:
            continue
        ultima[evento.issuer] = posicao
        guardados.append({"issuer": evento.issuer, "entrada": sessoes[posicao]})
    return pd.DataFrame(guardados, columns=["issuer", "entrada"])


def retornos_anormais(eventos: pd.DataFrame, precos: pd.DataFrame, universo: pd.DataFrame,
                      janela: int = JANELA) -> pd.DataFrame:
    """Per event (``issuer``, ``entrada``): the mean return of the issuer's classes in the universe of the entry's month
    from the entry's close to ``janela`` sessions later, minus the equal-weighted mean of every name of that month's
    universe with a price at the entry (a price that stops is carried forward); as ``core.recompra`` (DECISOES 315).
    Out: an end after the last session, or no class of the issuer in the month's universe."""
    carregados = precos.ffill()
    membros = universo.groupby("month")["security"].apply(list)
    linhas = []
    for evento in eventos.itertuples(index=False):
        inicio = precos.index.get_loc(evento.entrada)
        fim = inicio + janela
        mes = evento.entrada.to_period("M").to_timestamp()
        if fim >= len(precos.index) or mes not in membros.index:
            continue
        nomes = [papel for papel in membros[mes] if papel in precos.columns and pd.notna(precos[papel].iloc[inicio])]
        retornos = carregados[nomes].iloc[fim] / precos[nomes].iloc[inicio] - 1.0
        do_emissor = [papel for papel in nomes if emissor(papel) == evento.issuer]
        if not do_emissor:
            continue
        linhas.append({"issuer": evento.issuer, "entrada": evento.entrada,
                       "anormal": float(retornos[do_emissor].mean() - retornos.mean())})
    return pd.DataFrame(linhas, columns=["issuer", "entrada", "anormal"])


def carteira_mensal(anormais: pd.DataFrame) -> pd.Series:
    """Calendar month of entry (1st day) -> the mean abnormal return of the events entering in it."""
    meses = anormais["entrada"].dt.to_period("M").dt.to_timestamp()
    return anormais.groupby(meses)["anormal"].mean()


def t_newey_west(serie: pd.Series, lags: int) -> float:
    """t of the mean with the Newey-West (Bartlett) variance of ``lags`` lags, no small-sample correction."""
    x = np.asarray(serie, dtype=float)
    x = x[~np.isnan(x)]
    n, desvio = len(x), x - x.mean()
    variancia = desvio @ desvio / n
    for lag in range(1, lags + 1):
        variancia += 2.0 * (1.0 - lag / (lags + 1.0)) * (desvio[lag:] @ desvio[:-lag]) / n
    return float(x.mean() / np.sqrt(variancia / n))


def estrategia_sem_ofertas(nota: NotaDoMes, eventos: pd.DataFrame, setores: Mapping[str, str], nomes: int = NOMES,
                           por_setor: int = POR_SETOR, limites: Limites = LIMITES, janela: int = JANELA) -> Estrategia:
    """The Composite rule after removing the names whose issuer has an entry in the ``janela`` sessions ending at the
    decision session; house rules (a violation is ``CarteiraRecusada``)."""
    def _estrategia(treino: pd.DataFrame) -> pd.Series:
        decisao, inicio = treino.index[-1], treino.index[-min(janela, len(treino.index))]
        vetados = set(eventos.loc[(eventos["entrada"] >= inicio) & (eventos["entrada"] <= decisao), "issuer"])
        candidatos = [papel for papel in treino.columns if emissor(papel) not in vetados]
        mes = decisao.to_period("M").to_timestamp()
        pesos = carteira_da_nota(nota(mes, candidatos).dropna(), setores, nomes, por_setor)
        if pesos.empty:
            raise ValueError(f"{decisao:%Y-%m-%d}: no eligible name with a score")
        violacoes = checar_carteira(pesos, setores, estimar_momentos(treino[list(pesos.index)], shrink_mu=False).cov,
                                    limites)
        if violacoes:
            raise CarteiraRecusada(violacoes)
        return pesos
    return _estrategia
