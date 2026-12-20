"""
The MT5 executor (docs/superpowers/specs/2026-11-12-mt5-demo-design.md, plan step 3): the Composite's last record
(``paper-v3/composto.csv``) traded by itself on XP's MetaTrader 5 demo account, in B3's closing call. Since 2026-12-20
the 12/3 with 1% in Bitcoin (``simulador/mista_12_3_bitcoin.csv``) trades next to it, in the same account, as a second
book (docs/superpowers/specs/2026-12-20-12-3-mt5-design.md): own money, mark, targets and fills.

The Windows task "aleph mt5" runs it every weekday at 17:50 through the routines' launcher:
    <Python312>/pythonw.exe -X utf8 scripts/com_python_base.py scripts/rodar_paper.py mt5_executor
By hand:
    python -X utf8 scripts/mt5_executor.py --simular     (the orders it would send now; sends and writes nothing)
    python -X utf8 scripts/mt5_executor.py --leitura     (the book: shares, cash, value, fills)

Files: ``paper-mt5/`` (alvos.csv: the target of each record; execucoes.csv: each run that sent orders; ordens.csv:
each order; fills.csv: the book's deals, rewritten from the terminal on each run), and the same for the 12/3 in
``paper-mt5/12-3/``; a file ``paper-mt5/PARAR`` stops everything, ``paper-mt5/12-3/PARAR`` only the 12/3.
``%LOCALAPPDATA%/paper-mt5/runs.csv``: one line per book and run, the 12/3's note starting with "12/3: ".
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time as relogio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from core.mt5_book import (
    BAND,
    MAX_QUOTE_AGE,
    Side,
    cash_after,
    check_account,
    check_cash,
    check_names,
    check_quote,
    limit_price,
    orders_for,
    reference_price,
    target_shares,
    trim_for_cash,
    unit_lots,
)
from core.conta_mt5 import INICIAL, INICIAL_12_3
from core.mt5_corretora import MAGIC, MAGIC_12_3, Corretora, Cotacao, Fill, Terminal

CHAMADA, ULTIMO_ENVIO = time(17, 55, 15), time(17, 58, 30)   # B3's closing call 17:55-18:00 since 03/11/2026
PRIMEIRO_NEGOCIO = pd.Timestamp("2026-11-13")            # the account's first book deal: the history is read from here
CONFERENCIAS, CONFERENCIA_PAUSA_S = 3, 1.0               # a deal and its position may show up a moment apart
TENTATIVAS = 2                                           # the first send of a record and one resend next session
PACOTE_MT5 = RAIZ / ".venv-mt5"                          # MetaTrader5 installed with --no-deps (Windows only)
CABECALHO_RUNS = ["quando", "registro", "desfecho", "ordens", "nota"]


@dataclass(frozen=True)
class Pastas:
    """A book: what it follows, where it writes, its mark and its starting money."""
    registro: Path                  # paper-v3/composto.csv
    livro: Path                     # paper-mt5/
    runs: Path                      # %LOCALAPPDATA%/paper-mt5/runs.csv
    nome: str = ""                  # in the run's note; empty for the Composite
    magic: int = MAGIC
    inicial: float = INICIAL


PASTAS = Pastas(RAIZ / "paper-v3" / "composto.csv", RAIZ / "paper-mt5",
                Path(os.environ.get("LOCALAPPDATA", Path.home())) / "paper-mt5" / "runs.csv")
LIVRO_12_3 = Pastas(RAIZ / "simulador" / "mista_12_3_bitcoin.csv", PASTAS.livro / "12-3", PASTAS.runs, "12/3",
                    MAGIC_12_3, INICIAL_12_3)
LIVROS = (PASTAS, LIVRO_12_3)


@dataclass(frozen=True)
class Resultado:
    desfecho: str                   # enviado | nada | fora da chamada | parado | recusado | simulado
    registro: str = ""
    ordens: int = 0
    nota: str = ""


def _ler(arquivo: Path) -> pd.DataFrame:
    return pd.read_csv(arquivo) if arquivo.exists() else pd.DataFrame()


def _anexar(arquivo: Path, linhas: list[dict]) -> None:
    if not linhas:
        return
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    novo = not arquivo.exists()
    with arquivo.open("a", encoding="utf-8", newline="") as saida:
        escritor = csv.DictWriter(saida, fieldnames=list(linhas[0]), lineterminator="\n")
        if novo:
            escritor.writeheader()
        escritor.writerows(linhas)


def ultimo_registro(arquivo: Path, hoje: str) -> tuple[str, pd.Series]:
    """The date and weights of the last record up to ``hoje`` ("" and nothing without one): the 12/3's is dated the
    session it trades at, the next one when it is written."""
    tabela = pd.read_csv(arquivo)
    tabela = tabela[tabela["data"].astype(str) <= hoje]
    if tabela.empty:
        return "", pd.Series(dtype=float)
    data = str(tabela["data"].max())
    return data, tabela.loc[tabela["data"] == data].set_index("ticker")["peso"].astype(float)


def caixa(fills: pd.DataFrame, inicial: float = INICIAL) -> float:
    """The book's cash: the start minus its buys, plus its sells, minus the commissions charged."""
    if fills.empty:
        return inicial
    return float(cash_after(inicial, fills[["side", "volume", "price", "commission"]].itertuples(index=False)))


def tabela_de_fills(fills: Iterable[Fill]) -> pd.DataFrame:
    return pd.DataFrame([vars(f) for f in fills],
                        columns=["name", "symbol", "side", "volume", "price", "commission", "time", "order"])


def liquidas(fills: pd.DataFrame) -> pd.Series:
    """Net shares by name of ``fills`` (names sold to zero left out)."""
    if fills.empty:
        return pd.Series(dtype=int)
    soma = (fills["volume"] * fills["side"].map({"buy": 1, "sell": -1})).groupby(fills["name"]).sum().astype(int)
    return soma[soma != 0]


def divergencias(negociadas: pd.Series, posicoes: pd.Series) -> list[str]:
    """Names whose net filled shares, over all the books, differ from the account's positions: a history the terminal
    did not return whole, or a trade by hand on a book's position."""
    nomes = sorted(set(negociadas.index) | set(posicoes.index))
    return [n for n in nomes if int(negociadas.get(n, 0)) != int(posicoes.get(n, 0))]


def preco(cotacao: Cotacao | None) -> float:
    if cotacao is None:
        return 0.0
    if cotacao.last > 0:
        return cotacao.last
    return (cotacao.bid + cotacao.ask) / 2 if cotacao.bid > 0 and cotacao.ask > 0 else 0.0


@dataclass(frozen=True)
class Situacao:
    fills: pd.DataFrame             # the book's own deals
    detidas: pd.Series              # its shares by name, from those deals
    divergentes: list[str]          # names whose positions the books' deals do not add up to


def situacao(c: Corretora, pastas: Pastas, agora: datetime) -> Situacao:
    """What the book did and holds, from its own deals since the account's first one, and whether the deals of all the
    books add up to the account's positions (the account nets them, so a position alone cannot tell the books apart).
    Rewrites the book's ``fills.csv``: the terminal is the ledger's source."""
    for tentativa in range(CONFERENCIAS):
        todos = c.execucoes(PRIMEIRO_NEGOCIO, pd.Timestamp(agora) + pd.Timedelta(hours=1))
        divergentes = divergencias(liquidas(tabela_de_fills(todos)), c.posicoes())
        if not divergentes or tentativa == CONFERENCIAS - 1:
            break
        c.esperar(CONFERENCIA_PAUSA_S)
    fills = tabela_de_fills(f for f in todos if f.magic == pastas.magic)
    if not fills.empty:
        pastas.livro.mkdir(parents=True, exist_ok=True)
        fills.to_csv(pastas.livro / "fills.csv", index=False, lineterminator="\n")
    return Situacao(fills, liquidas(fills), divergentes)


def referencia(nome: str, cotacao: Cotacao | None, lado: Side) -> float:
    """The price an order on ``nome`` is sized and limited from: the last one, or for a thin name (``unit_lots``) the
    other side's (``core.mt5_book.reference_price``)."""
    ultimo = preco(cotacao)
    if cotacao is None or ultimo <= 0 or not unit_lots([nome]):
        return ultimo
    return reference_price(lado, ultimo, cotacao.bid, cotacao.ask)


def idade_maxima(nome: str, agora: pd.Timestamp) -> pd.Timedelta:
    """How old a quote may be: minutes for a stock; for a thin name, any quote of today's session (a holiday or a
    closed market still shows another day's)."""
    return agora - agora.normalize() if unit_lots([nome]) else MAX_QUOTE_AGE


def devido(registro: str, execucoes: pd.DataFrame, alvos: pd.DataFrame, detidas: pd.Series,
           hoje: str) -> tuple[str, pd.Series | None]:
    """("novo", None) for a record never sent; ("repetir", target) for a record sent once on an earlier session whose
    target is not held yet; ("nada", None) otherwise."""
    if not execucoes.empty:     # a run that sent nothing (stale quotes on a holiday) is not an attempt
        enviadas = execucoes.loc[(execucoes["registro"].astype(str) == registro) & (execucoes["enviadas"] > 0)]
    else:
        enviadas = execucoes
    if enviadas.empty:
        return "novo", None
    alvo = alvo_gravado(alvos, registro)
    nomes = sorted(set(alvo.index) | set(detidas.index))
    falta = (alvo.reindex(nomes, fill_value=0) != detidas.reindex(nomes, fill_value=0)).any()
    ultima = str(pd.Timestamp(enviadas["quando"].max()).date())
    if falta and len(enviadas) < TENTATIVAS and ultima < hoje:
        return "repetir", alvo
    return "nada", None


def alvo_gravado(alvos: pd.DataFrame, registro: str) -> pd.Series:
    """The target written for ``registro`` (shares by name; empty when none was written). A name written twice keeps
    its last line: a run killed between orders used to append the record's target again."""
    if alvos.empty:
        return pd.Series(dtype=int)
    linhas = alvos.loc[alvos["registro"].astype(str) == registro].drop_duplicates("nome", keep="last")
    return linhas.set_index("nome")["acoes"].astype(int)


def _parado(pastas: Pastas) -> bool:
    """``PARAR`` in the book's folder or in the one that holds it (the 12/3's is inside ``paper-mt5/``)."""
    return any((pasta / "PARAR").exists() for pasta in (pastas.livro, pastas.livro.parent))


def rodar(terminal: Terminal, pastas: Pastas, agora: Callable[[], datetime], esperar: Callable[[datetime], None],
          simular: bool = False) -> Resultado:
    if _parado(pastas):
        return Resultado("parado", nota="paper-mt5/PARAR exists")
    registro, pesos = ultimo_registro(pastas.registro, str(agora().date()))
    if not registro:
        return Resultado("nada", nota="no record due yet")
    with Corretora(terminal, magic=pastas.magic).conectar() as c:
        conta = c.conta()
        motivo = check_account(conta.is_demo, conta.server)
        if motivo:
            return Resultado("recusado", registro, nota=motivo)
        momento = agora()
        execucoes, alvos = _ler(pastas.livro / "execucoes.csv"), _ler(pastas.livro / "alvos.csv")
        atual = situacao(c, pastas, momento)
        fills, detidas = atual.fills, atual.detidas
        if atual.divergentes:
            return Resultado("recusado", registro, nota=f"fills do not match the positions of {atual.divergentes}")
        tipo, alvo = devido(registro, execucoes, alvos, detidas, str(momento.date()))
        if simular:
            tipo, alvo = "novo", None
        if tipo == "nada":
            return Resultado("nada", registro, nota="the book already holds the last record")
        if not simular:
            if momento.time() > ULTIMO_ENVIO:
                return Resultado("fora da chamada", registro, nota=f"{momento:%H:%M:%S} is after {ULTIMO_ENVIO}")
            if momento.time() < CHAMADA:
                esperar(datetime.combine(momento.date(), CHAMADA))
                momento = agora()
                if _parado(pastas):
                    return Resultado("parado", registro, nota="paper-mt5/PARAR created during the wait")

        nomes = sorted(set(pesos.index) | set(detidas.index))
        inteiros = unit_lots(nomes)
        ultimos = pd.Series({nome: referencia(nome, c.cotacao(nome), "buy" if nome in pesos.index else "sell")
                             for nome in nomes})
        sem = sorted(ultimos.index[ultimos <= 0])
        if sem:
            return Resultado("recusado", registro, nota=f"no quote for {sem}")
        dinheiro = caixa(fills, pastas.inicial)
        gravado = alvo_gravado(alvos, registro) if tipo == "novo" and not simular else pd.Series(dtype=int)
        if alvo is None and not gravado.empty:      # an earlier run of this record wrote it and was cut or sent nothing
            alvo = gravado
        if alvo is None:     # held shares at the sell limit, bought ones at the buy limit: the cash never goes negative
            valor = dinheiro + float((detidas.reindex(nomes, fill_value=0) * ultimos).sum()) * (1 - BAND)
            alvo = target_shares(pesos, ultimos.reindex(pesos.index) * (1 + BAND), valor)
        # a negative cash (the 13/11 first buy, filled at the limit) sells from the overweight names what the orders
        # need instead of refusing every session; check_cash below stays the guard (2026-11-18)
        aparado = trim_for_cash(alvo, detidas, pesos, ultimos, dinheiro, unit_lot=inteiros)
        cortado = bool((aparado != alvo.reindex(aparado.index, fill_value=0)).any())
        alvo = aparado
        ordens = orders_for(alvo, detidas, inteiros)
        motivo = check_names(ordens, nomes) or check_cash(ordens, ultimos, dinheiro)
        if motivo:
            return Resultado("recusado", registro, nota=motivo)
        aparo = f", trimmed for cash {dinheiro:,.2f}" if cortado else ""
        if simular:
            for o in ordens:
                print(f"{o.side:4} {o.volume:>6} {o.symbol:<8} ~R$ {o.volume * ultimos[o.name]:>10,.2f}")
            return Resultado("simulado", registro, len(ordens),
                             f"cash {dinheiro:,.2f}{aparo}, held {detidas.to_dict()}")

        quando = momento.isoformat(timespec="seconds")
        if (tipo == "novo" and gravado.empty) or cortado:      # the target read back last-wins is what was sent
            _anexar(pastas.livro / "alvos.csv", [{"registro": registro, "nome": n, "acoes": int(q)}
                                                 for n, q in alvo.items() if q > 0 or cortado])
        linhas, enviadas, parou = [], 0, False
        for o in ordens:
            if _parado(pastas):
                parou = True
                break
            cotacao = c.cotacao(o.symbol)
            instante = pd.Timestamp(agora())
            motivo = None if cotacao is None else check_quote(o.symbol, cotacao.bid, cotacao.ask, cotacao.time, instante,
                                                              idade_maxima(o.name, instante))
            ultimo = referencia(o.name, cotacao, o.side)
            if cotacao is None or motivo or ultimo <= 0:
                linhas.append({"quando": quando, "registro": registro, "nome": o.name, "symbol": o.symbol,
                               "side": o.side, "volume": o.volume, "limite": "", "ok": False, "retcode": "",
                               "order": "", "nota": motivo or "no quote"})
                continue
            limite = limit_price(o.side, ultimo)
            envio = c.enviar(o, limite, f"aleph {registro}")
            enviadas += envio.ok
            linhas.append({"quando": quando, "registro": registro, "nome": o.name, "symbol": o.symbol, "side": o.side,
                           "volume": o.volume, "limite": limite, "ok": envio.ok, "retcode": envio.retcode,
                           "order": envio.order, "nota": envio.comment})
        _anexar(pastas.livro / "ordens.csv", linhas)
        _anexar(pastas.livro / "execucoes.csv", [{"quando": quando, "registro": registro, "tipo": tipo,
                                                  "ordens": len(ordens), "enviadas": enviadas,
                                                  "caixa": round(dinheiro, 2)}])
        if parou:
            return Resultado("parado", registro, enviadas, f"paper-mt5/PARAR after {enviadas} of {len(ordens)} orders")
        return Resultado("enviado", registro, enviadas, f"{tipo}: {enviadas} of {len(ordens)} orders sent{aparo}")


def rodar_livros(terminal: Terminal, livros: Iterable[Pastas], agora: Callable[[], datetime],
                 esperar: Callable[[datetime], None], simular: bool = False) -> list[Resultado]:
    """Each book's run and its line in ``runs.csv`` (none in a dry run). A book that fails does not stop the next one;
    the first failure is raised at the end, for the launcher to record."""
    resultados, falhas = [], []
    for livro in livros:
        inicio = agora()
        try:
            resultado = rodar(terminal, livro, agora, esperar, simular=simular)
        except Exception as erro:       # noqa: BLE001 - raised below, after the other books ran
            falhas.append(erro)
            continue
        print(livro.nome or "Composite", resultado)
        if not simular:
            _anotar(resultado, livro, inicio)
        resultados.append(resultado)
    if falhas:
        raise falhas[0]
    return resultados


def leitura(terminal: Terminal, pastas: Pastas) -> None:
    with Corretora(terminal, magic=pastas.magic).conectar() as c:
        atual = situacao(c, pastas, datetime.now())
        fills, detidas = atual.fills, atual.detidas
        dinheiro = caixa(fills, pastas.inicial)
        valores = pd.Series({n: q * preco(c.cotacao(n)) for n, q in detidas.items()}, dtype=float)
    total = dinheiro + float(valores.sum())
    if atual.divergentes:
        print(f"The books' fills do not match the positions of {atual.divergentes}")
    print(f"{pastas.nome or 'Composite'}: R$ {total:,.2f} ({total / pastas.inicial - 1:+.2%} on "
          f"R$ {pastas.inicial:,.2f}); cash R$ {dinheiro:,.2f}; "
          f"{len(detidas)} names; {len(fills)} fills")
    if not detidas.empty:
        print(pd.DataFrame({"shares": detidas, "value": valores.round(2)}).to_string())


def _esperar(ate: datetime) -> None:
    relogio.sleep(max(0.0, (ate - datetime.now()).total_seconds()))


def _anotar(resultado: Resultado, livro: Pastas, inicio: datetime) -> None:
    nota = f"{livro.nome}: {resultado.nota}" if livro.nome else resultado.nota
    _anexar(livro.runs, [{"quando": inicio.isoformat(timespec="seconds"), "registro": resultado.registro,
                          "desfecho": resultado.desfecho, "ordens": resultado.ordens, "nota": nota[:300]}])


def ler_opcoes(argv: list[str] | None) -> argparse.Namespace:
    """The options from ``argv`` only, never from ``sys.argv``: the routines' launcher calls ``main()`` with its own
    arguments still there (``rodar_paper.py mt5_executor``), which argparse would reject with exit 2."""
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    argumentos.add_argument("--simular", action="store_true")
    argumentos.add_argument("--leitura", action="store_true")
    return argumentos.parse_args(argv if argv is not None else [])


def main(argv: list[str] | None = None) -> int:
    opcoes = ler_opcoes(argv)
    sys.path.insert(0, str(PACOTE_MT5))
    import MetaTrader5 as mt5
    if opcoes.leitura:
        for livro in LIVROS:
            leitura(mt5, livro)
        return 0
    resultados = rodar_livros(mt5, LIVROS, datetime.now, _esperar, simular=opcoes.simular)
    return 1 if any(r.desfecho == "recusado" for r in resultados) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
