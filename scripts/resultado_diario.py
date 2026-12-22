"""
The 20:00 report (the user, 2026-11-13): the simulator's Composite and 12/3 accounts (a preview of the 22:30
upkeep, built on B3's official closes) and the MT5 demo books (the Composite's; the 12/3's once it traded), by
email (``core.alerta_email``).

The Windows task "aleph resultado" runs it every weekday at 20:00 through the routines' launcher:
    <Python312>/pythonw.exe -X utf8 scripts/com_python_base.py scripts/rodar_paper.py resultado_diario
By hand:
    python -X utf8 scripts/resultado_diario.py --simular     (prints the email; sends and writes nothing)

No session today (BOVA11 has no daily bar for today) sends nothing. ``paper-mt5/patrimonio.csv`` keeps the book's
value of each day, ``paper-mt5/12-3/`` the 12/3's; ``%LOCALAPPDATA%/paper-resultado/runs.csv`` one line per run.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, time
from pathlib import Path
from time import sleep

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from core import alerta_email, cdi_lago, precos_do_app, simulador  # noqa: E402
from core import resultado_diario as rd  # noqa: E402
from core.mista import CONTA_NOVA, INICIO_NOVA  # noqa: E402
from core.mt5_book import check_account  # noqa: E402
from core.mt5_corretora import Corretora, Terminal, TerminalError  # noqa: E402
from scripts import mt5_executor as ex  # noqa: E402

CARTEIRA = "Composto"
SESSOES = 10                                   # daily bars read per symbol: the last session and today among them
DEPOIS_DO_FECHAMENTO = time(18, 15)            # B3's closing call ends at 18:00
TENTATIVAS, INTERVALO_S = 6, 120.0             # up to 10 minutes for the session to show (task limit 20 min)
LIVRO_TENTATIVAS, LIVRO_PAUSA_S = 3, 30.0     # the book on a new connection when the terminal's link fails
PACOTE_MT5 = RAIZ / ".venv-mt5"
ARQUIVO_ORDENS = RAIZ / "simulador" / "ordens.csv"
ARQUIVO_CALENDARIO = RAIZ / "lago" / "precos_diarios.parquet"
ARQUIVO_RECENTES = RAIZ / "lago" / "precos_recentes.parquet"
PASTA_MT5 = RAIZ / "paper-mt5"
RUNS = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "paper-resultado" / "runs.csv"


@dataclass(frozen=True)
class Resultado:
    desfecho: str                  # enviado | simulado | sem pregão | antes do fechamento | sem credenciais
    nota: str = ""
    assunto: str = ""
    corpo: str = ""


def _fechamento_de_hoje(c: Corretora, papel: str, fechamentos: pd.Series, hoje: pd.Timestamp,
                        notas: list[str]) -> float | None:
    if hoje in fechamentos.index:
        return float(fechamentos[hoje])
    cotacao = c.cotacao(papel)
    if cotacao is not None and cotacao.time.normalize() == hoje and cotacao.last > 0:
        notas.append(f"{papel}: sem barra diária no MT5, usado o último negócio do dia")
        return cotacao.last
    notas.append(f"{papel}: sem negócio hoje no MT5, mantido o fechamento anterior")
    return None


def _ler_b3(papel: str) -> tuple[float, pd.Timestamp] | None:
    """B3's quote service's last print of ``papel`` (``core.cotacao_b3``); None when the service fails."""
    import requests

    from core.cotacao_b3 import _baixar, ler_historico_do_dia
    try:
        return ler_historico_do_dia(_baixar(papel))
    except (OSError, requests.RequestException):
        return None


def linha_do_simulador(c: Corretora, hoje: pd.Timestamp, notas: list[str],
                       ler_b3: Callable[[str], tuple[float, pd.Timestamp] | None] | None = None
                       ) -> tuple[rd.Linha, rd.Linha | None, float]:
    """The previews for ``hoje`` of the Composite's account and of the 12/3's (None without it in the ledger), and
    BOVA11's change on the day: today's price is B3's official close; MT5's daily bars fill a name only when B3 has none
    (DECISOES 383)."""
    ler_b3 = ler_b3 or _ler_b3
    ordens = simulador.ler_ordens(ARQUIVO_ORDENS)
    ordens = ordens[ordens["carteira"].isin([CARTEIRA, CONTA_NOVA])]
    papeis = sorted({*ordens["ticker"], *simulador.REFERENCIAS})
    precos = precos_do_app.ler_fechamentos([f"{p}.SA" for p in papeis], simulador.INICIO.date(),
                                           (hoje - pd.Timedelta(days=1)).date(), ARQUIVO_CALENDARIO, ARQUIVO_RECENTES)
    precos = precos.rename(columns=lambda papel: papel.removesuffix(".SA"))
    ultimo = precos.index[-1]
    oficiais = {papel: rd.fechamento_oficial(ler_b3(papel), hoje) for papel in papeis}
    mt5_base, mt5_hoje = {}, {}
    for papel in papeis:
        if oficiais[papel] is not None:
            continue
        fechamentos = c.fechamentos(papel, SESSOES)
        if ultimo not in fechamentos.index:
            continue
        mt5_base[papel] = float(fechamentos[ultimo])
        hoje_px = _fechamento_de_hoje(c, papel, fechamentos, hoje, notas)
        if hoje_px is not None:
            mt5_hoje[papel] = hoje_px
    anteriores = c.fechamentos("BOVA11", SESSOES).index
    anteriores = anteriores[anteriores < hoje]
    if len(anteriores) and anteriores[-1] != ultimo:
        notas.append(f"o simulador parou em {ultimo:%d/%m/%Y}: a variação do dia vai desde esse fechamento")
    base, fechamento = rd.fechamentos_de_hoje(precos.ffill().iloc[-1], oficiais, mt5_base, mt5_hoje, notas)
    estendidos = rd.com_fechamento_de_hoje(precos, base, fechamento, hoje)
    cdi = cdi_lago.daily_selic(hoje.year - simulador.INICIO.year + 1, hoje.date())
    curvas = simulador.curvas(ordens, estendidos, cdi)
    bova = curvas["BOVA11"]
    mista = None
    if CONTA_NOVA in curvas:
        mista = rd.linha(curvas[CONTA_NOVA], simulador.CAPITAL_ACOES)
        if hoje >= INICIO_NOVA and ordens.loc[ordens["carteira"] == CONTA_NOVA, "data"].max() < INICIO_NOVA:
            notas.append(f"12/3: a troca de {INICIO_NOVA:%d/%m/%Y} ainda não entrou no simulador; até lá o valor é o da "
                         "conta da Composite")
    return rd.linha(curvas[CARTEIRA], simulador.CAPITAL_ACOES), mista, float(bova.iloc[-1] / bova.iloc[-2] - 1.0)


def livro_composto() -> ex.Pastas:
    return replace(ex.PASTAS, livro=PASTA_MT5)


def livro_12_3() -> ex.Pastas:
    return replace(ex.LIVRO_12_3, livro=PASTA_MT5 / "12-3")


def linha_do_livro(c: Corretora, hoje: pd.Timestamp, agora: datetime, notas: list[str], gravar: bool,
                   livro: ex.Pastas | None = None) -> tuple[rd.Linha | None, str]:
    """An MT5 demo book (the Composite's without ``livro``): cash from its fills plus its shares at today's close, kept
    in its ``patrimonio.csv``."""
    livro = livro or livro_composto()
    conta = c.conta()
    motivo = check_account(conta.is_demo, conta.server)
    if motivo:
        return None, motivo
    atual = ex.situacao(c, livro, agora)
    if atual.divergentes:
        notas.append(f"MetaTrader 5: os negócios das carteiras não batem com as posições de {', '.join(atual.divergentes)}")
    valor = ex.caixa(atual.fills, livro.inicial)
    for nome, acoes in atual.detidas.items():
        fechamentos = c.fechamentos(nome, SESSOES)
        preco = _fechamento_de_hoje(c, nome, fechamentos, hoje, notas)
        if preco is None:
            anteriores = fechamentos.loc[fechamentos.index < hoje]
            preco = float(anteriores.iloc[-1]) if not anteriores.empty else ex.preco(c.cotacao(nome))
        if not preco > 0:
            raise ValueError(f"{nome}: no close and no quote in the MT5 terminal")
        valor += acoes * preco
    arquivo = livro.livro / "patrimonio.csv"
    historico = pd.read_csv(arquivo) if arquivo.exists() else pd.DataFrame(columns=["data", "patrimonio"])
    historico = rd.anotar_patrimonio(historico, hoje, valor)
    if gravar:
        livro.livro.mkdir(parents=True, exist_ok=True)
        historico.assign(data=historico["data"].dt.strftime("%Y-%m-%d"), patrimonio=historico["patrimonio"].round(2)
                         ).to_csv(arquivo, index=False, lineterminator="\n")
    return rd.linha(rd.serie_do_historico(historico), livro.inicial), ""


@dataclass(frozen=True)
class Leitura:
    linha: rd.Linha | None
    motivo: str = ""               # why there is no line
    de_novo: bool = False          # a new connection may still read it


def _tentar_livro(c: Corretora, hoje: pd.Timestamp, agora: datetime, notas: list[str], gravar: bool,
                  livro: ex.Pastas) -> Leitura:
    """The book's line, or why there is none; ``de_novo`` says a new connection may still read it (the terminal's link
    failed: on 23/11 and 24/11 a terminal opened by the report itself answered the account read with
    (-10001, 'IPC send failed')). Notes reach ``notas`` only from the attempt that worked."""
    proprias: list[str] = []
    try:
        linha, motivo = linha_do_livro(c, hoje, agora, proprias, gravar, livro)
    except TerminalError as erro:
        return Leitura(None, f"TerminalError: {erro}", de_novo=True)
    except Exception as erro:          # noqa: BLE001 - the simulator's half still goes out
        return Leitura(None, f"{type(erro).__name__}: {erro}")
    notas.extend(nota for nota in proprias if nota not in notas)      # a name held by both books is said once
    return Leitura(linha, motivo)


def rodar(terminal: Terminal, agora: datetime, simular: bool = False,
          ler_b3: Callable[[str], tuple[float, pd.Timestamp] | None] | None = None,
          esperar: Callable[[float], None] = sleep) -> Resultado:
    hoje = pd.Timestamp(agora.date())
    ler_b3 = ler_b3 or _ler_b3
    if not simular and agora.time() < DEPOIS_DO_FECHAMENTO:
        return Resultado("antes do fechamento", f"{agora:%H:%M} is before {DEPOIS_DO_FECHAMENTO}")
    with Corretora(terminal).conectar() as c:
        def houve_pregao() -> bool:
            return (hoje in c.fechamentos("BOVA11", SESSOES).index
                    or rd.fechamento_oficial(ler_b3("BOVA11"), hoje) is not None)

        if not rd.aguardar_pregao(houve_pregao, esperar, TENTATIVAS, INTERVALO_S):
            return Resultado("sem pregão", f"BOVA11 has no close for {hoje:%d/%m/%Y} on B3 or MT5 after "
                                           f"{TENTATIVAS} tries")
        notas: list[str] = []
        sim, sim_mista, bova_dia = linha_do_simulador(c, hoje, notas, ler_b3)
        livros = [livro_composto()]
        if (livro_12_3().livro / "execucoes.csv").exists():        # it has traded
            livros.append(livro_12_3())
        leituras = [_tentar_livro(c, hoje, agora, notas, not simular, livro) for livro in livros]
    for _ in range(LIVRO_TENTATIVAS - 1):
        if not any(leitura.de_novo for leitura in leituras):
            break
        esperar(LIVRO_PAUSA_S)
        try:
            with Corretora(terminal).conectar() as c:
                leituras = [_tentar_livro(c, hoje, agora, notas, not simular, livro) if leitura.de_novo else leitura
                            for livro, leitura in zip(livros, leituras, strict=True)]
        except TerminalError as erro:
            leituras = [Leitura(None, f"TerminalError: {erro}", de_novo=True) if leitura.de_novo else leitura
                        for leitura in leituras]
    composto = leituras[0]
    mista = rd.LivroExtra(leituras[1].linha, leituras[1].motivo, livros[1].inicial) if len(leituras) > 1 else None
    assunto, corpo = rd.mensagem(hoje, sim, bova_dia, composto.linha, notas, composto.motivo, simulador.CAPITAL_ACOES,
                                 mista, sim_mista)
    if simular:
        return Resultado("simulado", "", assunto, corpo)
    credenciais = alerta_email.credenciais()
    if credenciais is None:
        return Resultado("sem credenciais", "GMAIL_USER / GMAIL_PASSWORD_APP missing", assunto, corpo)
    alerta_email.enviar(assunto, corpo, credenciais)
    sem_leitura = [f"; {livro.nome or 'MT5'} sem leitura: {leitura.motivo}"
                   for livro, leitura in zip(livros, leituras, strict=True) if leitura.linha is None]
    return Resultado("enviado", assunto + "".join(sem_leitura), assunto, corpo)


def _anotar(resultado: Resultado, inicio: datetime) -> None:
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    novo = not RUNS.exists()
    with RUNS.open("a", encoding="utf-8", newline="") as saida:
        escritor = csv.writer(saida, lineterminator="\n")
        if novo:
            escritor.writerow(["quando", "desfecho", "nota"])
        escritor.writerow([inicio.isoformat(timespec="seconds"), resultado.desfecho, resultado.nota[:300]])


def main(argv: list[str] | None = None) -> int:
    """Options from ``argv`` only: the routines' launcher calls ``main()`` with its own arguments in ``sys.argv``."""
    argumentos = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    argumentos.add_argument("--simular", action="store_true")
    opcoes = argumentos.parse_args(argv if argv is not None else [])
    sys.path.insert(0, str(PACOTE_MT5))
    import MetaTrader5 as mt5
    inicio = datetime.now()
    resultado = rodar(mt5, inicio, simular=opcoes.simular)
    if opcoes.simular:
        print(resultado.assunto, resultado.corpo, sep="\n\n")
    else:
        _anotar(resultado, inicio)
    print(resultado.desfecho, resultado.nota)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
