"""
Daily upkeep of the Aleph Quant (task "paper manutencao", weekdays at 10:00, 16:00 and 22:30, through
``scripts/rodar_paper.py manutencao``), so nothing after v1.0 depends on the user remembering it.

Usage: .venv/Scripts/python -X utf8 scripts/manutencao.py

Each run, in the app checkout on ``main``, after the lake and the paper routines have finished:
- paper-v2 readings: with 126 and 252 sessions after the first record (the pre-registered report and decision of
  ``scripts/paper_v2.py``), and once a month as information only (DECISOES 121), it runs ``paper_v2.py --leitura`` and
  saves its output to ``paper-v2/leituras/``; a reading counts only when its own session count reaches the target;
- paper-v3 readings: the same at 126 and 252 sessions after its first record (``scripts/paper_v3.py --leitura``,
  ``paper-v3/leituras/``), no monthly one (DECISOES 166 and 188);
- the app's liquidity snapshot (``scripts/liquidez_do_app.py``) when the lake has a newer closed month;
- ``lago/precos_recentes.parquet``: the nightly's sessions after the committed price file (``core.precos_do_app``),
  so the deployed app is one session old, not one rebalance old (DECISOES 124);
- ``lago/ativos.parquet``: the lake's list of the market panel's stocks, BDRs and ETFs (name, type, B3 sector), when
  its rows changed;
- the live backtest curves of the Aleph Quant screen (``scripts/curvas_ao_vivo.py``, DECISOES 188) when they are 5
  sessions behind the lake (about weekly; a ~3 minute run);
- the fictitious account's ledger (``core.simulador``), which only follows the paper-v3 records;
- the news/sentiment panel files (``scripts/painel_do_app.py``) from the lake's log on D:, numbers and public CVM
  filings only (DECISOES 124);
- the newest scored headlines (title, link, topic, tone) to the private repository ``alepha-manchetes`` through its
  clone next to the projects folder, which the deployed app reads with a token in Streamlit secrets (DECISOES 134);
- a commit of exactly those paths and a fast-forward push of ``main`` (never forced), which also publishes the paper
  routines' local commits to the deployed app.
It decides nothing about the portfolio. Outcomes go to ``%LOCALAPPDATA%/paper-manutencao/runs.csv``, which the 12h
watchdog reads; saved readings also raise a Windows notification.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # run as a script, only scripts/ is on it

if TYPE_CHECKING:
    from core.simulador_opcoes import Conta

Git = Callable[..., str]

LEITURAS = (126, 252)           # the pre-registered report and decision of paper_v2.py
RAMO = "main"                   # the branch the scheduled routines run on
# relative to the app checkout
ARQUIVO_CALENDARIO = Path("lago/precos_diarios.parquet")
ARQUIVO_REGISTRO = Path("paper-v2/carteiras.csv")
PASTA_LEITURAS = Path("paper-v2/leituras")
ARQUIVO_REGISTRO_V3 = Path("paper-v3/composto.csv")      # paper-v3's composite book (DECISOES 166)
PASTA_LEITURAS_V3 = Path("paper-v3/leituras")
ARQUIVO_CONSERVADORA_V3 = Path("paper-v3/conservadora.csv")
ARQUIVO_TOP5 = Path("simulador/top5.csv")              # the Top-5 account's record (core.top5, DECISOES 290)
ARQUIVO_MISTA_NOVA = Path("simulador/mista_12_3_bitcoin.csv")      # the same for its account on the screen (DECISOES 415)
ARQUIVO_MISTA = Path("simulador/mista_12_3.csv")       # the 12/3 account's record (core.mista, DECISOES 299)
ARQUIVO_FERMIONICA = Path("simulador/fermionica.csv")  # the Fermiônica account's record (core.fermionica_fantasma, 348)
ARQUIVO_COMPOSTO_80_20 = Path("simulador/composto_80_20.csv")   # the Composto 80/20's record (core.composto_80_20)
ARQUIVO_RENYI2 = Path("simulador/renyi2.csv")          # the Rényi-2 account's record (core.renyi2_fantasma, 398)
ARQUIVO_DEEP_RESEARCH = Path("simulador/deep_research.csv")   # the Deep Research account (core.deep_research_fantasma, 403)
ARQUIVO_SIMULADOR = Path("simulador/ordens.csv")        # the fictitious account's ledger
ARQUIVO_OPCOES = Path("simulador/opcoes.csv")            # the fictitious options account's ledger (DECISOES 259)
ARQUIVO_MARCAS_OPCOES = Path("simulador/opcoes_marcas.csv")   # its options' daily unit values
ARQUIVOS_OPCOES = (ARQUIVO_OPCOES, ARQUIVO_MARCAS_OPCOES)
ARQUIVOS_DEEP = (Path("simulador/opcoes_deep.csv"), Path("simulador/opcoes_deep_marcas.csv"))   # the deep OTM account
# the MT5 demo books' published files (spec 2026-11-17-conta-mt5-no-app-design.md; 12-3/: the 12/3's book, 2026-12-20);
# the rest of paper-mt5/ is ignored
ARQUIVOS_MT5 = (Path("paper-mt5/patrimonio.csv"), Path("paper-mt5/fills.csv"),
                Path("paper-mt5/12-3/patrimonio.csv"), Path("paper-mt5/12-3/fills.csv"))
ARQUIVO_CADEIA = Path("data/b3lake/option_chain_recent.parquet")   # the lake's recent option chains (outside git)
PASTA_DEEPSEEK = Path("deepseek")                         # the DeepSeek portfolio's record and opinions (DECISOES 240)
ARQUIVO_DEEPSEEK = PASTA_DEEPSEEK / "carteira.csv"
ARQUIVO_CONTROLE = PASTA_DEEPSEEK / "controle.csv"    # the DeepSeek list in equal weights (DECISOES 251)
ARQUIVO_LIQUIDEZ = Path("lago/liquidez.parquet")
ARQUIVO_ATIVOS = Path("lago/ativos.parquet")           # the market panel's tickers: name, type, B3 sector
ARQUIVO_RECENTES = Path("lago/precos_recentes.parquet")   # the sessions after the committed calendar (deployed app)
SOBREPOSICAO = 10           # committed sessions repeated in the small file (a stock may not trade on the last one)
# the live backtest curves of the Aleph Quant screen (scripts/curvas_ao_vivo.py, DECISOES 188), rerun about weekly
ARQUIVOS_DAS_CURVAS = (Path("docs/dados/curvas-ao-vivo.parquet"), Path("docs/curvas-ao-vivo.txt"),
                       Path("docs/dados/juros-diarios.parquet"))
DEFASAGEM_DAS_CURVAS = 5
ARQUIVOS_DO_PAINEL = (Path("lago/sentimento_diario.parquet"), Path("lago/fatos_relevantes.parquet"),
                      Path("lago/fundamentos.parquet"))
PASTA_DO_LOG = Path("D:/b3-datalake/sentiment")           # the lake's news/social log and CVM IPE filings
PASTA_DO_LAGO = Path("data/b3lake")             # the lake's exports (outside git)
_SEM_JANELA = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RAIZ = Path(__file__).resolve().parent.parent
_LOCAL = Path(os.environ.get("LOCALAPPDATA", Path.home()))
PASTA_ESTADO = _LOCAL / "paper-manutencao"     # runs.csv, outside the repository (the launcher's "manutencao")
TRAVA_DO_LAGO = _LOCAL / "b3lake" / "daily.lock"
ROTINAS_ANTES = ("b3lake daily", "paper trading", "paper v2", "paper v3")     # the upkeep waits for them to end
# the private headlines store (DECISOES 134): cloned next to the projects folder, outside every repository
URL_DAS_MANCHETES = "https://github.com/GabrielScript/alepha-manchetes.git"
CLONE_DAS_MANCHETES = RAIZ.parent.parent / "alepha-manchetes"


class Bloqueio(Exception):
    """A state only the user should resolve (another branch, a git operation in course, ``main`` behind origin)."""


def pregoes_desde_o_registro(calendario: pd.DatetimeIndex, registro: pd.DataFrame) -> int:
    """Sessions of the lake's calendar after the first registered close (as ``paper_v2.py --leitura`` counts them)."""
    if registro.empty:
        return 0
    return int((calendario > registro["data"].min()).sum())


def leituras_devidas(pregoes: int, pasta: Path, hoje: date, progresso: bool = True) -> dict[str, int]:
    """The readings not yet saved in ``pasta`` whose target was reached, name -> sessions the reading itself must
    count: the pre-registered ones at 126 and 252 sessions and, with ``progresso``, this month's progress
    (information only)."""
    alvos = {f"leitura-{alvo}": alvo for alvo in LEITURAS} | ({f"progresso-{hoje:%Y-%m}": 1} if progresso else {})
    return {nome: alvo for nome, alvo in alvos.items()
            if pregoes >= alvo and not (pasta / f"{nome}.txt").exists()}


def pregoes_da_saida(texto: str) -> int | None:
    """The session count in the first line of ``paper_v2.py --leitura`` ("...: 126 pregões, ..."); None without it."""
    achado = re.search(r": (\d+) pregões", texto.splitlines()[0] if texto else "")
    return int(achado.group(1)) if achado else None


def salvar_leituras(texto: str, devidas: dict[str, int], pasta: Path, agora: datetime,
                    tentativas: Path) -> list[Path]:
    """Saves the reading in ``pasta`` as each due name whose target its own session count reached; the others go to
    ``tentativas`` (outside the repository) with the time, and the next run retries them. Returns the saved ones."""
    pregoes = pregoes_da_saida(texto)
    feitas = []
    for nome, alvo in devidas.items():
        if pregoes is not None and pregoes >= alvo:
            destino = pasta / f"{nome}.txt"
            feitas.append(destino)
        else:
            destino = tentativas / f"{nome}-{agora:%Y%m%d-%H%M%S}.txt"
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto, encoding="utf-8", newline="\n")
    return feitas


def liquidez_nova(atual: Path, origem: Path) -> pd.DataFrame | None:
    """The snapshot of ``scripts/liquidez_do_app.py`` from the lake's exports in ``origem`` when its month is newer
    than the one in ``atual`` (or there is no snapshot yet); None otherwise."""
    from scripts.liquidez_do_app import instantaneo, ler_exports
    foto = instantaneo(*ler_exports(origem))
    if foto.empty:
        return None
    if atual.exists() and pd.Timestamp(foto["month"].iloc[0]) <= pd.Timestamp(
            pd.read_parquet(atual, columns=["month"])["month"].iloc[0]):
        return None
    return foto


def git_em(raiz: Path) -> Git:
    """``git -C raiz ...`` that never waits for a credential prompt (a hidden task would hang on it) and raises
    ``CalledProcessError`` or ``TimeoutExpired`` on failure."""
    ambiente = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}

    def git(*argumentos: str) -> str:
        return subprocess.run(["git", "-C", str(raiz), *argumentos], check=True, capture_output=True, text=True,
                              encoding="utf-8", env=ambiente, timeout=300, creationflags=_SEM_JANELA).stdout.rstrip()
    return git


def pendentes(git: Git, caminhos: list[str]) -> list[str]:
    """The paths of ``caminhos`` that differ from HEAD (new or changed): what a commit of them would take. No paths
    means nothing: ``git status`` without them lists the whole checkout, the user's loose files included. ``-z`` keeps a
    name with spaces unquoted."""
    if not caminhos:
        return []
    saida = git("status", "--porcelain", "-z", "--untracked-files=all", "--", *caminhos)
    return [entrada[3:] for entrada in saida.split(chr(0)) if entrada]


def commitar(git: Git, caminhos: list[str], mensagem: str) -> list[str]:
    """Commits exactly ``caminhos`` (never ``add -A``: the root has loose untracked files); returns the paths the
    commit took, none when they did not change."""
    if not caminhos:
        return []
    git("add", "--", *caminhos)
    feitos = git("diff", "--cached", "--name-only", "--", *caminhos).splitlines()
    if feitos:
        git("commit", "-q", "-m", mensagem, "--", *caminhos)
    return feitos


def publicar(git: Git) -> str:
    """Fast-forward push of ``main`` to ``origin``; ``Bloqueio`` when ``origin/main`` has commits ``main`` lacks (a
    routine neither merges nor forces: the user decides)."""
    git("fetch", "-q", "origin", RAMO)
    atras = int(git("rev-list", "--count", f"{RAMO}..origin/{RAMO}"))
    if atras:
        raise Bloqueio(f"origin/{RAMO} tem {atras} commit(s) que a {RAMO} local não tem: git pull à mão")
    frente = int(git("rev-list", "--count", f"origin/{RAMO}..{RAMO}"))
    if not frente:
        return f"{RAMO} em dia com origin"
    git("push", "-q", "origin", f"{RAMO}:{RAMO}")
    return f"push de {frente} commit(s)"


def conferir_checkout(raiz: Path, git: Git) -> None:
    """``Bloqueio`` unless the checkout is on ``main`` with no git operation in course (``index.lock``)."""
    ramo = git("rev-parse", "--abbrev-ref", "HEAD")
    if ramo != RAMO:
        raise Bloqueio(f"checkout em {ramo}, as rotinas rodam na {RAMO}: git switch {RAMO}")
    trava = Path(git("rev-parse", "--git-path", "index.lock"))
    if (trava if trava.is_absolute() else raiz / trava).exists():
        raise Bloqueio(f"operação do git em curso ({trava.as_posix()})")


@dataclass(frozen=True)
class Resultado:
    desfecho: str                       # "ok", or the watchdog's failure tokens: "falhou", "bloqueada", "lago rodando"
    nota: str
    avisos: list[tuple[str, str]]       # Windows notifications: (title, body)


@dataclass(frozen=True)
class Paper:
    """A forward log whose readings the upkeep saves: its registry, its readings folder, its name (commit prefix and
    attempts subfolder), the notification's prefix, whether it has the monthly progress reading and the start of the
    lines that sum a reading up in the notification."""
    registro: Path
    leituras: Path
    nome: str
    titulo: str
    progresso: bool
    resumo: str


PAPER_V2 = Paper(ARQUIVO_REGISTRO, PASTA_LEITURAS, "paper-v2", "Aleph Quant: ", True, "Critério")
PAPER_V3 = Paper(ARQUIVO_REGISTRO_V3, PASTA_LEITURAS_V3, "paper-v3", "Aleph Quant: paper-v3, ", False, "Decision")


def _titulo(nome: str, prefixo: str = PAPER_V2.titulo) -> str:
    if nome.startswith("leitura-"):
        return f"{prefixo}leitura de {nome.removeprefix('leitura-')} pregões"
    ano, mes = nome.removeprefix("progresso-").split("-")
    return f"{prefixo}progresso de {mes}/{ano}"


def _leituras(raiz: Path, git: Git, agora: datetime, ler_leitura: Callable[[], str], tentativas: Path,
              avisos: list[tuple[str, str]], paper: Paper = PAPER_V2) -> str:
    from scripts.paper_trading import ler_registro
    calendario = pd.DatetimeIndex(pd.read_parquet(raiz / ARQUIVO_CALENDARIO, columns=["date"])["date"])
    registro = ler_registro(raiz / paper.registro)
    devidas = leituras_devidas(pregoes_desde_o_registro(calendario, registro), raiz / paper.leituras, agora.date(),
                               paper.progresso)
    if paper is not PAPER_V2:           # paper-v2's attempts stay where they always were
        tentativas = tentativas / paper.nome
    notas = []
    if devidas:
        texto = ler_leitura()
        if not salvar_leituras(texto, devidas, raiz / paper.leituras, agora, tentativas):
            notas.append(f"{', '.join(devidas)} sem os pregões na saída, de novo na próxima rodada")
    # every saved reading not yet in HEAD, this run's or one whose commit failed before: commit, then notify
    salvas = pendentes(git, [caminho.relative_to(raiz).as_posix()
                             for caminho in sorted((raiz / paper.leituras).glob("*.txt"))])
    if salvas:
        commitar(git, salvas, f"{paper.nome}: {', '.join(Path(caminho).stem for caminho in salvas)}")
        for caminho in salvas:
            texto = (raiz / caminho).read_text(encoding="utf-8")
            resumo = "\n".join(linha for linha in texto.splitlines() if linha.startswith(paper.resumo))
            avisos.append((_titulo(Path(caminho).stem, paper.titulo), resumo or texto.splitlines()[0]))
        notas.append(", ".join(Path(caminho).stem for caminho in salvas))
    rotulo = "leituras" if paper is PAPER_V2 else f"leituras {paper.nome}"
    return f"{rotulo}: {'; '.join(notas) or 'nenhuma devida'}"


def _liquidez(raiz: Path, git: Git) -> str:
    foto = liquidez_nova(raiz / ARQUIVO_LIQUIDEZ, raiz / PASTA_DO_LAGO)
    if foto is not None:
        (raiz / ARQUIVO_LIQUIDEZ).parent.mkdir(parents=True, exist_ok=True)
        foto.to_parquet(raiz / ARQUIVO_LIQUIDEZ, index=False)
    # this run's snapshot or one whose commit failed before
    if not pendentes(git, [ARQUIVO_LIQUIDEZ.as_posix()]):
        return "liquidez: em dia"
    mes = f"{pd.read_parquet(raiz / ARQUIVO_LIQUIDEZ, columns=['month'])['month'].iloc[0]:%m/%Y}"
    commitar(git, [ARQUIVO_LIQUIDEZ.as_posix()], f"liquidez: snapshot de {mes} (manutenção)")
    return f"liquidez: {mes}"


def _no_head(raiz: Path, caminho: Path) -> bytes | None:
    """The bytes of ``caminho`` as committed in HEAD; None when HEAD does not have it."""
    feita = subprocess.run(["git", "-C", str(raiz), "show", f"HEAD:{caminho.as_posix()}"], capture_output=True,
                           timeout=300, creationflags=_SEM_JANELA)
    return feita.stdout if feita.returncode == 0 else None


def atualizar_recentes(raiz: Path, git: Git) -> str:
    """Writes ``lago/precos_recentes.parquet`` = the sessions of the nightly's ``lago/precos_diarios.parquet`` after
    the committed file's last one, plus its last ``SOBREPOSICAO`` sessions (``core.precos_do_app.emendar`` rescales the
    base there), and commits it; nothing when the nightly's file has no newer session. The big file is committed only
    by the paper routines' rebalances, so this is what keeps the deployed app one session old."""
    commitado = _no_head(raiz, ARQUIVO_CALENDARIO)
    if commitado is None:
        return "pregões recentes: sem o arquivo de preços no HEAD"
    datas = pd.read_parquet(io.BytesIO(commitado), columns=["date"])["date"]
    ultima = datas.max()
    inicio = datas.sort_values().iloc[-SOBREPOSICAO:].iloc[0]       # the overlap where the splice rescales the base
    precos = pd.read_parquet(raiz / ARQUIVO_CALENDARIO)
    if not (precos["date"] > ultima).any():
        return "pregões recentes: o arquivo do lago não passa do commitado"
    recentes = precos.loc[precos["date"] >= inicio].reset_index(drop=True)
    destino = raiz / ARQUIVO_RECENTES
    if not destino.exists() or not pd.read_parquet(destino).equals(recentes):
        # ~1,550 columns since every BDR and ETF: no pandas schema or statistics (about 1 KB per column per commit)
        recentes.to_parquet(destino, index=False, compression="zstd", store_schema=False, write_statistics=False)
    if not pendentes(git, [ARQUIVO_RECENTES.as_posix()]):
        return "pregões recentes: em dia"
    fim = f"{pd.Timestamp(recentes['date'].max()):%d/%m/%Y}"
    commitar(git, [ARQUIVO_RECENTES.as_posix()], f"data: pregões recentes até {fim} (manutenção)")
    return f"pregões recentes: até {fim}"


def atualizar_curvas(raiz: Path, git: Git, gerar: Callable[[], object]) -> str:
    """Reruns the live backtest curves of the Aleph Quant screen (``gerar``: ``scripts/curvas_ao_vivo.py``, ~3 minutes)
    when the file is missing or ``DEFASAGEM_DAS_CURVAS`` sessions of the lake's calendar behind, and commits both of
    its files (also a pair a failed commit left behind)."""
    arquivo = raiz / ARQUIVOS_DAS_CURVAS[0]
    calendario = pd.to_datetime(pd.read_parquet(raiz / ARQUIVO_CALENDARIO, columns=["date"])["date"])
    ultima = pd.read_parquet(arquivo, columns=["date"])["date"].max() if arquivo.exists() else None
    atrasada = ultima is None or int((calendario > ultima).sum()) >= DEFASAGEM_DAS_CURVAS
    if atrasada:
        gerar()
        ultima = pd.read_parquet(arquivo, columns=["date"])["date"].max()
    mudados = pendentes(git, [caminho.as_posix() for caminho in ARQUIVOS_DAS_CURVAS])
    if mudados:
        commitar(git, mudados, f"data: curvas ao vivo até {pd.Timestamp(ultima):%d/%m/%Y} (manutenção)")
    return (f"curvas ao vivo: até {pd.Timestamp(ultima):%d/%m/%Y}" if atrasada else
            f"curvas ao vivo: em dia (até {pd.Timestamp(ultima):%d/%m/%Y})")


def atualizar_ativos(raiz: Path, git: Git) -> str:
    """Copies the lake's list of the market panel's tickers (``data/b3lake/app_names.parquet``) to
    ``lago/ativos.parquet`` and commits it when its rows changed. The nightly writes only to the ignored folder: a
    versioned file it rewrote would leave the checkout dirty for the paper routines until this upkeep."""
    origem = raiz / PASTA_DO_LAGO / "app_names.parquet"
    if not origem.exists():
        return "ativos: sem a lista do lago"
    nomes, destino = pd.read_parquet(origem), raiz / ARQUIVO_ATIVOS
    if destino.exists() and pd.read_parquet(destino).equals(nomes):
        return "ativos: em dia"
    destino.parent.mkdir(exist_ok=True)
    nomes.to_parquet(destino, index=False)
    commitar(git, [ARQUIVO_ATIVOS.as_posix()], f"data: lista de ativos da tela, {len(nomes)} papéis (manutenção)")
    return f"ativos: {len(nomes)} papéis"


def atualizar_painel(raiz: Path, git: Git, pasta_do_log: Path | None,
                     gerar: Callable[[], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]) -> str:
    """Rebuilds the panel files (``scripts/painel_do_app.py``: the daily news tone, the recent CVM filings and the
    per-stock fundamentals; numbers and public filings only) and commits them; nothing without the lake's log."""
    if pasta_do_log is None or not pasta_do_log.exists():
        return "painel: sem o log do lago"
    tabelas = gerar()
    for arquivo, tabela in zip(ARQUIVOS_DO_PAINEL, tabelas):
        destino = raiz / arquivo
        destino.parent.mkdir(parents=True, exist_ok=True)
        if not destino.exists() or not pd.read_parquet(destino).equals(tabela):
            tabela.to_parquet(destino)
    caminhos = [arquivo.as_posix() for arquivo in ARQUIVOS_DO_PAINEL]
    if not pendentes(git, caminhos):
        return "painel: em dia"
    diario, fatos, fundamentos = tabelas
    resumo = f"{len(diario)} dia(s), {len(fatos)} fato(s), {len(fundamentos)} ação(ões)"
    commitar(git, caminhos, f"data: painel de notícias, fatos relevantes e fundamentos ({resumo})")
    return f"painel: {resumo}"


LojaDeManchetes = tuple[Path, str, Path | None, Callable[[], pd.DataFrame]]     # clone, url, the lake's log, gerar


def atualizar_manchetes(clone: Path, url: str, pasta_do_log: Path | None, gerar: Callable[[], pd.DataFrame],
                        agora: datetime) -> str:
    """Publishes the newest scored headlines (``gerar``: ``core.sentimento.manchetes``, title, link, topic and tone)
    as ``manchetes.json`` in the private repository ``url`` through its clone ``clone`` (cloned on the first run with
    the user's stored git login), committed and pushed only when the headlines changed; nothing without the lake's
    log. ``Bloqueio`` when the repository cannot be reached (not created yet, or the login lost access)."""
    from core.manchetes_online import ARQUIVO, para_json
    if pasta_do_log is None or not pasta_do_log.exists():
        return "manchetes: sem o log do lago"
    if not (clone / ".git").exists():
        try:
            git_em(clone.parent)("clone", "-q", url, clone.name)
        except subprocess.CalledProcessError as erro:
            raise Bloqueio(f"sem acesso ao repositório privado {url}: {(erro.stderr or '').strip()[-200:]}") from None
    git = git_em(clone)
    git("pull", "-q", "--ff-only", "origin", RAMO)
    manchetes = gerar()
    texto = para_json(manchetes, agora)
    arquivo = clone / ARQUIVO
    antes = json.loads(arquivo.read_text(encoding="utf-8"))["manchetes"] if arquivo.exists() else None
    if antes != json.loads(texto)["manchetes"]:        # a new publish time alone is no change
        arquivo.write_text(texto + "\n", encoding="utf-8", newline="\n")
    if not pendentes(git, [ARQUIVO]):
        return "manchetes: em dia"
    commitar(git, [ARQUIVO], f"manchetes: {len(manchetes)} de {agora:%d/%m/%Y %H:%M}")
    publicar(git)
    return f"manchetes: {len(manchetes)} publicada(s)"


def _gerar_manchetes(pasta_do_log: Path) -> pd.DataFrame:
    from core.manchetes_online import QUANTAS_MANCHETES
    from core.sentimento import ler_log, manchetes
    return manchetes(*ler_log(pasta_do_log, date.today() - timedelta(days=3)), quantas=QUANTAS_MANCHETES)


def _gerar_painel(raiz: Path, pasta_do_log: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from ativos_tela import ler_nomes
    from scripts.painel_do_app import gerar, tickers_do_painel
    return gerar(pasta_do_log, raiz / PASTA_DO_LAGO, tickers_do_painel(ler_nomes(raiz / ARQUIVO_ATIVOS)), date.today())


def ordens_do_simulador(raiz: Path, hoje: date, ordens: pd.DataFrame) -> pd.DataFrame:
    """The fictitious account's rebalances due on this checkout's records and price files, after ``ordens``."""
    from core import cdi_lago, precos_do_app, simulador
    from core.rebalanceio import custo_com_liquidez
    registros = {"Composto": pd.read_csv(raiz / ARQUIVO_REGISTRO_V3, parse_dates=["data"]),
                 "Conservadora": pd.read_csv(raiz / ARQUIVO_CONSERVADORA_V3, parse_dates=["data"])}
    for carteira, arquivo in (("DeepSeek", ARQUIVO_DEEPSEEK), ("Controle", ARQUIVO_CONTROLE), ("Top-5", ARQUIVO_TOP5),
                              ("12/3", ARQUIVO_MISTA), ("12/3 + Bitcoin", ARQUIVO_MISTA_NOVA), ("Fermiônica", ARQUIVO_FERMIONICA),
                              ("Composto 80/20", ARQUIVO_COMPOSTO_80_20), ("Rényi-2", ARQUIVO_RENYI2),
                              ("Deep Research", ARQUIVO_DEEP_RESEARCH)):
        if (raiz / arquivo).exists():
            registros[carteira] = pd.read_csv(raiz / arquivo, parse_dates=["data"])
    papeis = sorted({*ordens["ticker"], *(papel for registro in registros.values() for papel in registro["ticker"])})
    precos = precos_do_app.ler_fechamentos([f"{papel}.SA" for papel in papeis], simulador.INICIO.date(), hoje,
                                           raiz / ARQUIVO_CALENDARIO, raiz / ARQUIVO_RECENTES)
    foto = pd.read_parquet(raiz / ARQUIVO_LIQUIDEZ) if (raiz / ARQUIVO_LIQUIDEZ).exists() else None
    return simulador.ordens_devidas(ordens, registros, precos.rename(columns=lambda papel: papel.removesuffix(".SA")),
                                    cdi_lago.daily_selic(hoje.year - simulador.INICIO.year + 1, hoje),   # the Selic (user, 2026-11-04)
                                    custo_com_liquidez(foto, simulador.CUSTOS, simulador.CUSTO_BPS))


def opcoes_devidas(raiz: Path, hoje: date, livro: pd.DataFrame, marcas: pd.DataFrame,
                   conta: Conta | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """An options account's cycles and marks due on the lake's recent chains (``core.simulador_opcoes``; ``conta``
    None: the first account, "Opções")."""
    from core import cdi_lago, precos_do_app, simulador_opcoes
    cadeia = pd.read_parquet(raiz / ARQUIVO_CADEIA)
    cadeia["date"], cadeia["expiry"] = pd.to_datetime(cadeia["date"]), pd.to_datetime(cadeia["expiry"])
    nomes = pd.read_parquet(raiz / PASTA_DO_LAGO / "app_names.parquet")
    acoes = sorted(set(nomes.loc[nomes["asset_type"].isin(simulador_opcoes.TIPOS_DE_ACAO), "security"])
                   & set(cadeia["underlying"]))
    inicio = (pd.Timestamp(hoje) - pd.DateOffset(years=2)).date()          # 252 sessions back from any cycle
    papeis = simulador_opcoes.papeis_do_painel(acoes, livro)               # the book still expires if a name leaves
    fechamentos = precos_do_app.ler_fechamentos([f"{papel}.SA" for papel in papeis], inicio, hoje,
                                                raiz / ARQUIVO_CALENDARIO, raiz / ARQUIVO_RECENTES)
    fechamentos = fechamentos.rename(columns=lambda papel: papel.removesuffix(".SA"))
    selic = cdi_lago.daily_selic(2, hoje)
    return simulador_opcoes.atualizacao(livro, marcas, cadeia, fechamentos, acoes, selic,
                                        conta or simulador_opcoes.OPCOES)


def atualizar_opcoes(raiz: Path, git: Git, devidas: Callable[[pd.DataFrame, pd.DataFrame],
                                                              tuple[pd.DataFrame, pd.DataFrame]],
                     arquivos: tuple[Path, Path] = ARQUIVOS_OPCOES, rotulo: str = "opções") -> str:
    """Appends an options account's new orders and marks to its two ``arquivos`` (ledger, marks) and commits both
    (also rows a failed commit left)."""
    from core.simulador_opcoes import COLUNAS, COLUNAS_MARCAS, acrescentar, ler
    arquivo_livro, arquivo_marcas = arquivos
    livro = ler(raiz / arquivo_livro, COLUNAS, ["data", "vencimento"])
    marcas = ler(raiz / arquivo_marcas, COLUNAS_MARCAS, ["data"])
    novas, novas_marcas = devidas(livro, marcas)
    for arquivo, linhas in ((arquivo_livro, novas), (arquivo_marcas, novas_marcas)):
        if not linhas.empty:
            acrescentar(raiz / arquivo, linhas)
    caminhos = [arquivo_livro.as_posix(), arquivo_marcas.as_posix()]
    if not pendentes(git, caminhos):
        return f"{rotulo}: em dia"
    datas = [ler(raiz / arquivo, colunas, ["data"])["data"].max()
             for arquivo, colunas in ((arquivo_livro, COLUNAS), (arquivo_marcas, COLUNAS_MARCAS))]
    fim = f"{max(pd.Timestamp(data) for data in datas if pd.notna(data)):%d/%m/%Y}"
    commitar(git, [caminho for caminho in caminhos if (raiz / caminho).exists()],
             f"data: conta de {rotulo} até {fim} (manutenção)")
    return f"{rotulo}: até {fim}"


def atualizar_simulador(raiz: Path, git: Git, devidas: Callable[[pd.DataFrame], pd.DataFrame],
                        alertar: Callable[[pd.DataFrame], object] | None = None) -> str:
    """Appends to the ledger what ``devidas`` returns for it and commits it (also rows a failed commit left behind);
    ``alertar`` then gets the new orders (the email of DECISOES 240). A failed email is noted, the commit stays."""
    from core import simulador
    arquivo = raiz / ARQUIVO_SIMULADOR
    novas = devidas(simulador.ler_ordens(arquivo))
    if not novas.empty:
        simulador.acrescentar_ordens(arquivo, novas)
    if not pendentes(git, [ARQUIVO_SIMULADOR.as_posix()]):
        return "simulador: em dia"
    fim = f"{simulador.ler_ordens(arquivo)['data'].max():%d/%m/%Y}"
    commitar(git, [ARQUIVO_SIMULADOR.as_posix()], f"data: simulador até {fim} (manutenção)")
    nota = f"simulador: até {fim}"
    if alertar is None or novas.empty:
        return nota
    try:
        alertar(novas)
    except Exception as erro:           # noqa: BLE001 - the ledger is committed; the run notes the email's failure
        return f"{nota}; e-mail falhou: {type(erro).__name__}: {erro}"[:300]
    return f"{nota}; e-mail enviado"


def atualizar_top5(raiz: Path, git: Git, pesos_do_dia: Callable[[pd.Timestamp], pd.Series]) -> str:
    """Appends the Top-5 records due on the Composite's record (``core.top5.registros_devidos``; ``pesos_do_dia``:
    ``core.top5.pesos_do_dia``, which reads the lake only when a record is due) and commits the file."""
    from core import top5
    if not (raiz / ARQUIVO_REGISTRO_V3).exists():
        return "top-5: sem o registro da Composite"
    composto = pd.read_csv(raiz / ARQUIVO_REGISTRO_V3, parse_dates=["data"])
    novas = top5.registros_devidos(composto, top5.ler(raiz / ARQUIVO_TOP5), pesos_do_dia)
    if not novas.empty:
        top5.acrescentar(raiz / ARQUIVO_TOP5, novas)
    if not pendentes(git, [ARQUIVO_TOP5.as_posix()]):
        return "top-5: em dia"
    base = f"{top5.ler(raiz / ARQUIVO_TOP5)['base'].max():%d/%m/%Y}"
    commitar(git, [ARQUIVO_TOP5.as_posix()], f"data: registro da Composite top-5 de {base} (manutenção)")
    return f"top-5: registro de {base}"


def atualizar_mista(raiz: Path, git: Git, pesos_do_dia: Callable[[pd.Timestamp], pd.Series]) -> str:
    """Appends the 12/3 records due on the Composite's record (``core.top5.registros_devidos`` from ``core.mista.INICIO``;
    ``pesos_do_dia``: ``core.mista.pesos_do_dia``), in the new account's file too once it is open, and commits them."""
    from core import mista, top5
    if not (raiz / ARQUIVO_REGISTRO_V3).exists():
        return "12/3: sem o registro da Composite"
    composto = pd.read_csv(raiz / ARQUIVO_REGISTRO_V3, parse_dates=["data"])
    inicios = {ARQUIVO_MISTA: mista.INICIO}
    if (raiz / ARQUIVO_MISTA_NOVA).exists():
        inicios[ARQUIVO_MISTA_NOVA] = mista.INICIO_NOVA
    for arquivo, inicio in inicios.items():
        novas = top5.registros_devidos(composto, top5.ler(raiz / arquivo), pesos_do_dia, inicio)
        if not novas.empty:
            top5.acrescentar(raiz / arquivo, novas)
    mudados = pendentes(git, [arquivo.as_posix() for arquivo in inicios])
    if not mudados:
        return "12/3: em dia"
    base = f"{top5.ler(raiz / ARQUIVO_MISTA)['base'].max():%d/%m/%Y}"
    commitar(git, [arquivo.as_posix() for arquivo in inicios], f"data: registro da 12/3 de {base} (manutenção)")
    return f"12/3: registro de {base}"


def atualizar_fermionica(raiz: Path, git: Git, pesos_do_dia: Callable[[pd.Timestamp], pd.Series]) -> str:
    """Appends the Fermiônica records due on the Composite's record (``core.top5.registros_devidos`` from
    ``core.fermionica_fantasma.INICIO``; ``pesos_do_dia``: that module's ``pesos_do_dia``) and commits the file."""
    from core import fermionica_fantasma, top5
    if not (raiz / ARQUIVO_REGISTRO_V3).exists():
        return "Fermiônica: sem o registro da Composite"
    composto = pd.read_csv(raiz / ARQUIVO_REGISTRO_V3, parse_dates=["data"])
    novas = top5.registros_devidos(composto, top5.ler(raiz / ARQUIVO_FERMIONICA), pesos_do_dia,
                                   fermionica_fantasma.INICIO)
    if not novas.empty:
        top5.acrescentar(raiz / ARQUIVO_FERMIONICA, novas)
    if not pendentes(git, [ARQUIVO_FERMIONICA.as_posix()]):
        return "Fermiônica: em dia"
    base = f"{top5.ler(raiz / ARQUIVO_FERMIONICA)['base'].max():%d/%m/%Y}"
    commitar(git, [ARQUIVO_FERMIONICA.as_posix()], f"data: registro da Fermiônica de {base} (manutenção)")
    return f"Fermiônica: registro de {base}"


def atualizar_renyi2(raiz: Path, git: Git, pesos_do_dia: Callable[[pd.Timestamp], pd.Series]) -> str:
    """Appends the Rényi-2 records due on the Composite's record (``core.top5.registros_devidos`` from
    ``core.renyi2_fantasma.INICIO``; ``pesos_do_dia``: that module's ``pesos_do_dia``) and commits the file."""
    from core import renyi2_fantasma, top5
    if not (raiz / ARQUIVO_REGISTRO_V3).exists():
        return "Rényi-2: sem o registro da Composite"
    composto = pd.read_csv(raiz / ARQUIVO_REGISTRO_V3, parse_dates=["data"])
    novas = top5.registros_devidos(composto, top5.ler(raiz / ARQUIVO_RENYI2), pesos_do_dia, renyi2_fantasma.INICIO)
    if not novas.empty:
        top5.acrescentar(raiz / ARQUIVO_RENYI2, novas)
    if not pendentes(git, [ARQUIVO_RENYI2.as_posix()]):
        return "Rényi-2: em dia"
    base = f"{top5.ler(raiz / ARQUIVO_RENYI2)['base'].max():%d/%m/%Y}"
    commitar(git, [ARQUIVO_RENYI2.as_posix()], f"data: registro da Rényi-2 de {base} (manutenção)")
    return f"Rényi-2: registro de {base}"


def atualizar_composto_80_20(raiz: Path, git: Git, hoje: pd.Timestamp) -> str:
    """Appends the Composto 80/20 records due on ``hoje`` (``core.composto_80_20.registros_devidos``: the registration
    day, each month's first day, each new Composite record) and commits the file."""
    from core import composto_80_20, top5
    if not (raiz / ARQUIVO_REGISTRO_V3).exists():
        return "Composto 80/20: sem o registro da Composite"
    composto = pd.read_csv(raiz / ARQUIVO_REGISTRO_V3, parse_dates=["data"])
    novas = composto_80_20.registros_devidos(composto, top5.ler(raiz / ARQUIVO_COMPOSTO_80_20), hoje)
    if not novas.empty:
        top5.acrescentar(raiz / ARQUIVO_COMPOSTO_80_20, novas)
    if not pendentes(git, [ARQUIVO_COMPOSTO_80_20.as_posix()]):
        return "Composto 80/20: em dia"
    data = f"{top5.ler(raiz / ARQUIVO_COMPOSTO_80_20)['data'].max():%d/%m/%Y}"
    commitar(git, [ARQUIVO_COMPOSTO_80_20.as_posix()], f"data: registro da Composto 80/20 de {data} (manutenção)")
    return f"Composto 80/20: registro de {data}"


def atualizar_conta_mt5(raiz: Path, git: Git) -> str:
    """Commits the MT5 demo book's value and fills (written by the 21:00 report) when they differ from HEAD, so the
    app on Streamlit Cloud shows the book; the stop file, orders and targets stay local (``.gitignore``)."""
    patrimonio = raiz / ARQUIVOS_MT5[0]
    if not patrimonio.exists():
        return "conta MT5: sem leitura ainda"
    mudados = pendentes(git, [caminho.as_posix() for caminho in ARQUIVOS_MT5 if (raiz / caminho).exists()])
    if not mudados:
        return "conta MT5: em dia"
    fim = f"{pd.to_datetime(pd.read_csv(patrimonio)['data']).max():%d/%m/%Y}"
    commitar(git, mudados, f"data: conta demo MT5 até {fim} (manutenção)")
    return f"conta MT5: até {fim}"


def atualizar_deepseek(raiz: Path, git: Git, gerar: Callable[[], str]) -> str:
    """Runs the DeepSeek portfolio's opinion when due (``gerar``: ``scripts/carteira_deepseek.py``, DECISOES 240) and
    commits its folder when it wrote files."""
    nota = gerar()
    if pendentes(git, [PASTA_DEEPSEEK.as_posix()]):
        commitar(git, [PASTA_DEEPSEEK.as_posix()], "data: parecer do DeepSeek (manutenção)")
    return nota


def executar(raiz: Path, git: Git, trava_do_lago: Path, agora: datetime, ler_leitura: Callable[[], str],
             tentativas: Path = PASTA_ESTADO / "tentativas", pasta_do_log: Path | None = None,
             manchetes: LojaDeManchetes | None = None, ler_leitura_v3: Callable[[], str] | None = None,
             gerar_curvas: Callable[[], object] | None = None,
             simular: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
             alertar: Callable[[pd.DataFrame], object] | None = None,
             parecer_deepseek: Callable[[], str] | None = None,
             opcoes: Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]] | None = None,
             top5: Callable[[pd.Timestamp], pd.Series] | None = None,
             mista: Callable[[pd.Timestamp], pd.Series] | None = None,
             opcoes_deep: Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]] | None = None,
             fermionica: Callable[[pd.Timestamp], pd.Series] | None = None,
             composto_80_20: bool = False, conta_mt5: bool = False,
             renyi2: Callable[[pd.Timestamp], pd.Series] | None = None) -> Resultado:
    """One run: the due readings, the liquidity snapshot and the push, each on its own (a failure in one does not
    stop the others); ``ler_leitura`` runs ``paper_v2.py --leitura`` and returns its output; ``pasta_do_log``: the
    lake's news log (None: the panel step does nothing); ``manchetes``: the arguments of ``atualizar_manchetes`` but
    the time (None: no headlines step); ``ler_leitura_v3`` runs ``paper_v3.py --leitura`` (None: no paper-v3 step);
    ``gerar_curvas`` runs ``scripts/curvas_ao_vivo.py`` (None: no live curves step); ``simular``: the account's orders
    due for its ledger (None: no simulator step); ``top5``: the Top-5 weights of a Composite record's close (None: no
    Top-5 record step); ``mista`` / ``fermionica`` / ``renyi2``: the same for the 12/3, the Fermiônica and the Rényi-2
    accounts; ``opcoes`` /
    ``opcoes_deep``: the two options accounts' due rows (None: no such step); ``composto_80_20``: the Composto 80/20
    record step (it needs only the Composite's record and the day); ``conta_mt5``: the MT5 demo book's publish step."""
    if trava_do_lago.exists():
        return Resultado("lago rodando", "", [])
    try:
        conferir_checkout(raiz, git)
    except Bloqueio as bloqueio:
        return Resultado("bloqueada", str(bloqueio), [])
    except Exception as erro:           # noqa: BLE001 - git missing, a broken repository, a timeout
        return Resultado("falhou", f"checkout: {type(erro).__name__}: {erro}"[:300], [])
    avisos: list[tuple[str, str]] = []
    notas, desfecho = [], "ok"
    passos = [("leituras", lambda: _leituras(raiz, git, agora, ler_leitura, tentativas, avisos))]
    if ler_leitura_v3 is not None:
        passos.append(("leituras paper-v3",
                       lambda: _leituras(raiz, git, agora, ler_leitura_v3, tentativas, avisos, PAPER_V3)))
    passos += [("liquidez", lambda: _liquidez(raiz, git)),
              ("pregões recentes", lambda: atualizar_recentes(raiz, git)),
              ("ativos", lambda: atualizar_ativos(raiz, git)),          # before the panel, which reads the list
              ("painel", lambda: atualizar_painel(raiz, git, pasta_do_log, lambda: _gerar_painel(raiz, pasta_do_log)))]
    if parecer_deepseek is not None:            # before the simulator, which trades its record
        passos.append(("deepseek", lambda: atualizar_deepseek(raiz, git, parecer_deepseek)))
    if top5 is not None:                        # before the simulator, which trades its record
        passos.append(("top-5", lambda: atualizar_top5(raiz, git, top5)))
    if mista is not None:                       # before the simulator, which trades its record
        passos.append(("12/3", lambda: atualizar_mista(raiz, git, mista)))
    if fermionica is not None:                  # before the simulator, which trades its record
        passos.append(("Fermiônica", lambda: atualizar_fermionica(raiz, git, fermionica)))
    if composto_80_20:                          # before the simulator, which trades its record
        passos.append(("Composto 80/20", lambda: atualizar_composto_80_20(raiz, git, pd.Timestamp(agora.date()))))
    if renyi2 is not None:                      # before the simulator, which trades its record
        passos.append(("Rényi-2", lambda: atualizar_renyi2(raiz, git, renyi2)))
    if simular is not None:
        passos.append(("simulador", lambda: atualizar_simulador(raiz, git, simular, alertar)))
    if opcoes is not None:
        passos.append(("opções", lambda: atualizar_opcoes(raiz, git, opcoes)))
    if opcoes_deep is not None:
        passos.append(("opções deep OTM",
                       lambda: atualizar_opcoes(raiz, git, opcoes_deep, ARQUIVOS_DEEP, "opções deep OTM")))
    if conta_mt5:
        passos.append(("conta MT5", lambda: atualizar_conta_mt5(raiz, git)))
    if gerar_curvas is not None:
        passos.append(("curvas ao vivo", lambda: atualizar_curvas(raiz, git, gerar_curvas)))
    if manchetes is not None:
        passos.append(("manchetes", lambda: atualizar_manchetes(*manchetes, agora)))
    passos.append(("push", lambda: publicar(git)))
    for nome, passo in passos:
        try:
            notas.append(passo())
        except Bloqueio as bloqueio:
            notas.append(f"{nome}: {bloqueio}")
            desfecho = "bloqueada" if desfecho == "ok" else desfecho
        except Exception as erro:       # noqa: BLE001 - the run goes on; the watchdog reports the line
            notas.append(f"{nome}: {type(erro).__name__}: {erro}"[:300])
            desfecho = "falhou"
    return Resultado(desfecho, "; ".join(notas), avisos)


def esperar(rodando: Callable[[], bool], dormir: Callable[[float], None], pausa: float = 180, passo: float = 30,
            limite: float = 2_700) -> None:
    """Waits ``pausa`` (late tasks start together after the PC wakes), then while ``rodando``, up to ``limite``."""
    dormir(pausa)
    esperado = 0.0
    while rodando() and esperado < limite:
        dormir(passo)
        esperado += passo


def ler_leitura(raiz: Path, script: str = "scripts/paper_v2.py") -> str:
    """The output of ``script --leitura`` (paper-v2's or paper-v3's) run in the checkout ``raiz`` (it runs the lake's
    ``universe`` first); ``RuntimeError`` with its error output when it fails."""
    # python.exe next to the task's pythonw.exe: pythonw has no stdout to pipe
    python = Path(sys.executable).with_name("python.exe")
    feita = subprocess.run([str(python if python.exists() else sys.executable), "-X", "utf8", script, "--leitura"],
                           cwd=raiz, capture_output=True, text=True, encoding="utf-8", timeout=7_200,
                           creationflags=_SEM_JANELA)
    if feita.returncode:
        raise RuntimeError(f"{Path(script).name} --leitura saiu com {feita.returncode}: {feita.stderr.strip()[-300:]}")
    return feita.stdout


def rodar_curvas(raiz: Path) -> None:
    """Runs ``scripts/curvas_ao_vivo.py`` in the checkout ``raiz`` on its lake copy; ``RuntimeError`` on failure."""
    python = Path(sys.executable).with_name("python.exe")
    feita = subprocess.run([str(python if python.exists() else sys.executable), "-X", "utf8",
                            "scripts/curvas_ao_vivo.py"], cwd=raiz, capture_output=True, text=True, encoding="utf-8",
                           timeout=3_600, creationflags=_SEM_JANELA)
    if feita.returncode:
        raise RuntimeError(f"curvas_ao_vivo.py saiu com {feita.returncode}: {feita.stderr.strip()[-300:]}")


def tarefas_rodando(nomes: tuple[str, ...]) -> int:
    """How many of the scheduled tasks ``nomes`` are running now (a missing task counts as not running)."""
    comando = ("$nomes = $env:TAREFAS -split '\\|'; "
               "@(Get-ScheduledTask -TaskName $nomes -ErrorAction SilentlyContinue | "
               "Where-Object State -eq 'Running').Count")
    ambiente = {**os.environ, "TAREFAS": "|".join(nomes)}
    feita = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", comando], check=True,
                           capture_output=True, text=True, encoding="utf-8", env=ambiente, timeout=120,
                           creationflags=_SEM_JANELA)
    return int(feita.stdout.strip() or 0)


def rotinas_antes_rodando(consultar: Callable[[tuple[str, ...]], int] = tarefas_rodando) -> bool:
    """Whether one of ``ROTINAS_ANTES`` runs; a failed query (PowerShell error or timeout) counts as running, so the
    wait goes on up to its limit instead of the whole upkeep crashing before its runs.csv line."""
    try:
        return consultar(ROTINAS_ANTES) > 0
    except Exception:  # noqa: BLE001 - any failure of the query: keep waiting, bounded by esperar's limit
        return True


def avisar(raiz: Path, titulo: str, corpo: str, mostrar: bool = False) -> str:
    """A Windows notification through ``scripts/avisar.ps1`` (``mostrar``: only print "title | body", for tests)."""
    ambiente = {**os.environ, "AVISO_TITULO": titulo, "AVISO_CORPO": corpo}
    comando = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
               str(raiz / "scripts" / "avisar.ps1"), *(["-SoMostrar"] if mostrar else [])]
    return subprocess.run(comando, check=True, capture_output=True, text=True, encoding="utf-8", env=ambiente,
                          timeout=120, creationflags=_SEM_JANELA).stdout.rstrip("\n")


def notificar(resultado: Resultado, avisar_com: Callable[[str, str], object]) -> Resultado:
    """Sends each notification of the run; a failed one makes the run "falhou" (the watchdog then says so)."""
    falhas = []
    for titulo, corpo in resultado.avisos:
        try:
            avisar_com(titulo, corpo)
        except Exception as erro:       # noqa: BLE001 - the other notifications and the runs.csv line still go
            falhas.append(f"aviso: {type(erro).__name__}: {erro}"[:200])
    if not falhas:
        return resultado
    return Resultado("falhou", "; ".join([resultado.nota, *falhas]), resultado.avisos)


def anotar(pasta: Path, agora: datetime, resultado: Resultado) -> None:
    """One line in ``pasta/runs.csv`` (the header of the launcher's "manutencao" routine), read by the watchdog."""
    pasta.mkdir(parents=True, exist_ok=True)
    arquivo = pasta / "runs.csv"
    novo = not arquivo.exists()
    with arquivo.open("a", newline="", encoding="utf-8") as saida:
        escritor = csv.writer(saida, lineterminator="\n")
        if novo:
            escritor.writerow(["quando", "desfecho", "nota"])
        escritor.writerow([agora.isoformat(timespec="seconds"), resultado.desfecho, resultado.nota])


def alertar_por_email(novas: pd.DataFrame) -> None:
    """The simulator's new orders to the user's Gmail (``core.alerta_email``); an error when the .env lacks them."""
    from core import alerta_email
    credenciais = alerta_email.credenciais()
    if credenciais is None:
        raise RuntimeError("faltam GMAIL_USER e GMAIL_PASSWORD_APP no .env do ai-hedge-fund")
    alerta_email.enviar(*alerta_email.mensagem_das_ordens(novas), credenciais)


def rodar_parecer_deepseek() -> str:
    """``scripts/carteira_deepseek.py`` in a child process (its output is the step's note); a failure raises."""
    saida = subprocess.run([sys.executable, "-X", "utf8", str(RAIZ / "scripts" / "carteira_deepseek.py")], cwd=RAIZ,
                           capture_output=True, text=True, encoding="utf-8", timeout=1800, creationflags=_SEM_JANELA)
    linhas = (saida.stdout or "").strip().splitlines()
    if saida.returncode != 0:
        raise RuntimeError((linhas[-1] if linhas else (saida.stderr or "").strip()[-200:]) or "falhou")
    return linhas[-1] if linhas else "DeepSeek: sem saída"


def _pesos_do_top5(data: pd.Timestamp) -> pd.Series:
    from core import top5
    return top5.pesos_do_dia(data)


def _conta_deep():
    from core.simulador_opcoes import DEEP
    return DEEP


def _pesos_da_mista(data: pd.Timestamp) -> pd.Series:
    from core import mista
    return mista.pesos_do_dia(data)


def _pesos_da_fermionica(data: pd.Timestamp) -> pd.Series:
    from core import fermionica_fantasma
    return fermionica_fantasma.pesos_do_dia(data)


def _pesos_da_renyi2(data: pd.Timestamp) -> pd.Series:
    """The Rényi-2 weights on the Composite's names as recorded on ``data`` (the 2026-11-29 review)."""
    from core import renyi2_fantasma
    composto = pd.read_csv(RAIZ / ARQUIVO_REGISTRO_V3, parse_dates=["data"], dtype={"ticker": str})
    return renyi2_fantasma.pesos_do_dia(data, composto.loc[composto["data"] == data, "ticker"].tolist())


def main() -> int:
    agora = datetime.now()
    esperar(rotinas_antes_rodando, time.sleep)
    resultado = executar(RAIZ, git_em(RAIZ), TRAVA_DO_LAGO, agora, lambda: ler_leitura(RAIZ), pasta_do_log=PASTA_DO_LOG,
                         manchetes=(CLONE_DAS_MANCHETES, URL_DAS_MANCHETES, PASTA_DO_LOG,
                                    lambda: _gerar_manchetes(PASTA_DO_LOG)),
                         ler_leitura_v3=lambda: ler_leitura(RAIZ, "scripts/paper_v3.py"),
                         gerar_curvas=lambda: rodar_curvas(RAIZ),
                         simular=lambda ordens: ordens_do_simulador(RAIZ, agora.date(), ordens),
                         alertar=alertar_por_email, parecer_deepseek=rodar_parecer_deepseek,
                         opcoes=lambda livro, marcas: opcoes_devidas(RAIZ, agora.date(), livro, marcas),
                         opcoes_deep=lambda livro, marcas: opcoes_devidas(RAIZ, agora.date(), livro, marcas,
                                                                          _conta_deep()),
                         top5=_pesos_do_top5, mista=_pesos_da_mista, fermionica=_pesos_da_fermionica,
                         composto_80_20=True, conta_mt5=True, renyi2=_pesos_da_renyi2)
    resultado = notificar(resultado, lambda titulo, corpo: avisar(RAIZ, titulo, corpo))
    anotar(PASTA_ESTADO, agora, resultado)
    print(f"{resultado.desfecho}: {resultado.nota}".strip())
    return 0 if resultado.desfecho == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
