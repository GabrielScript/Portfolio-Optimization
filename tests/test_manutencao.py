"""The daily upkeep (``scripts/manutencao.py``): the paper-v2 readings at 126 and 252 sessions, the monthly progress
reading, the app's liquidity snapshot and the push of ``main``, each committed by explicit path."""

import csv
import json
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_sessions_are_counted_after_the_first_record_in_the_lakes_calendar():
    from scripts.manutencao import pregoes_desde_o_registro
    calendario = pd.DatetimeIndex(pd.bdate_range("2026-10-15", "2026-10-23"))
    registro = pd.DataFrame({"data": pd.to_datetime(["2026-10-19", "2026-10-19", "2026-10-21"])})
    assert pregoes_desde_o_registro(calendario, registro) == 4          # 20, 21, 22 and 23/10
    assert pregoes_desde_o_registro(calendario, registro.iloc[:0]) == 0


def test_due_readings_are_the_missing_ones_whose_session_target_was_reached(tmp_path):
    from scripts.manutencao import leituras_devidas
    hoje = date(2026, 11, 3)
    assert leituras_devidas(0, tmp_path, hoje) == {}                                  # nothing to read yet
    assert leituras_devidas(125, tmp_path, hoje) == {"progresso-2026-11": 1}
    assert leituras_devidas(126, tmp_path, hoje) == {"leitura-126": 126, "progresso-2026-11": 1}
    (tmp_path / "leitura-126.txt").write_text("feita", encoding="utf-8")
    (tmp_path / "progresso-2026-11.txt").write_text("feita", encoding="utf-8")
    assert leituras_devidas(300, tmp_path, hoje) == {"leitura-252": 252}


SAIDA_125 = ("Paper-v2 de 19/10/2026 a 23/04/2027: 125 pregões, 3 registros; guarda: sem mudança\n"
             "tabela\nCritério principal (pré-registro, decide só em 252 pregões): saída final da Conservadora >= a do "
             "BOVA11\n")


def test_a_reading_is_saved_only_when_its_own_session_count_reaches_the_target(tmp_path):
    # the calendar said 126, but the lake's universe stopped a day short: the reading counted 125
    from scripts.manutencao import salvar_leituras
    agora = datetime(2027, 4, 26, 10, 5, 0)
    leituras, tentativas = tmp_path / "leituras", tmp_path / "estado" / "tentativas"
    feitas = salvar_leituras(SAIDA_125, {"leitura-126": 126, "progresso-2027-04": 1}, leituras, agora, tentativas)
    assert feitas == [leituras / "progresso-2027-04.txt"]
    assert (leituras / "progresso-2027-04.txt").read_text(encoding="utf-8") == SAIDA_125
    assert [caminho.name for caminho in leituras.iterdir()] == ["progresso-2027-04.txt"]   # nothing loose in git
    tentativa = tentativas / "leitura-126-20270426-100500.txt"
    assert tentativa.read_text(encoding="utf-8") == SAIDA_125                     # kept, retried next run


def test_an_output_without_the_session_count_saves_nothing_final(tmp_path):
    from scripts.manutencao import salvar_leituras
    feitas = salvar_leituras("Paper-v2: nenhum pregão depois do 1º registro (ou nenhum registro)\n",
                             {"progresso-2026-10": 1}, tmp_path / "leituras", datetime(2026, 10, 26, 10, 0, 0),
                             tmp_path / "tentativas")
    assert (feitas, (tmp_path / "leituras").exists(), [caminho.name for caminho in (tmp_path / "tentativas").iterdir()]
            ) == ([], False, ["progresso-2026-10-20261026-100000.txt"])


def _exports(pasta, ate: str) -> None:
    """The two lake exports the snapshot reads: ``manifest.json`` and three months of ``monthly_metrics``."""
    pasta.mkdir(parents=True, exist_ok=True)
    (pasta / "manifest.json").write_text(json.dumps({"data_through": ate}), encoding="utf-8")
    pd.DataFrame({"month": [date(2026, 8, 1), date(2026, 9, 1), date(2026, 10, 1)], "security": ["PETR4"] * 3,
                  "quoted_spread": [0.004, 0.002, 0.010], "vol_daily": [0.02, 0.018, 0.05],
                  "median_dtv_brl": [1e9, 2e9, 3e9]}).to_parquet(pasta / "monthly_metrics.parquet", index=False)


def test_the_liquidity_snapshot_is_rebuilt_only_when_the_lake_closed_a_newer_month(tmp_path):
    from scripts.liquidez_do_app import instantaneo
    from scripts.manutencao import liquidez_nova
    origem, atual = tmp_path / "b3lake", tmp_path / "liquidez.parquet"
    _exports(origem, "2026-10-22")
    assert liquidez_nova(atual, origem)["month"].tolist() == [date(2026, 9, 1)]      # no snapshot yet
    instantaneo(pd.read_parquet(origem / "monthly_metrics.parquet"), date(2026, 10, 22)).to_parquet(atual)
    assert liquidez_nova(atual, origem) is None                                       # 09/2026 is the newest closed
    _exports(origem, "2026-11-03")
    assert liquidez_nova(atual, origem)["month"].tolist() == [date(2026, 10, 1)]


def test_no_closed_month_in_the_exports_means_no_new_snapshot(tmp_path):
    # a partial export whose metric months all start at or after the lake's last month: an empty snapshot
    from scripts.manutencao import liquidez_nova
    _exports(tmp_path / "b3lake", "2026-08-15")
    assert liquidez_nova(tmp_path / "sem.parquet", tmp_path / "b3lake") is None


def test_run_as_a_script_the_upkeep_still_imports_the_projects_modules(tmp_path):
    # `python scripts/manutencao.py` puts only scripts/ on sys.path (the tests' conftest adds the root)
    _exports(tmp_path / "b3lake", "2026-10-22")
    codigo = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import manutencao; "
              "print(manutencao.liquidez_nova(Path(sys.argv[2]) / 'sem.parquet', Path(sys.argv[2]) / 'b3lake')"
              "['month'].tolist())")
    feita = subprocess.run([sys.executable, "-X", "utf8", "-c", codigo, str(RAIZ / "scripts"), str(tmp_path)],
                           cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert (feita.returncode, feita.stdout.strip()) == (0, "[datetime.date(2026, 9, 1)]"), feita.stderr


def _rodar_git(*argumentos: str) -> str:
    return subprocess.run(["git", *argumentos], check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout.strip()


def _clone(origem: Path, destino: Path) -> Path:
    _rodar_git("clone", "-q", str(origem), str(destino))
    for chave, valor in (("user.email", "teste@exemplo"), ("user.name", "teste"), ("core.autocrlf", "false")):
        _rodar_git("-C", str(destino), "config", chave, valor)
    return destino


@pytest.fixture
def app(tmp_path) -> Path:
    """A clone on ``main`` of a bare ``origin`` with one commit, plus an untracked file of the kind the real root
    has (``dask.zip``)."""
    origem = tmp_path / "origem.git"
    _rodar_git("init", "-q", "--bare", "-b", "main", str(origem))
    semente = _clone(origem, tmp_path / "semente")
    (semente / "README.md").write_text("v1\n", encoding="utf-8")
    _rodar_git("-C", str(semente), "add", "README.md")
    _rodar_git("-C", str(semente), "commit", "-q", "-m", "inicio")
    _rodar_git("-C", str(semente), "push", "-q", "origin", "main")
    raiz = _clone(origem, tmp_path / "app")
    (raiz / "dask.zip").write_text("solto", encoding="utf-8")
    return raiz


def test_the_commit_takes_exactly_the_given_paths_and_nothing_when_they_did_not_change(app):
    from scripts.manutencao import commitar, git_em
    git = git_em(app)
    (app / "README.md").write_text("mexido à mão\n", encoding="utf-8")
    (app / "lago").mkdir()
    (app / "lago" / "liquidez.parquet").write_bytes(b"foto")
    assert commitar(git, ["lago/liquidez.parquet"], "liquidez: 10/2026") == ["lago/liquidez.parquet"]
    assert git("show", "--name-only", "--format=%s", "HEAD").splitlines() == [
        "liquidez: 10/2026", "", "lago/liquidez.parquet"]
    assert git("status", "--porcelain").splitlines() == [" M README.md", "?? dask.zip"]   # untouched
    assert commitar(git, ["lago/liquidez.parquet"], "liquidez: 10/2026") == []


def test_a_local_commit_is_pushed_fast_forward_and_nothing_happens_when_in_sync(app):
    from scripts.manutencao import commitar, git_em, publicar
    git = git_em(app)
    assert publicar(git) == "main em dia com origin"
    (app / "paper-v2").mkdir()
    (app / "paper-v2" / "carteiras.csv").write_text("data,ticker,peso,preco\n", encoding="utf-8")
    commitar(git, ["paper-v2/carteiras.csv"], "paper-v2: rebalancear")
    assert publicar(git) == "push de 1 commit(s)"
    assert _rodar_git("-C", str(app.parent / "origem.git"), "rev-parse", "main") == git("rev-parse", "HEAD")


def test_a_main_that_diverged_from_origin_is_not_pushed_and_blocks(app):
    # someone pushed from another machine: no merge and no force by an unattended routine, the user decides
    from scripts.manutencao import Bloqueio, commitar, git_em, publicar
    outro = _clone(app.parent / "origem.git", app.parent / "outro")
    (outro / "README.md").write_text("v2\n", encoding="utf-8")
    _rodar_git("-C", str(outro), "commit", "-q", "-am", "de outra máquina")
    _rodar_git("-C", str(outro), "push", "-q", "origin", "main")
    git = git_em(app)
    (app / "nota.txt").write_text("local\n", encoding="utf-8")
    commitar(git, ["nota.txt"], "local")
    with pytest.raises(Bloqueio, match="origin/main"):
        publicar(git)
    assert _rodar_git("-C", str(app.parent / "origem.git"), "log", "-1", "--format=%s", "main") == "de outra máquina"


def _saida(pregoes: int) -> str:
    return (f"Paper-v2 de 19/10/2026 a 26/04/2027: {pregoes} pregões, 3 registros; guarda: sem mudança\n"
            "                 CAGR\nConservadora    0.10\n"
            "Critério principal (pré-registro, decide só em 252 pregões): saída final da Conservadora >= a do BOVA11\n"
            "Critério secundário (adendo de 23/10/2026, decide só em 252 pregões): vol anual da Conservadora <= a do "
            "BOVA11\n")


def _checkout(app: Path, pregoes: int, ate: str = "2027-04-26") -> Path:
    """The files the upkeep reads in the app checkout: the lake's calendar with ``pregoes`` sessions after the first
    paper-v2 record (19/10/2026), the registry and the lake's exports."""
    (app / "lago").mkdir(exist_ok=True)
    datas = pd.bdate_range("2026-10-19", periods=pregoes + 1)
    pd.DataFrame({"date": datas, "PETR4": 1.0}).to_parquet(app / "lago" / "precos_diarios.parquet", index=False)
    (app / "paper-v2").mkdir(exist_ok=True)
    (app / "paper-v2" / "carteiras.csv").write_text("data,ticker,peso,preco\n2026-10-19,PETR4,1.0,30.0\n",
                                                    encoding="utf-8")
    _exports(app / "data" / "b3lake", ate)
    return app


def _origem(app: Path, *argumentos: str) -> str:
    return _rodar_git("-C", str(app.parent / "origem.git"), *argumentos)


def test_a_run_saves_the_due_readings_and_the_new_snapshot_commits_them_and_pushes(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)
    lidas = []
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2027, 4, 27, 10, 0),
                         lambda: lidas.append(1) or _saida(126))
    assert (resultado.desfecho, lidas) == ("ok", [1])                    # one reading serves both due names
    publicados = _origem(app, "ls-tree", "-r", "--name-only", "main").splitlines()
    assert {"paper-v2/leituras/leitura-126.txt", "paper-v2/leituras/progresso-2027-04.txt",
            "lago/liquidez.parquet"} <= set(publicados)
    assert "data/b3lake/manifest.json" not in publicados                  # only the upkeep's own paths
    titulos = [titulo for titulo, _ in resultado.avisos]
    assert titulos == ["Aleph Quant: leitura de 126 pregões", "Aleph Quant: progresso de 04/2027"]
    assert "Critério principal" in resultado.avisos[0][1]


def _saida_v3(pregoes: int) -> str:
    return (f"Paper-v3 from 19/10/2026 to 26/04/2027: {pregoes} pregões, 3 records; guard: no change\n"
            "tabela\nDecision (pre-registered, only at 252 sessions): composite final exit >= the Conservadora's\n")


def test_a_run_saves_paper_v3s_due_reading_in_its_own_folder_commits_and_notifies_it(app):
    # paper-v3 (DECISOES 166) reads at 126 and 252 sessions after its own first record; no monthly progress
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)
    (app / "paper-v3").mkdir()
    (app / "paper-v3" / "composto.csv").write_text("data,ticker,peso,preco\n2026-10-19,PETR4,1.0,30.0\n",
                                                   encoding="utf-8")
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2027, 4, 27, 10, 0), lambda: _saida(126),
                         ler_leitura_v3=lambda: _saida_v3(126))
    publicados = set(_origem(app, "ls-tree", "-r", "--name-only", "main").splitlines())
    assert resultado.desfecho == "ok"
    assert "paper-v3/leituras/leitura-126.txt" in publicados
    assert not any(caminho.startswith("paper-v3/leituras/progresso") for caminho in publicados)
    aviso = dict(resultado.avisos)["Aleph Quant: paper-v3, leitura de 126 pregões"]
    assert aviso.startswith("Decision (pre-registered")


def _nada_lido() -> str:
    raise AssertionError("the reading must not run")


def test_with_the_lake_running_the_run_does_nothing(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)
    (app / "daily.lock").write_text("", encoding="utf-8")
    antes = _rodar_git("-C", str(app), "rev-parse", "HEAD")
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2027, 4, 27, 10, 0), _nada_lido)
    assert (resultado.desfecho, _rodar_git("-C", str(app), "rev-parse", "HEAD")) == ("lago rodando", antes)
    assert not (app / "lago" / "liquidez.parquet").exists()


def test_a_checkout_off_main_blocks_the_run_and_touches_nothing(app):
    # the scheduled routines run this checkout: on another branch (22/10/2026) the user has to switch back
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)
    _rodar_git("-C", str(app), "switch", "-q", "-c", "feat/x")
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2027, 4, 27, 10, 0), _nada_lido)
    assert (resultado.desfecho, "feat/x" in resultado.nota) == ("bloqueada", True)
    assert not (app / "lago" / "liquidez.parquet").exists()


def test_a_git_operation_in_course_blocks_the_run(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)
    (app / ".git" / "index.lock").write_text("", encoding="utf-8")
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2027, 4, 27, 10, 0), _nada_lido)
    assert (resultado.desfecho, "index.lock" in resultado.nota) == ("bloqueada", True)
    assert not (app / "lago" / "liquidez.parquet").exists()


def test_a_failed_reading_does_not_stop_the_snapshot_and_the_push(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)

    def quebrada() -> str:
        raise subprocess.CalledProcessError(1, ["paper_v2.py", "--leitura"])
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2027, 4, 27, 10, 0), quebrada)
    assert (resultado.desfecho, "CalledProcessError" in resultado.nota) == ("falhou", True)
    assert "lago/liquidez.parquet" in _origem(app, "ls-tree", "-r", "--name-only", "main").splitlines()


def _sem_commit(git):
    """The real git, with ``commit`` failing (a late lock, a hook, the 300 s timeout)."""
    def quebrado(*argumentos: str) -> str:
        if argumentos[0] == "commit":
            raise subprocess.CalledProcessError(1, ["git", "commit"])
        return git(*argumentos)
    return quebrado


def test_a_reading_whose_commit_failed_is_committed_and_notified_by_the_next_run(app, tmp_path):
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)
    primeira = executar(app, _sem_commit(git_em(app)), app / "daily.lock", datetime(2027, 4, 27, 10, 0),
                        lambda: _saida(126), tentativas=tmp_path / "tentativas")
    assert (primeira.desfecho, primeira.avisos) == ("falhou", [])
    segunda = executar(app, git_em(app), app / "daily.lock", datetime(2027, 4, 28, 10, 0), _nada_lido,
                       tentativas=tmp_path / "tentativas")
    publicados = _origem(app, "ls-tree", "-r", "--name-only", "main").splitlines()
    assert segunda.desfecho == "ok"
    assert {"paper-v2/leituras/leitura-126.txt", "paper-v2/leituras/progresso-2027-04.txt",
            "lago/liquidez.parquet"} <= set(publicados)
    assert [titulo for titulo, _ in segunda.avisos] == ["Aleph Quant: leitura de 126 pregões",
                                                         "Aleph Quant: progresso de 04/2027"]


def test_a_git_error_while_checking_the_checkout_is_a_failed_run_not_a_crash(app, tmp_path):
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)
    real = git_em(app)

    def sem_rev_parse(*argumentos: str) -> str:
        if argumentos[0] == "rev-parse":
            raise subprocess.TimeoutExpired(["git", "rev-parse"], 300)
        return real(*argumentos)
    resultado = executar(app, sem_rev_parse, app / "daily.lock", datetime(2027, 4, 27, 10, 0), _nada_lido,
                         tentativas=tmp_path / "tentativas")
    assert (resultado.desfecho, resultado.nota.startswith("checkout: TimeoutExpired")) == ("falhou", True)


def test_the_run_waits_for_the_routines_still_running_but_not_forever():
    # PC woken after the schedule: the late tasks start together, so wait for the lake and the paper routines
    from scripts.manutencao import esperar
    estados, sonos = iter([True, True, False]), []
    esperar(lambda: next(estados), sonos.append, pausa=180, passo=30, limite=2_700)
    assert sonos == [180, 30, 30]
    sonos.clear()
    esperar(lambda: True, sonos.append, pausa=180, passo=30, limite=90)
    assert sonos == [180, 30, 30, 30]                                    # gives up after the limit


def test_each_run_appends_one_line_to_its_runs_csv_in_the_launchers_format(tmp_path):
    from scripts.manutencao import Resultado, anotar
    anotar(tmp_path, datetime(2026, 11, 3, 10, 0, 5), Resultado("ok", "liquidez: 10/2026; push de 1 commit(s)", []))
    anotar(tmp_path, datetime(2026, 11, 4, 10, 0, 5), Resultado("falhou", 'push: erro "x"', []))
    with (tmp_path / "runs.csv").open(encoding="utf-8", newline="") as entrada:
        linhas = list(csv.reader(entrada))
    assert linhas == [["quando", "desfecho", "nota"],
                      ["2026-11-03T10:00:05", "ok", "liquidez: 10/2026; push de 1 commit(s)"],
                      ["2026-11-04T10:00:05", "falhou", 'push: erro "x"']]


def _paper_v2_de_mentira(raiz: Path, corpo: str) -> Path:
    (raiz / "scripts").mkdir(parents=True, exist_ok=True)
    (raiz / "scripts" / "paper_v2.py").write_text(corpo, encoding="utf-8")
    return raiz


def test_the_reading_runs_paper_v2_with_leitura_in_the_checkout_and_returns_its_output(tmp_path):
    from scripts.manutencao import ler_leitura
    raiz = _paper_v2_de_mentira(tmp_path, "import sys\nprint('Paper-v2 de x a y: 126 pregões,', sys.argv[1:])\n")
    assert ler_leitura(raiz) == "Paper-v2 de x a y: 126 pregões, ['--leitura']\n"


def test_the_reading_can_run_paper_v3_with_leitura_in_the_checkout(tmp_path):
    from scripts.manutencao import ler_leitura
    raiz = _paper_v2_de_mentira(tmp_path, "")
    (raiz / "scripts" / "paper_v3.py").write_text(
        "import sys\nprint('Paper-v3 from x to y: 126 pregões,', sys.argv[1:])\n", encoding="utf-8")
    assert ler_leitura(raiz, "scripts/paper_v3.py") == "Paper-v3 from x to y: 126 pregões, ['--leitura']\n"


def test_a_reading_that_fails_raises_with_its_error_output(tmp_path):
    from scripts.manutencao import ler_leitura
    raiz = _paper_v2_de_mentira(tmp_path, "raise SystemExit('universe do lago falhou')\n")
    with pytest.raises(RuntimeError, match="universe do lago falhou"):
        ler_leitura(raiz)


RAIZ = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(sys.platform != "win32", reason="the notification is Windows PowerShell")
def test_the_notification_gets_title_and_body_intact_with_accents_quotes_and_lines():
    from scripts.manutencao import avisar
    corpo = 'Critério principal: saída final da Conservadora >= a do "BOVA11"\nCritério secundário: vol <= a do BOVA11'
    assert avisar(RAIZ, "Aleph Quant: leitura de 126 pregões", corpo, mostrar=True) == (
        f"Aleph Quant: leitura de 126 pregões | {corpo}")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Task Scheduler")
def test_tasks_that_do_not_exist_count_as_not_running():
    # a machine without the lake's task (or a renamed one) must not stop the upkeep
    from scripts.manutencao import tarefas_rodando
    assert tarefas_rodando(("tarefa que não existe 1", "tarefa que não existe 2")) == 0


def test_every_notification_is_sent_and_a_failed_one_is_recorded_in_the_outcome():
    from scripts.manutencao import Resultado, notificar
    enviados = []

    def avisar(titulo: str, corpo: str) -> None:
        if titulo == "quebra":
            raise subprocess.CalledProcessError(1, ["powershell.exe"])
        enviados.append((titulo, corpo))
    feito = Resultado("ok", "leituras: leitura-126", [("Aleph Quant: leitura de 126 pregões", "c"), ("quebra", "x")])
    resultado = notificar(feito, avisar)
    assert enviados == [("Aleph Quant: leitura de 126 pregões", "c")]
    assert (resultado.desfecho, resultado.nota.startswith("leituras: leitura-126; aviso: CalledProcessError")) == (
        "falhou", True)
    assert notificar(Resultado("ok", "nada", []), avisar) == Resultado("ok", "nada", [])


def _precos(datas: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({"date": datas.date, "PETR4": [float(i + 1) for i in range(len(datas))]})


def test_the_sessions_after_the_committed_price_file_are_committed_in_the_small_file(app):
    # the nightly rewrites lago/precos_diarios.parquet but nobody commits it between rebalances: the deployed app
    # reads lago/precos_recentes.parquet, the sessions after the committed file's last one plus an overlap of up to
    # 10 sessions before it (where the splice rescales the base)
    from scripts.manutencao import atualizar_recentes, git_em
    git = git_em(app)
    (app / "lago").mkdir()
    _precos(pd.bdate_range("2026-09-01", "2026-10-19")).to_parquet(app / "lago" / "precos_diarios.parquet", index=False)
    git("add", "lago/precos_diarios.parquet")
    git("commit", "-q", "-m", "marco")
    _precos(pd.bdate_range("2026-09-01", "2026-10-22")).to_parquet(app / "lago" / "precos_diarios.parquet", index=False)
    assert atualizar_recentes(app, git) == "pregões recentes: até 22/10/2026"
    assert git("show", "--name-only", "--format=%s", "HEAD").splitlines()[-1] == "lago/precos_recentes.parquet"
    recentes = pd.read_parquet(app / "lago" / "precos_recentes.parquet")
    assert [str(d) for d in recentes["date"]] == [str(d.date()) for d in pd.bdate_range("2026-10-06", "2026-10-22")]
    assert git("status", "--porcelain", "--", "lago").splitlines() == [" M lago/precos_diarios.parquet"]
    assert atualizar_recentes(app, git) == "pregões recentes: em dia"


def test_the_small_file_stays_small_with_every_bdr_and_etf_and_reads_back_as_the_nightlys_sessions(app):
    # since 2026-10-27 the lake publishes ~1,550 columns (every BDR and ETF): committed every session, the small file
    # must not carry ~1 KB of per-column metadata each time (pandas schema and statistics: 804 KB for 5 sessions)
    from core.precos_do_app import ler_fechamentos
    from scripts.manutencao import atualizar_recentes, git_em
    git = git_em(app)
    (app / "lago").mkdir()
    datas = pd.bdate_range("2026-09-01", "2026-10-22")
    gerador = np.random.default_rng(3)
    largo = pd.DataFrame(gerador.uniform(5, 50, (len(datas), 1550)).astype("float32"),
                         columns=[f"P{i:04d}34" for i in range(1550)]).assign(date=datas.date)[["date",
                                                                                               *[f"P{i:04d}34" for i in range(1550)]]]
    largo.iloc[:-3].to_parquet(app / "lago" / "precos_diarios.parquet", index=False)
    largo.iloc[:-3].to_parquet(app / "commitado.parquet", index=False)     # what the deployed app has as its base
    git("add", "lago/precos_diarios.parquet")
    git("commit", "-q", "-m", "marco")
    largo.to_parquet(app / "lago" / "precos_diarios.parquet", index=False)
    assert atualizar_recentes(app, git) == "pregões recentes: até 22/10/2026"
    pequeno = app / "lago" / "precos_recentes.parquet"
    assert pequeno.stat().st_size < 400_000
    lido = ler_fechamentos(["P000734.SA"], date(2026, 9, 1), date(2026, 10, 22), base=app / "commitado.parquet",
                           recentes=pequeno)
    assert lido["P000734.SA"].tolist() == pytest.approx(largo["P000734"].astype("float64").tolist())
    assert atualizar_recentes(app, git) == "pregões recentes: em dia"


def test_the_lakes_list_of_the_panels_tickers_is_committed_to_lago_only_when_its_content_changes(app):
    # the nightly writes it to the ignored data folder: a versioned file it rewrote would dirty the paper's checkout
    from scripts.manutencao import atualizar_ativos, git_em
    git = git_em(app)
    assert atualizar_ativos(app, git) == "ativos: sem a lista do lago"
    (app / "data" / "b3lake").mkdir(parents=True)
    nomes = pd.DataFrame({"security": ["PETR4", "AAPL34"], "name": ["PETROBRAS", "APPLE"],
                          "asset_type": ["stock", "bdr"], "sector": ["Petróleo, Gás e Biocombustíveis", None]})
    nomes.to_parquet(app / "data" / "b3lake" / "app_names.parquet", index=False)
    assert atualizar_ativos(app, git) == "ativos: 2 papéis"
    assert git("show", "--name-only", "--format=%s", "HEAD").splitlines()[-1] == "lago/ativos.parquet"
    assert pd.read_parquet(app / "lago" / "ativos.parquet").equals(nomes)
    nomes.to_parquet(app / "data" / "b3lake" / "app_names.parquet", index=False, compression="zstd")  # same rows
    assert atualizar_ativos(app, git) == "ativos: em dia"


def test_the_news_panel_files_are_rebuilt_and_committed_and_without_the_lakes_log_nothing_happens(app, tmp_path):
    from scripts.manutencao import atualizar_painel, git_em
    git = git_em(app)
    diario = pd.DataFrame({"dia": pd.to_datetime(["2026-10-23"]), "itens": [383]})
    fatos = pd.DataFrame({"ticker": ["PETR4"], "data": [date(2026, 10, 16)]})
    fundamentos = pd.DataFrame({"P/L": [5.7]}, index=["PETR4"])
    tabelas = (diario, fatos, fundamentos)
    assert atualizar_painel(app, git, tmp_path / "sem-log", lambda: tabelas) == "painel: sem o log do lago"

    def nao_gerar():
        raise AssertionError("no log, nothing to generate")
    (app / "sem-log").mkdir()                                       # review finding 10: no stand-in path any more
    assert atualizar_painel(app, git, None, nao_gerar) == "painel: sem o log do lago"
    (tmp_path / "log").mkdir()
    assert atualizar_painel(app, git, tmp_path / "log", lambda: tabelas) == "painel: 1 dia(s), 1 fato(s), 1 ação(ões)"
    assert git("show", "--name-only", "--format=%s", "HEAD").splitlines()[2:] == [
        "lago/fatos_relevantes.parquet", "lago/fundamentos.parquet", "lago/sentimento_diario.parquet"]
    assert pd.read_parquet(app / "lago" / "fundamentos.parquet").index.tolist() == ["PETR4"]
    assert atualizar_painel(app, git, tmp_path / "log", lambda: tabelas) == "painel: em dia"


def test_a_nightly_file_with_no_session_after_the_committed_one_leaves_the_small_file_alone(app):
    # review finding 5: the lake did not run (or the checkout's file is older than HEAD's): nothing is overwritten
    from scripts.manutencao import atualizar_recentes, git_em
    git = git_em(app)
    (app / "lago").mkdir()
    _precos(pd.bdate_range("2026-10-01", "2026-10-19")).to_parquet(app / "lago" / "precos_diarios.parquet", index=False)
    git("add", "lago/precos_diarios.parquet")
    git("commit", "-q", "-m", "marco")
    (app / "lago" / "precos_recentes.parquet").write_bytes(b"o bom")
    _precos(pd.bdate_range("2026-10-01", "2026-10-16")).to_parquet(app / "lago" / "precos_diarios.parquet", index=False)
    assert atualizar_recentes(app, git) == "pregões recentes: o arquivo do lago não passa do commitado"
    assert (app / "lago" / "precos_recentes.parquet").read_bytes() == b"o bom"


def _loja_privada(tmp_path: Path) -> str:
    """The private headlines store's ``origin``: a bare repository with ``main`` and a README, as GitHub creates it."""
    origem = tmp_path / "alepha-manchetes.git"
    _rodar_git("init", "-q", "--bare", "-b", "main", str(origem))
    semente = _clone(origem, tmp_path / "semente-manchetes")
    (semente / "README.md").write_text("privado\n", encoding="utf-8")
    _rodar_git("-C", str(semente), "add", "README.md")
    _rodar_git("-C", str(semente), "commit", "-q", "-m", "inicio")
    _rodar_git("-C", str(semente), "push", "-q", "origin", "main")
    return str(origem)


def _manchetes_do_log() -> pd.DataFrame:
    return pd.DataFrame({"quando": pd.to_datetime(["2026-10-26 09:10"]), "fonte": ["valor"],
                         "titulo": ["Copom mantém Selic"], "tema": ["Juros e inflação"], "tom": [-0.25],
                         "link": ["https://valor.com.br/a"]})


@pytest.fixture
def identidade_do_git(monkeypatch):
    """The commits of a clone the upkeep makes itself carry this identity (a CI runner may have none)."""
    for nome in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{nome}_NAME", "teste")
        monkeypatch.setenv(f"{nome}_EMAIL", "teste@exemplo")


def test_the_headlines_step_clones_the_private_store_and_publishes_the_file_only_when_it_changes(tmp_path,
                                                                                                identidade_do_git):
    from core.manchetes_online import de_json
    from scripts.manutencao import atualizar_manchetes
    url, clone = _loja_privada(tmp_path), tmp_path / "alepha-manchetes"
    (tmp_path / "log").mkdir()
    nota = atualizar_manchetes(clone, url, tmp_path / "log", _manchetes_do_log, datetime(2026, 10, 26, 10, 5))
    assert nota == "manchetes: 1 publicada(s)"
    publicado = _rodar_git("-C", url, "show", "main:manchetes.json")
    manchetes, gerado_em = de_json(publicado)
    assert manchetes["titulo"].tolist() == ["Copom mantém Selic"] and gerado_em == datetime(2026, 10, 26, 10, 5)
    nota = atualizar_manchetes(clone, url, tmp_path / "log", _manchetes_do_log, datetime(2026, 10, 26, 22, 30))
    assert nota == "manchetes: em dia"
    assert _rodar_git("-C", url, "rev-list", "--count", "main") == "2"


def test_a_private_store_not_reachable_blocks_only_the_headlines_step_and_the_app_is_still_pushed(app, tmp_path,
                                                                                                 identidade_do_git):
    from scripts.manutencao import executar, git_em
    _checkout(app, 126)
    (tmp_path / "log").mkdir()
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2027, 4, 27, 10, 0), lambda: _saida(126),
                         manchetes=(tmp_path / "alepha-manchetes", str(tmp_path / "nao-criado.git"),
                                    tmp_path / "log", _manchetes_do_log))
    assert resultado.desfecho == "bloqueada"
    assert "manchetes: sem acesso ao repositório privado" in resultado.nota
    assert "lago/liquidez.parquet" in _origem(app, "ls-tree", "-r", "--name-only", "main").splitlines()


def _curvas_ate(app: Path, ultima: str) -> None:
    destino = app / "docs" / "dados"
    destino.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fase": 0, "date": pd.bdate_range(end=ultima, periods=3), "Conservadora": 1.0}).to_parquet(
        destino / "curvas-ao-vivo.parquet", index=False)


def test_the_live_curves_are_rerun_and_committed_once_they_are_five_sessions_behind_the_lake(app):
    # DECISOES 188: the screen's backtest table is a live descriptive rerun; refreshed about weekly, not nightly (RAM)
    from scripts.manutencao import atualizar_curvas, git_em
    _checkout(app, 10)                                       # calendar 19/10/2026 .. 02/11/2026
    _curvas_ate(app, "2026-10-27")                           # 28, 29, 30/10, 2/11: 4 sessions behind
    rodadas = []

    def gerar() -> None:
        rodadas.append(1)
        _curvas_ate(app, "2026-11-02")
        (app / "docs" / "curvas-ao-vivo.txt").write_text("saída\n", encoding="utf-8")
    git = git_em(app)
    assert atualizar_curvas(app, git, gerar).startswith("curvas ao vivo: em dia") and rodadas == []
    _curvas_ate(app, "2026-10-26")                           # 5 sessions behind
    assert atualizar_curvas(app, git, gerar) == "curvas ao vivo: até 02/11/2026"
    assert rodadas == [1]
    assert git("log", "-1", "--format=%s") == "data: curvas ao vivo até 02/11/2026 (manutenção)"
    assert not git("status", "--porcelain", "--", "docs")


def test_a_run_with_the_live_curves_step_reruns_them_and_pushes_the_commit(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 10)

    def gerar() -> None:
        _curvas_ate(app, "2026-11-02")
        (app / "docs" / "curvas-ao-vivo.txt").write_text("saída\n", encoding="utf-8")
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2026, 11, 3, 22, 30), lambda: _saida(10),
                         gerar_curvas=gerar)
    assert resultado.desfecho == "ok" and "curvas ao vivo: até 02/11/2026" in resultado.nota
    assert "docs/dados/curvas-ao-vivo.parquet" in _origem(app, "ls-tree", "-r", "--name-only", "main").splitlines()


def _ordens_do_dia(data: str) -> pd.DataFrame:
    return pd.DataFrame({"data": [pd.Timestamp(data)], "carteira": ["Composto"], "ticker": ["PETR4"], "ordem": [100],
                         "preco": [30.0], "custo": [1.5]})


def test_the_simulator_step_appends_the_orders_due_commits_them_and_then_is_up_to_date(app):
    from scripts.manutencao import ARQUIVO_SIMULADOR, atualizar_simulador, git_em
    git = git_em(app)
    devidas = [_ordens_do_dia("2026-11-03"), pd.DataFrame()]
    assert atualizar_simulador(app, git, lambda _ordens: devidas.pop(0)) == "simulador: até 03/11/2026"
    assert git("log", "-1", "--format=%s") == "data: simulador até 03/11/2026 (manutenção)"
    assert git("show", "--name-only", "--format=", "HEAD").splitlines() == [ARQUIVO_SIMULADOR.as_posix()]
    vistas = []
    assert atualizar_simulador(app, git, lambda ordens: vistas.append(ordens) or devidas.pop(0)) == "simulador: em dia"
    assert vistas[0]["ticker"].tolist() == ["PETR4"]             # the next run sees the ledger it wrote


def test_the_options_step_appends_orders_and_marks_commits_both_and_then_is_up_to_date(app):
    from core.simulador_opcoes import COLUNAS, COLUNAS_MARCAS
    from scripts.manutencao import ARQUIVO_MARCAS_OPCOES, ARQUIVO_OPCOES, atualizar_opcoes, git_em
    git = git_em(app)
    ordem = pd.DataFrame([dict.fromkeys(COLUNAS, None) | {"data": pd.Timestamp("2026-11-06"), "ideia": "A",
                                                          "ticker": "PETRW300", "quantidade": 100, "preco": 0.5}])
    marca = pd.DataFrame([{"data": pd.Timestamp("2026-11-09"), "ticker": "PETRW300", "valor": 0.6, "vencida": False}])
    devidas = [(ordem, marca), (pd.DataFrame(columns=COLUNAS), pd.DataFrame(columns=COLUNAS_MARCAS))]
    assert atualizar_opcoes(app, git, lambda _livro, _marcas: devidas.pop(0)) == "opções: até 09/11/2026"
    assert sorted(git("show", "--name-only", "--format=", "HEAD").splitlines()) == sorted(
        [ARQUIVO_OPCOES.as_posix(), ARQUIVO_MARCAS_OPCOES.as_posix()])
    vistos = []
    assert atualizar_opcoes(app, git, lambda livro, marcas: vistos.append((livro, marcas)) or devidas.pop(0)) == (
        "opções: em dia")
    assert vistos[0][0]["ticker"].tolist() == ["PETRW300"] and vistos[0][1]["valor"].tolist() == [0.6]


def test_the_deep_options_step_writes_and_commits_its_own_two_files(app):
    from core.simulador_opcoes import COLUNAS
    from scripts.manutencao import ARQUIVOS_DEEP, ARQUIVO_OPCOES, atualizar_opcoes, git_em
    git = git_em(app)
    ordem = pd.DataFrame([dict.fromkeys(COLUNAS, None) | {"data": pd.Timestamp("2026-11-09"), "ideia": "A",
                                                          "ticker": "PETRW250", "quantidade": 100, "preco": 0.05}])
    marca = pd.DataFrame([{"data": pd.Timestamp("2026-11-10"), "ticker": "PETRW250", "valor": 0.04, "vencida": False}])
    assert atualizar_opcoes(app, git, lambda _livro, _marcas: (ordem, marca), ARQUIVOS_DEEP, "opções deep OTM") == (
        "opções deep OTM: até 10/11/2026")
    assert git("log", "-1", "--format=%s") == "data: conta de opções deep OTM até 10/11/2026 (manutenção)"
    assert sorted(git("show", "--name-only", "--format=", "HEAD").splitlines()) == sorted(
        caminho.as_posix() for caminho in ARQUIVOS_DEEP)
    assert not (app / ARQUIVO_OPCOES).exists()                              # the first account's ledger untouched


def test_the_simulator_step_emails_the_new_orders_and_a_failed_email_keeps_the_commit(app):
    # DECISOES 240: every buy or sell of the fictitious account goes to the user's email
    from scripts.manutencao import atualizar_simulador, git_em
    git = git_em(app)
    alertas = []
    assert atualizar_simulador(app, git, lambda _ordens: _ordens_do_dia("2026-11-03"),
                               alertar=alertas.append) == "simulador: até 03/11/2026; e-mail enviado"
    assert alertas[0]["ticker"].tolist() == ["PETR4"]
    assert atualizar_simulador(app, git, lambda _ordens: pd.DataFrame(), alertar=alertas.append) == "simulador: em dia"
    assert len(alertas) == 1

    def falha(_novas):
        raise OSError("sem rede")
    nota = atualizar_simulador(app, git, lambda _ordens: _ordens_do_dia("2026-11-04"), alertar=falha)
    assert nota == "simulador: até 04/11/2026; e-mail falhou: OSError: sem rede"
    assert git("log", "-1", "--format=%s") == "data: simulador até 04/11/2026 (manutenção)"


def test_the_deepseek_step_commits_its_folder_when_the_opinion_wrote_files(app):
    from scripts.manutencao import PASTA_DEEPSEEK, atualizar_deepseek, git_em
    git = git_em(app)

    def gerar() -> str:
        (app / PASTA_DEEPSEEK / "pareceres").mkdir(parents=True)
        (app / PASTA_DEEPSEEK / "carteira.csv").write_text("data,ticker,peso\n2026-11-04,PETR4,1.0\n", encoding="utf-8")
        (app / PASTA_DEEPSEEK / "pareceres" / "2026-11-03.json").write_text("{}", encoding="utf-8")
        return "DeepSeek: 1 de 15 favoráveis"
    assert atualizar_deepseek(app, git, gerar) == "DeepSeek: 1 de 15 favoráveis"
    assert git("log", "-1", "--format=%s") == "data: parecer do DeepSeek (manutenção)"
    assert sorted(git("show", "--name-only", "--format=", "HEAD").splitlines()) == [
        "deepseek/carteira.csv", "deepseek/pareceres/2026-11-03.json"]
    antes = git("rev-parse", "HEAD")
    assert atualizar_deepseek(app, git, lambda: "DeepSeek: em dia") == "DeepSeek: em dia"
    assert git("rev-parse", "HEAD") == antes


def test_the_simulator_step_with_nothing_due_commits_nothing(app):
    from scripts.manutencao import atualizar_simulador, git_em
    git = git_em(app)
    antes = git("rev-parse", "HEAD")
    assert atualizar_simulador(app, git, lambda _ordens: pd.DataFrame()) == "simulador: em dia"
    assert git("rev-parse", "HEAD") == antes


def test_a_ledger_a_failed_commit_left_behind_is_committed_on_the_next_run(app):
    from core.simulador import acrescentar_ordens
    from scripts.manutencao import ARQUIVO_SIMULADOR, atualizar_simulador, git_em
    acrescentar_ordens(app / ARQUIVO_SIMULADOR, _ordens_do_dia("2026-11-03"))
    git = git_em(app)
    assert atualizar_simulador(app, git, lambda _ordens: pd.DataFrame()) == "simulador: até 03/11/2026"
    assert not git("status", "--porcelain", "--", "simulador")


def test_a_run_with_the_simulator_step_pushes_its_ledger(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 10)
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2026, 11, 4, 10, 0), lambda: _saida(10),
                         simular=lambda _ordens: _ordens_do_dia("2026-11-03"))
    assert resultado.desfecho == "ok" and "simulador: até 03/11/2026" in resultado.nota
    assert "simulador/ordens.csv" in _origem(app, "ls-tree", "-r", "--name-only", "main").splitlines()


def test_the_simulator_reads_the_paper_records_the_price_files_and_buys_on_the_first_close(app, monkeypatch):
    from scripts import manutencao as m
    (app / "lago").mkdir()
    (app / "paper-v3").mkdir()
    papeis = ["AAAA3", "BBBB3", "CCCC3", "DDDD3", "EEEE3"]
    dias = pd.bdate_range("2026-11-03", periods=2)
    pd.DataFrame({"date": dias[:1], **dict.fromkeys(papeis, 10.0), "BOVA11": 100.0, "IVVB11": 100.0}).to_parquet(
        app / m.ARQUIVO_CALENDARIO, index=False)
    for nome in ("composto", "conservadora"):
        pd.DataFrame({"data": "2026-10-27", "ticker": papeis, "peso": 0.2, "preco": 9.0}).to_csv(
            app / "paper-v3" / f"{nome}.csv", index=False)
    monkeypatch.setattr("core.cdi_lago.daily_cdi", lambda _anos, _hoje: pd.Series(dtype=float))
    from core.simulador import ler_ordens
    novas = m.ordens_do_simulador(app, date(2026, 11, 4), ler_ordens(app / m.ARQUIVO_SIMULADOR))
    assert set(novas["carteira"]) == {"Composto", "Conservadora"}
    assert set(novas["data"]) == {dias[0]}
    assert set(novas["ticker"]) == set(papeis)
    assert (novas["custo"] > 0).all()                            # no snapshot: the 10 bps of a name outside it


def test_pendentes_sem_caminhos_nao_devolve_o_repositorio_inteiro():
    """git status with no path lists every dirty file; paper-v3's readings folder does not exist before its 1st reading,
    and on 30/10/2026 the upkeep tried to add and push the user's loose files."""
    from scripts.manutencao import pendentes

    def git(*_argumentos: str) -> str:
        return " M lago/precos_diarios.parquet\n?? Artigos_PO/TRIAGEM.md"
    assert pendentes(git, []) == []


def test_commitar_sem_caminhos_nao_toca_no_git():
    from scripts.manutencao import commitar

    def git(*argumentos: str) -> str:
        raise AssertionError(f"git called: {argumentos}")
    assert commitar(git, [], "nada") == []


def test_arquivo_novo_com_espaco_no_nome_volta_sem_aspas(app):
    from scripts.manutencao import git_em, pendentes
    (app / "um arquivo.txt").write_text("x", encoding="utf-8")
    assert pendentes(git_em(app), ["um arquivo.txt"]) == ["um arquivo.txt"]


def test_curvas_com_o_calendario_em_date_como_o_arquivo_publicado(app):
    from scripts.manutencao import ARQUIVO_CALENDARIO, atualizar_curvas, git_em
    _checkout(app, 10)
    calendario = pd.read_parquet(app / ARQUIVO_CALENDARIO)
    calendario["date"] = pd.to_datetime(calendario["date"]).dt.date             # pyarrow date32, as the lake writes it
    calendario.to_parquet(app / ARQUIVO_CALENDARIO, index=False)
    _curvas_ate(app, "2026-10-27")
    assert atualizar_curvas(app, git_em(app), lambda: None).startswith("curvas ao vivo: em dia")


def _registro_do_composto(app: Path, *datas: str) -> None:
    (app / "paper-v3").mkdir(exist_ok=True)
    pd.DataFrame({"data": [d for d in datas for _ in range(2)], "ticker": ["AAAA3", "BBBB3"] * len(datas),
                  "peso": 0.5, "preco": 9.0}).to_csv(app / "paper-v3" / "composto.csv", index=False)


def _cinco(data: pd.Timestamp) -> pd.Series:
    return pd.Series(0.2, index=["AAAA3.SA", "BBBB3.SA", "CCCC3.SA", "DDDD3.SA", "EEEE3.SA"])


def test_the_top5_step_records_the_composites_record_in_force_and_commits_it_once(app):
    # the user, 2026-11-06 (DECISOES 290): the record the simulator trades for the Top-5 account
    from core import top5
    from scripts.manutencao import ARQUIVO_TOP5, atualizar_top5, git_em
    _registro_do_composto(app, "2026-10-27")
    git = git_em(app)
    dias = []
    assert atualizar_top5(app, git, lambda data: dias.append(data) or _cinco(data)) == "top-5: registro de 27/10/2026"
    assert dias == [pd.Timestamp("2026-10-27")]
    registro = top5.ler(app / ARQUIVO_TOP5)
    assert set(registro["data"]) == {top5.INICIO} and len(registro) == 5
    assert not git("status", "--porcelain", "--", str(ARQUIVO_TOP5))            # committed
    antes = git("rev-parse", "HEAD")
    assert atualizar_top5(app, git, lambda data: pytest.fail("no new Composite record")) == "top-5: em dia"
    assert git("rev-parse", "HEAD") == antes


def test_the_top5_step_without_the_composites_record_does_nothing(app):
    from scripts.manutencao import atualizar_top5, git_em
    assert atualizar_top5(app, git_em(app), _cinco) == "top-5: sem o registro da Composite"


def test_a_run_with_the_top5_step_records_it_before_the_simulator_trades(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 10)
    _registro_do_composto(app, "2026-10-27")
    vistos = []
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2026, 11, 6, 22, 30), lambda: _saida(10),
                         simular=lambda ordens: vistos.append((app / "simulador" / "top5.csv").exists()) or
                         pd.DataFrame(), top5=_cinco)
    assert resultado.desfecho == "ok" and vistos == [True]
    assert resultado.nota.index("top-5: registro de 27/10/2026") < resultado.nota.index("simulador:")


def test_the_simulator_trades_the_top5_record_when_it_exists(app, monkeypatch):
    from scripts import manutencao as m
    (app / "lago").mkdir()
    (app / "paper-v3").mkdir()
    papeis = ["AAAA3", "BBBB3", "CCCC3", "DDDD3", "EEEE3"]
    dias = pd.bdate_range("2026-11-03", periods=4)
    pd.DataFrame({"date": dias, **dict.fromkeys(papeis, 10.0), "BOVA11": 100.0, "IVVB11": 100.0}).to_parquet(
        app / m.ARQUIVO_CALENDARIO, index=False)
    for nome in ("composto", "conservadora"):
        pd.DataFrame({"data": "2026-10-27", "ticker": papeis, "peso": 0.2, "preco": 9.0}).to_csv(
            app / "paper-v3" / f"{nome}.csv", index=False)
    from core import top5
    top5.acrescentar(app / m.ARQUIVO_TOP5, top5.registros_devidos(
        pd.read_csv(app / "paper-v3" / "composto.csv", parse_dates=["data"]), top5.vazio(), _cinco))
    monkeypatch.setattr("core.cdi_lago.daily_cdi", lambda _anos, _hoje: pd.Series(dtype=float))
    from core.simulador import ler_ordens
    novas = m.ordens_do_simulador(app, date(2026, 11, 6), ler_ordens(app / m.ARQUIVO_SIMULADOR))
    assert set(novas.loc[novas["carteira"] == "Top-5", "data"]) == {pd.Timestamp("2026-11-06")}
    assert set(novas.loc[novas["carteira"] == "Top-5", "ticker"]) == set(papeis)


def _doze_e_tres(data: pd.Timestamp) -> pd.Series:
    return pd.Series(1 / 15, index=[*(f"P{i:02d}3.SA" for i in range(12)), "MUTC34", "W1DC34", "ITLC34"])


def test_the_12_3_step_records_the_composites_record_in_force_and_commits_it_once(app):
    # the user, 2026-11-07 (DECISOES 299): the record the simulator trades for the 12/3 account
    from core import mista, top5
    from scripts.manutencao import ARQUIVO_MISTA, atualizar_mista, git_em
    _registro_do_composto(app, "2026-10-27")
    git = git_em(app)
    assert atualizar_mista(app, git, _doze_e_tres) == "12/3: registro de 27/10/2026"
    registro = top5.ler(app / ARQUIVO_MISTA)
    assert set(registro["data"]) == {mista.INICIO} and len(registro) == 15
    assert not git("status", "--porcelain", "--", str(ARQUIVO_MISTA))
    antes = git("rev-parse", "HEAD")
    assert atualizar_mista(app, git, lambda data: pytest.fail("no new Composite record")) == "12/3: em dia"
    assert git("rev-parse", "HEAD") == antes


def test_the_12_3_step_also_records_the_new_account_once_it_is_open(app):
    # the user, 2026-12-20 (DECISOES 415): its first record is written by hand; the step adds each later Composite record
    from core import mista, top5
    from scripts.manutencao import ARQUIVO_MISTA, ARQUIVO_MISTA_NOVA, atualizar_mista, git_em
    _registro_do_composto(app, "2026-10-27")
    git = git_em(app)
    atualizar_mista(app, git, _doze_e_tres)
    assert not (app / ARQUIVO_MISTA_NOVA).exists()
    aberta = top5.ler(app / ARQUIVO_MISTA).assign(data=mista.INICIO_NOVA)
    top5.acrescentar(app / ARQUIVO_MISTA_NOVA, aberta)
    _registro_do_composto(app, "2027-02-01")
    atualizar_mista(app, git, _doze_e_tres)
    nova = top5.ler(app / ARQUIVO_MISTA_NOVA)
    assert sorted(nova["data"].unique()) == [mista.INICIO_NOVA, pd.Timestamp("2027-02-01")]
    assert not git("status", "--porcelain", "--", str(ARQUIVO_MISTA_NOVA))


def test_a_run_with_the_12_3_step_records_it_before_the_simulator_trades(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 10)
    _registro_do_composto(app, "2026-10-27")
    vistos = []
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2026, 11, 9, 22, 30), lambda: _saida(10),
                         simular=lambda ordens: vistos.append((app / "simulador" / "mista_12_3.csv").exists()) or
                         pd.DataFrame(), mista=_doze_e_tres)
    assert resultado.desfecho == "ok" and vistos == [True]
    assert resultado.nota.index("12/3: registro de 27/10/2026") < resultado.nota.index("simulador:")


def _quinze(data: pd.Timestamp) -> pd.Series:
    return pd.Series(1 / 15, index=[f"P{i:02d}3.SA" for i in range(15)])


def test_the_fermionic_step_records_the_composites_record_in_force_and_commits_it_once(app):
    # the user, 2026-11-11 (DECISOES 348): the record the simulator trades for the "Fermiônica" account
    from core import fermionica_fantasma, top5
    from scripts.manutencao import ARQUIVO_FERMIONICA, atualizar_fermionica, git_em
    _registro_do_composto(app, "2026-10-27")
    git = git_em(app)
    assert atualizar_fermionica(app, git, _quinze) == "Fermiônica: registro de 27/10/2026"
    registro = top5.ler(app / ARQUIVO_FERMIONICA)
    assert set(registro["data"]) == {fermionica_fantasma.INICIO} and len(registro) == 15
    assert not git("status", "--porcelain", "--", str(ARQUIVO_FERMIONICA))
    antes = git("rev-parse", "HEAD")
    assert atualizar_fermionica(app, git, lambda data: pytest.fail("no new Composite record")) == "Fermiônica: em dia"
    assert git("rev-parse", "HEAD") == antes


def test_a_run_with_the_fermionic_step_records_it_before_the_simulator_trades(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 10)
    _registro_do_composto(app, "2026-10-27")
    vistos = []
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2026, 11, 12, 22, 30), lambda: _saida(10),
                         simular=lambda ordens: vistos.append((app / "simulador" / "fermionica.csv").exists()) or
                         pd.DataFrame(), fermionica=_quinze)
    assert resultado.desfecho == "ok" and vistos == [True]
    assert resultado.nota.index("Fermiônica: registro de 27/10/2026") < resultado.nota.index("simulador:")


def test_the_simulator_trades_the_fermionic_record_when_it_exists(app, monkeypatch):
    from core import fermionica_fantasma, top5
    from scripts import manutencao as m
    (app / "lago").mkdir()
    (app / "paper-v3").mkdir()
    papeis = [f"P{i:02d}3" for i in range(15)]
    dias = pd.bdate_range("2026-11-09", periods=4)
    pd.DataFrame({"date": dias, **dict.fromkeys(papeis, 10.0), "BOVA11": 100.0, "IVVB11": 100.0}).to_parquet(
        app / m.ARQUIVO_CALENDARIO, index=False)
    for nome in ("composto", "conservadora"):
        pd.DataFrame({"data": "2026-10-27", "ticker": papeis, "peso": 1 / 15, "preco": 9.0}).to_csv(
            app / "paper-v3" / f"{nome}.csv", index=False)
    top5.acrescentar(app / m.ARQUIVO_FERMIONICA, top5.registros_devidos(
        pd.read_csv(app / "paper-v3" / "composto.csv", parse_dates=["data"]), top5.vazio(), _quinze,
        fermionica_fantasma.INICIO))
    monkeypatch.setattr("core.cdi_lago.daily_cdi", lambda _anos, _hoje: pd.Series(dtype=float))
    from core.simulador import ler_ordens
    novas = m.ordens_do_simulador(app, date(2026, 11, 12), ler_ordens(app / m.ARQUIVO_SIMULADOR))
    assert set(novas.loc[novas["carteira"] == "Fermiônica", "data"]) == {fermionica_fantasma.INICIO}
    assert set(novas.loc[novas["carteira"] == "Fermiônica", "ticker"]) == set(papeis)


def _renyi2(data: pd.Timestamp) -> pd.Series:
    pesos = pd.Series(np.linspace(1.0, 2.0, 15), index=[f"P{i:02d}3.SA" for i in range(15)])
    return pesos / pesos.sum()


def test_the_renyi2_step_records_the_composites_record_in_force_and_commits_it_once(app):
    # the user, 2026-11-28 (DECISOES 398): the record the simulator trades for the "Rényi-2" account
    from core import renyi2_fantasma, top5
    from scripts.manutencao import ARQUIVO_RENYI2, atualizar_renyi2, git_em
    _registro_do_composto(app, "2026-10-27")
    git = git_em(app)
    assert atualizar_renyi2(app, git, _renyi2) == "Rényi-2: registro de 27/10/2026"
    registro = top5.ler(app / ARQUIVO_RENYI2)
    assert set(registro["data"]) == {renyi2_fantasma.INICIO} and len(registro) == 15
    assert registro["peso"].sum() == pytest.approx(1.0) and registro["peso"].nunique() == 15
    assert not git("status", "--porcelain", "--", str(ARQUIVO_RENYI2))
    antes = git("rev-parse", "HEAD")
    assert atualizar_renyi2(app, git, lambda data: pytest.fail("no new Composite record")) == "Rényi-2: em dia"
    assert git("rev-parse", "HEAD") == antes


def test_a_run_with_the_renyi2_step_records_it_before_the_simulator_trades(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 10)
    _registro_do_composto(app, "2026-10-27")
    vistos = []
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2026, 11, 30, 22, 30), lambda: _saida(10),
                         simular=lambda ordens: vistos.append((app / "simulador" / "renyi2.csv").exists()) or
                         pd.DataFrame(), renyi2=_renyi2)
    assert resultado.desfecho == "ok" and vistos == [True]
    assert resultado.nota.index("Rényi-2: registro de 27/10/2026") < resultado.nota.index("simulador:")


def test_the_simulator_trades_the_renyi2_record_when_it_exists(app, monkeypatch):
    from core import renyi2_fantasma, top5
    from scripts import manutencao as m
    (app / "lago").mkdir()
    (app / "paper-v3").mkdir()
    papeis = [f"P{i:02d}3" for i in range(15)]
    dias = pd.bdate_range("2026-11-27", periods=4)
    pd.DataFrame({"date": dias, **dict.fromkeys(papeis, 10.0), "BOVA11": 100.0, "IVVB11": 100.0}).to_parquet(
        app / m.ARQUIVO_CALENDARIO, index=False)
    for nome in ("composto", "conservadora"):
        pd.DataFrame({"data": "2026-10-27", "ticker": papeis, "peso": 1 / 15, "preco": 9.0}).to_csv(
            app / "paper-v3" / f"{nome}.csv", index=False)
    top5.acrescentar(app / m.ARQUIVO_RENYI2, top5.registros_devidos(
        pd.read_csv(app / "paper-v3" / "composto.csv", parse_dates=["data"]), top5.vazio(), _renyi2,
        renyi2_fantasma.INICIO))
    monkeypatch.setattr("core.cdi_lago.daily_cdi", lambda _anos, _hoje: pd.Series(dtype=float))
    from core.simulador import ler_ordens
    novas = m.ordens_do_simulador(app, date(2026, 11, 30), ler_ordens(app / m.ARQUIVO_SIMULADOR))
    assert set(novas.loc[novas["carteira"] == "Rényi-2", "data"]) == {renyi2_fantasma.INICIO}
    assert set(novas.loc[novas["carteira"] == "Rényi-2", "ticker"]) == set(papeis)


def test_a_run_updates_the_deep_options_account_right_after_the_first_one(app):
    from core.simulador_opcoes import COLUNAS, COLUNAS_MARCAS
    from scripts.manutencao import executar, git_em
    _checkout(app, 10)
    nada = (pd.DataFrame(columns=COLUNAS), pd.DataFrame(columns=COLUNAS_MARCAS))
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2026, 11, 9, 22, 30), lambda: _saida(10),
                         opcoes=lambda _livro, _marcas: nada, opcoes_deep=lambda _livro, _marcas: nada)
    assert resultado.desfecho == "ok"
    assert resultado.nota.index("opções: em dia") < resultado.nota.index("opções deep OTM: em dia")


def test_the_80_20_step_records_the_registration_day_and_commits_it_once(app):
    # the user, 2026-11-13 (spec 2026-11-13-composto-80-20-design): the record the "Composto 80/20" account trades
    from core import composto_80_20, top5
    from scripts.manutencao import ARQUIVO_COMPOSTO_80_20, atualizar_composto_80_20, git_em
    _registro_do_composto(app, "2026-10-27")
    git = git_em(app)
    hoje = pd.Timestamp("2026-11-13")
    assert atualizar_composto_80_20(app, git, hoje) == "Composto 80/20: registro de 13/11/2026"
    registro = top5.ler(app / ARQUIVO_COMPOSTO_80_20)
    assert set(registro["data"]) == {composto_80_20.INICIO} and registro["peso"].sum() == pytest.approx(1.0)
    assert registro.set_index("ticker")["peso"][composto_80_20.ETF] == pytest.approx(0.20)
    assert not git("status", "--porcelain", "--", str(ARQUIVO_COMPOSTO_80_20))
    antes = git("rev-parse", "HEAD")
    assert atualizar_composto_80_20(app, git, hoje) == "Composto 80/20: em dia"
    assert git("rev-parse", "HEAD") == antes


def test_a_run_with_the_80_20_step_records_it_before_the_simulator_trades(app):
    from scripts.manutencao import executar, git_em
    _checkout(app, 10)
    _registro_do_composto(app, "2026-10-27")
    vistos = []
    resultado = executar(app, git_em(app), app / "daily.lock", datetime(2026, 11, 13, 22, 30), lambda: _saida(10),
                         simular=lambda ordens: vistos.append((app / "simulador" / "composto_80_20.csv").exists()) or
                         pd.DataFrame(), composto_80_20=True)
    assert resultado.desfecho == "ok" and vistos == [True]
    assert resultado.nota.index("Composto 80/20: registro de 13/11/2026") < resultado.nota.index("simulador:")


def test_the_simulator_trades_the_80_20_record_when_it_exists(app, monkeypatch):
    from core import composto_80_20, top5
    from scripts import manutencao as m
    (app / "lago").mkdir()
    (app / "paper-v3").mkdir()
    papeis = [f"P{i:02d}3" for i in range(15)]
    dias = pd.bdate_range("2026-11-10", periods=4)
    pd.DataFrame({"date": dias, **dict.fromkeys(papeis, 10.0), "BITH11": 90.0, "BOVA11": 100.0, "IVVB11": 100.0}
                 ).to_parquet(app / m.ARQUIVO_CALENDARIO, index=False)
    for nome in ("composto", "conservadora"):
        pd.DataFrame({"data": "2026-10-27", "ticker": papeis, "peso": 1 / 15, "preco": 9.0}).to_csv(
            app / "paper-v3" / f"{nome}.csv", index=False)
    composto = pd.read_csv(app / "paper-v3" / "composto.csv", parse_dates=["data"])
    top5.acrescentar(app / m.ARQUIVO_COMPOSTO_80_20,
                     composto_80_20.registros_devidos(composto, composto_80_20.vazio(), pd.Timestamp("2026-11-13")))
    monkeypatch.setattr("core.cdi_lago.daily_cdi", lambda _anos, _hoje: pd.Series(dtype=float))
    from core.simulador import ler_ordens
    novas = m.ordens_do_simulador(app, date(2026, 11, 13), ler_ordens(app / m.ARQUIVO_SIMULADOR))
    contas = novas[novas["carteira"] == composto_80_20.CARTEIRA]
    assert set(contas["data"]) == {composto_80_20.INICIO} and set(contas["ticker"]) == {*papeis, "BITH11"}


def test_the_upkeep_also_waits_for_paper_v3():
    from scripts import manutencao
    assert "paper v3" in manutencao.ROTINAS_ANTES


def test_a_failed_query_of_the_running_tasks_counts_as_still_running_not_as_a_crash():
    from scripts import manutencao

    def falha(nomes):
        raise TimeoutError("powershell timed out")
    assert manutencao.rotinas_antes_rodando(falha) is True


def test_the_mt5_step_commits_exactly_the_value_and_fills_files_and_then_is_up_to_date(app):
    from scripts.manutencao import ARQUIVOS_MT5, atualizar_conta_mt5, git_em
    git = git_em(app)
    pasta = app / "paper-mt5"
    pasta.mkdir()
    (pasta / "patrimonio.csv").write_text("data,patrimonio\n2026-11-13,97719.38\n2026-11-16,96828.81\n",
                                          encoding="utf-8")
    (pasta / "fills.csv").write_text("name,symbol,side,volume,price,commission,time,order\n", encoding="utf-8")
    (pasta / "12-3").mkdir()                    # the 12/3's book, published next to the Composite's (2026-12-20)
    for nome in ("patrimonio.csv", "fills.csv", "alvos.csv"):
        (pasta / "12-3" / nome).write_text("data\n", encoding="utf-8")
    (pasta / "ordens.csv").write_text("fica local\n", encoding="utf-8")
    (pasta / "PARAR").write_text("", encoding="utf-8")
    assert atualizar_conta_mt5(app, git) == "conta MT5: até 16/11/2026"
    assert _rodar_git("-C", str(app), "log", "-1", "--format=%s") == "data: conta demo MT5 até 16/11/2026 (manutenção)"
    assert sorted(_rodar_git("-C", str(app), "show", "--name-only", "--format=", "HEAD").splitlines()) == \
        sorted(caminho.as_posix() for caminho in ARQUIVOS_MT5)
    assert atualizar_conta_mt5(app, git) == "conta MT5: em dia"


def test_the_mt5_step_without_the_folder_says_so(app):
    from scripts.manutencao import atualizar_conta_mt5, git_em
    assert atualizar_conta_mt5(app, git_em(app)) == "conta MT5: sem leitura ainda"


@pytest.mark.parametrize(("caminho", "ignorado"), [("paper-mt5/PARAR", True), ("paper-mt5/ordens.csv", True),
                                                    ("paper-mt5/alvos.csv", True), ("paper-mt5/execucoes.csv", True),
                                                    ("paper-mt5/patrimonio.csv", False), ("paper-mt5/fills.csv", False),
                                                    ("paper-mt5/12-3/ordens.csv", True), ("paper-mt5/12-3/PARAR", True),
                                                    ("paper-mt5/12-3/patrimonio.csv", False),
                                                    ("paper-mt5/12-3/fills.csv", False)])
def test_the_gitignore_publishes_only_the_mt5_value_and_fills(caminho, ignorado):
    feito = subprocess.run(["git", "-C", str(RAIZ), "check-ignore", "-q", "--no-index", caminho])
    assert (feito.returncode == 0) is ignorado
