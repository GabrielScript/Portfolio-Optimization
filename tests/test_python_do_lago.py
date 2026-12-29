"""The lake command the paper routines run on their due days (DECISOES 285): the lake's base-Python runner when it
exists (the venv's python.exe cannot write outside the project since 2026-11-02), else the venv's python as before."""


def test_with_the_base_runner_the_lake_command_goes_through_it(tmp_path):
    from core.python_do_lago import comando_do_lago
    local, roaming = tmp_path / "local", tmp_path / "roaming"
    runner = local / "b3lake" / "run_base.py"
    python = roaming / "uv" / "python" / "cpython-3.14-windows-x86_64-none" / "python.exe"
    for arquivo in (runner, python):
        arquivo.parent.mkdir(parents=True)
        arquivo.write_text("")
    assert comando_do_lago(tmp_path / "lago", "universe", local=local, roaming=roaming) == [
        str(python), "-E", str(runner), "b3lake.cli", "universe"]


def test_without_the_runner_it_falls_back_to_the_lakes_venv_python(tmp_path):
    from core.python_do_lago import comando_do_lago
    assert comando_do_lago(tmp_path, "fundamentals", local=tmp_path / "x", roaming=tmp_path / "y") == [
        str(tmp_path / ".venv" / "Scripts" / "python.exe"), "-E", "-m", "b3lake.cli", "fundamentals"]


def test_the_lake_command_does_not_import_the_apps_packages(tmp_path):
    """The tasks' launcher exports the app's Python 3.12 packages in PYTHONPATH; the lake's Python 3.14 loaded the
    app's lxml from there and died on import, every upkeep since 2026-12-01 (DECISOES 421)."""
    import os
    import subprocess
    import sys

    from core.python_do_lago import PYTHON_DO_UV, RUNNER, comando_do_lago
    local, roaming, pacotes_do_app = tmp_path / "local", tmp_path / "roaming", tmp_path / "app"
    for arquivo in (local / RUNNER, roaming / PYTHON_DO_UV):
        arquivo.parent.mkdir(parents=True)
    (roaming / PYTHON_DO_UV).write_text("")
    (local / RUNNER).write_text("import importlib.util\nprint(importlib.util.find_spec('pacote_do_app') is not None)\n")
    pacotes_do_app.mkdir()
    (pacotes_do_app / "pacote_do_app.py").write_text("")
    _, *argumentos = comando_do_lago(tmp_path, "universe", local=local, roaming=roaming)
    feita = subprocess.run([sys.executable, *argumentos], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONPATH": str(pacotes_do_app)})
    assert feita.stdout.strip() == "False"
