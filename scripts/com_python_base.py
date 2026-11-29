"""Runs an app script with the base Python 3.12 and the app venv's packages, the workaround of the lake's
``%LOCALAPPDATA%/b3lake/run_base.py`` (2026-11-03): since about 2026-11-02 the venv's python.exe/pythonw.exe are
denied file writes outside the project folders, while the base interpreter is not.

The venv's packages go ahead of the base install's: the base has its own pandas (2.3.3), whose ``pct_change()`` fills
gaps, so a task would decide with another rule than the backtest measured (the 2026-11-29 review).

Usage (Windows task): <Python312>/pythonw.exe -X utf8 scripts/com_python_base.py scripts/rodar_paper.py sentinela
"""

import os
import re
import runpy
import site
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PACOTES = RAIZ / ".venv" / "Lib" / "site-packages"


def venv_na_frente(pacotes: Path) -> None:
    """``pacotes`` (and what its .pth files add) at the front of ``sys.path``, ahead of the base site-packages."""
    antes = list(sys.path)
    site.addsitedir(str(pacotes))
    sys.path[:] = [caminho for caminho in sys.path if caminho not in antes] + antes


def conferir_pandas(carregada: str, requisitos: Path) -> None:
    """``SystemExit`` unless ``carregada`` is the pandas pinned in ``requisitos``: a task that runs on another pandas
    decides with another rule than the one measured, so it does not run at all."""
    fixada = re.search(r"^pandas==(\S+)", requisitos.read_text(encoding="utf-8"), re.M)[1]
    if carregada != fixada:
        raise SystemExit(f"pandas {carregada} loaded, {fixada} pinned in {requisitos.name}: the task would not run "
                         f"the rule the backtest measured ({PACOTES} missing or broken?)")


def main() -> None:
    venv_na_frente(PACOTES)
    import pandas
    conferir_pandas(pandas.__version__, RAIZ / "requirements.txt")
    # the children (the upkeep's carteira_deepseek.py, readings, live curves) run sys.executable, this base interpreter:
    # they get the venv's packages and the project root ahead of the base site-packages (DECISOES 286)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(PACOTES), str(RAIZ), *filter(None, [os.environ.get("PYTHONPATH")])])
    os.chdir(RAIZ)
    sys.path.insert(0, str(RAIZ))
    script = sys.argv[1]
    sys.argv = [script, *sys.argv[2:]]
    runpy.run_path(str(RAIZ / script), run_name="__main__")


if __name__ == "__main__":
    main()
