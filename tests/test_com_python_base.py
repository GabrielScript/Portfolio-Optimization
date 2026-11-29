"""scripts/com_python_base.py: the daily tasks' launcher (base Python 3.12) must run them with the venv's pinned
packages, the ones the backtest was measured with (the 2026-11-29 review)."""

import os
import re
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
LANCADOR = RAIZ / "scripts" / "com_python_base.py"
PYTHON_BASE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python312" / "python.exe"
PANDAS_FIXADO = re.search(r"^pandas==(\S+)", (RAIZ / "requirements.txt").read_text(encoding="utf-8"), re.M)[1]


@pytest.mark.skipif(not PYTHON_BASE.exists(), reason="the daily tasks' base Python 3.12 is not installed here")
def test_a_script_run_by_the_launcher_imports_the_venvs_pandas(tmp_path: Path) -> None:
    sonda = tmp_path / "sonda.py"
    sonda.write_text("import pandas\nprint(pandas.__version__)\n", encoding="utf-8")
    saida = subprocess.run([str(PYTHON_BASE), "-X", "utf8", str(LANCADOR), str(sonda)],
                           capture_output=True, text=True, timeout=120, check=True)
    assert saida.stdout.strip() == PANDAS_FIXADO


def test_the_launcher_refuses_a_pandas_other_than_the_pinned_one(tmp_path: Path) -> None:
    from scripts.com_python_base import conferir_pandas
    requisitos = tmp_path / "requirements.txt"
    requisitos.write_text("numpy==2.5.4\npandas==3.0.6\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=r"2\.3\.3.*3\.0\.6"):
        conferir_pandas("2.3.3", requisitos)
