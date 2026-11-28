"""
Freeze the follow-on offering events (``docs/superpowers/specs/2026-11-28-ofertas-acoes-design.md``) from the CVM
files downloaded on 28/11/2026, before stage A reads any return.

    ../Portfolio-Optimization/.venv/Scripts/python -X utf8 scripts/ofertas_congelar.py D:/cvm_ofertas/raw_2026-11-28 <issuer_roots.parquet>

Writes ``docs/dados/2026-11-28-ofertas/`` (eventos.parquet, issuer_roots.parquet, SHA256SUMS, LEIAME.md).
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from core.ofertas import eventos_de_ofertas  # noqa: E402

SAIDA = RAIZ / "docs" / "dados" / "2026-11-28-ofertas"
SETORES = RAIZ / "docs" / "dados" / "2026-10-22" / "sectors.parquet"
ESPERADOS = {"oferta_distribuicao.csv": "d27ae9651c33f8a355f109e14d79b731c0feb545d2a31d9bfc29abfa71026fa2",
             "oferta_resolucao_160.csv": "3c1f396058062041a77d8569cd0d25c5ca4fbcb27592dfa9007209377a1e0df2",
             "issuer_roots.parquet": "38e0f3a30475fea9759898fba58dbe46d21f1e5244788b4e7923b66dc6f9429f"}


def _sha256(arquivo: Path) -> str:
    return hashlib.sha256(arquivo.read_bytes()).hexdigest()


def main(argv: list[str]) -> int:
    bruto, raizes_arquivo = Path(argv[0]), Path(argv[1])
    arquivos = {"oferta_distribuicao.csv": bruto / "oferta_distribuicao.csv",
                "oferta_resolucao_160.csv": bruto / "oferta_resolucao_160.csv", "issuer_roots.parquet": raizes_arquivo}
    for nome, caminho in arquivos.items():
        if _sha256(caminho) != ESPERADOS[nome]:
            raise SystemExit(f"{nome}: sha256 differs from the pre-registration")
    distrib = pd.read_csv(arquivos["oferta_distribuicao.csv"], sep=";", encoding="latin1", dtype=str)
    r160 = pd.read_csv(arquivos["oferta_resolucao_160.csv"], sep=";", encoding="latin1", dtype=str)
    raizes = pd.read_parquet(raizes_arquivo).astype(str)
    emissores = pd.read_parquet(SETORES, columns=["issuer", "code_cvm"]).dropna().astype(str)
    eventos = eventos_de_ofertas(distrib, r160, raizes, emissores)
    SAIDA.mkdir(parents=True, exist_ok=True)
    eventos.to_parquet(SAIDA / "eventos.parquet", index=False)
    shutil.copyfile(raizes_arquivo, SAIDA / "issuer_roots.parquet")
    somas = {nome: _sha256(SAIDA / nome) for nome in ("eventos.parquet", "issuer_roots.parquet")}
    (SAIDA / "SHA256SUMS").write_text("".join(f"{valor} *{nome}\n" for nome, valor in somas.items()), encoding="utf-8",
                                      newline="\n")
    por_ano = eventos["informacao"].dt.year.value_counts().sort_index()
    (SAIDA / "LEIAME.md").write_text(
        "# Follow-on offering events (frozen 2026-11-28)\n\n"
        "Built by `scripts/ofertas_congelar.py` from the CVM open data (`dados.cvm.gov.br/dados/OFERTA/DISTRIB`) "
        "downloaded on 28/11/2026, with the rules of `docs/superpowers/specs/2026-11-28-ofertas-acoes-design.md`.\n\n"
        f"Inputs (sha256): {', '.join(f'{nome} {valor}' for nome, valor in ESPERADOS.items())}.\n\n"
        f"`eventos.parquet`: {len(eventos)} rows (issuer, informacao), {eventos['issuer'].nunique()} issuers, "
        f"{eventos['informacao'].min():%Y-%m-%d} to {eventos['informacao'].max():%Y-%m-%d}. Entries, the one-year "
        "listing rule and the 63-session de-duplication are applied at read time (`core.ofertas.com_entrada`).\n\n"
        "Rows by year of the information date: " + ", ".join(f"{ano} {n}" for ano, n in por_ano.items()) + ".\n",
        encoding="utf-8", newline="\n")
    print(f"{len(eventos)} events, {eventos['issuer'].nunique()} issuers; by year: {por_ano.to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
