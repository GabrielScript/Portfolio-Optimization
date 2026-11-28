"""
Stage A of the follow-on offering reading (``docs/superpowers/specs/2026-11-28-ofertas-acoes-design.md``, committed
before any return-based number): the one-year abnormal return after an offering, read once.

    ../Portfolio-Optimization/.venv/Scripts/python -X utf8 scripts/ofertas_etapa_a.py > docs/ofertas-etapa-a-2026-11-28.txt

Frozen prices and universe of ``docs/dados/2026-10-22``, frozen events of ``docs/dados/2026-11-28-ofertas``. No network.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from core.ofertas import JANELA, carteira_mensal, com_entrada, retornos_anormais, t_newey_west  # noqa: E402
from scripts import avaliar_robustez  # noqa: E402
from scripts.qpo_montar import FOLDER, LAST_SESSION  # noqa: E402

EVENTOS = RAIZ / "docs" / "dados" / "2026-11-28-ofertas" / "eventos.parquet"
PRIMEIRA = pd.Timestamp("2006-01-02")
LAGS = 12
GATE_MEAN, GATE_T = -0.03, -2.0
SUBPERIODOS = {"2006-2012": ("2006-01-01", "2012-12-31"), "2013-2019": ("2013-01-01", "2019-12-31"),
               "2020-2026": ("2020-01-01", "2026-12-31")}


def _resumo(anormais: pd.DataFrame) -> dict[str, float]:
    mensal = carteira_mensal(anormais)
    return {"events": float(len(anormais)), "months": float(len(mensal)), "mean (monthly portfolio)": mensal.mean(),
            "NW t": t_newey_west(mensal, LAGS) if len(mensal) > LAGS + 1 else float("nan"),
            "median event": anormais["anormal"].median(), "share negative": float((anormais["anormal"] < 0).mean())}


def main() -> int:
    inicio = time.perf_counter()
    avaliar_robustez.PASTA_PRECOS = avaliar_robustez.PASTA_UNIVERSO = FOLDER
    dados = avaliar_robustez.carregar()
    precos = dados.precos.loc[:LAST_SESSION]
    eventos = pd.read_parquet(EVENTOS)
    print(f"Files (sha256): {dados.sha256}; events file {EVENTOS.name}: {len(eventos)} rows; prices "
          f"{precos.index[0]:%d/%m/%Y} to {precos.index[-1]:%d/%m/%Y}")
    entradas = com_entrada(eventos, precos)
    entradas = entradas[entradas["entrada"] >= PRIMEIRA]
    print(f"kept with an entry from {PRIMEIRA:%d/%m/%Y} (one-year listing, one deal per 63 sessions): {len(entradas)}")
    tabelas = {}
    for janela in (JANELA, 63):
        anormais = retornos_anormais(entradas, precos, dados.universo, janela=janela)
        linhas = {f"all ({janela} sessions)": _resumo(anormais)}
        if janela == JANELA:
            para_portao = linhas[f"all ({janela} sessions)"]
            for rotulo, (de, ate) in SUBPERIODOS.items():
                trecho = anormais[(anormais["entrada"] >= de) & (anormais["entrada"] <= ate)]
                if len(trecho):
                    linhas[f"{rotulo} ({janela})"] = _resumo(trecho)
        tabelas[janela] = pd.DataFrame(linhas).T
    print(pd.concat(tabelas.values()).to_string(float_format=lambda x: f"{x:.4f}"))
    passou = para_portao["mean (monthly portfolio)"] <= GATE_MEAN and para_portao["NW t"] <= GATE_T
    print(f"gate (mean <= {GATE_MEAN:.1%} and NW t <= {GATE_T}, {LAGS} lags, {JANELA} sessions): "
          f"{'PASSED' if passou else 'not passed'}")
    print(f"(total {time.perf_counter() - inicio:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
