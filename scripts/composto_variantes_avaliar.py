"""
The one reading of three design choices of the Composite found in the code review
(``docs/superpowers/specs/2026-11-11-composite-variants-design.md``, committed before any number).

    ../Portfolio-Optimization/.venv/Scripts/python -X utf8 scripts/composto_variantes_avaliar.py > docs/composto-variantes-2026-11-11.txt
    ... scripts/composto_variantes_avaliar.py setor > docs/composto-sem-teto-2026-11-11.txt
    (``docs/superpowers/specs/2026-11-11-composite-sector-cap-design.md``: the Composite without the sector cap)
    ... scripts/composto_variantes_avaliar.py setor2 > docs/composto-2-por-setor-2026-11-18.txt
    (``docs/superpowers/specs/2026-11-18-composite-two-per-sector-design.md``: 2 a sector; the uncapped arm re-read)
    ... scripts/composto_variantes_avaliar.py todos > docs/composto-todos-setores-2026-11-28.txt
    (``docs/superpowers/specs/2026-11-28-composite-every-sector-design.md``: every sector, 2 a sector at most)
    ... scripts/composto_variantes_avaliar.py teoremas > docs/qpo-teoremas-2026-11-28.txt
    ... scripts/composto_variantes_avaliar.py qubo46c > docs/qubo46c-2026-11-28.txt
    ... scripts/composto_variantes_avaliar.py qubo56c > docs/qubo56c-2026-11-28.txt
    (``docs/superpowers/specs/2026-11-28-qubo56c-design.md``: attempt 56 with Theorem 4's alpha)
    (``docs/superpowers/specs/2026-11-28-qpo-theorems-design.md``: arms of docs/teoremas-qpo-2026-11-28.md)
    ... scripts/composto_variantes_avaliar.py pernas > docs/composto-pernas-2026-12-17.txt
    (``docs/superpowers/specs/2026-12-17-composite-leave-one-out-design.md``: the Composite without one leg at a time)

Per phase: the anchor (the Composite's replay is attempt 51's published curve), then the four arms next to the
Composite, the Conservadora, BOVA11 and the CDI.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import fermionica_fantasma, market_data  # noqa: E402
from core.backtest import Congelamento, Estrategia, ResultadoBacktest, walk_forward_dinamico  # noqa: E402
from core.composto import estrategia_por_nota  # noqa: E402
from core.composto_pernas import nota_sem  # noqa: E402
from core.composto_variantes import neutral_composite_score  # noqa: E402
from core.config import ConfigBacktest, taxa_anual_para_aritmetica  # noqa: E402
from core.crescimento_lucro import nota_de_crescimento  # noqa: E402
from core.fermionica import com_pesos_eic  # noqa: E402
from core.metrics import cagr, comparar_benchmark  # noqa: E402
from core.qpo_teoremas import com_pesos_renyi2, estrategia_campo_medio  # noqa: E402
from core.risco import LIMITES, Limites  # noqa: E402
from core.sinais import NOMES, POR_SETOR, carteira_da_nota, conservadora, estrategia_conservadora  # noqa: E402
from core.valor import NotaDoMes  # noqa: E402
from core.views import nota_media_dos_escores  # noqa: E402
from scripts import avaliar_conservadora, avaliar_robustez, avaliar_valor  # noqa: E402
from scripts.avaliar_robustez import FASES, _acoes, contar_tentativas, referencias  # noqa: E402
from scripts.avaliar_universo_dinamico import ANOS_DE_CDI, CFG_BT  # noqa: E402
from scripts.qpo_avaliar import CONSERVADORA, _year_table  # noqa: E402
from scripts.qpo_montar import FOLDER, LAST_SESSION, RUN_DATE  # noqa: E402
from scripts.qubo_universo_avaliar import PASTA_CVM, _value_score, with_retries  # noqa: E402
from scripts.xquad_avaliar import COMPOSITE, CURVAS_51, DSR_MIN, P_MIN, metricas  # noqa: E402

ANCHOR_TOL = 1e-9
MONTHLY, THREE_YEARS = 21, 756
EXTRA_COST = 0.002                 # 30 bps instead of 10 bps a side, per unit of annual turnover (approximation)
CURVES_FILE = CURVAS_51.parent / "composto-variantes-curvas-2026-11-11.parquet"


@dataclass(frozen=True)
class Contexto:
    """What an arm built by a function sees: the score, the sectors, the monthly panel, the daily CDI, the Selic."""
    nota: NotaDoMes
    setores: Mapping[str, str]
    mensal: object
    cdi: pd.Series
    selic: float
    componentes: tuple[NotaDoMes, NotaDoMes] | None = None      # (value, profit growth): family pernas only


@dataclass(frozen=True)
class Arm:
    cfg: ConfigBacktest
    neutral: bool = False
    por_setor: int = POR_SETOR
    cobrir_setores: bool = False
    construir: Callable[[Contexto], Estrategia] | None = None     # None: the Composite's rule with the fields above

    @property
    def limites(self) -> Limites:
        """The house limits; a research arm above 4 per sector lifts the 30% sector rule it is testing."""
        return LIMITES if self.por_setor <= POR_SETOR else replace(LIMITES, teto_setor=1.0)

    @property
    def offset(self) -> int:
        """Sessions cut from the start of the prices so that the first decision is attempt 51's."""
        return CFG_BT.janela_treino - self.cfg.janela_treino


ARMS = {"Composite-21": Arm(replace(CFG_BT, janela_teste=MONTHLY)),
        "Composite-3y": Arm(replace(CFG_BT, janela_treino=THREE_YEARS)),
        "Composite-neutral": Arm(CFG_BT, neutral=True),
        "Composite-all": Arm(replace(CFG_BT, janela_teste=MONTHLY, janela_treino=THREE_YEARS), neutral=True)}
SECTOR_ARMS = {"Composite-sem-teto": Arm(CFG_BT, por_setor=NOMES)}
# 2026-11-18 (docs/superpowers/specs/2026-11-18-composite-two-per-sector-design.md): 2 a sector, and 347's uncapped arm
# re-read on today's code
SECTOR2_ARMS = {"Composite-2-por-setor": Arm(CFG_BT, por_setor=2), "Composite-sem-teto": Arm(CFG_BT, por_setor=NOMES)}
# 2026-11-28 (docs/superpowers/specs/2026-11-28-composite-every-sector-design.md): every sector, 2 a sector at most, and
# 387's 2-per-sector arm re-read on the same table
EVERY_SECTOR_ARMS = {"Composite-todos-setores": Arm(CFG_BT, por_setor=2, cobrir_setores=True),
                     "Composite-2-por-setor": Arm(CFG_BT, por_setor=2)}
FAMILIES = {"variantes": (ARMS, CURVES_FILE),
            "setor": (SECTOR_ARMS, CURVAS_51.parent / "composto-sem-teto-curvas-2026-11-11.parquet"),
            "setor2": (SECTOR2_ARMS, CURVAS_51.parent / "composto-2-por-setor-curvas-2026-11-18.parquet"),
            "todos": (EVERY_SECTOR_ARMS, CURVAS_51.parent / "composto-todos-setores-curvas-2026-11-28.parquet")}
# re-read arms (347's uncapped, 387's 2-per-sector) are not new rows of the ledger


# 2026-11-28 (docs/superpowers/specs/2026-11-28-qpo-theorems-design.md): arms of docs/teoremas-qpo-2026-11-28.md
def _max_sharpe_46(ctx: Contexto, seletor, nota: NotaDoMes | None = None) -> Estrategia:
    """Attempt 46's post-processing: maximum Sharpe at the registration's Selic on the selected names; the score is
    the Conservadora's unless ``nota`` is given (attempt 56: the Composite's)."""
    from core.qpo import CFG_MAX_SHARPE, selection_then_max_sharpe
    cfg = replace(CFG_MAX_SHARPE, taxa_livre_risco=taxa_anual_para_aritmetica(ctx.selic))
    return selection_then_max_sharpe(seletor, ctx.mensal.retornos, ctx.mensal.proventos, ctx.setores, cfg, ctx.cdi,
                                     nota)


def _seletor_56(ctx: Contexto, escala: float):
    """Attempt 56's selection: the full-universe annealed QUBO with at most 4 picks a sector."""
    from core.qpo import K, qubo_selector
    from core.qubo_universo import FULL_UNIVERSE, SECTOR_CAP, anneal_solver
    return qubo_selector(ctx.setores, FULL_UNIVERSE, K, anneal_solver(ctx.setores, SECTOR_CAP, {}), {},
                         alpha_scale=escala)


def _pesos_iguais(ctx: Contexto, seletor) -> Estrategia:
    """The selector's picks of the Composite score at equal weights, house rules (the Composite's construction)."""
    from core.backtest import CarteiraRecusada
    from core.estimation import estimar_momentos
    from core.risco import LIMITES, checar_carteira

    def _estrategia(treino: pd.DataFrame) -> pd.Series:
        mes = treino.index[-1].to_period("M").to_timestamp()
        nomes = seletor(treino.index[-1], treino, ctx.nota(mes, list(treino.columns)).dropna())
        pesos = pd.Series(1.0 / len(nomes), index=nomes)
        violacoes = checar_carteira(pesos, ctx.setores, estimar_momentos(treino[nomes], shrink_mu=False).cov, LIMITES)
        if violacoes:
            raise CarteiraRecusada(violacoes)
        return pesos
    return _estrategia


def _qubo46c(ctx: Contexto) -> Estrategia:
    """Attempt 46 with the alpha scaled by sqrt(12) (Theorem 4); core.qubo_universo needs PySCIPOpt."""
    from core.qpo import IC_ANNUAL_SCALE, K, qubo_selector
    from core.qubo_universo import FULL_UNIVERSE, SECTOR_CAP, anneal_solver
    return _max_sharpe_46(ctx, qubo_selector(ctx.setores, FULL_UNIVERSE, K, anneal_solver(ctx.setores, SECTOR_CAP, {}),
                                             {}, alpha_scale=IC_ANNUAL_SCALE))


def _ic_scale() -> float:
    from core.qpo import IC_ANNUAL_SCALE
    return IC_ANNUAL_SCALE


def _top15_max_sharpe(ctx: Contexto) -> Estrategia:
    """QPO-2's control: the plain top 15 of the Conservadora under the caps, then attempt 46's post-processing."""
    return _max_sharpe_46(ctx, lambda data, treino, score: list(carteira_da_nota(score, ctx.setores, NOMES,
                                                                                 POR_SETOR).index))


THEOREM_ARMS = {
    "Fermiônica": Arm(CFG_BT, construir=lambda ctx: fermionica_fantasma.estrategia(ctx.nota, ctx.setores)),
    "Campo-medio-15": Arm(CFG_BT, construir=lambda ctx: estrategia_campo_medio(ctx.nota, ctx.setores)),
    "Composite-R2": Arm(CFG_BT, construir=lambda ctx: com_pesos_renyi2(estrategia_por_nota(ctx.nota, ctx.setores),
                                                                       ctx.setores)),
    "Campo-medio-15-R2": Arm(CFG_BT, construir=lambda ctx: com_pesos_renyi2(
        estrategia_campo_medio(ctx.nota, ctx.setores), ctx.setores)),
    "Composite-EIC": Arm(CFG_BT, construir=lambda ctx: com_pesos_eic(estrategia_por_nota(ctx.nota, ctx.setores),
                                                                     ctx.setores))}
QUBO_ARMS = {"QUBO-46c": Arm(CFG_BT, construir=_qubo46c), "Top15-Cons-MaxSharpe": Arm(CFG_BT, construir=_top15_max_sharpe)}
FAMILIES["teoremas"] = (THEOREM_ARMS, CURVAS_51.parent / "qpo-teoremas-curvas-2026-11-28.parquet")
FAMILIES["qubo46c"] = (QUBO_ARMS, CURVAS_51.parent / "qubo46c-curvas-2026-11-28.parquet")
# 2026-11-28 (docs/superpowers/specs/2026-11-28-qubo56c-design.md): attempt 56 with Theorem 4's alpha; QUBO-56 re-read
QUBO56_ARMS = {
    "QUBO-56": Arm(CFG_BT, construir=lambda ctx: _max_sharpe_46(ctx, _seletor_56(ctx, 1.0), ctx.nota)),
    "QUBO-56c": Arm(CFG_BT, construir=lambda ctx: _max_sharpe_46(ctx, _seletor_56(ctx, _ic_scale()), ctx.nota)),
    "QUBO-56c-EW": Arm(CFG_BT, construir=lambda ctx: _pesos_iguais(ctx, _seletor_56(ctx, _ic_scale())))}
FAMILIES["qubo56c"] = (QUBO56_ARMS, CURVAS_51.parent / "qubo56c-curvas-2026-11-28.parquet")
# the Fermiônica, Composite-EIC and Top15-Cons-MaxSharpe are re-reads or controls, not new rows of the ledger


# 2026-12-17 (docs/superpowers/specs/2026-12-17-composite-leave-one-out-design.md): the Composite without one leg
def _sem_perna(perna: str) -> Arm:
    def construir(ctx: Contexto) -> Estrategia:
        valor, crescimento = ctx.componentes
        return estrategia_por_nota(nota_sem(perna, ctx.mensal.retornos, ctx.mensal.proventos, valor, crescimento),
                                   ctx.setores)
    return Arm(CFG_BT, construir=construir)


LEG_OF_ARM = {"Composite-sem-baixa-vol": "baixa_vol", "Composite-sem-dividendos": "dividendos",
              "Composite-sem-momento": "momento", "Composite-sem-valor": "valor",
              "Composite-sem-crescimento": "crescimento"}
FAMILIES["pernas"] = ({nome: _sem_perna(perna) for nome, perna in LEG_OF_ARM.items()},
                      CURVAS_51.parent / "composto-pernas-curvas-2026-12-17.parquet")
NEW_ROWS = {"setor2": 1, "todos": 1, "teoremas": 3, "qubo46c": 1, "qubo56c": 2, "pernas": 5}
# DECISOES' running count (384, 387, 392, then run A; 404's pre-registered OPA arm); main's ledger lacks unmerged branches
RUNNING_N = {"setor2": 201, "todos": 202, "teoremas": 203, "qubo46c": 206, "qubo56c": 207, "pernas": 210}
# attempt 51's saved curve predates DECISOES 349 and 360: these families anchor on the replay's CAGR instead
BASELINE_CAGR = {familia: {0: 0.218, 21: 0.203, 42: 0.192} for familia in ("setor2", "todos", "teoremas", "qubo46c", "qubo56c")}
# DECISOES 405 (parent income and the Bradsaude reorganization) moved the replay to 21.77 / 19.99 / 19.27%
BASELINE_CAGR["pernas"] = {0: 0.218, 21: 0.200, 42: 0.193}
# a second anchor: a re-read arm whose CAGR is known on today's code (DECISOES 382)
SECOND_ANCHOR = {"teoremas": ("Fermiônica", {0: 0.231, 21: 0.203, 42: 0.206})}
BASELINE_TOL = 0.0015                            # the baseline is quoted to 0.1 point


def components(mensal) -> tuple[NotaDoMes, NotaDoMes]:
    """Attempt 51's value and profit-growth components, as ``scripts.qubo_universo_avaliar._value_score`` builds
    them."""
    avaliar_valor.PASTA_UNIVERSO = FOLDER
    balancos, _ = avaliar_valor.carregar_balancos(PASTA_CVM)
    return (nota_media_dos_escores(*avaliar_valor.notas(balancos, mensal).values()),
            nota_de_crescimento(balancos.fundamentos))


def neutral_score(mensal) -> NotaDoMes:
    """Attempt 51's three components (``scripts.qubo_universo_avaliar._value_score``) under the neutral fill."""
    return neutral_composite_score(
        lambda mes, candidatos: conservadora(mensal.retornos, mensal.proventos, mes, candidatos), *components(mensal))


def recording(estrategia: Estrategia, registro: dict, setores: Mapping[str, str] | None = None) -> Estrategia:
    """``estrategia`` keeping, per decision date, (number of eligible names, names held, sectors held, sectors with an
    eligible name); the sector counts are 0 without ``setores``."""
    setores = setores or {}

    def contar(papeis) -> int:
        return len({setores[papel] for papel in papeis if papel in setores})

    def _estrategia(treino: pd.DataFrame) -> pd.Series:
        pesos = estrategia(treino)
        registro[treino.index[-1]] = (treino.shape[1], frozenset(pesos.index), contar(pesos.index),
                                      contar(treino.columns))
        return pesos
    return _estrategia


def profile(registro: dict, do_composite: dict, resultado: ResultadoBacktest) -> dict[str, float]:
    comuns = [len(linha[1] & do_composite[data][1]) for data, linha in registro.items() if data in do_composite]
    giro = resultado.turnover_anual_medio
    linhas = list(registro.values())
    return {"turnover": giro, "refusals": float(len(resultado.recusas)), "decisions": float(len(registro)),
            "eligible": float(np.mean([linha[0] for linha in linhas])),
            "held": float(np.mean([len(linha[1]) for linha in linhas])),
            "held min": float(min(len(linha[1]) for linha in linhas)),
            "sectors held": float(np.mean([linha[2] for linha in linhas])),
            "sectors held min": float(min(linha[2] for linha in linhas)),
            "sectors eligible": float(np.mean([linha[3] for linha in linhas])),
            "changed": float(np.mean([linha[1] != do_composite[data][1] for data, linha in registro.items()
                                      if data in do_composite])),
            "shared": float(np.mean(comuns)) if comuns else float("nan"), "extra cost at 30 bps": EXTRA_COST * giro}


def main(argv: list[str]) -> int:
    familia = argv[0] if argv else "variantes"
    arms, curves_file = FAMILIES[familia]
    baseline = BASELINE_CAGR.get(familia)
    inicio = time.perf_counter()
    avaliar_robustez.PASTA_PRECOS = avaliar_robustez.PASTA_UNIVERSO = FOLDER
    dados = avaliar_robustez.carregar()
    mensal = avaliar_conservadora.carregar_mensal(FOLDER)
    notas = {False: _value_score(mensal, com_crescimento=True)[0], True: neutral_score(mensal)}
    componentes = components(mensal) if familia == "pernas" else None
    selic = market_data.obter_selic_meta(RUN_DATE)
    cdi = with_retries(lambda: market_data.baixar_cdi_diario(ANOS_DE_CDI, hoje=RUN_DATE))
    publicadas = pd.read_parquet(CURVAS_51)
    precos = dados.precos.loc[:LAST_SESSION]
    novas = NEW_ROWS.get(familia, len(arms))
    n = max(contar_tentativas(), RUNNING_N.get(familia, 0)) + novas
    print(f"DSR N {n} (with these {novas} new rows); arms {list(arms)}; data to {LAST_SESSION:%d/%m/%Y}")

    gate: dict[str, list[tuple[float, float]]] = {nome: [] for nome in arms}
    salvas = []
    for fase in FASES:
        def rodar(estrategia: Estrategia, nome: str, arm: Arm = Arm(CFG_BT)) -> ResultadoBacktest:
            return walk_forward_dinamico(_acoes(precos.iloc[fase + arm.offset:]), dados.universo, estrategia, arm.cfg,
                                         nome, Congelamento())

        do_composite: dict = {}
        replay = rodar(recording(estrategia_por_nota(notas[False], dados.setores), do_composite, dados.setores),
                       COMPOSITE)
        indice = replay.valores.index
        if baseline is not None:
            composite = replay.valores
            taxa = cagr(composite)                       # the house's 252-session annualization, as the baseline
            if not abs(taxa - baseline[fase]) <= BASELINE_TOL:
                raise SystemExit(f"phase {fase}: anchor failed, the Composite's replay CAGR {taxa:.2%} is not the "
                                 f"baseline {baseline[fase]:.1%}")
            ancora = f"Composite replay CAGR {taxa:.2%} (baseline {baseline[fase]:.1%})"
        else:
            composite = publicadas.loc[publicadas["fase"] == fase].set_index("date")["Composto"].reindex(indice)
            desvio = float((replay.valores / composite - 1.0).abs().max())
            if not desvio < ANCHOR_TOL:
                raise SystemExit(f"phase {fase}: anchor failed, the Composite's replay is {desvio:.2e} off its curve")
            ancora = f"Composite replay off by {desvio:.1e}"
        print(f"\n=== Phase {fase}: {indice[0]:%d/%m/%Y} to {indice[-1]:%d/%m/%Y}; anchor: {ancora} ===", flush=True)

        curvas, perfis, registros = {}, {COMPOSITE: profile(do_composite, do_composite, replay)}, {}
        contexto = Contexto(notas[False], dados.setores, mensal, cdi, selic.valor, componentes)
        for nome, arm in arms.items():
            registro: dict = {}
            estrategia = (arm.construir(replace(contexto, nota=notas[arm.neutral])) if arm.construir is not None else
                          estrategia_por_nota(notas[arm.neutral], dados.setores, por_setor=arm.por_setor,
                                              limites=arm.limites, cobrir_setores=arm.cobrir_setores))
            braco = rodar(recording(estrategia, registro, dados.setores), nome, arm)
            if not braco.valores.index.equals(indice):
                raise SystemExit(f"phase {fase}: {nome} does not share the Composite's dates")
            curvas[nome], perfis[nome], registros[nome] = braco.valores, profile(registro, do_composite, braco), registro
            segunda = SECOND_ANCHOR.get(familia)
            if segunda is not None and segunda[0] == nome:
                taxa = cagr(braco.valores)
                if not abs(taxa - segunda[1][fase]) <= BASELINE_TOL:
                    raise SystemExit(f"phase {fase}: second anchor failed, {nome}'s CAGR {taxa:.2%} is not "
                                     f"{segunda[1][fase]:.1%}")
                print(f"second anchor: {nome} CAGR {taxa:.2%} (known {segunda[1][fase]:.1%})", flush=True)
        if {"Campo-medio-15", "Fermiônica"} <= registros.keys():
            campo, fermi = registros["Campo-medio-15"], registros["Fermiônica"]
            comuns = [len(campo[data][1] & fermi[data][1]) for data in campo if data in fermi]
            print(f"Campo-medio-15 shares {np.mean(comuns):.2f} names with the Fermiônica on average", flush=True)
        curvas[COMPOSITE] = composite
        curvas[CONSERVADORA] = rodar(estrategia_conservadora(mensal.retornos, mensal.proventos, dados.setores),
                                     CONSERVADORA).valores
        curvas["BOVA11"] = referencias(precos.iloc[fase:], CFG_BT)["BOVA11"].valores.reindex(indice)
        rf = market_data.serie_rf_diaria(indice, cdi, selic.valor)
        curvas["CDI"] = pd.Series(np.cumprod(1.0 + rf.to_numpy()), index=indice)
        salvas.append(pd.DataFrame(curvas).assign(fase=fase).rename_axis("date").reset_index())
        tabela = metricas(curvas, rf, n)
        for nome in tabela.index:
            if nome != COMPOSITE:
                tabela.loc[nome, "beta vs Comp"] = comparar_benchmark(curvas[nome], curvas[COMPOSITE], rf).beta
            if nome != "BOVA11":
                tabela.loc[nome, "beta vs BOVA"] = comparar_benchmark(curvas[nome], curvas["BOVA11"], rf).beta
        print(tabela.to_string(float_format=lambda x: f"{x:.3f}"))
        print("Profile (turnover a year; eligible = names with the whole window per decision; shared = names in "
              "common with the Composite on its decision dates; extra cost = CAGR lost at 30 bps, approximate):")
        print(pd.DataFrame(perfis).T.to_string(float_format=lambda x: f"{x:.3f}"))
        print("Calendar years:")
        print(_year_table({k: v for k, v in curvas.items() if k != CONSERVADORA})
              .to_string(float_format=lambda x: f"{x:.1%}"))
        for nome in arms:
            gate[nome].append((float(tabela.loc[nome, "P[> Comp]"]), float(tabela.loc[nome, "DSR"])))
        print(f"(phase {fase} done in {time.perf_counter() - inicio:.0f} s)", flush=True)

    pd.concat(salvas).to_parquet(curves_file, index=False)
    print(f"\nCurves saved: {curves_file.name}")
    print(f"\nGate per arm (P[> Composite] >= {P_MIN} and DSR >= {DSR_MIN} in every phase):")
    for nome, leituras in gate.items():
        passa = all(p >= P_MIN and d >= DSR_MIN for p, d in leituras)
        print(f"  {nome}: {[(round(p, 3), round(d, 3)) for p, d in leituras]} -> "
              + ("CANDIDATE (forward fictitious account only)" if passa else "fails"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
