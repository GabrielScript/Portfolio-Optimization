"""
qpo_teoremas.py - Arms built on the five QPO results of ``docs/teoremas-qpo-2026-11-28.md``
(``docs/superpowers/specs/2026-11-28-qpo-theorems-design.md``). Research only, except ``com_pesos_renyi2``: the
"Rényi-2" fictitious account's weights (``core.renyi2_fantasma``, DECISOES 398). No paper log or screen reads this.
NumPy and SciPy only.

- Theorem 2: for C = B B' + Psi (unit diagonal), log det C_S = sum_{i in S} log(1 - R_i^2) + log det(I + M_S).
  ``estrategia_campo_medio`` keeps the single-name term of the Fermiônica's F = 2 theta sum z + log det C_S at
  theta = 0.5 with one factor: the top 15 by z_i + log(1 - R_i^2).
- Theorem 3: the Rényi-2 entropy of rho(w) = sum w_i |c_i><c_i| is -log w'(C o C)w; ``renyi2_weights`` are the
  weights of least purity under the caps (a strictly convex quadratic program).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core.backtest import CarteiraRecusada, Estrategia
from core.diversidade import GroupCap, shrunk_correlation
from core.estimation import estimar_momentos
from core.fermionica import FULL_UNIVERSE, _room_under_caps
from core.qpo import candidates
from core.risco import LIMITES, Limites, checar_carteira
from core.sinais import NOMES, POR_SETOR, carteira_da_nota
from core.valor import NotaDoMes

R2_CEILING = 1.0 - 1e-9          # log(1 - R^2) stays finite

Correlation = Callable[[pd.DataFrame], np.ndarray]


def factor_log_det(cargas: np.ndarray, psi: np.ndarray, picks: Sequence[int]) -> tuple[float, float]:
    """Theorem 2's two terms of log det C_S for C = B B' + diag(psi): (sum log psi_S, log det(I_K + B_S' Psi_S^-1 B_S))."""
    picks = list(picks)
    b, p = np.asarray(cargas, dtype=float)[picks], np.asarray(psi, dtype=float)[picks]
    coletivo = np.linalg.slogdet(np.eye(b.shape[1]) + b.T @ (b / p[:, None]))[1]
    return float(np.log(p).sum()), float(coletivo)


def factor_r2(corr: np.ndarray) -> np.ndarray:
    """One-factor share of each name's variance: l1 v1_i^2 from C's top eigenpair (at most C_ii = 1, because
    C - l1 v1 v1' is positive semidefinite), clipped below 1."""
    valores, vetores = np.linalg.eigh(np.asarray(corr, dtype=float))
    return np.clip(valores[-1] * vetores[:, -1] ** 2, 0.0, R2_CEILING)


def mean_field_score(z: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """z_i + log(1 - R_i^2): the Fermiônica's single-name term at theta = 0.5 (2 theta = 1)."""
    return np.asarray(z, dtype=float) + np.log1p(-factor_r2(corr))


def _house_rules(pesos: pd.Series, setores: Mapping[str, str], treino: pd.DataFrame, limites: Limites) -> pd.Series:
    violacoes = checar_carteira(pesos, setores, estimar_momentos(treino[list(pesos.index)], shrink_mu=False).cov,
                                limites)
    if violacoes:
        raise CarteiraRecusada(violacoes)
    return pesos


def estrategia_campo_medio(nota: NotaDoMes, setores: Mapping[str, str], nomes: int = NOMES,
                           por_setor: int = POR_SETOR, limites: Limites = LIMITES,
                           correlation: Correlation = shrunk_correlation) -> Estrategia:
    """Equal weights on the top ``nomes`` by ``mean_field_score`` among the Fermiônica's candidates, under the caps of
    ``carteira_da_nota``; when the caps leave no choice, the Composite's portfolio. House rules as the Composite."""
    def _estrategia(treino: pd.DataFrame) -> pd.Series:
        mes = treino.index[-1].to_period("M").to_timestamp()
        score = nota(mes, list(treino.columns)).dropna()
        candidatos = candidates(score, setores, FULL_UNIVERSE)
        if not candidatos:
            raise ValueError(f"{treino.index[-1]:%Y-%m-%d}: no eligible name with a score")
        if _room_under_caps(candidatos, setores, por_setor) <= nomes:
            return _house_rules(carteira_da_nota(score, setores, nomes, por_setor), setores, treino, limites)
        valores = score[candidatos].to_numpy(dtype=float)
        desvio = valores.std()
        z = (valores - valores.mean()) / desvio if desvio > 0 else np.zeros(len(valores))
        ajustada = pd.Series(mean_field_score(z, correlation(treino[candidatos])), index=candidatos)
        return _house_rules(carteira_da_nota(ajustada, setores, nomes, por_setor), setores, treino, limites)
    return _estrategia


def renyi2_purity(corr: np.ndarray, pesos: np.ndarray) -> float:
    """tr rho(w)^2 = w'(C o C)w (Theorem 3)."""
    w = np.asarray(pesos, dtype=float)
    return float(w @ (np.asarray(corr, dtype=float) ** 2) @ w)


def renyi2_weights(corr: np.ndarray, teto: float, grupos: Sequence[GroupCap] = ()) -> np.ndarray:
    """The weights of least ``renyi2_purity`` with sum 1, 0 <= w_i <= ``teto`` and each group's sum within its cap:
    strictly convex, solved by SLSQP from equal weights. ValueError when the caps cannot sum to 1 or SLSQP fails."""
    hadamard = np.asarray(corr, dtype=float) ** 2
    k = len(hadamard)
    if k * teto < 1.0:
        raise ValueError(f"{k} names at most {teto:.0%} each cannot sum to 1")
    restricoes = [{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}]
    for posicoes, limite in grupos:
        indicador = np.zeros(k)
        indicador[list(posicoes)] = 1.0
        restricoes.append({"type": "ineq", "fun": lambda w, a=indicador, b=limite: b - a @ w,
                           "jac": lambda w, a=indicador: -a})
    solucao = minimize(lambda w: (w @ hadamard @ w, 2.0 * hadamard @ w), np.full(k, 1.0 / k), jac=True,
                       method="SLSQP", bounds=[(0.0, teto)] * k, constraints=restricoes,
                       options={"ftol": 1e-14, "maxiter": 1000})
    if not solucao.success:
        raise ValueError(f"Rényi-2 weights did not converge: {solucao.message}")
    pesos = np.clip(solucao.x, 0.0, teto)
    return pesos / pesos.sum()


def com_pesos_renyi2(estrategia: Estrategia, setores: Mapping[str, str], limites: Limites = LIMITES,
                     correlation: Correlation = shrunk_correlation) -> Estrategia:
    """``estrategia``'s names at ``renyi2_weights`` of their training-window correlation, inside the house's name and
    sector caps; the house rules."""
    def _estrategia(treino: pd.DataFrame) -> pd.Series:
        nomes = list(estrategia(treino).index)
        por_setor = pd.Series(range(len(nomes))).groupby([setores[papel] for papel in nomes]).apply(list)
        pesos = renyi2_weights(correlation(treino[nomes]), limites.peso_maximo_acao,
                               [(posicoes, limites.teto_setor) for posicoes in por_setor])
        return _house_rules(pd.Series(pesos, index=nomes), setores, treino, limites)
    return _estrategia
