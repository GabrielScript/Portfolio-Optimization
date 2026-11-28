"""The five QPO results (docs/teoremas-qpo-2026-11-28.md) and the arms built on them
(docs/superpowers/specs/2026-11-28-qpo-theorems-design.md)."""

import numpy as np
import pandas as pd
import pytest


def _factor_model(n: int = 12, k: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A correlation matrix C = B B' + Psi with unit diagonal, K = ``k`` factors."""
    gerador = np.random.default_rng(seed)
    cargas = gerador.uniform(-0.45, 0.45, (n, k))
    psi = 1.0 - (cargas**2).sum(axis=1)
    return cargas @ cargas.T + np.diag(psi), cargas, psi


def test_theorem_2_the_log_det_is_the_single_name_sum_plus_the_factor_term():
    from core.qpo_teoremas import factor_log_det
    corr, cargas, psi = _factor_model()
    picks = [0, 3, 4, 7, 11]
    separavel, coletivo = factor_log_det(cargas, psi, picks)
    assert separavel == pytest.approx(np.log(psi[picks]).sum())
    assert separavel + coletivo == pytest.approx(np.linalg.slogdet(corr[np.ix_(picks, picks)])[1])
    assert 0.0 <= coletivo <= 3 * np.log(1.0 + np.trace(cargas[picks].T @ (cargas[picks] / psi[picks, None])) / 3)


def test_theorem_3_the_purity_of_the_eic_state_is_the_hadamard_square_quadratic_form():
    from core.qpo_teoremas import renyi2_purity
    corr, _, _ = _factor_model(n=6, seed=1)
    pesos = np.array([0.3, 0.1, 0.2, 0.15, 0.05, 0.2])
    valores, vetores = np.linalg.eigh(corr)
    raiz = (vetores * np.sqrt(valores)) @ vetores.T                    # columns: unit vectors with <c_i|c_j> = C_ij
    rho = sum(p * np.outer(raiz[:, i], raiz[:, i]) for i, p in enumerate(pesos))
    assert np.trace(rho) == pytest.approx(1.0)
    assert renyi2_purity(corr, pesos) == pytest.approx(np.trace(rho @ rho))
    assert np.linalg.eigvalsh(corr * corr).min() > 0                  # Schur: C o C is positive definite


def test_the_one_factor_r2_is_the_top_eigenpairs_share_and_never_reaches_one():
    from core.qpo_teoremas import factor_r2
    rho = np.array([0.9, 0.6, 0.3, 0.0])
    corr = np.outer(rho, rho)
    np.fill_diagonal(corr, 1.0)
    r2 = factor_r2(corr)
    valores, vetores = np.linalg.eigh(corr)
    assert r2 == pytest.approx(valores[-1] * vetores[:, -1] ** 2)
    assert (r2 < 1.0).all() and r2[0] > r2[1] > r2[2] > r2[3]


def test_renyi2_weights_are_equal_without_correlation_and_beat_every_feasible_point_under_the_caps():
    from core.qpo_teoremas import renyi2_purity, renyi2_weights
    assert renyi2_weights(np.eye(5), 0.3) == pytest.approx(np.full(5, 0.2))
    corr, _, _ = _factor_model(n=8, seed=2)
    grupos = [([0, 1, 2], 0.30)]
    pesos = renyi2_weights(corr, 0.20, grupos)
    assert pesos.sum() == pytest.approx(1.0) and pesos.max() <= 0.20 + 1e-9 and pesos[:3].sum() <= 0.30 + 1e-9
    gerador = np.random.default_rng(3)
    for _ in range(300):
        rivais = gerador.dirichlet(np.ones(8))
        if rivais.max() <= 0.20 and rivais[:3].sum() <= 0.30:
            assert renyi2_purity(corr, pesos) <= renyi2_purity(corr, rivais) + 1e-12


def _treino(colunas: list[str], fator: np.ndarray, pregoes: int = 400, seed: int = 4) -> pd.DataFrame:
    """Daily returns with loading ``fator`` on one common factor (unit total variance before scaling)."""
    gerador = np.random.default_rng(seed)
    comum = gerador.normal(size=(pregoes, 1))
    proprio = gerador.normal(size=(pregoes, len(colunas)))
    valores = 0.01 * (comum * fator + proprio * np.sqrt(1.0 - fator**2))
    return pd.DataFrame(valores, index=pd.bdate_range(end="2021-02-26", periods=pregoes), columns=colunas)


def test_the_mean_field_arm_swaps_a_highly_correlated_name_for_a_slightly_lower_scored_independent_one():
    from core.qpo_teoremas import estrategia_campo_medio
    nomes = [f"{letra * 4}3" for letra in "ABCDEFGH"]
    notas = dict(zip(nomes, [1.05, 1.9, 1.8, 1.7, 1.6, 1.5, 1.0, 0.0]))
    fator = np.array([0.95, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])          # AAAA3 is almost the market
    setores = dict(zip(nomes, ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]))
    nota = lambda mes, candidatos: pd.Series(notas).reindex(list(candidatos))      # noqa: E731
    pesos = estrategia_campo_medio(nota, setores, nomes=6, por_setor=1)(_treino(nomes, fator))
    # the plain ranking holds AAAA3 (1.05 > 1.0); its log(1 - R^2) hands the slot to GGGG3
    assert sorted(pesos.index) == ["BBBB3", "CCCC3", "DDDD3", "EEEE3", "FFFF3", "GGGG3"]
    assert pesos.to_numpy() == pytest.approx(np.full(6, 1 / 6))
