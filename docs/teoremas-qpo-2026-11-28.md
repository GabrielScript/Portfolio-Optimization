# Five results on our quantum and quantum-inspired arms (2026-11-28)

Written for the user's goal of 28/11 ("novas abordagens e provas de teoremas matemáticos em Quantum Finance
Portfolio Optimization ... verifique os nossos braços"). Each result is proved here and checked numerically in
`tests/test_qpo_teoremas.py`. Notation: n candidates, C their return correlation (positive definite, unit diagonal),
S a set of k names, C_S its k x k block, z the cross-sectional z-score of the Composite score, w portfolio weights.

## Theorem 1 - the Fermiônica is the MAP of a k-DPP

The Fermiônica (`core.fermionica`, DECISOES 343-348) picks argmax over |S| = k of F_theta(S) = 2 theta sum_{i in S}
z_i + log det C_S. Let q_i = e^{theta z_i} and L = diag(q) C diag(q). Then det L_S = (prod_{i in S} q_i)^2 det C_S,
so log det L_S = F_theta(S): the Fermiônica is the most likely set of the k-DPP P(S) proportional to det L_S, with
quality q and similarity C (Kulesza and Taskar, 2012). Proof: L_S = diag(q_S) C_S diag(q_S) and the determinant is
multiplicative. QED.

## Theorem 2 - the determinant splits into a single-name tilt and a factor-spreading term

Let C = B B' + Psi with B in R^{n x K} (row b_i) and Psi = diag(psi), psi_i > 0. For every set S,

    log det C_S = sum_{i in S} log psi_i + log det( I_K + sum_{i in S} b_i b_i' / psi_i ).

Because C has a unit diagonal, psi_i = 1 - |b_i|^2 = 1 - R_i^2, R_i^2 the share of name i's variance the K factors
explain. Hence

    F_theta(S) = sum_{i in S} [ 2 theta z_i + log(1 - R_i^2) ]  +  Gamma(S),   Gamma(S) = log det(I_K + M_S),
    M_S = sum_{i in S} g_i,  g_i = b_i b_i' / psi_i (positive semidefinite).

Proof. C_S = Psi_S^{1/2} (I_k + U U') Psi_S^{1/2} with U = Psi_S^{-1/2} B_S (k x K). By Sylvester's determinant
identity det(I_k + U U') = det(I_K + U'U), and U'U = sum_{i in S} b_i b_i' / psi_i. Take logarithms. QED.

Corollaries.
- (a) Gamma is monotone (adding a positive semidefinite g_i cannot lower log det) and 0 <= Gamma(S) <= K log(1 +
  tr(M_S) / K), with equality on the right only when M_S is a multiple of I_K (concavity of log on the eigenvalues
  of M_S, AM-GM). Gamma rewards a set whose factor exposures are spread evenly over the factors.
- (b) One factor (K = 1, b_i = rho_i, the name's correlation with the factor): with g_i = rho_i^2 / (1 - rho_i^2)
  and G_S = sum_{j in S} g_j, adding name i to S changes F by 2 theta z_i + log(1 - rho_i^2) + log(1 + g_i / (1 +
  G_S)). The first-order sensitivity to rho_i^2 is -1/(1 - rho_i^2) from the single-name term and at most
  1 / ((1 + G_S)(1 - rho_i^2)^2) from Gamma: their ratio is 1 / ((1 + G_S)(1 - rho_i^2)). At rho = 0.5 and 15 names
  (G_S ~ 5) the collective term returns 22% of the single-name penalty.

Reading: to first order the Fermiônica is the Composite score plus a "betting against correlation" penalty
log(1 - R_i^2) on each name. This is the formal version of the 17/11 review's measurement (Fermiônica beta against
the Composite -0.03, t -5/-6; factor alpha t < 2): its lead is a low-correlation tilt, not diversification magic.

## Theorem 3 - the Rényi-2 entropy of the EIC state is a convex quadratic program

`core.diversidade.state_entropy` uses rho(w) = sum_i w_i |c_i><c_i| with unit vectors <c_i|c_j> = C_ij (the columns
of C^{1/2}) and w on the simplex. Then

    tr rho(w)^2 = w' (C o C) w,   so   S_2(rho(w)) = -log w' (C o C) w,

C o C the elementwise (Hadamard) square. C o C is positive definite (Schur product theorem: the Hadamard product of
a positive definite and a positive semidefinite matrix with positive diagonal is positive definite), so the weights
of largest S_2 over the capped simplex are the unique solution of a strictly convex quadratic program.
1 / w'(C o C) w is an effective number of bets (1 / sum w_i^2 at C = I, 1 for identical names), and S_2 <= S (the
von Neumann entropy the EIC weights maximize; Rényi entropies do not increase with the order).

Proof. rho^2 = sum_{i,j} w_i w_j |c_i><c_i|c_j><c_j|, so tr rho^2 = sum_{i,j} w_i w_j <c_i|c_j> <c_j|c_i> =
sum_{i,j} w_i w_j C_ij^2. QED.

## Theorem 4 - the QUBO's Grinold-Kahn alpha is too small under every decay profile (review finding QPO-1)

`core.qpo.qubo_alphas` sets alpha_i = IC0 sigma_i z_i with IC0 = 0.059, the Conservadora's monthly rank IC, and
sigma_i the annualized volatility of `estimar_momentos` (daily x 252). Under the fundamental law's linear-Gaussian
model, E[r_i^(1m) | z] = IC sigma_i^(1m) z_i with sigma^(1m) = sigma / sqrt(12) (iid months). A portfolio held h
months and rebalanced every h months earns per year (12 / h) times the alpha of its h-month holding. If the IC holds
in each of the h months, the annual alpha is 12 IC sigma^(1m) z = sqrt(12) IC sigma z; if it lasts one month only,
it is (12 / h) IC sigma^(1m) z = (sqrt(12) / h) IC sigma z. For the Composite's h = 3 the correct factor lies in
[sqrt(12) / 3, sqrt(12)] = [1.155, 3.464]; the code uses 1, below the whole range. QED. With lambda = 1 against
the annual Sigma, the QUBO is therefore mostly a variance minimizer (the review: 150 of 198 picks change).

## Theorem 5 - why the volatility target raises Sharpe and not return

Let excess returns be r_t = mu + sigma_t e_t with a constant conditional mean mu, sigma_t known at t - 1,
E[e_t | F_{t-1}] = 0 and Var(e_t | F_{t-1}) = 1. The managed position w_t = c / sigma_t^2 has Sharpe mu sqrt(E[sigma_t^-2]), the
buy-and-hold Sharpe is mu / sqrt(E[sigma_t^2]), and the first is at least the second, with equality only when
sigma_t is constant. Proof: E[w_t r_t] = c mu E[sigma^-2] and E[w_t^2 sigma_t^2] = c^2 E[sigma^-2], so the managed
Sharpe is mu sqrt(E[sigma^-2]); Jensen on the convex 1/x gives E[sigma^-2] >= 1 / E[sigma^2]. QED. The theorem is
about Sharpe at any scale c; without leverage (w_t <= 1) the managed book holds less stock on average, so its CAGR
falls unless the timing gain exceeds the lost equity premium. That is the vol-target reading (DECISOES, branch
`feat/vol-target-motor`): Sharpe over the CDI 0.57 -> 0.62, maximum drawdown -40% -> -20%, CAGR -0.2 to -0.8 point.

## Proposition 6 - what the house gate asks of any challenger

`core.robustez.psr_da_diferenca` is the probabilistic Sharpe ratio of the daily difference of the two curves against
0. To first order (the skew and kurtosis terms vanish as the daily Sharpe goes to 0) it is Phi(IR sqrt(T)), IR the
annualized information ratio against the Composite and T years. On 09/02/2010-16/10/2026 (T = 16.7), P >= 0.95 needs
IR >= 1.645 / sqrt(16.7) = 0.40 in every phase. Read back from their P, the best rows so far have IR = Phi^-1(P) /
sqrt(T): Composite-EIC (P 0.91 / 0.72 / 0.85) 0.33 / 0.14 / 0.25, the Fermiônica (P 0.85 / 0.45 / 0.85) 0.25 /
-0.03 / 0.25. A challenger needs about +1.6 points a year at 4% tracking error, or +0.6 at 1.5%, in each phase.
