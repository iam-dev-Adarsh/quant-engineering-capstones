"""Four long-only weight schemes from a covariance matrix.

Each returns weights summing to one, non-negative, indexed like the input.
None of them sees anything but the covariance handed to it, which is what
makes the no-look-ahead test meaningful: if the covariance is built from past
days only, so are the weights.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

__all__ = [
    "PORTFOLIOS",
    "equal_weight",
    "minimum_variance",
    "risk_budget",
    "risk_contributions",
    "risk_parity",
    "weights_for",
]

PORTFOLIOS = ("equal_weight", "min_variance_sample", "min_variance_lw", "risk_parity")


def equal_weight(n: int) -> np.ndarray:
    """One over the number of assets."""
    if n <= 0:
        raise ValueError("n must be positive")
    return np.full(n, 1.0 / n)


def minimum_variance(cov: np.ndarray) -> np.ndarray:
    """Long-only global minimum variance portfolio.

    Solved as a quadratic programme rather than through the closed-form
    inverse, because the closed form regularly produces large negative weights
    on bonds that should be held long.
    """
    cov = np.asarray(cov, dtype="float64")
    n = cov.shape[0]
    if n == 1:
        return np.ones(1)

    def objective(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return 2.0 * cov @ w

    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)},)
    result = minimize(
        objective,
        equal_weight(n),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=constraints,
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if not result.success:
        raise ValueError(f"minimum variance failed: {result.message}")
    weights = np.clip(result.x, 0.0, None)
    return weights / weights.sum()


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Each asset contribution to portfolio volatility.

    The pieces sum to the portfolio volatility by Euler decomposition, so the
    share of risk is the contribution divided by that total.
    """
    weights = np.asarray(weights, dtype="float64")
    cov = np.asarray(cov, dtype="float64")
    variance = float(weights @ cov @ weights)
    if variance <= 0:
        raise ValueError("portfolio variance is not positive")
    return weights * (cov @ weights) / np.sqrt(variance)


def risk_budget(cov: np.ndarray, budgets: np.ndarray | None = None) -> np.ndarray:
    """Solve for the weights that give each asset its target share of risk.

    Uses the Spinu formulation, which is convex and needs no equality
    constraint: minimising 0.5 x cov x - sum(b * log x) over x > 0 gives
    weights proportional to x. Solving with a log objective and an equality
    constraint instead is how risk parity silently collapses to equal weight,
    because the objective is constant along the constraint and the optimiser
    has nothing to move.

    The problem is solved on the covariance matrix itself. Scaling to a
    correlation matrix is tempting for conditioning, but it answers a different
    question: dividing by the outer product of the volatilities is not a scalar
    multiple, so weights that equalise risk on one matrix do not equalise it on
    the other. On this data that difference reached 15.9 percentage points, so
    the check below would have failed every month.
    """
    cov = np.asarray(cov, dtype="float64")
    n = cov.shape[0]
    if budgets is None:
        budgets = np.full(n, 1.0 / n)
    budgets = np.asarray(budgets, dtype="float64")
    budgets = budgets / budgets.sum()

    def objective(x: np.ndarray) -> float:
        return float(0.5 * x @ cov @ x - budgets @ np.log(x))

    def gradient(x: np.ndarray) -> np.ndarray:
        return cov @ x - budgets / x

    # The result is judged by whether risk is actually equal, never by the
    # solver's status flag. L-BFGS-B reports failure when it cannot satisfy
    # ftol, and with ftol at 1e-15 that happens whenever the answer is already
    # optimal: the line search has nothing left to improve and returns
    # ABNORMAL. On Linux this rejected four assets whose starting point was
    # already the answer, while the weights were correct to machine precision.
    # A status flag is a statement about the search, not about the point.
    #
    # Starting points still matter for reaching the optimum at all. On quiet
    # 2009 bond windows an inverse-volatility start stalls, so both are tried.
    best = None
    best_gap = np.inf
    for start in (np.ones(n), 1.0 / np.sqrt(np.diag(cov))):
        result = minimize(
            objective,
            start,
            jac=gradient,
            method="L-BFGS-B",
            bounds=[(1e-12, None)] * n,
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 5000},
        )
        candidate = result.x
        if not np.all(np.isfinite(candidate)) or np.any(candidate <= 0.0):
            continue
        weights = candidate / candidate.sum()
        contributions = risk_contributions(weights, cov)
        shares = contributions / contributions.sum()
        gap = float(np.max(np.abs(shares - budgets)))
        if gap < best_gap:
            best, best_gap = weights, gap
        if best_gap <= 1e-9:
            break
    if best is None or best_gap > 1e-6:
        raise ValueError(f"risk parity did not equalise risk: gap {best_gap:.3e}")
    return best


def risk_parity(cov: np.ndarray) -> np.ndarray:
    """Equal risk contribution weights, long only."""
    return risk_budget(cov)


def weights_for(name: str, sample_cov: np.ndarray, lw_cov: np.ndarray) -> np.ndarray:
    """Dispatch by portfolio name."""
    n = np.asarray(sample_cov).shape[0]
    if name == "equal_weight":
        return equal_weight(n)
    if name == "min_variance_sample":
        return minimum_variance(sample_cov)
    if name == "min_variance_lw":
        return minimum_variance(lw_cov)
    if name == "risk_parity":
        return risk_parity(sample_cov)
    raise ValueError(f"unknown portfolio {name!r}")