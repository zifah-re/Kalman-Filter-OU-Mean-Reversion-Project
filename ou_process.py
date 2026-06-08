import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
import pandas as pd
import os

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def ou_log_likelihood(params: np.ndarray, X: np.ndarray, dt: float) -> float:
    theta, mu, sigma = params

    if theta <= 1e-8 or sigma <= 1e-8:
        return 1e10

    e_dt  = np.exp(-theta * dt)
    e_2dt = np.exp(-2.0 * theta * dt)

    cond_mean = X[:-1] * e_dt + mu * (1.0 - e_dt)
    cond_var  = (sigma ** 2 / (2.0 * theta)) * (1.0 - e_2dt)

    if cond_var <= 0:
        return 1e10

    log_liks = norm.logpdf(X[1:], loc=cond_mean, scale=np.sqrt(cond_var))
    return -np.sum(log_liks)


def fit_ou_mle(
    spread: np.ndarray,
    dt: float = 1.0 / (252.0 * 6.5),
    n_restarts: int = 5,
) -> dict:
    X = spread[~np.isnan(spread)]
    X = X[np.abs(X) > 1e-12]

    if len(X) < 30:
        raise ValueError(f"Too few valid spread observations ({len(X)}) to fit OU model.")

    best_result = None
    best_nll    = np.inf
    rng = np.random.default_rng(seed=17)

    for _ in range(n_restarts):
        theta0 = rng.uniform(0.5, 10.0)
        mu0    = np.mean(X) + rng.normal(0.0, np.std(X) * 0.1)
        sigma0 = np.std(X) * rng.uniform(0.3, 3.0)

        try:
            res = minimize(
                ou_log_likelihood,
                x0      = [theta0, mu0, sigma0],
                args    = (X, dt),
                method  = "L-BFGS-B",
                bounds  = [(1e-8, None), (None, None), (1e-8, None)],
                options = {"maxiter": 3000, "ftol": 1e-14, "gtol": 1e-10},
            )
            if res.success and np.isfinite(res.fun) and res.fun < best_nll:
                best_nll    = res.fun
                best_result = res
        except Exception:
            continue

    if best_result is None:
        raise RuntimeError("OU MLE failed to converge across all restarts.")

    theta, mu, sigma = best_result.x

    sigma_eq = sigma / np.sqrt(2.0 * theta)
    hours_per_year  = 252.0 * 6.5
    half_life_hours = (np.log(2.0) / theta) * hours_per_year
    half_life_days  = half_life_hours / 6.5

    return {
        "theta":           theta,
        "mu":              mu,
        "sigma":           sigma,
        "sigma_eq":        sigma_eq,
        "half_life_hours": half_life_hours,
        "half_life_days":  half_life_days,
        "log_likelihood":  -best_nll,
        "n_obs":           len(X),
    }


def viability_verdict(params: dict) -> str:
    """Classify mean-reversion speed for strategy viability."""
    hl_h = params["half_life_hours"]
    hl_d = params["half_life_days"]
    if hl_h < 0.5:
        return "ULTRA-HF: sub-30-min reversion -- latency/execution sensitive"
    elif hl_h < 4.0:
        return "VIABLE: intraday mean reversion -- workable with hourly bars"
    elif hl_h < 24.0:
        return "BORDERLINE: ~daily reversion -- transaction costs are critical"
    elif hl_d < 5.0:
        return "SWING: weekly reversion -- requires low-cost execution"
    else:
        return "DISCARD: half-life too long for statistical arbitrage"


def run_ou_estimation(df: pd.DataFrame, interval_hours: float = 1.0) -> dict:
    spread = df["spread"].values
    dt     = interval_hours / (252.0 * 6.5)

    print(f"[OU-MLE] Fitting OU model on {len(spread):,} spread observations "
          f"(dt = {dt:.8f} yr) ...")
    params = fit_ou_mle(spread, dt=dt)

    print("\n" + "-" * 54)
    print("  OU PARAMETER ESTIMATES  (MLE on exact discrete density)")
    print("-" * 54)
    print(f"  theta (mean reversion speed) : {params['theta']:.6f}  [1/yr, annualised]")
    print(f"  mu    (equilibrium level)    : {params['mu']:.6f}")
    print(f"  sigma (process volatility)   : {params['sigma']:.6f}  [annualised]")
    print(f"  sigma_eq (stationary std)     : {params['sigma_eq']:.6f}")
    print(f"  Half-life                 : {params['half_life_hours']:.2f} h"
          f"  ({params['half_life_days']:.2f} trading days)")
    print(f"  Implied bar-to-bar AC1    : {np.exp(-params['theta'] / (252*6.5)):.4f}"
          f"  (positive is correct for OU)")
    print(f"  Log-likelihood            : {params['log_likelihood']:.2f}")
    print(f"  n observations            : {params['n_obs']:,}")
    print(f"\n  Verdict: {viability_verdict(params)}")
    print("-" * 54)

    pd.DataFrame([params]).to_csv(os.path.join(OUTPUT_DIR, "ou_params.csv"), index=False)
    print(f"[OU-MLE] Saved -> {OUTPUT_DIR}/ou_params.csv")

    return params


if __name__ == "__main__":
    np.random.seed(0)
    theta_true  = 3.0
    mu_true     = 0.0
    sigma_true  = 0.02
    dt          = 1.0 / (252 * 6.5)
    N           = 1000

    X    = np.zeros(N)
    e_dt = np.exp(-theta_true * dt)
    cvar = sigma_true ** 2 / (2 * theta_true) * (1 - np.exp(-2 * theta_true * dt))
    for t in range(1, N):
        X[t] = X[t - 1] * e_dt + mu_true * (1 - e_dt) + np.sqrt(cvar) * np.random.randn()

    params = fit_ou_mle(X, dt=dt)

    assert params["theta"] > 0
    assert params["sigma"] > 0
    assert abs(params["theta"] - theta_true) < 1.5
    assert abs(params["mu"] - mu_true) < 0.05
    assert abs(params["sigma"] - sigma_true) < 0.01

    print(f"True  theta={theta_true:.2f}   mu={mu_true:.2f}   sigma={sigma_true:.4f}")
    print(f"Est.  theta={params['theta']:.4f}   mu={params['mu']:.4f}   sigma={params['sigma']:.6f}")
    print(f"Half-life: {params['half_life_hours']:.2f} hours")
    print("[OK] All OU MLE assertions passed")
