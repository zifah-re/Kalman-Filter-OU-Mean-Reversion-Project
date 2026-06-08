import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import pandas as pd
import os

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def expected_first_passage_time(z_star: float, theta: float, sigma_eq: float) -> float:
    z = abs(z_star)
    if z < 1e-8:
        return 1.0 / theta 

    phi = norm.pdf(z)
    Phi = norm.cdf(z)

    if phi < 1e-15:
        return np.inf  

    return (np.sqrt(2 * np.pi) / theta) * (Phi / phi)


def profit_rate(z_star: float, theta: float, sigma_eq: float, cost_z: float) -> float:
    if z_star <= cost_z + 1e-6:
        return 0.0  

    profit = (z_star - cost_z) * sigma_eq
    E_T    = expected_first_passage_time(z_star, theta, sigma_eq)

    if E_T <= 0 or np.isinf(E_T):
        return 0.0

    return profit / E_T


def find_optimal_threshold(
    theta: float,
    sigma_eq: float,
    cost_z: float,        
    search_bounds: tuple = (0.01, 6.0),
) -> dict:
    result = minimize_scalar(
        lambda z: -profit_rate(z, theta, sigma_eq, cost_z),
        bounds  = search_bounds,
        method  = "bounded",
        options = {"xatol": 1e-8},
    )
    z_star     = result.x
    max_rate   = -result.fun
    E_T_opt    = expected_first_passage_time(z_star, theta, sigma_eq)

    return {
        "z_star_entry":       z_star,
        "z_star_exit":        0.0,        
        "profit_rate":        max_rate,
        "expected_hold_time": E_T_opt,
        "cost_z":             cost_z,
    }


def cost_sensitivity_surface(
    theta: float,
    sigma_eq: float,
    cost_range: np.ndarray = None,
    sigma_range: np.ndarray = None,
) -> pd.DataFrame:
    if cost_range is None:
        cost_range  = np.linspace(0.0, 1.5, 30)
    if sigma_range is None:
        sigma_range = np.linspace(0.5, 2.0, 20) * sigma_eq

    records = []
    for c in cost_range:
        for s_eq in sigma_range:
            opt = find_optimal_threshold(theta, s_eq, c)
            records.append({
                "cost_z":      c,
                "sigma_eq":    s_eq,
                "z_star":      opt["z_star_entry"],
                "profit_rate": opt["profit_rate"],
            })

    return pd.DataFrame(records)


def run_optimal_control(ou_params: dict, transaction_cost_bps: float = 5.0) -> dict:
    theta    = ou_params["theta"]
    sigma_eq = ou_params["sigma_eq"]
    mu       = ou_params["mu"]

    rt_cost_price = transaction_cost_bps / 10_000   
    cost_z        = rt_cost_price / sigma_eq if sigma_eq > 0 else 0.1

    print(f"\n[optimal] theta={theta:.4f}  sigma_eq={sigma_eq:.6f}  cost_z={cost_z:.4f}")

    opt = find_optimal_threshold(theta, sigma_eq, cost_z)

    entry_spread = mu + opt["z_star_entry"] * sigma_eq
    exit_spread  = mu   

    print("\n" + "=" * 50)
    print("  STOCHASTIC OPTIMAL CONTROL -- RESULTS")
    print("=" * 50)
    print(f"  Optimal Entry Threshold:   z* = +/-{opt['z_star_entry']:.4f} sigma")
    print(f"  Entry Spread Level (long): {entry_spread:.6f}")
    print(f"  Exit at:                   {exit_spread:.6f}  (mean)")
    print(f"  Expected Hold Time:        {opt['expected_hold_time']:.2f} bars")
    print(f"  Profit Rate (per bar):     {opt['profit_rate']:.8f}")
    print("=" * 50)

    print("[optimal] Building transaction cost sensitivity surface ...")
    surface = cost_sensitivity_surface(theta, sigma_eq)
    out_path = os.path.join(OUTPUT_DIR, "cost_sensitivity.csv")
    surface.to_csv(out_path, index=False)
    print(f"[optimal] Saved -> {out_path}")

    return {**opt, "entry_spread": entry_spread, "exit_spread": exit_spread, "surface": surface}


if __name__ == "__main__":
    test_params = {
        "theta":    3.0,
        "mu":       0.0,
        "sigma":    0.02,
        "sigma_eq": 0.02 / np.sqrt(2 * 3.0),
    }

    result = run_optimal_control(test_params, transaction_cost_bps=5.0)
    print(f"\nOptimal entry at: +/-{result['z_star_entry']:.3f} sigma")
    print(f"(Naive +/-2 sigma rule deviates by {abs(result['z_star_entry'] - 2.0):.3f} sigma)")
