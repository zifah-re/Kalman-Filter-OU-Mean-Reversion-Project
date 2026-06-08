import numpy as np
import pandas as pd
import os

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CALIBRATION_WINDOW = 60 


def kalman_filter_hedge_ratio(
    price_a: np.ndarray,
    price_b: np.ndarray,
    delta: float = 1e-5,
    obs_noise: float = 1e-3,
    init_window: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(price_a)
    assert len(price_b) == n, "Series must be the same length."

    Q = delta / (1.0 - delta)
    R = obs_noise

    beta     = np.zeros(n)
    beta_var = np.zeros(n)
    spread   = np.zeros(n)

    w = min(init_window, n - 1)
    x0 = price_b[:w]
    y0 = price_a[:w]
    xx = np.dot(x0, x0)
    beta[0]     = np.dot(x0, y0) / xx if xx > 0 else 1.0
    beta_var[0] = 1.0
    spread[0]   = price_a[0] - beta[0] * price_b[0]

    for t in range(1, n):
        x_t = price_b[t]

        beta_pred = beta[t - 1]
        P_pred    = beta_var[t - 1] + Q

        S = x_t ** 2 * P_pred + R
        K = P_pred * x_t / S

        innovation  = price_a[t] - beta_pred * x_t
        beta[t]     = beta_pred + K * innovation
        beta_var[t] = (1.0 - K * x_t) * P_pred
        spread[t]   = price_a[t] - beta[t] * x_t

    return beta, spread, beta_var


def kalman_filter_mean(
    spread: np.ndarray,
    process_noise: float = 1e-4,
    obs_noise: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(spread)
    mu     = np.zeros(n)
    mu_var = np.zeros(n)

    warmup    = min(20, n)
    mu[0]     = np.nanmean(spread[:warmup])
    mu_var[0] = np.nanvar(spread[:warmup]) if warmup > 1 else 1.0

    Q = process_noise
    R = obs_noise

    for t in range(1, n):
        if np.isnan(spread[t]):
            mu[t]     = mu[t - 1]
            mu_var[t] = mu_var[t - 1] + Q
            continue

        mu_pred = mu[t - 1]
        P_pred  = mu_var[t - 1] + Q

        K         = P_pred / (P_pred + R)
        mu[t]     = mu_pred + K * (spread[t] - mu_pred)
        mu_var[t] = (1.0 - K) * P_pred

    return mu, mu_var


def compute_static_mean(spread: np.ndarray, window: int = CALIBRATION_WINDOW) -> np.ndarray:
    s = pd.Series(spread)
    return s.rolling(window, min_periods=min(20, window)).mean().values


def compute_zscores(
    spread: np.ndarray,
    mu_dynamic: np.ndarray = None,
    window: int = 100,
) -> np.ndarray:
    s = pd.Series(spread)
    if mu_dynamic is not None:
        centre = pd.Series(mu_dynamic)
    else:
        centre = s.rolling(window, min_periods=50).mean()
    deviations = s - centre
    sig = deviations.rolling(window, min_periods=50).std()
    return (deviations / sig).values




def run_kalman(
    df: pd.DataFrame,
    ticker_a: str = "QQQ",
    ticker_b: str = "AAPL",
    delta: float = 1e-5,
    obs_noise: float = 1e-3,
    zscore_window: int = 100,
    calibration_window: int = CALIBRATION_WINDOW,
    mean_process_noise: float = 1e-4,
    mean_obs_noise: float = 1e-2,
) -> pd.DataFrame:
    log_a = df[f"{ticker_a}_log"].values
    log_b = df[f"{ticker_b}_log"].values

    print(f"[kalman] Running Kalman filter on {len(log_a):,} observations ...")

    beta, spread, beta_var = kalman_filter_hedge_ratio(
        log_a, log_b, delta=delta, obs_noise=obs_noise
    )

    mu_static = compute_static_mean(spread, window=calibration_window)

    mu_kalman, mu_var = kalman_filter_mean(
        spread,
        process_noise=mean_process_noise,
        obs_noise=mean_obs_noise,
    )

    zscores = compute_zscores(spread, window=zscore_window)

    df = df.copy()
    df["beta"]          = beta
    df["beta_std"]      = np.sqrt(np.clip(beta_var, 0, None))
    df["spread"]        = spread
    df["mu_static"]     = mu_static
    df["mu_kalman"]     = mu_kalman
    df["mu_kalman_std"] = np.sqrt(np.clip(mu_var, 0, None))
    df["spread_zscore"] = zscores

    out_path = os.path.join(OUTPUT_DIR, "kalman_output.csv")
    df.to_csv(out_path)
    print(f"[kalman] Saved -> {out_path}")
    print(f"[kalman] beta range: [{beta.min():.4f}, {beta.max():.4f}]")
    print(f"[kalman] Spread std: {spread.std():.6f}")
    print(f"[kalman] Static mean (last): {mu_static[~np.isnan(mu_static)][-1]:.6f}")
    print(f"[kalman] Kalman mean range: [{mu_kalman.min():.6f}, {mu_kalman.max():.6f}]")
    valid_z = zscores[np.isfinite(zscores)]
    print(f"[kalman] Z-score range (valid): [{valid_z.min():.2f}, {valid_z.max():.2f}]")

    return df


if __name__ == "__main__":
    np.random.seed(42)
    N = 500
    true_beta = np.cumsum(np.random.randn(N) * 0.01) + 1.5
    price_b   = np.cumsum(np.random.randn(N) * 0.01) + 5.0
    noise     = np.random.randn(N) * 0.005
    price_a   = true_beta * price_b + noise

    beta_est, spread, beta_var = kalman_filter_hedge_ratio(price_a, price_b)
    mu_k, mu_v = kalman_filter_mean(spread)
    zscores    = compute_zscores(spread, window=100)

    assert beta_est[0] != 0.0,           "FAIL: beta prior is zero (OLS init not working)"
    assert np.isfinite(beta_est).all(),  "FAIL: non-finite beta values"
    assert np.isfinite(spread).all(),    "FAIL: non-finite spread values"
    assert beta_var[0] > 0,              "FAIL: initial variance must be positive"
    assert np.isfinite(mu_k).all(),      "FAIL: non-finite Kalman mean"

    tracking_err = np.abs(beta_est[50:] - true_beta[50:]).mean()
    assert tracking_err < 0.2, f"FAIL: beta tracking error too large ({tracking_err:.4f})"
    assert spread.std() < price_a.std() * 0.5, "FAIL: spread not stationary vs price"

    valid_z = zscores[np.isfinite(zscores)]
    assert len(valid_z) > 0,                "FAIL: no valid z-scores produced"
    assert abs(valid_z.mean()) < 0.5,       "FAIL: z-score mean not near zero"
    assert 0.5 < valid_z.std() < 1.5,      "FAIL: z-score std not near 1.0"

    print("Synthetic test:")
    print(f"  True beta final:       {true_beta[-1]:.4f}")
    print(f"  Estimated beta final:  {beta_est[-1]:.4f}")
    print(f"  beta tracking error:   {tracking_err:.4f}")
    print(f"  Spread std:            {spread.std():.6f}")
    print(f"  Kalman mean range:     [{mu_k.min():.6f}, {mu_k.max():.6f}]")
    print(f"  Z-score mean/std:      {valid_z.mean():.4f} / {valid_z.std():.4f}")
    print("  [OK] All assertions passed")
