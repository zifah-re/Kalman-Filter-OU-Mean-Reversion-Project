import os
import numpy as np
import pandas as pd

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

TICKER_A        = "QQQ"
TICKER_B        = "AAPL"
PERIOD          = "60d"
INTERVAL        = "1h"
HALF_SPREAD_BPS = 2.0
OUTPUT_DIR      = "data"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def download_pair(ticker_a: str, ticker_b: str, period: str, interval: str) -> pd.DataFrame:
    if not YFINANCE_AVAILABLE:
        return pd.DataFrame()

    print(f"[pipeline] Downloading {ticker_a} and {ticker_b} "
          f"| period={period}, interval={interval}")

    try:
        raw_a = yf.download(ticker_a, period=period, interval=interval,
                            auto_adjust=True, progress=False)
        raw_b = yf.download(ticker_b, period=period, interval=interval,
                            auto_adjust=True, progress=False)
    except Exception as e:
        print(f"[pipeline] Download exception: {e}")
        return pd.DataFrame()

    if isinstance(raw_a.columns, pd.MultiIndex):
        raw_a.columns = raw_a.columns.get_level_values(0)
    if isinstance(raw_b.columns, pd.MultiIndex):
        raw_b.columns = raw_b.columns.get_level_values(0)

    if raw_a.empty or raw_b.empty:
        return pd.DataFrame()

    df = pd.DataFrame({
        f"{ticker_a}_close":  raw_a["Close"],
        f"{ticker_a}_volume": raw_a["Volume"],
        f"{ticker_b}_close":  raw_b["Close"],
        f"{ticker_b}_volume": raw_b["Volume"],
    }).dropna()

    if len(df) < 10:
        return pd.DataFrame()

    print(f"[pipeline] Aligned rows: {len(df):,}  "
          f"|  {df.index[0]} to {df.index[-1]}")
    return df


def simulate_bid_ask(df: pd.DataFrame, ticker: str, half_spread_bps: float) -> pd.DataFrame:
    """Derive bid / ask / mid from the close price."""
    mid = df[f"{ticker}_close"]
    delta = mid * (half_spread_bps / 10_000.0)
    df[f"{ticker}_mid"] = mid
    df[f"{ticker}_bid"] = mid - delta
    df[f"{ticker}_ask"] = mid + delta
    return df


def add_log_prices(df: pd.DataFrame, tickers: list) -> pd.DataFrame:
    """Log prices for Kalman / OLS modelling."""
    for t in tickers:
        df[f"{t}_log"] = np.log(df[f"{t}_mid"])
    return df


def generate_synthetic_pair(
    ticker_a: str, ticker_b: str, n: int = 500
) -> pd.DataFrame:
    print(f"[pipeline] Generating synthetic cointegrated {ticker_a}/{ticker_b} (n={n}) ...")
    np.random.seed(42)

    dt      = 1.0 / (252.0 * 6.5)
    sigma_b = 0.22

    log_b   = np.cumsum(np.random.randn(n) * sigma_b * np.sqrt(dt) + 0.10 * dt)
    price_b = 220.0 * np.exp(log_b)

    beta_true       = np.full(n, 1.15)
    beta_true[250:] = 1.18

    theta_ou = 3.0
    mu_ou    = 0.0
    sigma_ou = 0.08
    e_dt     = np.exp(-theta_ou * dt)
    ou_var   = sigma_ou ** 2 / (2 * theta_ou) * (1 - np.exp(-2 * theta_ou * dt))
    spread_ou = np.zeros(n)
    for t in range(1, n):
        spread_ou[t] = (spread_ou[t - 1] * e_dt + mu_ou * (1 - e_dt)
                        + np.sqrt(ou_var) * np.random.randn())

    log_a   = beta_true * log_b + spread_ou
    price_a = 480.0 * np.exp(log_a - log_a[0])

    dates = pd.bdate_range("2025-01-02", periods=n, freq="1h")[:n]
    hs    = HALF_SPREAD_BPS / 10_000.0

    df = pd.DataFrame({
        f"{ticker_a}_mid":  price_a,
        f"{ticker_a}_bid":  price_a * (1.0 - hs),
        f"{ticker_a}_ask":  price_a * (1.0 + hs),
        f"{ticker_a}_log":  np.log(price_a),
        f"{ticker_b}_mid":  price_b,
        f"{ticker_b}_bid":  price_b * (1.0 - hs),
        f"{ticker_b}_ask":  price_b * (1.0 + hs),
        f"{ticker_b}_log":  np.log(price_b),
    }, index=dates)

    print(f"[pipeline] Synthetic rows: {len(df):,}  "
          f"|  {df.index[0]} to {df.index[-1]}")
    return df


def run_pipeline() -> pd.DataFrame:
    """Attempt live download; fall back to synthetic data on any failure."""
    df = download_pair(TICKER_A, TICKER_B, PERIOD, INTERVAL)

    if df.empty:
        print("[pipeline] Live download unavailable — using synthetic data.")
        df = generate_synthetic_pair(TICKER_A, TICKER_B)
    else:
        df = simulate_bid_ask(df, TICKER_A, HALF_SPREAD_BPS)
        df = simulate_bid_ask(df, TICKER_B, HALF_SPREAD_BPS)
        df = add_log_prices(df, [TICKER_A, TICKER_B])

    out_path = os.path.join(OUTPUT_DIR, "pair_data.csv")
    df.to_csv(out_path)
    print(f"[pipeline] Saved -> {out_path}  ({len(df):,} rows)")
    return df


if __name__ == "__main__":
    df = run_pipeline()
    print("\nSample output:")
    cols = [c for c in [f"{TICKER_A}_mid", f"{TICKER_A}_bid", f"{TICKER_A}_ask",
                        f"{TICKER_B}_mid", f"{TICKER_B}_bid", f"{TICKER_B}_ask"]
            if c in df.columns]
    print(df[cols].tail(5).to_string())
