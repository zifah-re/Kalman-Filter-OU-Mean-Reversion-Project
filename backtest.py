import numpy as np
import pandas as pd
import os

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_backtest(
    df: pd.DataFrame,
    z_entry: float = 1.8,
    z_exit: float = 0.10,
    z_stop: float = 3.0,
    notional: float = 10_000.0,
    ticker_a: str = "QQQ",
    ticker_b: str = "AAPL",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate the mean-reversion strategy over the full sample."""
    df = df.dropna(subset=["spread_zscore", "beta"]).copy()
    df = df.reset_index(drop=False)
    n  = len(df)

    if n == 0:
        raise ValueError("No rows remain after dropping NaN z-scores. "
                         "Check Kalman warmup window vs. data length.")

    starting_capital = notional * 2.0
    equity           = np.full(n, np.nan)
    equity[0]        = starting_capital
    current_equity   = starting_capital

    in_position   = False
    direction     = 0
    entry_idx     = None
    entry_price_a = None
    entry_price_b = None
    entry_beta    = None
    entry_z       = None
    shares_a      = None
    shares_b      = None

    trade_log = []
    floating_pnl = 0.0

    zscores = df["spread_zscore"].values

    for t in range(1, n):
        row = df.iloc[t]
        z   = row["spread_zscore"]
        b   = row["beta"]

        if not in_position:
            floating_pnl = 0.0

            # Z-momentum check: don't enter if the spread is still accelerating
            # away from zero (catching a falling knife in trending regimes).
            z_prev  = zscores[t - 1] if t >= 1 else 0.0
            z_prev2 = zscores[t - 2] if t >= 2 else 0.0
            still_trending = (abs(z) > abs(z_prev) > abs(z_prev2))

            if not still_trending and z < -z_entry:
                direction     = +1
                entry_idx     = t
                entry_price_a = row[f"{ticker_a}_ask"]
                entry_price_b = row[f"{ticker_b}_bid"]
                entry_beta    = b
                entry_z       = z
                shares_a      = notional / entry_price_a
                shares_b      = (notional * entry_beta) / entry_price_b
                in_position   = True

            elif not still_trending and z > z_entry:
                direction     = -1
                entry_idx     = t
                entry_price_a = row[f"{ticker_a}_bid"]
                entry_price_b = row[f"{ticker_b}_ask"]
                entry_beta    = b
                entry_z       = z
                shares_a      = notional / entry_price_a
                shares_b      = (notional * entry_beta) / entry_price_b
                in_position   = True

        elif in_position:
            if direction == +1:
                val_a = row[f"{ticker_a}_bid"]
                val_b = row[f"{ticker_b}_ask"]
            else:
                val_a = row[f"{ticker_a}_ask"]
                val_b = row[f"{ticker_b}_bid"]

            pnl_a_float  = direction * shares_a * (val_a - entry_price_a)
            pnl_b_float  = -direction * shares_b * (val_b - entry_price_b)
            floating_pnl = pnl_a_float + pnl_b_float

            at_mean  = abs(z) < z_exit
            stop_hit = abs(z) > z_stop
            last_bar = (t == n - 1)

            if at_mean or stop_hit or last_bar:
                if direction == +1:
                    exit_price_a = row[f"{ticker_a}_bid"]
                    exit_price_b = row[f"{ticker_b}_ask"]
                else:
                    exit_price_a = row[f"{ticker_a}_ask"]
                    exit_price_b = row[f"{ticker_b}_bid"]

                pnl_a = direction * shares_a * (exit_price_a - entry_price_a)
                pnl_b = -direction * shares_b * (exit_price_b - entry_price_b)
                total_pnl = pnl_a + pnl_b

                current_equity += total_pnl
                floating_pnl = 0.0

                exit_reason = "stop" if stop_hit else ("eod" if last_bar else "mean")

                trade_log.append({
                    "entry_bar":     entry_idx,
                    "exit_bar":      t,
                    "direction":     direction,
                    "entry_z":       entry_z,
                    "exit_z":        z,
                    "hold_bars":     t - entry_idx,
                    "entry_price_a": entry_price_a,
                    "exit_price_a":  exit_price_a,
                    "entry_price_b": entry_price_b,
                    "exit_price_b":  exit_price_b,
                    "shares_a":      shares_a,
                    "shares_b":      shares_b,
                    "pnl_a":         pnl_a,
                    "pnl_b":         pnl_b,
                    "total_pnl":     total_pnl,
                    "exit_reason":   exit_reason,
                })

                in_position = False
                direction   = 0

        equity[t] = current_equity + (floating_pnl if in_position else 0.0)

    equity_series = pd.Series(equity).ffill().bfill()
    df["equity"]  = equity_series.values

    trades_df = pd.DataFrame(trade_log)

    df.to_csv(os.path.join(OUTPUT_DIR, "backtest_bars.csv"), index=False)
    if not trades_df.empty:
        trades_df.to_csv(os.path.join(OUTPUT_DIR, "trades.csv"), index=False)

    return df, trades_df


def compute_tearsheet(
    trades_df: pd.DataFrame,
    bars_df: pd.DataFrame,
    bars_per_year: int = int(252 * 6.5),
) -> dict:
    """Compute institutional-quality performance metrics."""
    if trades_df.empty:
        print("[backtest] WARNING: No trades executed.")
        print("  Possible causes: z_entry too high, data too short, or z-scores all NaN.")
        return {}

    pnl = trades_df["total_pnl"]
    eq  = bars_df["equity"].dropna()

    eq_returns = eq.pct_change().dropna()

    rolling_max  = eq.cummax()
    drawdown     = (eq - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    n_trades      = len(trades_df)
    win_rate      = float((pnl > 0).mean())
    avg_win       = float(pnl[pnl > 0].mean()) if (pnl > 0).any() else 0.0
    avg_loss      = float(pnl[pnl < 0].mean()) if (pnl < 0).any() else 0.0
    gross_wins    = float(pnl[pnl > 0].sum()) if (pnl > 0).any() else 0.0
    gross_losses  = abs(float(pnl[pnl < 0].sum())) if (pnl < 0).any() else 1e-9
    profit_factor = gross_wins / gross_losses

    sharpe = (float(eq_returns.mean()) / float(eq_returns.std()) * np.sqrt(bars_per_year)
              if float(eq_returns.std()) > 0 else 0.0)
    calmar = (float(eq_returns.mean()) * bars_per_year / abs(max_drawdown)
              if max_drawdown < 0 else np.inf)

    avg_hold  = float(trades_df["hold_bars"].mean())
    n_stops   = int((trades_df["exit_reason"] == "stop").sum())
    total_pnl = float(pnl.sum())
    final_eq  = float(eq.iloc[-1])

    metrics = {
        "n_trades":      n_trades,
        "win_rate":      win_rate,
        "avg_win":       avg_win,
        "avg_loss":      avg_loss,
        "profit_factor": profit_factor,
        "sharpe_ratio":  sharpe,
        "calmar_ratio":  calmar,
        "max_drawdown":  max_drawdown,
        "total_pnl":     total_pnl,
        "avg_hold_bars": avg_hold,
        "stop_loss_pct": n_stops / n_trades,
        "final_equity":  final_eq,
    }

    print("\n" + "=" * 57)
    print("  STRATEGY TEAR SHEET")
    print("=" * 57)
    print(f"  Trades executed   : {n_trades}")
    print(f"  Win rate          : {win_rate:.1%}")
    print(f"  Profit factor     : {profit_factor:.2f}")
    print(f"  Avg win / loss    : ${avg_win:,.2f}  /  ${avg_loss:,.2f}")
    print(f"  Sharpe ratio      : {sharpe:.3f}")
    print(f"  Calmar ratio      : {calmar:.3f}")
    print(f"  Max drawdown      : {max_drawdown:.2%}")
    print(f"  Avg hold (bars)   : {avg_hold:.1f}")
    print(f"  Stop-loss hits    : {n_stops}  ({n_stops/n_trades:.1%} of trades)")
    print(f"  Total PnL         : ${total_pnl:,.2f}")
    print(f"  Final equity      : ${final_eq:,.2f}")
    print("=" * 57)

    pd.DataFrame([metrics]).to_csv(os.path.join(OUTPUT_DIR, "tearsheet.csv"), index=False)
    return metrics


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    np.random.seed(42)
    N   = 50
    idx = pd.date_range("2025-01-02", periods=N, freq="1h")

    z_seq = np.zeros(N, dtype=float)
    z_seq[2]  = -2.0
    z_seq[6]  =  0.0
    z_seq[10] =  2.0
    z_seq[14] =  0.0

    df_test = pd.DataFrame({
        "QQQ_mid": 100.0, "QQQ_bid": 99.98,  "QQQ_ask": 100.02,
        "AAPL_mid": 50.0, "AAPL_bid": 49.99, "AAPL_ask": 50.01,
        "beta": 0.5, "spread": 0.0, "spread_zscore": z_seq,
    }, index=idx)

    bars, trades = run_backtest(df_test, z_entry=1.5, z_stop=4.0, notional=1000.0)

    assert not trades.empty, "FAIL: no trades triggered"
    t0 = trades.iloc[0]
    assert abs(t0["entry_price_a"] - 100.02) < 1e-6, \
        f"FAIL: long spread should enter A on ask (100.02), got {t0['entry_price_a']}"
    assert "equity" in bars.columns
    assert bars["equity"].isna().sum() == 0
    assert bars["equity"].iloc[-1] > 0

    print(f"Trades triggered: {len(trades)}")
    print(f"Entry price A (expect 100.02 for long): {t0['entry_price_a']:.4f}")
    print(f"Bid-ask enforcement: OK")
    print(f"Final equity: ${bars['equity'].iloc[-1]:,.2f}")
    print("[OK] All backtest assertions passed")
