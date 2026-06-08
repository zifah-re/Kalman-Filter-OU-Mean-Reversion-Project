import argparse
import importlib.util
import os
import sys
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

CANDIDATE_PAIRS = [
    ("KO",   "PEP",  "Coca-Cola / Pepsi (Cola duopoly)"),
    ("JPM",  "BAC",  "JPMorgan / BofA (US bank rate exposure)"),
    ("XOM",  "CVX",  "Exxon / Chevron (Oil majors)"),
    ("WMT",  "TGT",  "Walmart / Target (Big-box retail)"),
    ("MSFT", "GOOGL","Microsoft / Google (Mega-cap tech)"),
    ("GLD",  "IAU",  "SPDR Gold / iShares Gold (Same underlying)"),
    ("XLK",  "QQQ",  "Tech sector ETF / Nasdaq ETF"),
    ("SPY",  "IVV",  "S&P 500 ETFs (Near-identical trackers)"),
    ("QQQ",  "AAPL", "Nasdaq ETF / Apple (Current baseline)"),
]


def _load_module(module_name: str, filename: str):
    path = os.path.join(os.path.dirname(__file__), filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_pair(
    ticker_a: str,
    ticker_b: str,
    interval: str = "1h",
    periods: list = None,
    delta: float = 1e-6,
    z_entry: float = 1.5,
    z_stop: float = 3.0,
    notional: float = 10_000.0,
) -> dict:
    if periods is None:
        periods = ["60d", "730d"]

    results = {"ticker_a": ticker_a, "ticker_b": ticker_b}

    interval_map = {"1m": 1/60, "5m": 5/60, "15m": 15/60, "30m": 0.5,
                    "1h": 1.0, "1d": 6.5}
    interval_h = interval_map.get(interval, 1.0)

    try:
        pipeline_mod = _load_module("data_pipeline",     "data_pipeline.py")
        kalman_mod   = _load_module("kalman_filter",     "kalman_filter.py")
        ou_mod       = _load_module("ou_process",        "ou_process.py")
        opt_mod      = _load_module("optimal_boundaries","optimal_boundaries.py")
        bt_mod       = _load_module("backtest",          "backtest.py")
    except Exception as e:
        return {"error": str(e)}

    period_results = {}

    for period in periods:
        try:
            pipeline_mod.TICKER_A = ticker_a
            pipeline_mod.TICKER_B = ticker_b
            pipeline_mod.PERIOD   = period
            pipeline_mod.INTERVAL = interval

            df = pipeline_mod.run_pipeline()
            if len(df) < 100:
                period_results[period] = {"skipped": "insufficient data"}
                continue

            df = kalman_mod.run_kalman(
                df, ticker_a=ticker_a, ticker_b=ticker_b,
                delta=delta, zscore_window=100,
            )

            ou = ou_mod.run_ou_estimation(df, interval_hours=interval_h)
            opt = opt_mod.run_optimal_control(ou, transaction_cost_bps=5.0)

            bars_df, trades_df = bt_mod.run_backtest(
                df,
                z_entry=z_entry,
                z_stop=z_stop,
                notional=notional,
                ticker_a=ticker_a,
                ticker_b=ticker_b,
            )

            if trades_df.empty:
                period_results[period] = {"skipped": "no trades"}
                continue

            eq  = bars_df["equity"].dropna()
            ret = eq.pct_change().dropna()
            bpy = int(252 * 6.5) if interval == "1h" else 252
            sharpe = (float(ret.mean()) / float(ret.std()) * np.sqrt(bpy)
                      if float(ret.std()) > 0 else 0.0)

            pnl        = trades_df["total_pnl"]
            win_rate   = float((pnl > 0).mean())
            n_stops    = int((trades_df["exit_reason"] == "stop").sum())
            stop_rate  = n_stops / len(trades_df)
            total_pnl  = float(pnl.sum())
            max_dd     = float(((eq - eq.cummax()) / eq.cummax()).min())
            y = df[f"{ticker_a}_mid"].values
            x = df[f"{ticker_b}_mid"].values
            covariance = np.cov(x, y)[0, 1]
            variance = np.var(x)
            beta_ols = covariance / variance if variance > 0 else 1.0
            static_spread = y - beta_ols * x
            
            if len(static_spread) > 100:
                adf_stat, adf_pval, _, _, _, _ = adfuller(static_spread)
            else:
                adf_pval = 1.0

            period_results[period] = {
                "n_trades":       len(trades_df),
                "sharpe":         sharpe,
                "win_rate":       win_rate,
                "stop_rate":      stop_rate,
                "total_pnl":      total_pnl,
                "max_drawdown":   max_dd,
                "half_life_h":    ou["half_life_hours"],
                "n_rows":         len(df),
                "adf_pval":       adf_pval,
            }

        except Exception as e:
            period_results[period] = {"error": str(e)[:80]}

    results["periods"] = period_results
    return results


def composite_score(r: dict) -> float:
    """
    Composite score for pair ranking.
    Weights: 60d Sharpe × 0.4 + 730d Sharpe × 0.6.
    Penalises if stop rate > 20% in either period.
    Returns -999 if data is missing for both periods.
    """
    p = r.get("periods", {})
    scores = []

    weights = {"60d": 0.4, "730d": 0.6}
    for period, w in weights.items():
        pr = p.get(period, {})
        if "sharpe" not in pr:
            continue
        s = pr["sharpe"]
        stop_penalty = max(0, pr.get("stop_rate", 0) - 0.15) * 4.0
        adf_pval = pr.get("adf_pval", 1.0)
        adf_penalty = 0.0
        if adf_pval > 0.05:
            adf_penalty = (adf_pval - 0.05) * 10.0
            
        scores.append((s - stop_penalty - adf_penalty) * w)

    return sum(scores) if scores else -999.0


def main():
    parser = argparse.ArgumentParser(description="Pair Screener")
    parser.add_argument("--interval", default="1h")
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print("  PAIR SCREENER — Kalman Filter OU Mean Reversion")
    print(f"  Interval: {args.interval}  |  Periods: 60d, 730d")
    print("=" * 72)

    rows = []
    for ticker_a, ticker_b, desc in CANDIDATE_PAIRS:
        print(f"\n{'─'*72}")
        print(f"  Testing: {ticker_a} / {ticker_b}  ({desc})")
        print(f"{'─'*72}")

        r = score_pair(ticker_a, ticker_b, interval=args.interval)
        r["description"] = desc
        score = composite_score(r)
        r["score"] = score
        rows.append(r)

    print("\n\n" + "=" * 90)
    print("  SCREENING RESULTS — RANKED BY COMPOSITE SCORE")
    print("=" * 90)
    print(f"  {'Rank':<5} {'Pair':<14} {'Score':>7}  │  "
          f"{'60d Sharpe':>10} {'60d ADF(p)':>10}  │  "
          f"{'730d Sharpe':>11} {'730d ADF(p)':>11} {'730d MaxDD':>10}  │  "
          f"{'Half-Life':>10}")
    print("  " + "─" * 92)

    rows.sort(key=lambda x: x.get("score", -999), reverse=True)

    for rank, r in enumerate(rows, 1):
        p = r.get("periods", {})
        p60  = p.get("60d",  {})
        p730 = p.get("730d", {})

        pair = f"{r['ticker_a']}/{r['ticker_b']}"

        sh60  = f"{p60.get('sharpe', float('nan')):+.3f}"  if "sharpe"  in p60  else "N/A"
        adf60 = f"{p60.get('adf_pval', float('nan')):.3f}" if "adf_pval" in p60 else "N/A"
        sh730 = f"{p730.get('sharpe', float('nan')):+.3f}" if "sharpe"  in p730 else "N/A"
        adf730= f"{p730.get('adf_pval',float('nan')):.3f}" if "adf_pval" in p730 else "N/A"
        dd730 = f"{p730.get('max_drawdown',float('nan')):.1%}" if "max_drawdown" in p730 else "N/A"
        hl    = f"{p60.get('half_life_h', p730.get('half_life_h', float('nan'))):.1f}h" \
                if ("half_life_h" in p60 or "half_life_h" in p730) else "N/A"
        score = f"{r['score']:+.3f}" if r["score"] != -999.0 else "N/A"

        tag = "  ← RECOMMENDED" if rank == 1 else ("  ← RUNNER-UP" if rank == 2 else "")

        print(f"  {rank:<5} {pair:<14} {score:>7}  │  "
              f"{sh60:>10} {adf60:>10}  │  "
              f"{sh730:>11} {adf730:>11} {dd730:>10}  │  "
              f"{hl:>10}{tag}")

    print("=" * 90)

    best = rows[0]
    print(f"\n  BEST PAIR: {best['ticker_a']} / {best['ticker_b']}")
    print(f"  {best['description']}")
    print(f"\n  To run the full strategy on the best pair:")
    print(f"    python run_all.py --ticker-a {best['ticker_a']} "
          f"--ticker-b {best['ticker_b']} --period 60d")
    print(f"    python run_all.py --ticker-a {best['ticker_a']} "
          f"--ticker-b {best['ticker_b']} --period 730d")
    print()

    summary_rows = []
    for r in rows:
        p = r.get("periods", {})
        for period in ["60d", "730d"]:
            pr = p.get(period, {})
            summary_rows.append({
                "ticker_a": r["ticker_a"],
                "ticker_b": r["ticker_b"],
                "description": r["description"],
                "period": period,
                "score": r["score"],
                **{k: v for k, v in pr.items() if k != "error"},
            })
    pd.DataFrame(summary_rows).to_csv("results/pair_screening.csv", index=False)
    print("  Full results saved -> results/pair_screening.csv")


if __name__ == "__main__":
    main()
