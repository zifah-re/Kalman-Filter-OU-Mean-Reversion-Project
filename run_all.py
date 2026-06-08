import argparse
import importlib.util
import os
import sys


def _load_module(module_name: str, filename: str):
    path = os.path.join(os.path.dirname(__file__), filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser(
        description="Dynamic State-Space Arbitrage — Full Pipeline Runner"
    )
    parser.add_argument("--ticker-a",   default="MSFT")
    parser.add_argument("--ticker-b",   default="GOOGL")
    parser.add_argument("--period",     default="730d")
    parser.add_argument("--interval",   default="1h")
    parser.add_argument("--delta",      default=1e-6, type=float,
                        help="Kalman process noise delta (smaller = slower β drift)")
    parser.add_argument("--zscore-window", default=100, type=int)
    parser.add_argument("--calibration-window", default=60, type=int,
                        help="Bars for static OU mean calibration (video: 60)")
    parser.add_argument("--mean-process-noise", default=1e-5, type=float,
                        help="Q for Kalman mean filter — controls regime adaptation speed. "
                             "1e-5 ≈ 3-day half-life (tracks oil/macro shifts without chasing noise)")
    parser.add_argument("--mean-obs-noise", default=1e-2, type=float,
                        help="R for Kalman mean filter (lower = trust data more)")
    parser.add_argument("--z-entry",    default=None, type=float,
                        help="Override entry z-score (default: max(1.5, optimal z*))")
    parser.add_argument("--z-stop",     default=3.0,  type=float)
    parser.add_argument("--cost-bps",   default=5.0,  type=float)
    parser.add_argument("--notional",   default=10_000, type=float)
    args = parser.parse_args()

    TICKER_A = args.ticker_a
    TICKER_B = args.ticker_b

    print("\n" + "=" * 60)
    print("  DYNAMIC STATE-SPACE ARBITRAGE")
    print(f"  Pair: {TICKER_A} / {TICKER_B}")
    print(f"  Interval: {args.interval}  |  Period: {args.period}")
    print(f"  Kalman delta: {args.delta}  |  Calibration window: {args.calibration_window} bars")
    print(f"  Cost: {args.cost_bps} bps")
    print("=" * 60)

    print("\n=== STAGE 1: DATA PIPELINE ===")
    pipeline_mod = _load_module("data_pipeline", "data_pipeline.py")
    pipeline_mod.TICKER_A = TICKER_A
    pipeline_mod.TICKER_B = TICKER_B
    pipeline_mod.PERIOD   = args.period
    pipeline_mod.INTERVAL = args.interval
    df = pipeline_mod.run_pipeline()

    if len(df) < 50:
        print("ERROR: Too few data points. Try a longer period or coarser interval.")
        sys.exit(1)

    print("\n=== STAGE 2: KALMAN FILTER ===")
    kalman_mod = _load_module("kalman_filter", "kalman_filter.py")
    df = kalman_mod.run_kalman(
        df,
        ticker_a=TICKER_A,
        ticker_b=TICKER_B,
        delta=args.delta,
        zscore_window=args.zscore_window,
        calibration_window=args.calibration_window,
        mean_process_noise=args.mean_process_noise,
        mean_obs_noise=args.mean_obs_noise,
    )

    print("\n=== STAGE 3: OU PROCESS MLE ===")
    ou_mod = _load_module("ou_process", "ou_process.py")
    interval_map = {"1m": 1/60, "5m": 5/60, "15m": 15/60, "30m": 0.5,
                    "1h": 1.0, "1d": 6.5}
    interval_h   = interval_map.get(args.interval, 1.0)
    ou_params    = ou_mod.run_ou_estimation(df, interval_hours=interval_h)

    print("\n=== STAGE 4: STOCHASTIC OPTIMAL CONTROL ===")
    opt_mod = _load_module("optimal_boundaries", "optimal_boundaries.py")
    opt     = opt_mod.run_optimal_control(ou_params, transaction_cost_bps=args.cost_bps)

    if args.z_entry is not None:
        z_entry = args.z_entry
    else:
        z_entry = max(1.5, opt["z_star_entry"])
    print(f"\n[runner] Using optimal z_entry = +/-{z_entry:.3f} sigma")

    print("\n=== STAGE 5: BACKTEST ===")
    bt_mod = _load_module("backtest", "backtest.py")
    bars_df, trades_df = bt_mod.run_backtest(
        df,
        z_entry=z_entry,
        z_stop=args.z_stop,
        notional=args.notional,
        ticker_a=TICKER_A,
        ticker_b=TICKER_B,
    )
    metrics = bt_mod.compute_tearsheet(trades_df, bars_df)

    print("\n=== STAGE 6: GENERATING TEAR SHEET ===")
    plots_mod = _load_module("pnl_plots", "pnl_plots.py")
    plots_mod.run_all_plots(bars_df, trades_df, metrics, opt["surface"],
                            ticker_a=TICKER_A, ticker_b=TICKER_B)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("  Plots   -> ./plots/")
    print("  Results -> ./results/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
