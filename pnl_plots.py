import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import norm
from scipy.optimize import minimize_scalar
import os
import sys

OUTPUT_DIR = "plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BG      = "#0d1117"
PANEL   = "#161b22"
GREEN   = "#3fb950"
RED     = "#f85149"
BLUE    = "#58a6ff"
ORANGE  = "#ffa657"
PURPLE  = "#bc8cff"
GREY    = "#8b949e"
WHITE   = "#e6edf3"

plt.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    PANEL,
    "axes.edgecolor":    GREY,
    "axes.labelcolor":   WHITE,
    "text.color":        WHITE,
    "xtick.color":       GREY,
    "ytick.color":       GREY,
    "grid.color":        "#21262d",
    "grid.linewidth":    0.8,
    "font.family":       "monospace",
    "axes.titlesize":    11,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
})

def plot_state_tracking(df: pd.DataFrame, ticker_a="QQQ", ticker_b="AAPL"):
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), facecolor=BG)
    fig.subplots_adjust(hspace=0.45, top=0.94, bottom=0.06)
    fig.suptitle("KALMAN STATE-SPACE ESTIMATOR  |  Static vs Dynamic Mean (Video Concept)",
                 fontsize=13, color=WHITE, fontweight="bold", x=0.05, ha="left")

    t = np.arange(len(df))
    idx = df.index
    ax1 = axes[0]
    p_a = df[f"{ticker_a}_mid"]
    p_b = df[f"{ticker_b}_mid"]
    ax1_twin = ax1.twinx()

    ax1.plot(idx, p_a, color=BLUE, lw=1.0, label=ticker_a)
    ax1_twin.plot(idx, p_b, color=ORANGE, lw=1.0, label=ticker_b, alpha=0.85)

    ax1.set_ylabel(f"{ticker_a} Price", color=BLUE)
    ax1_twin.set_ylabel(f"{ticker_b} Price", color=ORANGE)
    ax1.tick_params(axis='y', labelcolor=BLUE)
    ax1_twin.tick_params(axis='y', labelcolor=ORANGE)
    ax1.set_title("Asset Prices", loc="left", pad=4)
    ax1.grid(True, alpha=0.4)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="upper left", framealpha=0.15, fontsize=8)

    ax2 = axes[1]
    beta     = df["beta"].values
    beta_std = df["beta_std"].values

    ax2.fill_between(idx,
                     beta - 2 * beta_std,
                     beta + 2 * beta_std,
                     alpha=0.15, color=PURPLE, label="±2σ uncertainty")
    ax2.fill_between(idx,
                     beta - beta_std,
                     beta + beta_std,
                     alpha=0.25, color=PURPLE)
    ax2.plot(idx, beta, color=PURPLE, lw=1.2, label="β_t (Kalman)")

    ax2.set_ylabel("Hedge Ratio β_t")
    ax2.set_title("Kalman-Estimated Dynamic Hedge Ratio", loc="left", pad=4)
    ax2.legend(loc="upper right", framealpha=0.15, fontsize=8)
    ax2.grid(True, alpha=0.4)

    ax3 = axes[2]
    spread = df["spread"].values
    ax3.plot(idx, spread, color=WHITE, lw=0.5, alpha=0.5, label="Spread ε_t")

    if "mu_static" in df.columns:
        ax3.plot(idx, df["mu_static"], color=GREY, lw=1.2, ls="--",
                 label="μ static (60-bar OU calibration)")
    if "mu_kalman" in df.columns:
        ax3.plot(idx, df["mu_kalman"], color=GREEN, lw=1.2,
                 label="μ Kalman (dynamic mean)")

    ax3.set_ylabel("Spread Level")
    ax3.set_title("Static vs Kalman Mean  —  Trust Model vs Trust Data", loc="left", pad=4)
    ax3.legend(loc="upper right", framealpha=0.15, fontsize=8)
    ax3.grid(True, alpha=0.4)

    ax4 = axes[3]
    z = df["spread_zscore"].values

    ax4.fill_between(idx, z, 0, where=(z > 0), alpha=0.3, color=RED, interpolate=True)
    ax4.fill_between(idx, z, 0, where=(z < 0), alpha=0.3, color=GREEN, interpolate=True)
    ax4.plot(idx, z, color=WHITE, lw=0.6, alpha=0.7)

    for level, color, label in [(1.8, ORANGE, "z* entry"), (-1.8, ORANGE, None),
                                 (0.1, GREY, "exit"), (-0.1, GREY, None)]:
        ax4.axhline(level, color=color, lw=0.8, ls="--", alpha=0.7, label=label)

    ax4.set_ylabel("Spread Z-Score")
    ax4.set_title("Kalman Spread Z-Score (demeaned by dynamic μ)", loc="left", pad=4)
    ax4.legend(loc="upper right", framealpha=0.15, fontsize=8)
    ax4.grid(True, alpha=0.4)
    ax4.set_ylim(-5, 5)

    plt.savefig(os.path.join(OUTPUT_DIR, "01_state_tracking.png"),
                dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("[plots] Saved -> plots/01_state_tracking.png")

def plot_pnl_curve(bars_df: pd.DataFrame, trades_df: pd.DataFrame, metrics: dict):
    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.50, wspace=0.35,
                            top=0.91, bottom=0.08)
    fig.suptitle("STRATEGY PERFORMANCE TEAR SHEET  |  Kalman Mean-Reversion",
                 fontsize=13, color=WHITE, fontweight="bold", x=0.05, ha="left")

    eq  = bars_df["equity"].dropna()
    idx = eq.index

    ax_eq = fig.add_subplot(gs[0, :])
    rolling_max = eq.cummax()
    drawdown    = (eq - rolling_max) / rolling_max

    ax_eq.fill_between(idx, eq.iloc[0], eq, alpha=0.12, color=GREEN)
    ax_eq.plot(idx, eq, color=GREEN, lw=1.5, label="Equity")
    ax_eq.axhline(eq.iloc[0], color=GREY, lw=0.6, ls="--", alpha=0.5)

    ax_dd = ax_eq.twinx()
    ax_dd.fill_between(idx, drawdown * 100, 0, alpha=0.25, color=RED, interpolate=True)
    ax_dd.plot(idx, drawdown * 100, color=RED, lw=0.6, alpha=0.6, label="Drawdown %")
    ax_dd.set_ylabel("Drawdown %", color=RED, fontsize=8)
    ax_dd.tick_params(axis='y', labelcolor=RED)

    if not trades_df.empty:
        for _, tr in trades_df.iterrows():
            try:
                entry_dt = bars_df.index[int(tr["entry_bar"])]
                exit_dt  = bars_df.index[int(tr["exit_bar"])]
                color    = GREEN if tr["total_pnl"] > 0 else RED
                ax_eq.axvspan(entry_dt, exit_dt, alpha=0.04, color=color)
            except (IndexError, KeyError):
                pass

    ax_eq.set_ylabel("Portfolio Equity ($)")
    ax_eq.set_title("Equity Curve  +  Drawdown Overlay", loc="left", pad=4)
    ax_eq.grid(True, alpha=0.4)
    ax_eq.legend(loc="upper left", framealpha=0.15, fontsize=8)

    ax_dist = fig.add_subplot(gs[1, 0])
    if not trades_df.empty:
        pnl = trades_df["total_pnl"]
        bins = np.linspace(pnl.min() * 1.1, pnl.max() * 1.1, 30)
        ax_dist.hist(pnl[pnl > 0], bins=bins, color=GREEN, alpha=0.7, label="Winners")
        ax_dist.hist(pnl[pnl < 0], bins=bins, color=RED,   alpha=0.7, label="Losers")
        ax_dist.axvline(pnl.mean(), color=ORANGE, lw=1.2, ls="--", label=f"Mean ${pnl.mean():.1f}")
        ax_dist.set_title("Trade PnL Distribution", loc="left", pad=4)
        ax_dist.set_xlabel("PnL ($)")
        ax_dist.legend(framealpha=0.15, fontsize=8)
        ax_dist.grid(True, alpha=0.4)

    ax_hold = fig.add_subplot(gs[1, 1])
    if not trades_df.empty:
        ax_hold.scatter(trades_df["hold_bars"], trades_df["total_pnl"],
                        c=trades_df["total_pnl"], cmap="RdYlGn",
                        vmin=-abs(trades_df["total_pnl"]).max(),
                        vmax= abs(trades_df["total_pnl"]).max(),
                        s=25, alpha=0.7, edgecolors="none")
        ax_hold.axhline(0, color=GREY, lw=0.7, ls="--")
        ax_hold.set_title("PnL vs. Hold Duration", loc="left", pad=4)
        ax_hold.set_xlabel("Hold (bars)")
        ax_hold.set_ylabel("PnL ($)")
        ax_hold.grid(True, alpha=0.4)

    ax_met = fig.add_subplot(gs[2, :])
    ax_met.axis("off")

    if metrics:
        m_text = (
            f"  Trades: {metrics.get('n_trades', 0):>6}    │    "
            f"Win Rate: {metrics.get('win_rate', 0):.1%}    │    "
            f"Profit Factor: {metrics.get('profit_factor', 0):.2f}    │    "
            f"Sharpe: {metrics.get('sharpe_ratio', 0):.3f}    │    "
            f"Max DD: {metrics.get('max_drawdown', 0):.2%}    │    "
            f"Calmar: {metrics.get('calmar_ratio', 0):.3f}    │    "
            f"Total PnL: ${metrics.get('total_pnl', 0):,.2f}"
        )
        ax_met.text(0.02, 0.55, m_text, transform=ax_met.transAxes,
                    fontsize=8.5, color=WHITE, fontfamily="monospace",
                    bbox=dict(facecolor=PANEL, edgecolor=ORANGE, pad=8, alpha=0.9))

    plt.savefig(os.path.join(OUTPUT_DIR, "02_pnl_curve.png"),
                dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("[plots] Saved -> plots/02_pnl_curve.png")


def plot_friction_impact(surface_df: pd.DataFrame, base_sharpe: float = None):

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG)
    fig.suptitle("FRICTION IMPACT ANALYSIS  |  Strategy Economic Moat",
                 fontsize=13, color=WHITE, fontweight="bold", x=0.05, ha="left")
    fig.subplots_adjust(wspace=0.35, top=0.87, bottom=0.12)

    pivot    = surface_df.pivot_table(index="cost_z", columns="sigma_eq", values="profit_rate")
    cost_arr = surface_df["cost_z"].unique()
    cost_arr.sort()
    ax1 = axes[0]
    sigma_vals  = sorted(surface_df["sigma_eq"].unique())
    n_lines     = len(sigma_vals)
    colours     = plt.cm.cool(np.linspace(0.2, 0.9, n_lines))

    for i, sv in enumerate(sigma_vals[::max(1, n_lines//5)]):
        sub = surface_df[surface_df["sigma_eq"].round(8) == round(sv, 8)]
        if len(sub) > 1:
            ax1.plot(sub["cost_z"], sub["profit_rate"],
                     color=colours[i], lw=1.2, alpha=0.85,
                     label=f"σ_eq={sv:.4f}")

    ax1.axhline(0, color=RED, lw=0.8, ls="--", alpha=0.7)
    ax1.set_xlabel("Transaction Cost (z-score units)")
    ax1.set_ylabel("Profit Rate (per bar)")
    ax1.set_title("Profit Rate vs. Transaction Cost", loc="left", pad=4)
    ax1.legend(fontsize=7, framealpha=0.15, ncol=2)
    ax1.grid(True, alpha=0.4)

    ax1.axvspan(ax1.get_xlim()[0] if ax1.get_xlim()[0] > 0 else 0,
                ax1.get_xlim()[1] * 0.3, alpha=0.05, color=GREEN)

    ax2 = axes[1]
    sub_mid = surface_df[surface_df["sigma_eq"] ==
                         surface_df["sigma_eq"].unique()[len(surface_df["sigma_eq"].unique())//2]]

    ax2.plot(sub_mid["cost_z"], sub_mid["z_star"],
             color=BLUE, lw=1.5, label="Optimal z* threshold")
    ax2.axhline(2.0, color=ORANGE, lw=0.9, ls="--", alpha=0.7, label="Naive ±2σ rule")
    ax2.fill_between(sub_mid["cost_z"], sub_mid["z_star"], 2.0,
                     where=(sub_mid["z_star"] > 2.0), alpha=0.1, color=ORANGE,
                     label="Waiting too long (lost PnL)")
    ax2.fill_between(sub_mid["cost_z"], sub_mid["z_star"], 2.0,
                     where=(sub_mid["z_star"] < 2.0), alpha=0.1, color=GREEN,
                     label="Entering too early (cost drag)")
    ax2.set_xlabel("Transaction Cost (z-score units)")
    ax2.set_ylabel("Optimal Entry Threshold z*")
    ax2.set_title("Optimal Threshold vs. Cost  (Naive ±2σ Benchmark)", loc="left", pad=4)
    ax2.legend(fontsize=8, framealpha=0.15)
    ax2.grid(True, alpha=0.4)

    plt.savefig(os.path.join(OUTPUT_DIR, "03_friction_impact.png"),
                dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("[plots] Saved -> plots/03_friction_impact.png")


def plot_optimal_surface(surface_df: pd.DataFrame):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(12, 8), facecolor=BG)
    ax  = fig.add_subplot(111, projection="3d", facecolor=PANEL)
    fig.suptitle("OPTIMAL BOUNDARY SURFACE  |  z*(θ, σ_eq)",
                 fontsize=13, color=WHITE, fontweight="bold", x=0.05, ha="left")

    pivot     = surface_df.pivot_table(index="cost_z", columns="sigma_eq", values="z_star")
    X, Y      = np.meshgrid(pivot.columns.values, pivot.index.values)
    Z         = pivot.values

    cmap = LinearSegmentedColormap.from_list("arb", [GREEN, BLUE, PURPLE])
    surf = ax.plot_surface(X, Y, Z, cmap=cmap, alpha=0.85,
                           linewidth=0, antialiased=True)

    ax.set_xlabel("σ_eq", color=WHITE, labelpad=10)
    ax.set_ylabel("Cost (z units)", color=WHITE, labelpad=10)
    ax.set_zlabel("Optimal z*", color=WHITE, labelpad=10)
    ax.tick_params(colors=GREY)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(GREY)
    ax.yaxis.pane.set_edgecolor(GREY)
    ax.zaxis.pane.set_edgecolor(GREY)

    cb = fig.colorbar(surf, ax=ax, fraction=0.02, pad=0.06)
    cb.ax.yaxis.set_tick_params(color=GREY)
    cb.set_label("Optimal Entry z*", color=WHITE)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=GREY)

    plt.savefig(os.path.join(OUTPUT_DIR, "04_optimal_surface.png"),
                dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print("[plots] Saved -> plots/04_optimal_surface.png")


def run_all_plots(bars_df, trades_df, metrics, surface_df,
                  ticker_a: str = "XOM", ticker_b: str = "CVX"):
    print("\n[plots] Generating all tear sheet plots ...")
    plot_state_tracking(bars_df, ticker_a=ticker_a, ticker_b=ticker_b)
    plot_pnl_curve(bars_df, trades_df, metrics)
    plot_friction_impact(surface_df)
    plot_optimal_surface(surface_df)
    print("[plots] All plots complete -> ./plots/")


if __name__ == "__main__":
    print("Run via master runner: python run_all.py")
