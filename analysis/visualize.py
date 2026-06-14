"""
Visualization suite for Blackjack Betting Strategy Analysis.

Produces 5 publication-quality charts:
  1. Bankroll trajectory (median ± IQR)
  2. Survival curves (Kaplan-Meier style)
  3. Final bankroll distribution (violin plot)
  4. Risk vs Return scatter
  5. Bet sizing by True Count heatmap
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

# ── Style ──────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
PALETTE = {
    "Flat Betting":     "#2196F3",   # blue
    "Martingale":       "#F44336",   # red
    "Anti-Martingale":  "#FF9800",   # orange
    "Hi-Lo Counting":   "#4CAF50",   # green
    "Kelly Criterion":  "#9C27B0",   # purple
    "RL Betting Agent": "#00BCD4",   # cyan
}
STRATEGY_ORDER = [
    "Flat Betting", "Martingale", "Anti-Martingale",
    "Hi-Lo Counting", "Kelly Criterion", "RL Betting Agent"
]


# ---------------------------------------------------------------------------
# 1. Bankroll Trajectory
# ---------------------------------------------------------------------------

def plot_bankroll_trajectory(all_results: dict, save_path: str):
    fig, ax = plt.subplots(figsize=(12, 6))

    for strategy in STRATEGY_ORDER:
        if strategy not in all_results:
            continue
        results = all_results[strategy]
        # Pad / truncate all histories to the same length
        max_len = max(len(r["bankroll_history"]) for r in results)
        padded = []
        for r in results:
            h = r["bankroll_history"]
            if len(h) < max_len:
                h = h + [h[-1]] * (max_len - len(h))
            padded.append(h[:max_len])

        arr = np.array(padded)   # (n_players, max_len)
        median = np.median(arr, axis=0)
        q25    = np.percentile(arr, 25, axis=0)
        q75    = np.percentile(arr, 75, axis=0)

        x = np.arange(max_len)
        color = PALETTE[strategy]
        ax.plot(x, median, label=strategy, color=color, linewidth=2)
        ax.fill_between(x, q25, q75, color=color, alpha=0.15)

    ax.axhline(1000, color="black", linestyle="--", linewidth=1, alpha=0.5, label="Initial bankroll ($1000)")
    ax.set_xlabel("Hands Played", fontsize=13)
    ax.set_ylabel("Bankroll ($)", fontsize=13)
    ax.set_title("Bankroll Trajectory by Betting Strategy\n(Median ± IQR across 500 simulated players)", fontsize=14)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_xlim(0, max_len - 1)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# 2. Survival Curves  (fraction of players still in game)
# ---------------------------------------------------------------------------

def plot_survival_curves(all_results: dict, save_path: str):
    fig, ax = plt.subplots(figsize=(12, 6))

    for strategy in STRATEGY_ORDER:
        if strategy not in all_results:
            continue
        results = all_results[strategy]
        max_len = max(len(r["bankroll_history"]) for r in results)
        n = len(results)

        # At each hand, count players with bankroll >= min_bet
        survival = np.ones((n, max_len))
        for i, r in enumerate(results):
            h = np.array(r["bankroll_history"])
            for t in range(max_len):
                if t < len(h):
                    survival[i, t] = 1 if h[t] >= 10 else 0
                else:
                    survival[i, t] = survival[i, t-1]   # keep last state

        mean_survival = survival.mean(axis=0)
        ax.plot(np.arange(max_len), mean_survival,
                label=strategy, color=PALETTE[strategy], linewidth=2)

    ax.set_xlabel("Hands Played", fontsize=13)
    ax.set_ylabel("Fraction of Players Solvent", fontsize=13)
    ax.set_title("Survival Curves by Betting Strategy\n(Fraction of 500 players still able to bet)", fontsize=14)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# 3. Final Bankroll Distribution (violin)
# ---------------------------------------------------------------------------

def plot_final_bankroll_distribution(df: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(13, 6))

    data_list = []
    label_list = []
    for strategy in STRATEGY_ORDER:
        sub = df[df["strategy"] == strategy]["final_bankroll"]
        if len(sub) > 0:
            data_list.append(sub.values)
            label_list.append(strategy)

    colors = [PALETTE[s] for s in label_list]
    parts = ax.violinplot(data_list, positions=range(len(label_list)),
                          showmedians=True, showextrema=True)

    for i, (pc, color) in enumerate(zip(parts["bodies"], colors)):
        pc.set_facecolor(color)
        pc.set_alpha(0.6)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(2)
    parts["cmaxes"].set_color("grey")
    parts["cmins"].set_color("grey")
    parts["cbars"].set_color("grey")

    ax.axhline(1000, color="black", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xticks(range(len(label_list)))
    ax.set_xticklabels(label_list, rotation=20, ha="right", fontsize=11)
    ax.set_ylabel("Final Bankroll ($)", fontsize=13)
    ax.set_title("Final Bankroll Distribution after 500 Hands\n(Violin plot: width = density, horizontal line = median)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# 4. Risk vs Return Scatter
# ---------------------------------------------------------------------------

def plot_risk_return(df: pd.DataFrame, save_path: str):
    fig, ax = plt.subplots(figsize=(9, 7))

    for strategy in STRATEGY_ORDER:
        sub = df[df["strategy"] == strategy]
        if len(sub) == 0:
            continue
        x = sub["final_bankroll"].std()           # risk: std dev
        y = sub["final_bankroll"].mean()           # return: mean final bankroll
        ruin = sub["ruined"].mean()

        color = PALETTE[strategy]
        size  = 200 + ruin * 1500                 # bigger = higher ruin rate
        ax.scatter(x, y, s=size, color=color, alpha=0.85, edgecolors="white", linewidth=1.5, zorder=3)
        ax.annotate(
            strategy,
            (x, y),
            textcoords="offset points",
            xytext=(8, 5),
            fontsize=10,
            color=color,
            fontweight="bold",
        )

    ax.axhline(1000, color="black", linestyle="--", alpha=0.4, linewidth=1)
    ax.set_xlabel("Risk (Std Dev of Final Bankroll, $)", fontsize=13)
    ax.set_ylabel("Average Final Bankroll ($)", fontsize=13)
    ax.set_title("Risk vs Return Profile\n(Dot size ∝ ruin rate)", fontsize=14)

    # Legend for dot size
    for rr, label in [(0.01, "~1% ruin"), (0.2, "~20% ruin"), (0.7, "~70% ruin")]:
        ax.scatter([], [], s=200 + rr*1500, color="grey", alpha=0.6, label=label)
    ax.legend(title="Ruin Rate", fontsize=9, title_fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# 5. Bet Sizing by True Count (Hi-Lo vs RL Agent)
# ---------------------------------------------------------------------------

def plot_bet_sizing_by_count(all_results: dict, save_path: str):
    """Show how Hi-Lo Counting and RL Agent adjust bets with True Count."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, strategy in zip(axes, ["Hi-Lo Counting", "RL Betting Agent"]):
        if strategy not in all_results:
            continue
        results = all_results[strategy]

        counts = []
        bets   = []
        for r in results[:100]:   # use first 100 players for clarity
            counts.extend(r["count_history"])
            bets.extend(r["bet_history"])

        counts = np.array(counts)
        bets   = np.array(bets)

        # Bin by true count
        tc_bins = np.arange(-5.5, 6.5, 1)
        tc_centers = np.arange(-5, 6)
        mean_bets  = []
        std_bets   = []
        for tc in tc_centers:
            mask = (counts >= tc - 0.5) & (counts < tc + 0.5)
            if mask.sum() > 0:
                mean_bets.append(bets[mask].mean())
                std_bets.append(bets[mask].std())
            else:
                mean_bets.append(np.nan)
                std_bets.append(0)

        mean_bets = np.array(mean_bets)
        std_bets  = np.array(std_bets)

        color = PALETTE[strategy]
        ax.bar(tc_centers, mean_bets, width=0.8, color=color, alpha=0.7, label="Mean Bet")
        ax.errorbar(tc_centers, mean_bets, yerr=std_bets, fmt="none",
                    color="black", capsize=4, linewidth=1.5)

        ax.axhline(10, color="grey", linestyle="--", linewidth=1, alpha=0.6, label="Min bet ($10)")
        ax.set_xlabel("True Count (Hi-Lo)", fontsize=12)
        ax.set_ylabel("Average Bet ($)", fontsize=12)
        ax.set_title(f"{strategy}\nBet Sizing by True Count", fontsize=13)
        ax.set_xlim(-6, 6)
        ax.legend(fontsize=9)

    plt.suptitle("How Intelligent Strategies Adjust Bets with Card Count", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results_dir = "experiments/results"
    plots_dir   = "experiments/plots"
    os.makedirs(plots_dir, exist_ok=True)

    # Load data
    with open(f"{results_dir}/all_results.pkl", "rb") as f:
        all_results = pickle.load(f)
    df = pd.read_csv(f"{results_dir}/simulation_summary.csv")

    print("Generating visualizations...")

    plot_bankroll_trajectory(all_results, f"{plots_dir}/1_bankroll_trajectory.png")
    plot_survival_curves(all_results, f"{plots_dir}/2_survival_curves.png")
    plot_final_bankroll_distribution(df, f"{plots_dir}/3_final_bankroll_dist.png")
    plot_risk_return(df, f"{plots_dir}/4_risk_return.png")
    plot_bet_sizing_by_count(all_results, f"{plots_dir}/5_bet_sizing_by_count.png")

    print("\nAll visualizations saved to experiments/plots/")
