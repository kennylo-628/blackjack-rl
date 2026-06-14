# Blackjack Betting Strategy Analysis via Reinforcement Learning

**SDSC4009 — Data Intelligence in Action | City University of Hong Kong**

## Overview

A controlled large-scale simulation comparing six betting strategies in six-deck blackjack. Uses a two-layer architecture that isolates bet sizing from play decisions: a Q-Learning play agent (42% win rate, matching theoretical optimum) is shared across all strategies, ensuring all performance differences are attributable solely to bet sizing. 500 players x 500 hands x 6 strategies = 1.5 million total hands.

> **The RL Betting Agent autonomously discovers card-counting behaviour** — betting more when the True Count is high — without ever being programmed with the concept of card counting. This emergent behaviour confirms that True Count carries genuine information about deck favourability.

## Architecture

```
Layer 1: Q-Learning Play Agent (shared)
    State: (player_sum, dealer_upcard, usable_ace, true_count)
    Actions: Hit, Stand, Double, Split
    Training: 500,000 episodes → 41.8% win rate

Layer 2: Six Betting Strategies (compared)
    ┌──────────────────┬─────────────────┬──────────────────┐
    │ Flat Betting      │ Martingale      │ Anti-Martingale  │
    │ (baseline)        │ (aggressive)    │ (momentum)       │
    ├──────────────────┼─────────────────┼──────────────────┤
    │ Hi-Lo Counting    │ Kelly Criterion │ RL Betting Agent │
    │ (information)     │ (mathematical)  │ (AI-learned)     │
    └──────────────────┴─────────────────┴──────────────────┘
```

## Results

| Strategy | Mean Final Bankroll | Std Dev | Ruin Rate | p-value vs Flat |
|----------|-------------------|---------|-----------|-----------------|
| Flat Betting | $703 | $233 | 0.0% | — |
| Kelly Criterion | $700 | $230 | 0.0% | 0.810 (ns) |
| RL Betting Agent | $632 | $369 | 6.0% | < 0.001 *** |
| Hi-Lo Counting | $589 | $364 | 11.2% | < 0.001 *** |
| Anti-Martingale | $541 | $385 | 13.4% | < 0.001 *** |
| Martingale | $501 | $905 | 72.8% | < 0.001 *** |

## Key Findings

1. **Conservative strategies dominate**: Flat Betting and Kelly achieve 0% ruin rate and the highest mean bankrolls
2. **Martingale is catastrophic**: 72.8% bankruptcy rate, worst mean bankroll despite highest total wagers
3. **Kelly Criterion = Flat Betting** (p = 0.81): mathematical optimality is inaccessible in negative-EV games
4. **RL agent rediscovers card counting**: bets more at high True Count without being taught to
5. **No strategy overcomes the house edge**: all produce negative mean returns (-29.7% to -49.9%)

## Visualisations

### Bankroll Trajectories (Median +/- IQR)
![Bankroll Trajectories](experiments/plots/1_bankroll_trajectory.png)

### Survival Curves
![Survival Curves](experiments/plots/2_survival_curves.png)

### Final Bankroll Distribution
![Final Bankroll Distribution](experiments/plots/3_final_bankroll_dist.png)

### Risk-Return Scatter
![Risk-Return Scatter](experiments/plots/4_risk_return.png)

### Bet Sizing by True Count (Hi-Lo vs RL — Emergent Behaviour)
![Bet Sizing by True Count](experiments/plots/5_bet_sizing_by_count.png)

## Game Environment

- 6 decks (312 cards), cut card at position 260
- Dealer hits on soft 17, peeks for blackjack
- Player actions: Hit, Stand, Double Down, Split (once)
- Blackjack pays 3:2
- Table limits: $10 min, $500 max
- Hi-Lo running count tracked automatically

## Q-Learning Play Agent

- **State**: (player_sum, dealer_upcard, usable_ace, true_count_discretised) — 3,960 states
- **Actions**: 4 (Hit, Stand, Double, Split)
- **Training**: epsilon-greedy, epsilon: 1.0 → 0.05 over 500,000 episodes, alpha=0.01, gamma=0.99
- **Result**: 41.8% win rate (theoretical optimum ~ 42%)

## RL Betting Agent

- **State**: (true_count[-5,+5], bankroll_ratio_bin, shoe_depth_bin)
- **Actions**: 5 discrete bet levels (1x-5x base bet)
- **Training**: 200,000 sessions on frozen play agent, alpha=0.05, gamma=0.95
- **Emergent behaviour**: independently learns to bet more at positive True Counts

## Tech Stack

Python 3, NumPy, Matplotlib, Seaborn, pandas, SciPy, tqdm

## Quick Start

```bash
pip install -r requirements.txt

# Train play agent
python training/train_play_agent.py

# Run all simulations
python training/run_simulations.py
```

## Project Structure

```
blackjack-rl/
├── environments/       # Custom 6-deck Blackjack env with cut card + Hi-Lo count
├── agents/             # Q-Learning play agent
├── betting/            # 5 fixed strategies + RL betting agent
├── training/           # Training and simulation scripts
├── analysis/           # Statistical analysis and visualisation
├── experiments/
│   ├── plots/          # 5 generated PNG plots
│   └── results/        # CSV summary + pickled agents
├── tests/              # Unit tests
├── notebooks/          # Exploration notebooks
├── utils/              # Helper functions
└── requirements.txt
```

## References

1. Thorp, E.O. (1962). *Beat the Dealer*.
2. Sutton, R.S. & Barto, A.G. (2018). *Reinforcement Learning: An Introduction*.
3. Farama Gymnasium Blackjack-v1.
4. Watkins, C.J.C.H. & Dayan, P. (1992). Q-Learning.
5. Kelly, J.L. (1956). A new interpretation of information rate.

## Author

Kenneth Lo — BSc Data Science, City University of Hong Kong
