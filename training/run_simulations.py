"""
Run large-scale simulations comparing all betting strategies.
Simulates 500 players × 500 hands each, tracks full bankroll history.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from tqdm import tqdm

from environments.blackjack_env import BlackjackEnv
from agents.q_learning_agent import QLearningPlayAgent
from betting.strategies import get_all_strategies
from betting.rl_betting_agent import RLBettingAgent, discretise_state


# ── Configuration ──────────────────────────────────────────────────────────
N_PLAYERS     = 500      # simulated players per strategy
N_HANDS       = 500      # hands per player session
INITIAL_BK    = 1000.0   # starting bankroll
BASE_BET      = 10.0
MIN_BET       = 10.0
MAX_BET       = 500.0


def play_session(
    play_agent: QLearningPlayAgent,
    betting_strategy,
    initial_bankroll: float,
    n_hands: int,
    seed: int,
) -> dict:
    """
    Simulate one player session with a given betting strategy.
    Returns detailed session statistics.
    """
    env = BlackjackEnv(
        initial_bankroll=initial_bankroll,
        min_bet=MIN_BET,
        max_bet=MAX_BET,
        seed=seed,
    )

    bankroll_history = [initial_bankroll]
    bet_history      = []
    reward_history   = []
    count_history    = []

    consecutive_wins  = 0
    consecutive_losses = 0
    last_result = None
    last_bet    = BASE_BET

    for hand_idx in range(n_hands):
        if env.bankroll < MIN_BET:
            break   # bankroll exhausted — player out

        # Build info dict for betting strategy
        info_for_bet = {
            "bankroll":           env.bankroll,
            "initial_bankroll":   initial_bankroll,
            "true_count":         env.shoe.true_count,
            "shoe_depth":         env.shoe.cards_dealt / env.shoe.cut_card_pos,
            "last_result":        last_result,
            "last_bet":           last_bet,
            "min_bet":            MIN_BET,
            "max_bet":            MAX_BET,
            "consecutive_wins":   consecutive_wins,
            "consecutive_losses": consecutive_losses,
            "bankroll_ratio":     env.bankroll / initial_bankroll,
        }

        # Get bet from strategy
        if hasattr(betting_strategy, 'get_bet'):
            bet = betting_strategy.get_bet(info_for_bet)
        else:
            bet = BASE_BET

        count_history.append(env.shoe.true_count)
        bet_history.append(bet)

        # Play hand
        obs = env.new_hand(bet=bet)
        play_state = env.state_tuple()
        hand_reward = 0.0

        # Dealer peek: if dealer has blackjack, hand is resolved instantly
        # 莊家blackjack → 閒家無動作，直接結算
        if obs.get("dealer_blackjack", False):
            player_bj = (obs["player_sum"] == 21 and len(env.hands[0].cards) == 2)
            hand_reward = 0.0 if player_bj else -bet
        else:
            done = False
            while not done:
                valid = obs["valid_actions"]
                action = play_agent.greedy_action(play_state, valid)
                obs, reward, done, info = env.step(action)
                play_state = env.state_tuple()
                hand_reward += reward

        reward_history.append(hand_reward)
        bankroll_history.append(env.bankroll)

        # Update streak tracking
        if hand_reward > 0:
            last_result = "win"
            consecutive_wins += 1
            consecutive_losses = 0
        elif hand_reward < 0:
            last_result = "loss"
            consecutive_losses += 1
            consecutive_wins = 0
        else:
            last_result = "push"
            consecutive_wins = 0
            consecutive_losses = 0

        last_bet = bet

    # ── Compute session statistics ────────────────────────────────────────
    rewards = np.array(reward_history)
    bets    = np.array(bet_history)
    bkroll  = np.array(bankroll_history)

    hands_played = len(rewards)
    wins   = (rewards > 0).sum()
    losses = (rewards < 0).sum()
    pushes = (rewards == 0).sum()

    return {
        "final_bankroll":      env.bankroll,
        "max_bankroll":        bkroll.max(),
        "min_bankroll":        bkroll.min(),
        "hands_played":        hands_played,
        "win_rate":            wins / hands_played if hands_played > 0 else 0,
        "loss_rate":           losses / hands_played if hands_played > 0 else 0,
        "push_rate":           pushes / hands_played if hands_played > 0 else 0,
        "total_wagered":       bets.sum(),
        "net_profit":          env.bankroll - initial_bankroll,
        "roi":                 (env.bankroll - initial_bankroll) / initial_bankroll,
        "bankroll_history":    bkroll.tolist(),
        "bet_history":         bets.tolist(),
        "reward_history":      rewards.tolist(),
        "count_history":       count_history,
        "ruined":              env.bankroll < MIN_BET,
    }


def run_all_simulations(play_agent, rl_bet_agent):
    """Run simulations for all strategies and return results."""
    strategies = get_all_strategies(
        base_bet=BASE_BET, min_bet=MIN_BET, max_bet=MAX_BET
    )
    strategies.append(rl_bet_agent)   # add RL betting agent

    all_results = {}

    for strategy in strategies:
        print(f"\n{'─'*50}")
        print(f"Simulating: {strategy.name}")
        print(f"{'─'*50}")

        results = []
        for player_id in tqdm(range(N_PLAYERS), desc=strategy.name):
            seed = player_id * 1000 + hash(strategy.name) % 1000
            result = play_session(
                play_agent=play_agent,
                betting_strategy=strategy,
                initial_bankroll=INITIAL_BK,
                n_hands=N_HANDS,
                seed=seed,
            )
            result["player_id"] = player_id
            results.append(result)

        all_results[strategy.name] = results

        # Quick summary
        final_bks  = [r["final_bankroll"] for r in results]
        win_rates  = [r["win_rate"] for r in results]
        ruin_count = sum(r["ruined"] for r in results)
        print(f"  Avg final bankroll: ${np.mean(final_bks):.0f} ± ${np.std(final_bks):.0f}")
        print(f"  Avg win rate:       {np.mean(win_rates):.2%}")
        print(f"  Players ruined:     {ruin_count}/{N_PLAYERS} ({ruin_count/N_PLAYERS:.1%})")

    return all_results


def save_summary(all_results: dict, path: str):
    """Save summary statistics to CSV."""
    rows = []
    for strategy_name, results in all_results.items():
        for r in results:
            rows.append({
                "strategy":        strategy_name,
                "player_id":       r["player_id"],
                "final_bankroll":  r["final_bankroll"],
                "net_profit":      r["net_profit"],
                "roi":             r["roi"],
                "win_rate":        r["win_rate"],
                "hands_played":    r["hands_played"],
                "total_wagered":   r["total_wagered"],
                "ruined":          r["ruined"],
                "max_bankroll":    r["max_bankroll"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"\nSummary saved to {path}")
    return df


if __name__ == "__main__":
    os.makedirs("experiments/results", exist_ok=True)

    # Load agents
    play_agent = QLearningPlayAgent()
    play_agent.load("experiments/results/play_agent.pkl")

    rl_bet_agent = RLBettingAgent(base_bet=BASE_BET, min_bet=MIN_BET, max_bet=MAX_BET)
    rl_bet_agent.load("experiments/results/rl_betting_agent.pkl")

    # Run simulations
    all_results = run_all_simulations(play_agent, rl_bet_agent)

    # Save summary
    df = save_summary(all_results, "experiments/results/simulation_summary.csv")
    print("\n=== FINAL COMPARISON ===")
    summary = df.groupby("strategy").agg(
        avg_final_bankroll=("final_bankroll", "mean"),
        std_final_bankroll=("final_bankroll", "std"),
        avg_win_rate=("win_rate", "mean"),
        ruin_rate=("ruined", "mean"),
        avg_roi=("roi", "mean"),
    ).round(4)
    print(summary.to_string())

    import pickle
    with open("experiments/results/all_results.pkl", "wb") as f:
        pickle.dump(all_results, f)
    print("\nFull results saved to experiments/results/all_results.pkl")
