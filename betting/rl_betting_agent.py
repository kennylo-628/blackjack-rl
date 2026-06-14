"""
RL Betting Agent — learns optimal bet sizing.

State: (true_count_discretised, bankroll_ratio_bin, shoe_depth_bin)
Action: discrete bet levels [1×, 2×, 3×, 4×, 5×] base bet

This agent learns WHEN to bet big and when to bet small,
combining card counting information with bankroll management.
"""

import numpy as np
import pickle
from collections import defaultdict
from tqdm import tqdm

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from environments.blackjack_env import BlackjackEnv, STAND
from agents.q_learning_agent import QLearningPlayAgent


# Discrete bet levels as multiples of base_bet
BET_MULTIPLIERS = [1, 2, 3, 4, 5]
N_ACTIONS = len(BET_MULTIPLIERS)


def discretise_state(true_count: float, bankroll_ratio: float, shoe_depth: float) -> tuple:
    """Convert continuous values to discrete bins for Q-table."""
    tc_bin = int(np.clip(round(true_count), -5, 5))              # -5 to +5
    br_bin = int(np.clip(bankroll_ratio * 4, 0, 7))              # 8 bins: 0-0.25, 0.25-0.5, ...2+
    sd_bin = int(np.clip(shoe_depth * 4, 0, 3))                  # 4 bins: early, mid, late, deep
    return (tc_bin, br_bin, sd_bin)


class RLBettingAgent:
    """
    Q-Learning agent that learns bet sizing.
    Uses a pre-trained play agent for hand decisions.
    """

    def __init__(
        self,
        base_bet: float = 10.0,
        min_bet: float = 10.0,
        max_bet: float = 500.0,
        alpha: float = 0.05,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9998,
    ):
        self.base_bet = base_bet
        self.min_bet = min_bet
        self.max_bet = max_bet
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.q_table: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(N_ACTIONS))
        self.training_rewards: list[float] = []

    @property
    def name(self):
        return "RL Betting Agent"

    def get_bet(self, info: dict) -> float:
        state = discretise_state(
            info.get("true_count", 0),
            info.get("bankroll_ratio", 1.0),
            info.get("shoe_depth", 0.0),
        )
        action = self._greedy_action(state)
        multiplier = BET_MULTIPLIERS[action]
        bet = self.base_bet * multiplier
        return float(np.clip(bet, self.min_bet, min(self.max_bet, info["bankroll"])))

    def _select_action(self, state: tuple, training: bool = True) -> int:
        if training and np.random.random() < self.epsilon:
            return np.random.randint(N_ACTIONS)
        return int(np.argmax(self.q_table[state]))

    def _greedy_action(self, state: tuple) -> int:
        return self._select_action(state, training=False)

    def _update(self, state, action, reward, next_state, done):
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])
        self.q_table[state][action] += self.alpha * (target - self.q_table[state][action])
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def train(
        self,
        play_agent: QLearningPlayAgent,
        n_episodes: int = 200_000,
        initial_bankroll: float = 1000.0,
        seed: int = 42,
        log_interval: int = 5_000,
    ):
        """Train the betting agent using a pre-trained play agent."""
        print(f"Training RL Betting Agent for {n_episodes:,} episodes...")

        episode_rewards = []

        for ep in tqdm(range(n_episodes), desc="Training Betting Agent"):
            env = BlackjackEnv(initial_bankroll=initial_bankroll, seed=seed + ep)
            session_reward = 0.0

            # Play one shoe (~26 hands before cut card)
            hands_in_session = 0
            while not env.shoe.needs_reshuffle and env.bankroll >= self.min_bet and hands_in_session < 30:
                # Get betting state BEFORE new hand
                br_ratio = env.bankroll / env.initial_bankroll
                bet_state = discretise_state(
                    env.shoe.true_count,
                    br_ratio,
                    env.shoe.cards_dealt / env.shoe.cut_card_pos,
                )
                action = self._select_action(bet_state, training=True)
                multiplier = BET_MULTIPLIERS[action]
                bet = float(np.clip(
                    self.base_bet * multiplier,
                    self.min_bet,
                    min(self.max_bet, env.bankroll)
                ))

                obs = env.new_hand(bet=bet)
                play_state = env.state_tuple()

                # Dealer peek: if dealer has blackjack, resolve immediately
                if obs.get("dealer_blackjack", False):
                    player_bj = (obs["player_sum"] == 21 and len(env.hands[0].cards) == 2)
                    hand_reward = 0.0 if player_bj else -bet
                else:
                    # Play hand with trained play agent
                    done = False
                    hand_reward = 0.0
                    while not done:
                        valid = obs["valid_actions"]
                        play_action = play_agent.greedy_action(play_state, valid)
                        obs, reward, done, info = env.step(play_action)
                        play_state = env.state_tuple()
                        hand_reward += reward

                # Update betting Q-table
                next_br_ratio = env.bankroll / env.initial_bankroll
                next_bet_state = discretise_state(
                    env.shoe.true_count,
                    next_br_ratio,
                    env.shoe.cards_dealt / env.shoe.cut_card_pos,
                )
                self._update(bet_state, action, hand_reward, next_bet_state, done=False)
                session_reward += hand_reward
                hands_in_session += 1

            episode_rewards.append(session_reward)

            if (ep + 1) % log_interval == 0:
                avg = np.mean(episode_rewards[-log_interval:])
                self.training_rewards.append(avg)

        print(f"Training complete. Final avg session reward: {np.mean(episode_rewards[-5_000:]):.2f}")
        return self.training_rewards

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"q_table": dict(self.q_table), "epsilon": self.epsilon_min}, f)
        print(f"RL Betting Agent saved to {path}")

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(N_ACTIONS), data["q_table"])
        self.epsilon = data.get("epsilon", self.epsilon_min)
        print(f"RL Betting Agent loaded from {path}")
