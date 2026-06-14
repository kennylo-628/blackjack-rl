"""
Q-Learning Play Agent for Blackjack.

Learns optimal hit/stand/double/split decisions.
State: (player_sum, dealer_upcard, usable_ace, true_count)
"""

import numpy as np
import pickle
from collections import defaultdict
from tqdm import tqdm

import sys
sys.path.insert(0, '..')
from environments.blackjack_env import BlackjackEnv, HIT, STAND, DOUBLE, SPLIT


class QLearningPlayAgent:
    """
    Tabular Q-Learning agent for play decisions.

    State space: player_sum (4-21) × dealer_upcard (1-10) × usable_ace (0,1) × true_count (-5..5)
    = 18 × 10 × 2 × 11 = 3,960 states
    Action space: Hit(0), Stand(1), Double(2), Split(3)
    """

    def __init__(
        self,
        alpha: float = 0.01,       # learning rate
        gamma: float = 0.99,       # discount factor
        epsilon: float = 1.0,      # initial exploration rate
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9999,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table: state → [Q(s, a0), Q(s, a1), Q(s, a2), Q(s, a3)]
        self.q_table: dict[tuple, np.ndarray] = defaultdict(lambda: np.zeros(4))
        self.training_rewards: list[float] = []

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state: tuple, valid_actions: list[int], training: bool = True) -> int:
        if training and np.random.random() < self.epsilon:
            return np.random.choice(valid_actions)
        q_vals = self.q_table[state].copy()
        # Mask invalid actions
        mask = np.full(4, -np.inf)
        for a in valid_actions:
            mask[a] = q_vals[a]
        return int(np.argmax(mask))

    def greedy_action(self, state: tuple, valid_actions: list[int]) -> int:
        return self.select_action(state, valid_actions, training=False)

    # ------------------------------------------------------------------
    # Q-Learning update
    # ------------------------------------------------------------------

    def update(self, state, action, reward, next_state, done, next_valid_actions):
        if done:
            target = reward
        else:
            next_q = self.q_table[next_state]
            best_next = max(next_q[a] for a in next_valid_actions)
            target = reward + self.gamma * best_next

        self.q_table[state][action] += self.alpha * (target - self.q_table[state][action])

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        n_episodes: int = 500_000,
        initial_bankroll: float = 100_000,   # large bankroll so it never runs out
        bet: float = 10.0,
        seed: int = 42,
        log_interval: int = 10_000,
    ):
        """Train the agent for n_episodes hands."""
        env = BlackjackEnv(initial_bankroll=initial_bankroll, seed=seed)
        episode_rewards = []

        print(f"Training Q-Learning Play Agent for {n_episodes:,} episodes...")

        for ep in tqdm(range(n_episodes), desc="Training"):
            # Auto-reshuffle if bankroll somehow depletes (shouldn't happen with large bankroll)
            if env.bankroll < bet:
                env.reset_session()

            obs = env.new_hand(bet=bet)
            state = (obs["player_sum"], obs["dealer_upcard"], obs["usable_ace"], obs["true_count"])
            ep_reward = 0.0

            # Dealer peek: if dealer has blackjack, hand is already resolved
            if obs.get("dealer_blackjack", False):
                ep_reward = 0.0 if obs["player_sum"] == 21 and len(env.hands[0].cards) == 2 else -bet
            else:
                done = False
                while not done:
                    valid = obs["valid_actions"]
                    action = self.select_action(state, valid, training=True)
                    obs, reward, done, info = env.step(action)
                    next_state = (obs["player_sum"], obs["dealer_upcard"], obs["usable_ace"], obs["true_count"])
                    next_valid = obs["valid_actions"]
                    self.update(state, action, reward, next_state, done, next_valid)
                    state = next_state
                    ep_reward += reward

            episode_rewards.append(ep_reward)

            if (ep + 1) % log_interval == 0:
                avg = np.mean(episode_rewards[-log_interval:])
                self.training_rewards.append(avg)

        print(f"Training complete. Final avg reward (last 10K): {np.mean(episode_rewards[-10_000:]):.4f}")
        return self.training_rewards

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, n_hands: int = 50_000, bet: float = 10.0, seed: int = 99) -> dict:
        """Evaluate agent performance on n_hands."""
        env = BlackjackEnv(initial_bankroll=n_hands * bet * 2, seed=seed)
        wins = losses = pushes = 0
        total_reward = 0.0

        for _ in range(n_hands):
            if env.bankroll < bet:
                break
            obs = env.new_hand(bet=bet)
            state = env.state_tuple()

            # Handle dealer blackjack (peek resolved hand)
            if obs.get("dealer_blackjack", False):
                reward = 0.0 if obs["player_sum"] == 21 and len(env.hands[0].cards) == 2 else -bet
            else:
                done = False
                while not done:
                    valid = obs["valid_actions"]
                    action = self.greedy_action(state, valid)
                    obs, reward, done, info = env.step(action)
                    state = env.state_tuple()
            total_reward += reward
            if reward > 0:
                wins += 1
            elif reward < 0:
                losses += 1
            else:
                pushes += 1

        total = wins + losses + pushes
        return {
            "win_rate": wins / total if total > 0 else 0,
            "loss_rate": losses / total if total > 0 else 0,
            "push_rate": pushes / total if total > 0 else 0,
            "expected_return_per_hand": total_reward / total if total > 0 else 0,
            "hands_played": total,
        }

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"q_table": dict(self.q_table), "epsilon": self.epsilon}, f)
        print(f"Agent saved to {path}")

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(4), data["q_table"])
        self.epsilon = data.get("epsilon", self.epsilon_min)
        print(f"Agent loaded from {path}")

    # ------------------------------------------------------------------
    # Strategy table extraction
    # ------------------------------------------------------------------

    def get_strategy_table(self) -> dict:
        """
        Extract learned strategy as a dict:
        (player_sum, dealer_upcard, usable_ace) → best action name
        """
        from environments.blackjack_env import ACTION_NAMES
        table = {}
        for ps in range(4, 22):
            for du in range(1, 11):
                for ua in [0, 1]:
                    # Average over true count
                    q_vals = np.zeros(4)
                    for tc in range(-5, 6):
                        state = (ps, du, ua, tc)
                        q_vals += self.q_table[state]
                    q_vals /= 11
                    best_action = int(np.argmax(q_vals))
                    table[(ps, du, ua)] = ACTION_NAMES[best_action]
        return table
