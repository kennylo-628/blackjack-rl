"""
Betting Strategy Implementations.

All strategies share the same interface:
    bet = strategy.get_bet(info: dict) -> float

Where info contains:
    - bankroll:       current bankroll
    - true_count:     Hi-Lo true count
    - shoe_depth:     fraction of shoe dealt (0-1)
    - last_result:    last hand result ('win', 'loss', 'push', None)
    - last_bet:       previous hand bet amount
    - initial_bankroll: starting bankroll
    - min_bet:        table minimum
    - max_bet:        table maximum
    - consecutive_losses: streak of losses
    - consecutive_wins:   streak of wins
"""

from abc import ABC, abstractmethod
import numpy as np


class BettingStrategy(ABC):
    """Base class for all betting strategies."""

    def __init__(self, min_bet: float = 10.0, max_bet: float = 500.0):
        self.min_bet = min_bet
        self.max_bet = max_bet

    def clip(self, bet: float, bankroll: float) -> float:
        return float(np.clip(bet, self.min_bet, min(self.max_bet, bankroll)))

    @abstractmethod
    def get_bet(self, info: dict) -> float:
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ---------------------------------------------------------------------------
# 1. Flat Betting — Conservative Baseline
# ---------------------------------------------------------------------------

class FlatBetting(BettingStrategy):
    """
    Always bet the same fixed amount.
    Most conservative strategy; minimises variance.
    """

    def __init__(self, bet_amount: float = 10.0, **kwargs):
        super().__init__(**kwargs)
        self.bet_amount = bet_amount

    def get_bet(self, info: dict) -> float:
        return self.clip(self.bet_amount, info["bankroll"])

    @property
    def name(self):
        return "Flat Betting"


# ---------------------------------------------------------------------------
# 2. Martingale — Aggressive (double after loss)
# ---------------------------------------------------------------------------

class Martingale(BettingStrategy):
    """
    Double the bet after every loss; reset to base bet after a win.
    High risk of ruin; relies on eventual win to recover all losses.
    """

    def __init__(self, base_bet: float = 10.0, **kwargs):
        super().__init__(**kwargs)
        self.base_bet = base_bet

    def get_bet(self, info: dict) -> float:
        if info["last_result"] == "loss":
            next_bet = info["last_bet"] * 2
        else:
            next_bet = self.base_bet
        return self.clip(next_bet, info["bankroll"])

    @property
    def name(self):
        return "Martingale"


# ---------------------------------------------------------------------------
# 3. Anti-Martingale (Paroli) — Aggressive on wins
# ---------------------------------------------------------------------------

class AntiMartingale(BettingStrategy):
    """
    Double the bet after every win; reset to base bet after a loss.
    Rides winning streaks; limits loss exposure.
    Cap progression at 3 consecutive wins then reset.
    """

    def __init__(self, base_bet: float = 10.0, max_progression: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.base_bet = base_bet
        self.max_progression = max_progression

    def get_bet(self, info: dict) -> float:
        wins = info.get("consecutive_wins", 0)
        if info["last_result"] == "win" and wins < self.max_progression:
            next_bet = info["last_bet"] * 2
        else:
            next_bet = self.base_bet
        return self.clip(next_bet, info["bankroll"])

    @property
    def name(self):
        return "Anti-Martingale"


# ---------------------------------------------------------------------------
# 4. Hi-Lo Card Counting — Intelligent strategy
# ---------------------------------------------------------------------------

class HiLoCountingStrategy(BettingStrategy):
    """
    Scales bet with True Count.
    True Count ≤ 1  → minimum bet (unfavourable)
    True Count 2    → 2× base bet
    True Count 3    → 3× base bet  (etc.)
    True Count ≥ 5  → 5× base bet  (capped)

    This replicates the professional card counter's 1-5 spread.
    """

    def __init__(self, base_bet: float = 10.0, spread: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.base_bet = base_bet
        self.spread = spread

    def get_bet(self, info: dict) -> float:
        tc = info.get("true_count", 0)
        if tc <= 1:
            multiplier = 1
        elif tc >= self.spread:
            multiplier = self.spread
        else:
            multiplier = int(tc)
        next_bet = self.base_bet * multiplier
        return self.clip(next_bet, info["bankroll"])

    @property
    def name(self):
        return "Hi-Lo Counting"


# ---------------------------------------------------------------------------
# 5. Kelly Criterion — Mathematically optimal sizing
# ---------------------------------------------------------------------------

class KellyCriterion(BettingStrategy):
    """
    Kelly fraction: f* = (bp - q) / b
        b = net odds (1 for even-money bets)
        p = probability of winning
        q = 1 - p

    In blackjack, p varies with True Count.
    Base win probability ~42.5%; each TC unit adds ~0.5%.
    Uses half-Kelly for safety.

    Reference: Kelly (1956), Fortune's Formula.
    """

    def __init__(
        self,
        base_win_prob: float = 0.425,
        tc_win_adj: float = 0.005,
        kelly_fraction: float = 0.5,   # half-Kelly
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.base_win_prob = base_win_prob
        self.tc_win_adj = tc_win_adj
        self.kelly_fraction = kelly_fraction

    def get_bet(self, info: dict) -> float:
        tc = info.get("true_count", 0)
        p = self.base_win_prob + tc * self.tc_win_adj
        p = float(np.clip(p, 0.01, 0.99))
        q = 1 - p
        b = 1.0   # even money (simplified)
        kelly_f = (b * p - q) / b
        kelly_f = max(kelly_f, 0)  # never bet when edge is negative
        kelly_f *= self.kelly_fraction

        bankroll = info["bankroll"]
        next_bet = kelly_f * bankroll
        return self.clip(next_bet, bankroll)

    @property
    def name(self):
        return "Kelly Criterion"


# ---------------------------------------------------------------------------
# Strategy factory
# ---------------------------------------------------------------------------

def get_all_strategies(
    base_bet: float = 10.0,
    min_bet: float = 10.0,
    max_bet: float = 500.0,
) -> list[BettingStrategy]:
    """Return one instance of each strategy with consistent parameters."""
    kwargs = dict(min_bet=min_bet, max_bet=max_bet)
    return [
        FlatBetting(bet_amount=base_bet, **kwargs),
        Martingale(base_bet=base_bet, **kwargs),
        AntiMartingale(base_bet=base_bet, **kwargs),
        HiLoCountingStrategy(base_bet=base_bet, **kwargs),
        KellyCriterion(**kwargs),
        # RL Betting Agent will be added in Step 6
    ]
