"""
Custom 6-Deck Blackjack Environment with Cut Card and Card Counting.

Game Structure (莊家 vs 閒家):
─────────────────────────────────────────────────────
  莊家 (Dealer / Casino):
    - Fixed rules: must hit on any total ≤ 16, and on soft 17
    - Plays AFTER the player — only if player has not busted
    - Has a hidden hole card revealed only after player finishes
    - Peeks for blackjack when showing Ace or 10-value:
        if dealer has blackjack → hand ends immediately, no player action
    - House edge comes from: player busting = immediate loss
      (even if dealer would also bust)

  閒家 (Player):
    - Sees only dealer's upcard (one card face-up)
    - Plays first; free to Hit / Stand / Double Down / Split
    - Blackjack (natural 21 on first 2 cards) pays 3:2
      UNLESS dealer also has blackjack (push)
    - Busting (>21) is an immediate loss regardless of dealer hand

Rules enforced:
- 6 decks (312 cards), cut card at ~260
- Dealer hits on soft 17
- Player can: Hit, Stand, Double Down, Split (once per hand)
- Blackjack pays 3:2
- Dealer peek: hand ends immediately if dealer has natural blackjack
- Hi-Lo running count tracked automatically
"""

import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUITS = 4
RANKS = 13          # Ace=1, 2-10, J=11, Q=12, K=13
NUM_DECKS = 6
TOTAL_CARDS = SUITS * RANKS * NUM_DECKS   # 312

# Card values for Blackjack
def card_value(rank: int) -> int:
    """Return blackjack point value for a rank (1-13)."""
    if rank == 1:
        return 11  # Ace (high by default; lowered to 1 if bust)
    elif rank >= 10:
        return 10  # 10, J, Q, K
    else:
        return rank


# Hi-Lo counting values  (+1 low, 0 neutral, -1 high)
HI_LO_COUNT = {
    1: -1,   # Ace
    2: +1, 3: +1, 4: +1, 5: +1, 6: +1,
    7: 0,  8: 0,  9: 0,
    10: -1, 11: -1, 12: -1, 13: -1   # 10, J, Q, K
}

# Actions
HIT    = 0
STAND  = 1
DOUBLE = 2
SPLIT  = 3
ACTION_NAMES = {0: "Hit", 1: "Stand", 2: "Double", 3: "Split"}


# ---------------------------------------------------------------------------
# Shoe
# ---------------------------------------------------------------------------

class Shoe:
    """
    6-deck shoe with a cut card.
    Tracks running count and cards remaining.
    """

    def __init__(self, num_decks: int = NUM_DECKS, cut_card_pos: int = 260, seed: Optional[int] = None):
        self.num_decks = num_decks
        self.cut_card_pos = cut_card_pos   # reshuffle trigger when cards_dealt >= this
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Build and shuffle a fresh shoe."""
        # ranks 1-13, 4 suits each, num_decks copies
        self.cards = np.tile(np.repeat(np.arange(1, 14), SUITS), self.num_decks)
        self.rng.shuffle(self.cards)
        self.pos = 0               # next card index
        self.running_count = 0     # Hi-Lo running count

    @property
    def cards_dealt(self) -> int:
        return self.pos

    @property
    def cards_remaining(self) -> int:
        return len(self.cards) - self.pos

    @property
    def decks_remaining(self) -> float:
        return self.cards_remaining / 52.0

    @property
    def true_count(self) -> float:
        """True Count = Running Count / Decks Remaining."""
        dr = self.decks_remaining
        if dr < 0.5:
            return 0.0
        return self.running_count / dr

    @property
    def needs_reshuffle(self) -> bool:
        return self.cards_dealt >= self.cut_card_pos

    def draw(self) -> int:
        """Draw one card from the shoe. Returns rank (1-13)."""
        if self.pos >= len(self.cards):
            self.reset()   # safety: reshuffle if exhausted
        rank = int(self.cards[self.pos])
        self.pos += 1
        self.running_count += HI_LO_COUNT[rank]
        return rank


# ---------------------------------------------------------------------------
# Hand
# ---------------------------------------------------------------------------

class Hand:
    """Represents one blackjack hand (player or dealer)."""

    def __init__(self, bet: float = 1.0):
        self.cards: list[int] = []
        self.bet = bet
        self.done = False        # True when standing, busted, or blackjack

    def add_card(self, rank: int):
        self.cards.append(rank)

    @property
    def value(self) -> int:
        """Best hand value ≤ 21, or lowest bust value."""
        total = sum(card_value(r) for r in self.cards)
        # Convert aces from 11 to 1 as needed
        aces = self.cards.count(1)
        while total > 21 and aces > 0:
            total -= 10
            aces -= 1
        return total

    @property
    def is_soft(self) -> bool:
        """True if hand contains a usable Ace (counted as 11)."""
        total = sum(card_value(r) for r in self.cards)
        aces = self.cards.count(1)
        while total > 21 and aces > 0:
            total -= 10
            aces -= 1
        # If we still have an ace counted as 11
        return (1 in self.cards) and (total <= 21) and (sum(card_value(r) for r in self.cards) != total)

    @property
    def is_bust(self) -> bool:
        return self.value > 21

    @property
    def is_blackjack(self) -> bool:
        return len(self.cards) == 2 and self.value == 21

    @property
    def is_pair(self) -> bool:
        if len(self.cards) != 2:
            return False
        v1 = min(card_value(self.cards[0]), 10)
        v2 = min(card_value(self.cards[1]), 10)
        return v1 == v2

    def __repr__(self):
        return f"Hand(cards={self.cards}, value={self.value}, bet={self.bet})"


# ---------------------------------------------------------------------------
# BlackjackEnv
# ---------------------------------------------------------------------------

class BlackjackEnv:
    """
    Custom 6-deck Blackjack environment.

    State (for RL agent):
        (player_sum, dealer_upcard_value, usable_ace,
         true_count_clipped, bankroll_ratio, shoe_depth)

        - player_sum:        4-21
        - dealer_upcard:     1-10
        - usable_ace:        0 or 1
        - true_count:        clipped to [-5, +5], discretised to int
        - bankroll_ratio:    current_bankroll / initial_bankroll, clipped [0,2]
        - shoe_depth:        cards_dealt / cut_card_pos, clipped [0,1]

    Actions: 0=Hit, 1=Stand, 2=Double, 3=Split
    """

    def __init__(
        self,
        initial_bankroll: float = 1000.0,
        min_bet: float = 10.0,
        max_bet: float = 500.0,
        num_decks: int = NUM_DECKS,
        cut_card_pos: int = 260,
        seed: Optional[int] = None,
    ):
        self.initial_bankroll = initial_bankroll
        self.min_bet = min_bet
        self.max_bet = max_bet
        self.shoe = Shoe(num_decks=num_decks, cut_card_pos=cut_card_pos, seed=seed)

        # Session state
        self.bankroll = initial_bankroll
        self.hands: list[Hand] = []
        self.dealer_hand: Optional[Hand] = None
        self.current_hand_idx = 0
        self.hand_over = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset_session(self):
        """Reset bankroll and shoe for a new session."""
        self.bankroll = self.initial_bankroll
        self.shoe.reset()
        self.hand_over = True

    def new_hand(self, bet: float) -> dict:
        """
        Start a new hand with a given bet.

        Deal order (standard casino):
          1. Player card 1 (face up)
          2. Dealer card 1 (face up  — the "upcard")
          3. Player card 2 (face up)
          4. Dealer card 2 (face down — the "hole card")

        Dealer Peek:
          If dealer upcard is Ace or 10-value, dealer peeks at hole card.
          If dealer has blackjack → hand is resolved immediately (no player action).
          This is stored in self.dealer_blackjack and returned in the obs so
          callers can detect an instant-resolve hand (done=True from the start).

        Returns the initial observation (and done=True if dealer blackjack).
        """
        bet = float(np.clip(bet, self.min_bet, min(self.max_bet, self.bankroll)))
        if self.bankroll < self.min_bet:
            raise ValueError("Bankroll too low to place minimum bet.")

        # Reshuffle shoe if cut card reached
        if self.shoe.needs_reshuffle:
            self.shoe.reset()

        # Deal: player c1, dealer upcard, player c2, dealer hole card
        player_hand = Hand(bet=bet)
        dealer_hand = Hand(bet=0)

        player_hand.add_card(self.shoe.draw())   # player card 1
        dealer_hand.add_card(self.shoe.draw())   # dealer upcard (face-up)
        player_hand.add_card(self.shoe.draw())   # player card 2
        dealer_hand.add_card(self.shoe.draw())   # dealer hole card (face-down)

        self.hands = [player_hand]
        self.dealer_hand = dealer_hand
        self.current_hand_idx = 0
        self.hand_over = False
        self.dealer_blackjack = False

        # Deduct bet from bankroll immediately
        self.bankroll -= bet

        # ── Dealer Peek (US rules) ─────────────────────────────────────
        # Dealer peeks when showing Ace or any 10-value card.
        # If hole card gives dealer a natural blackjack, resolve now.
        upcard_val = card_value(dealer_hand.cards[0])
        if upcard_val in (11, 10):   # Ace=11, or 10/J/Q/K=10
            if dealer_hand.is_blackjack:
                self.dealer_blackjack = True
                self.hand_over = True
                # Settle immediately: player BJ = push, else loss
                if player_hand.is_blackjack:
                    self.bankroll += bet   # push — return bet
                # else: bet already deducted, no return = loss

        return self._get_obs()

    def step(self, action: int) -> tuple[dict, float, bool, dict]:
        """
        Take an action on the current hand.

        Returns: (observation, reward, done, info)
          - reward is 0 until hand is fully resolved
          - done=True means this hand is finished

        Note: if dealer_blackjack=True, the hand was resolved in new_hand()
        and step() should NOT be called.  The caller should check hand_over.
        """
        # Guard: if dealer had blackjack, hand is already resolved
        if self.dealer_blackjack or self.hand_over:
            reward = 0.0 if self.hands[0].is_blackjack else -self.hands[0].bet
            return self._get_obs(), reward, True, self._info()

        hand = self.hands[self.current_hand_idx]

        if action == HIT:
            hand.add_card(self.shoe.draw())
            if hand.is_bust or hand.value == 21:
                hand.done = True
                return self._advance_or_resolve()

        elif action == STAND:
            hand.done = True
            return self._advance_or_resolve()

        elif action == DOUBLE:
            extra = min(hand.bet, self.bankroll)
            hand.bet += extra
            self.bankroll -= extra
            hand.add_card(self.shoe.draw())
            hand.done = True
            return self._advance_or_resolve()

        elif action == SPLIT:
            if not hand.is_pair or len(self.hands) >= 4:
                # Invalid split → treat as stand
                hand.done = True
                return self._advance_or_resolve()
            # Create two new hands from the pair
            card1, card2 = hand.cards[0], hand.cards[1]
            extra = min(hand.bet, self.bankroll)
            self.bankroll -= extra

            h1 = Hand(bet=hand.bet)
            h1.add_card(card1)
            h1.add_card(self.shoe.draw())

            h2 = Hand(bet=extra)
            h2.add_card(card2)
            h2.add_card(self.shoe.draw())

            # Replace current hand with two split hands
            self.hands[self.current_hand_idx:self.current_hand_idx+1] = [h1, h2]

        return self._get_obs(), 0.0, False, self._info()

    def get_valid_actions(self) -> list[int]:
        """Return list of currently valid actions."""
        hand = self.hands[self.current_hand_idx]
        actions = [HIT, STAND]
        if len(hand.cards) == 2 and self.bankroll >= hand.bet:
            actions.append(DOUBLE)
        if hand.is_pair and len(self.hands) < 4 and self.bankroll >= hand.bet:
            actions.append(SPLIT)
        return actions

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self) -> dict:
        hand = self.hands[self.current_hand_idx]
        dealer_upcard = min(card_value(self.dealer_hand.cards[0]), 10)
        true_count = int(np.clip(self.shoe.true_count, -5, 5))
        bankroll_ratio = float(np.clip(self.bankroll / self.initial_bankroll, 0, 2))
        shoe_depth = float(np.clip(self.shoe.cards_dealt / self.shoe.cut_card_pos, 0, 1))

        return {
            "player_sum":       hand.value,
            "dealer_upcard":    dealer_upcard,   # only upcard visible to player (閒家只見一張)
            "usable_ace":       int(hand.is_soft),
            "true_count":       true_count,        # -5 to +5
            "bankroll_ratio":   bankroll_ratio,    # 0 to 2
            "shoe_depth":       shoe_depth,        # 0 to 1
            "valid_actions":    self.get_valid_actions(),
            "dealer_blackjack": getattr(self, "dealer_blackjack", False),  # hand resolved immediately
            "hand_over":        self.hand_over,
        }

    # ------------------------------------------------------------------
    # Internal logic
    # ------------------------------------------------------------------

    def _advance_or_resolve(self) -> tuple[dict, float, bool, dict]:
        """Move to next hand or resolve all hands against dealer."""
        # Check if there are more hands to play
        next_idx = self.current_hand_idx + 1
        while next_idx < len(self.hands) and self.hands[next_idx].done:
            next_idx += 1

        if next_idx < len(self.hands):
            self.current_hand_idx = next_idx
            return self._get_obs(), 0.0, False, self._info()

        # All player hands done → dealer plays
        reward = self._dealer_play_and_settle()
        self.hand_over = True
        return self._get_obs(), reward, True, self._info()

    def _dealer_play_and_settle(self) -> float:
        """
        Dealer plays out their hand and all player hands are settled.
        Returns total net reward for this round.

        Note: This is only called when the dealer did NOT have blackjack.
        Dealer blackjack is handled immediately in new_hand() via peek.
        """
        # Dealer hits on soft 17 (莊家規則：固定出牌，無選擇)
        while True:
            dv = self.dealer_hand.value
            ds = self.dealer_hand.is_soft
            if dv < 17 or (dv == 17 and ds):
                self.dealer_hand.add_card(self.shoe.draw())
            else:
                break

        dealer_val = self.dealer_hand.value
        dealer_bj = self.dealer_hand.is_blackjack
        total_reward = 0.0

        for hand in self.hands:
            pv = hand.value
            pbj = hand.is_blackjack

            if hand.is_bust:
                # Already deducted bet; no return
                result = -hand.bet
            elif pbj and not dealer_bj:
                # Blackjack pays 3:2
                payout = hand.bet * 2.5
                self.bankroll += payout
                result = hand.bet * 1.5
            elif dealer_bj and not pbj:
                result = -hand.bet
            elif dealer_bj and pbj:
                # Push
                self.bankroll += hand.bet
                result = 0.0
            elif dealer_val > 21 or pv > dealer_val:
                payout = hand.bet * 2
                self.bankroll += payout
                result = hand.bet
            elif pv == dealer_val:
                # Push
                self.bankroll += hand.bet
                result = 0.0
            else:
                result = -hand.bet

            total_reward += result

        return total_reward

    def _info(self) -> dict:
        return {
            "bankroll": self.bankroll,
            "running_count": self.shoe.running_count,
            "true_count": self.shoe.true_count,
            "cards_dealt": self.shoe.cards_dealt,
            "shoe_depth": self.shoe.cards_dealt / self.shoe.cut_card_pos,
        }

    # ------------------------------------------------------------------
    # Convenience: state tuple for tabular RL
    # ------------------------------------------------------------------

    def state_tuple(self) -> tuple:
        """Compact state tuple for use as dict key in Q-tables."""
        obs = self._get_obs()
        return (
            obs["player_sum"],
            obs["dealer_upcard"],
            obs["usable_ace"],
            obs["true_count"],
        )
