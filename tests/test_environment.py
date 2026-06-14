"""Unit tests for the custom Blackjack environment."""

import sys
sys.path.insert(0, '..')

from environments.blackjack_env import BlackjackEnv, Shoe, Hand, HIT, STAND, DOUBLE


def test_shoe_basic():
    shoe = Shoe(seed=42)
    assert shoe.cards_remaining == 312
    card = shoe.draw()
    assert 1 <= card <= 13
    assert shoe.cards_remaining == 311
    print("✅ Shoe basic draw OK")

def test_shoe_cut_card():
    shoe = Shoe(cut_card_pos=10, seed=42)
    for _ in range(10):
        shoe.draw()
    assert shoe.needs_reshuffle
    print("✅ Shoe cut card trigger OK")

def test_shoe_true_count():
    shoe = Shoe(seed=42)
    for _ in range(52):
        shoe.draw()
    tc = shoe.true_count
    assert isinstance(tc, float)
    print(f"✅ True count after 52 cards: {tc:.2f}")

def test_hand_value():
    h = Hand()
    h.add_card(1)   # Ace
    h.add_card(10)  # 10
    assert h.value == 21
    assert h.is_blackjack
    print("✅ Blackjack hand OK")

def test_hand_bust():
    h = Hand()
    h.add_card(10)
    h.add_card(10)
    h.add_card(5)
    assert h.is_bust
    print("✅ Bust hand OK")

def test_hand_soft_ace():
    h = Hand()
    h.add_card(1)   # Ace
    h.add_card(6)   # 6 → soft 17
    assert h.value == 17
    h.add_card(5)   # → 22 → Ace becomes 1 → 12
    assert h.value == 12
    assert not h.is_bust
    print("✅ Soft Ace conversion OK")

def test_env_new_hand():
    env = BlackjackEnv(initial_bankroll=1000, seed=42)
    obs = env.new_hand(bet=10)
    assert "player_sum" in obs
    assert "dealer_upcard" in obs
    assert 4 <= obs["player_sum"] <= 21
    assert 1 <= obs["dealer_upcard"] <= 10
    assert env.bankroll == 990  # 1000 - 10 bet
    print(f"✅ New hand OK | Player: {obs['player_sum']}, Dealer upcard: {obs['dealer_upcard']}")

def test_env_full_hand():
    env = BlackjackEnv(initial_bankroll=1000, seed=42)
    obs = env.new_hand(bet=10)
    # Play until done
    done = False
    steps = 0
    while not done:
        obs, reward, done, info = env.step(STAND)
        steps += 1
        if steps > 20:
            break
    assert done
    assert isinstance(reward, float)
    print(f"✅ Full hand complete | Reward: {reward}, Bankroll: {info['bankroll']:.0f}")

def test_env_100_hands():
    env = BlackjackEnv(initial_bankroll=10000, seed=0)
    wins = losses = pushes = 0
    for _ in range(100):
        obs = env.new_hand(bet=10)
        done = False
        while not done:
            obs, reward, done, info = env.step(STAND)
        if reward > 0:
            wins += 1
        elif reward < 0:
            losses += 1
        else:
            pushes += 1
    total = wins + losses + pushes
    print(f"✅ 100 hands: {wins}W / {losses}L / {pushes}P | Win rate: {wins/total:.1%}")

if __name__ == "__main__":
    test_shoe_basic()
    test_shoe_cut_card()
    test_shoe_true_count()
    test_hand_value()
    test_hand_bust()
    test_hand_soft_ace()
    test_env_new_hand()
    test_env_full_hand()
    test_env_100_hands()
    print("\n🎉 All tests passed!")
