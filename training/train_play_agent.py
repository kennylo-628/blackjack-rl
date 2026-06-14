"""Train the Q-Learning Play Agent and save the model."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from agents.q_learning_agent import QLearningPlayAgent

if __name__ == "__main__":
    agent = QLearningPlayAgent(
        alpha=0.01,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9999,
    )

    # Train
    rewards = agent.train(n_episodes=500_000, seed=42)

    # Evaluate
    print("\nEvaluating...")
    results = agent.evaluate(n_hands=50_000, seed=99)
    print(f"Win Rate:            {results['win_rate']:.2%}")
    print(f"Loss Rate:           {results['loss_rate']:.2%}")
    print(f"Push Rate:           {results['push_rate']:.2%}")
    print(f"Expected Return/Hand: {results['expected_return_per_hand']:.4f}")

    # Save
    os.makedirs("experiments/results", exist_ok=True)
    agent.save("experiments/results/play_agent.pkl")
    print("\nDone! Model saved.")
