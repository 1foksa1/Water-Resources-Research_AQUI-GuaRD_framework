"""
Monte Carlo Execution Script for 500 Stochastic Geological Realizations
"""

import argparse
import numpy as np
from tqdm import tqdm
from src.environment import SubsurfaceAquiferEnvironment
from src.agent import CMDPPolicyOptimizer

def run_monte_carlo_evaluation(num_episodes: int = 500):
    print(f"Starting AQUI-GuaRD Monte Carlo Evaluation across {num_episodes} realizations...")
    well_locations = [(30, 30), (30, 70), (70, 30), (70, 70)]
    env = SubsurfaceAquiferEnvironment(grid_size=100)
    agent = CMDPPolicyOptimizer(well_locations=well_locations)

    final_masses = []
    max_drawdowns = []

    for episode in tqdm(range(num_episodes), desc="Monte Carlo Rollouts"):
        state = env.reset()
        episode_reward = 0.0
        peak_drawdown = 0.0

        for t in range(250): # 250 simulated days
            actions = agent.sample_policy_action(state)
            state, reward, drawdown, done = env.step(actions)
            episode_reward += reward
            peak_drawdown = max(peak_drawdown, drawdown)
            if done:
                break

        final_mass = np.sum(state["concentration"]) * (env.dx**2) * env.porosity
        final_masses.append(final_mass)
        max_drawdowns.append(peak_drawdown)

    mean_mass = np.mean(final_masses)
    mean_drawdown = np.mean(max_drawdowns)
    print("\n--- Evaluation Results ---")
    print(f"Mean Final Contaminant Mass: {mean_mass:.2f} kg")
    print(f"Mean Peak Drawdown: {mean_drawdown:.2f} m")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AQUI-GuaRD Monte Carlo simulations.")
    parser.add_argument("--episodes", type=int, default=500, help="Number of Monte Carlo episodes.")
    args = parser.parse_args()
    run_monte_carlo_evaluation(num_episodes=args.episodes)
