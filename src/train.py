"""
train.py
---------

Executable script to train reinforcement learning agents for the adaptive
royalty mechanism.  The environment is constructed from synthetic data and
exposes continuous action spaces.  Supported algorithms include Soft
Actor‑Critic (SAC), Deep Deterministic Policy Gradient (DDPG), Twin
Delayed DDPG (TD3), Proximal Policy Optimization (PPO), Advantage Actor
Critic (A2C) and a simple baseline DPM‑SAC (which uses SAC on the custom
environment with fairness weighting).  After training the script will
evaluate the learned policy on a specified number of episodes and report
aggregate metrics.

Note
----
This script relies on the ``stable‑baselines3`` package for agent
implementations.  Please ensure the packages listed in ``requirements.txt``
are installed before running.
"""

from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import numpy as np

from stable_baselines3 import SAC, DDPG, TD3, PPO, A2C
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .data import generate_synthetic_dataset, tasks_to_dataframe, Task
from .env import RoyaltyEnv
from .metrics import average_return, gini_coefficient, average_energy, average_delay


ALGORITHMS = {
    "sac": SAC,
    "dpm-sac": SAC,  # Alias for SAC on the custom environment
    "ddpg": DDPG,
    "td3": TD3,
    "ppo": PPO,
    "a2c": A2C,
}


def evaluate_agent(
    model, env: RoyaltyEnv, episodes: int = 10
) -> Tuple[float, float, float, float]:
    """Evaluate a trained agent on multiple episodes.

    Parameters
    ----------
    model : BaseAlgorithm
        A trained agent supporting the ``predict`` method.
    env : RoyaltyEnv
        The environment on which to evaluate.  A fresh copy of the
        environment is created for each episode.
    episodes : int, optional
        Number of episodes to average over.

    Returns
    -------
    tuple
        A 4‑tuple containing (average_return, average_fairness,
        average_energy, average_delay).
    """
    returns: List[float] = []
    fairness_list: List[float] = []
    energies: List[float] = []
    delays: List[float] = []
    for _ in range(episodes):
        obs = env.reset()
        done = False
        ep_returns: List[float] = []
        ep_fairness: List[float] = []
        ep_energy: List[float] = []
        ep_delay: List[float] = []
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_returns.append(reward)
            ep_fairness.append(info.get("fairness", 0.0))
            ep_energy.append(info.get("energy", 0.0))
            ep_delay.append(info.get("delay", 0.0))
        returns.append(float(np.mean(ep_returns)))
        fairness_list.append(float(np.mean(ep_fairness)))
        energies.append(float(np.mean(ep_energy)))
        delays.append(float(np.mean(ep_delay)))
    return (
        float(np.mean(returns)),
        float(np.mean(fairness_list)),
        float(np.mean(energies)),
        float(np.mean(delays)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL agents on the adaptive royalty environment")
    parser.add_argument("--algorithm", type=str, default="dpm-sac", choices=list(ALGORITHMS.keys()), help="RL algorithm to train")
    parser.add_argument("--num_tasks", type=int, default=500, help="Number of synthetic tasks to generate")
    parser.add_argument("--episodes", type=int, default=20, help="Number of training episodes (converted to timesteps internally)")
    parser.add_argument("--timesteps", type=int, default=20000, help="Total timesteps for training")
    parser.add_argument("--eval_episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory to save trained models and logs")
    args = parser.parse_args()

    # Generate synthetic data
    tasks: List[Task] = generate_synthetic_dataset(num_tasks=args.num_tasks, seed=args.seed)

    # Create environment factory for vectorized training
    def make_env(seed_offset: int = 0) -> RoyaltyEnv:
        return RoyaltyEnv(
            tasks=tasks,
            horizon=50,
            tasks_per_step_mean=10.0,
            cluster_components=10,
            lambda_reward=0.1,
            energy_weight=0.01,
            delay_weight=0.01,
            seed=args.seed + seed_offset,
        )

    # Wrap environment in Monitor and DummyVecEnv
    env = DummyVecEnv([lambda: Monitor(make_env())])

    # Instantiate algorithm
    AlgoClass = ALGORITHMS[args.algorithm]
    # Determine policy type: MlpPolicy works for all continuous action algorithms in stable‑baselines3
    policy_type = "MlpPolicy"
    model = AlgoClass(policy_type, env, verbose=1, seed=args.seed)

    # Train
    model.learn(total_timesteps=args.timesteps)
    # Save model
    os.makedirs(args.results_dir, exist_ok=True)
    model_path = os.path.join(args.results_dir, f"{args.algorithm}_model.zip")
    model.save(model_path)

    # Evaluate on a fresh environment
    eval_env = make_env(seed_offset=999)
    avg_return, avg_fairness, avg_energy, avg_delay = evaluate_agent(model, eval_env, episodes=args.eval_episodes)

    print("\n=== Evaluation Results ===")
    print(f"Average return: {avg_return:.4f}")
    print(f"Average fairness (1 - Gini): {avg_fairness:.4f}")
    print(f"Average energy consumption: {avg_energy:.4f}")
    print(f"Average delay: {avg_delay:.4f}")

    # Persist evaluation metrics to a file
    metrics_file = os.path.join(args.results_dir, f"{args.algorithm}_metrics.txt")
    with open(metrics_file, "w") as f:
        f.write("Evaluation metrics\n")
        f.write(f"Average return: {avg_return:.4f}\n")
        f.write(f"Average fairness (1 - Gini): {avg_fairness:.4f}\n")
        f.write(f"Average energy consumption: {avg_energy:.4f}\n")
        f.write(f"Average delay: {avg_delay:.4f}\n")
    print(f"Metrics saved to {metrics_file}")


if __name__ == "__main__":  # pragma: no cover
    main()