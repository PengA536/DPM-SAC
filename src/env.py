"""
env.py
-------

Gym environment for the adaptive royalty allocation problem.  The
environment models a sequence of intellectual‑property tasks arriving over
time.  At each time step the agent selects a royalty rate between 0 and 1,
which determines how much of each task's value is distributed to its
contributors.  The reward encourages maximizing platform revenue while
promoting fairness and minimizing resource consumption.  Nonparametric
clustering of task features via a Dirichlet process mixture model informs
state generation.

The environment is compatible with reinforcement learning libraries such as
Stable‑Baselines3.  All random operations are reproducible when a seed is
provided.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Sequence

import gym
from gym import spaces
import numpy as np

from .data import Task
from .dpm import DPMClustering
from .metrics import gini_coefficient


@dataclass
class RoyaltyEnv(gym.Env):
    """Custom Gym environment for adaptive royalty allocation.

    Parameters
    ----------
    tasks : list of Task
        Full collection of synthetic tasks from which arrivals are drawn.
    horizon : int, optional
        Number of time steps in an episode.  When the current step reaches
        ``horizon`` the environment returns ``done=True``.
    tasks_per_step_mean : float, optional
        Mean of the Poisson distribution governing how many tasks arrive at
        each time step.  A value of 10 implies on average ten tasks per
        step.
    cluster_components : int, optional
        Maximum number of mixture components for the DPM.  The cluster
        weights form part of the observed state.  Larger values allow more
        nuanced latent categories at the cost of a higher‑dimensional state.
    lambda_reward : float, optional
        Weight applied to the fairness term in the reward.  Larger values
        encourage the agent to allocate more royalties to equalize
        contributor earnings.
    energy_weight : float, optional
        Penalty coefficient for energy consumption.  Higher values penalize
        tasks that require more computational resources.
    delay_weight : float, optional
        Penalty coefficient for delay.  Higher values discourage the agent
        from allowing task queues to build up.
    seed : int or None, optional
        Random seed for reproducibility.  Both Python's ``random`` module
        and NumPy's default RNG are seeded.
    """

    tasks: List[Task]
    horizon: int = 50
    tasks_per_step_mean: float = 10.0
    cluster_components: int = 10
    lambda_reward: float = 0.1
    energy_weight: float = 0.01
    delay_weight: float = 0.01
    seed: Optional[int] = None

    # Internal fields not set via constructor
    _step: int = field(init=False, default=0)
    _rng: np.random.Generator = field(init=False, repr=False)
    _task_queue: List[Task] = field(init=False, repr=False)
    _dpm: DPMClustering = field(init=False, repr=False)
    _prev_reward: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        # Initialize random generators
        self._rng = np.random.default_rng(self.seed)
        random.seed(self.seed)
        # Copy tasks so that original list remains unchanged
        self._all_tasks: List[Task] = list(self.tasks)
        # Instantiate a Dirichlet process mixture model
        self._dpm = DPMClustering(
            n_components=self.cluster_components, random_state=self.seed
        )
        # Define action space: continuous royalty rate between 0 and 1
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        # Observation consists of: mean usage, mean value, normalized task count,
        # cluster weight vector, previous reward.  The dimension is therefore
        # 3 + cluster_components + 1 = cluster_components + 4.
        obs_dim = self.cluster_components + 4
        # Use large finite bounds for observation space; RL algorithms
        # accommodate unbounded observations by scaling internally.
        high = np.full(obs_dim, 1e6, dtype=np.float32)
        low = -high
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        # Prepare the initial task queue
        self.reset()

    def reset(self) -> np.ndarray:
        """Reset the environment for a new episode.

        Returns
        -------
        ndarray
            Initial observation.
        """
        self._step = 0
        self._prev_reward = 0.0
        # Shuffle tasks and create a working copy for this episode
        self._task_queue = self._all_tasks.copy()
        self._rng.shuffle(self._task_queue)
        # Generate initial observation
        return self._get_observation([])

    def _draw_tasks_for_step(self) -> List[Task]:
        """Sample a Poisson number of tasks from the queue for the current step.

        If the queue runs empty the remaining required tasks are drawn from
        the beginning of the queue (wrap around).  This allows arbitrarily
        long episodes without running out of tasks.
        """
        # Determine how many tasks arrive at this step
        n_tasks = int(self._rng.poisson(lam=self.tasks_per_step_mean))
        if n_tasks <= 0:
            return []
        selected: List[Task] = []
        for _ in range(n_tasks):
            if not self._task_queue:
                # Refill by reshuffling the full task list
                self._task_queue = self._all_tasks.copy()
                self._rng.shuffle(self._task_queue)
            selected.append(self._task_queue.pop())
        return selected

    def _compute_reward(
        self, tasks: List[Task], action: float
    ) -> Tuple[float, float, float, float, float]:
        """Compute reward and intermediate quantities for a batch of tasks.

        Parameters
        ----------
        tasks : list of Task
            Tasks being processed at the current time step.
        action : float
            The royalty rate selected by the agent.  Values must lie in
            ``[0, 1]``, and any out‑of‑range values are clipped.

        Returns
        -------
        tuple of floats
            A 5‑tuple containing (reward, platform_return, fairness_measure,
            energy_consumption, delay).  The fairness measure equals
            ``1 - gini_coefficient(revenues)``.
        """
        # Clip action to [0, 1]
        royalty_rate = float(np.clip(action, 0.0, 1.0))
        # Compute per task returns for contributors and platform
        platform_return = 0.0
        contributor_revenues: List[float] = []
        for t in tasks:
            # Portion allocated to contributors
            contrib_part = t.value * royalty_rate
            platform_part = t.value - contrib_part
            platform_return += platform_part
            # Distribute contributor revenue according to shares
            for share in t.contributions:
                contributor_revenues.append(share * contrib_part)
        # Fairness: use 1 - Gini coefficient to reward equal distribution
        gini = gini_coefficient(contributor_revenues)
        fairness_measure = 1.0 - gini
        # Energy consumption proportional to number of tasks
        energy_consumption = float(len(tasks))
        # Delay proportional to queue length; here we assume the number of
        # arriving tasks approximates system load
        delay = float(len(tasks))
        # Weighted reward
        reward = (
            platform_return
            + self.lambda_reward * fairness_measure
            - self.energy_weight * energy_consumption
            - self.delay_weight * delay
        )
        return reward, platform_return, fairness_measure, energy_consumption, delay

    def _get_observation(self, tasks: Sequence[Task]) -> np.ndarray:
        """Assemble the observation vector.

        The observation contains summary statistics of the current batch of
        tasks and the latent cluster weights.  If ``tasks`` is empty the
        feature statistics are set to zero and the DPM is not updated.
        """
        # Compute feature statistics
        if tasks:
            usages = np.array([t.usage for t in tasks], dtype=np.float32)
            values = np.array([t.value for t in tasks], dtype=np.float32)
            mean_usage = float(usages.mean())
            mean_value = float(values.mean())
            task_count = float(len(tasks))
            # Fit DPM on current batch
            features = np.column_stack((usages, values))
            try:
                self._dpm.fit(features)
                cluster_weights = self._dpm.cluster_weights()
            except Exception:
                # In pathological cases (e.g., one task) the fit may fail; fall back to uniform weights
                cluster_weights = np.zeros(self.cluster_components, dtype=np.float32)
                cluster_weights[0] = 1.0
        else:
            mean_usage = 0.0
            mean_value = 0.0
            task_count = 0.0
            # Return previous cluster weights if available, else uniform distribution
            try:
                cluster_weights = self._dpm.cluster_weights()
            except Exception:
                cluster_weights = np.zeros(self.cluster_components, dtype=np.float32)
                cluster_weights[0] = 1.0
        # Normalize task count relative to tasks_per_step_mean to keep values
        # roughly in [0, 1]
        norm_task_count = task_count / max(1.0, self.tasks_per_step_mean)
        # Build observation vector: [mean_usage, mean_value, norm_task_count, cluster_weights..., prev_reward]
        obs = np.concatenate(
            [
                np.array([mean_usage, mean_value, norm_task_count], dtype=np.float32),
                cluster_weights.astype(np.float32),
                np.array([self._prev_reward], dtype=np.float32),
            ]
        )
        return obs

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """Run one timestep of the environment's dynamics.

        Parameters
        ----------
        action : ndarray
            A one‑dimensional array containing the royalty rate.  Values
            outside the interval [0, 1] are clipped.

        Returns
        -------
        observation : ndarray
            The next observation from the environment.
        reward : float
            The scalar reward achieved by the previous action.
        done : bool
            Whether the episode has terminated.
        info : dict
            Supplementary information useful for debugging and analysis.
        """
        # Draw tasks for this step
        tasks = self._draw_tasks_for_step()
        # Compute reward and intermediate quantities
        reward, platform_return, fairness_measure, energy_consumption, delay = self._compute_reward(tasks, float(action[0]))
        # Update internal state
        self._prev_reward = reward
        obs = self._get_observation(tasks)
        self._step += 1
        done = bool(self._step >= self.horizon)
        info = {
            "platform_return": platform_return,
            "fairness": fairness_measure,
            "energy": energy_consumption,
            "delay": delay,
            "tasks_processed": len(tasks),
        }
        return obs, reward, done, info