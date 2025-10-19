"""
metrics.py
----------

Collection of metric functions used to evaluate reinforcement learning
performance on the adaptive royalty allocation problem.  The definitions
below follow those presented in the research paper: average return,
fairness measured via the Gini coefficient, average energy consumption,
average delay and convergence steps.
"""

from __future__ import annotations

from typing import Sequence, List

import numpy as np


def gini_coefficient(revenues: Sequence[float]) -> float:
    """Compute the Gini coefficient for a vector of revenues.

    The Gini coefficient is a measure of statistical dispersion intended to
    represent the income or wealth distribution of a population.  A value of
    0 corresponds to perfect equality (all contributors receive the same
    revenue) and a value of 1 denotes maximal inequality.

    Parameters
    ----------
    revenues : sequence of float
        Revenue amounts received by each contributor during a single time
        step.  All values should be non‑negative; zeros are permitted.

    Returns
    -------
    float
        The Gini coefficient.  For empty inputs the coefficient is defined
        to be zero.
    """
    arr = np.array(revenues, dtype=float)
    if arr.size == 0:
        return 0.0
    # Revenues must be non‑negative for the Gini definition
    arr = np.clip(arr, a_min=0.0, a_max=None)
    sorted_arr = np.sort(arr)
    n = sorted_arr.size
    # Avoid division by zero when the sum is zero; return zero fairness penalty
    sum_arr = sorted_arr.sum()
    if sum_arr == 0:
        return 0.0
    # Compute the Gini coefficient according to the classical formula
    cum_index = np.arange(1, n + 1)
    gini = 1.0 - (2.0 / n) * (np.dot(cum_index, sorted_arr) / sum_arr) + (1.0 / n)
    return float(gini)


def average_return(rewards: Sequence[float]) -> float:
    """Compute the arithmetic mean of a sequence of rewards.

    Parameters
    ----------
    rewards : sequence of float
        Reward values recorded across time steps.

    Returns
    -------
    float
        The average reward, or zero if the input is empty.
    """
    if len(rewards) == 0:
        return 0.0
    return float(np.mean(rewards))


def average_energy(energies: Sequence[float]) -> float:
    """Compute the mean energy consumption over all time steps.

    Parameters
    ----------
    energies : sequence of float
        Energy consumption values recorded at each time step.

    Returns
    -------
    float
        The mean energy consumption, or zero if the input is empty.
    """
    if len(energies) == 0:
        return 0.0
    return float(np.mean(energies))


def average_delay(delays: Sequence[float]) -> float:
    """Compute the mean delay across time steps.

    Parameters
    ----------
    delays : sequence of float
        Delay values for each time step.

    Returns
    -------
    float
        The average delay, or zero if the input is empty.
    """
    if len(delays) == 0:
        return 0.0
    return float(np.mean(delays))


def convergence_step(average_rewards: Sequence[float], epsilon: float = 1e-3) -> int:
    """Estimate the iteration at which a reward sequence has converged.

    Convergence is defined as the earliest index ``t`` such that the
    absolute difference between successive average rewards falls below
    ``epsilon`` for all subsequent time steps.  If the sequence never
    satisfies this criterion the total length is returned.

    Parameters
    ----------
    average_rewards : sequence of float
        Sequence of average rewards measured over training iterations.
    epsilon : float, optional
        Threshold for detecting convergence.  Smaller values enforce a
        tighter convergence criterion.

    Returns
    -------
    int
        The estimated convergence step (zero‑indexed).  If ``average_rewards``
        is empty the function returns 0.
    """
    if not average_rewards:
        return 0
    for t in range(len(average_rewards) - 1):
        if all(
            abs(average_rewards[k + 1] - average_rewards[k]) < epsilon
            for k in range(t, len(average_rewards) - 1)
        ):
            return t
    return len(average_rewards)