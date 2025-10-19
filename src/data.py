"""
data.py
---------

This module provides utilities for generating synthetic datasets that simulate
intellectual‑property tasks as described in the accompanying research paper.
Each task is characterized by a timestamp, historical usage frequency, an
estimated monetary value and a set of contributor shares.  The generator
creates realistic variability in these parameters while remaining entirely
self‑contained.  See the README for further details.

Example
-------
```
from src.data import generate_synthetic_dataset
tasks = generate_synthetic_dataset(num_tasks=500, seed=42)
print(tasks[:5])
```
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd


@dataclass
class Task:
    """Data container for a single synthetic intellectual‑property task.

    Attributes
    ----------
    task_id : int
        An integer identifier for the task.
    timestamp : float
        A synthetic creation timestamp sampled uniformly in [0, 1].  In
        applications this might correspond to the time at which a piece of
        creative content is registered on the blockchain.
    usage : float
        Historical usage frequency.  Values are drawn from an exponential
        distribution to capture the heavy‑tailed nature of content popularity.
    value : float
        Estimated monetary value of the task.  Values follow a log‑normal
        distribution parameterized by ``mu`` and ``sigma``.
    contributions : np.ndarray
        A one‑dimensional array of contributor shares summing to one.  The
        number of contributors per task is drawn uniformly from
        ``num_contributors_range``.
    """

    task_id: int
    timestamp: float
    usage: float
    value: float
    contributions: np.ndarray = field(repr=False)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the task as a JSON‑serializable dictionary.

        Returns
        -------
        dict
            A dictionary representation of the task suitable for writing to
            JSON or CSV formats.
        """
        return {
            "task_id": self.task_id,
            "timestamp": self.timestamp,
            "usage": self.usage,
            "value": self.value,
            # Store contributions as a JSON string to preserve variable length
            "contributions": json.dumps(self.contributions.tolist()),
        }


def generate_synthetic_dataset(
    num_tasks: int = 500,
    num_contributors_range: Tuple[int, int] = (1, 5),
    mu: float = 0.0,
    sigma: float = 1.0,
    seed: Optional[int] = None,
) -> List[Task]:
    """Generate a list of synthetic intellectual‑property tasks.

    Parameters
    ----------
    num_tasks : int, optional
        Total number of tasks to generate.  The default value produces 500
        tasks.  Larger values yield richer simulation environments but may
        require more compute during training.
    num_contributors_range : tuple of int, optional
        Inclusive lower and upper bounds on the number of contributors per
        task.  A task will be assigned a random number of contributors
        uniformly drawn from this range.  Each contributor's share is sampled
        from a Dirichlet distribution so that the shares sum to one.
    mu : float, optional
        Mean of the underlying normal distribution used to generate the
        log‑normal ``value``.  Adjusting this parameter shifts the overall
        scale of the simulated task values.
    sigma : float, optional
        Standard deviation of the underlying normal distribution used to
        generate the log‑normal ``value``.  Larger values lead to greater
        variance in task valuations.
    seed : int or None, optional
        Random seed for reproducibility.  When provided, the pseudo‑random
        number generator is seeded so that repeated calls produce identical
        datasets.

    Returns
    -------
    List[Task]
        A list containing ``num_tasks`` synthetic Task objects.
    """
    rng = np.random.default_rng(seed)

    tasks: List[Task] = []
    low, high = num_contributors_range
    for i in range(num_tasks):
        # Uniform timestamp in [0, 1]
        timestamp = float(rng.random())
        # Exponential usage frequency; scale parameter = 1.0
        usage = float(rng.exponential(scale=1.0))
        # Log‑normal value
        value = float(np.exp(rng.normal(loc=mu, scale=sigma)))
        # Random number of contributors
        n_contrib = int(rng.integers(low, high + 1))
        # Dirichlet to generate shares summing to one
        contributions = rng.dirichlet(alpha=np.ones(n_contrib))
        task = Task(
            task_id=i,
            timestamp=timestamp,
            usage=usage,
            value=value,
            contributions=contributions,
        )
        tasks.append(task)
    return tasks


def tasks_to_dataframe(tasks: List[Task]) -> pd.DataFrame:
    """Convert a list of Task objects into a pandas DataFrame.

    The resulting DataFrame has one row per task and columns for each
    attribute.  Contributor shares are stored as JSON strings so that
    variable‑length arrays can be represented in a tabular format.

    Parameters
    ----------
    tasks : list of Task
        The tasks to convert.

    Returns
    -------
    pandas.DataFrame
        A DataFrame with columns ``task_id``, ``timestamp``, ``usage``,
        ``value`` and ``contributions``.
    """
    return pd.DataFrame([task.to_dict() for task in tasks])


def save_tasks_csv(tasks: List[Task], path: str) -> None:
    """Save a list of tasks to a CSV file.

    Parameters
    ----------
    tasks : list of Task
        The tasks to save.
    path : str
        Destination path of the CSV file.  Parent directories will be created
        if they do not already exist.
    """
    df = tasks_to_dataframe(tasks)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":  # pragma: no cover
    # Example usage: generate a dataset and write to the data folder when run
    import argparse

    parser = argparse.ArgumentParser(description="Generate a synthetic IP dataset")
    parser.add_argument("--num_tasks", type=int, default=500, help="Number of tasks to generate")
    parser.add_argument("--mu", type=float, default=0.0, help="Mean of log‑normal distribution")
    parser.add_argument("--sigma", type=float, default=1.0, help="Standard deviation of log‑normal distribution")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument(
        "--output", type=str, default=os.path.join("data", "synthetic_tasks.csv"),
        help="Output CSV file path relative to project root",
    )
    args = parser.parse_args()

    tasks = generate_synthetic_dataset(
        num_tasks=args.num_tasks,
        mu=args.mu,
        sigma=args.sigma,
        seed=args.seed,
    )
    out_path = args.output
    # If the provided path is relative, resolve it against the current working directory
    out_path = os.path.abspath(out_path)
    save_tasks_csv(tasks, out_path)
    print(f"Saved {len(tasks)} tasks to {out_path}")