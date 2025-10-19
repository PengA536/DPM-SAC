# Adaptive Royalty Mechanism for Smart Contracts

This repository contains a **reproducible implementation** of the
experimental framework described in the paper **“Adaptive Royalty
Mechanism for Smart Contract Platforms Based on Deep Reinforcement
Learning and Dirichlet Process Mixture: Serving the Intellectual
Property Ecosystem.”**  The goal of the project is to model dynamic
royalty allocation on blockchain platforms where creative assets arrive
continuously and contributor relationships are uncertain.  By combining
a non‑parametric Bayesian clustering model with modern deep
reinforcement learning techniques, the framework aims to maximize
platform revenue while respecting fairness among rights holders and
controlling operational costs.

The code is structured to be **easy to understand and extend**.  All
core logic resides in the `src/` directory, synthetic data resides in
`data/`, and training artefacts are written to `results/`.  Running
the provided scripts will generate the data, train the agents and
evaluate them on unseen episodes.

## Contents

The repository has the following top‑level structure:

```text
adaptive_royalty_dpm_sac/
├── data/              # Placeholder for generated or external datasets
├── envs/              # (Unused) reserved for future environment variants
├── models/            # (Unused) reserved for saved model artefacts
├── results/           # Populated with trained models and evaluation metrics
├── src/               # Source code implementing data generation, clustering, the environment and training
│   ├── data.py        # Synthetic data generator for IP tasks
│   ├── dpm.py         # Dirichlet process mixture clustering using a Bayesian Gaussian mixture
│   ├── env.py         # Custom Gym environment modelling royalty allocation
│   ├── metrics.py     # Utility functions for computing fairness and other metrics
│   └── train.py       # Command line script to train and evaluate RL agents
├── requirements.txt   # Python dependencies required to run the experiments
└── README.md          # You are here
```

## Getting Started

### Prerequisites

You will need **Python 3.8+** and a recent C++ compiler to build the
dependencies.  The recommended way to set up a reproducible
environment is via [`virtualenv`](https://virtualenv.pypa.io/) or
[`conda`](https://docs.conda.io/).  The required packages are listed
in `requirements.txt`.  For instance, using `pip`:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The key dependencies are:

- **NumPy** and **Pandas** for numerical and tabular data handling.
- **Scikit‑Learn** for the Bayesian Gaussian mixture model approximating
  the Dirichlet process mixture.
- **Gym** for the reinforcement learning environment API.
- **PyTorch** and **Stable‑Baselines3** for implementing and training
  RL agents (SAC, DDPG, TD3, PPO, A2C).
- **Matplotlib** for plotting (optional, used in user analyses).

### Generating the Synthetic Dataset

The paper proposes to evaluate the royalty mechanism on a synthetic
dataset that simulates intellectual‑property tasks.  Tasks are
generated with random timestamps, usage frequencies, monetary values
and contributor shares.  To create your own dataset run the following
command from the project root:

```bash
python -m src.data --num_tasks 500 --output data/synthetic_tasks.csv
```

This will write a CSV file containing 500 tasks into the `data/`
directory.  Each row has columns for the task identifier, timestamp,
usage, value and the JSON‑encoded array of contributor shares.

By default the training script generates a fresh dataset in memory
without loading from disk.  If you wish to use a pre‑generated
dataset, modify the training code accordingly (e.g. by reading
`data/synthetic_tasks.csv` via `pandas.read_csv`).

### Training a Reinforcement Learning Agent

Training is orchestrated by `src/train.py`.  The script allows you
to select different algorithms and hyperparameters.  To train the
proposed **DPM‑SAC** (implemented as a Soft Actor‑Critic agent on the
custom environment) run:

```bash
python -m src.train --algorithm dpm-sac --num_tasks 500 --timesteps 20000
```

Options:

* `--algorithm` – one of `dpm-sac`, `sac`, `ddpg`, `td3`, `ppo`, `a2c`.  The
  default `dpm-sac` trains a SAC agent; other algorithms serve as
  baselines.
* `--num_tasks` – number of synthetic tasks to draw.  Increasing this
  adds diversity but lengthens training.
* `--timesteps` – total number of environment interactions for
  training.  Adjust this value based on available compute.
* `--episodes` – number of episodes (horizon × tasks per step) used to
  determine the `timesteps` argument when not specified.
* `--eval_episodes` – number of episodes for evaluation after training.
* `--seed` – random seed for reproducibility.

Trained models and evaluation metrics are written to the directory
specified by `--results_dir` (default: `results/`).  A text file
containing summary statistics will accompany each model.

### Evaluating an Agent

The training script automatically evaluates the trained agent on a
fresh environment after learning.  However you can also load a saved
model later and evaluate it manually:

```python
import os
from stable_baselines3 import SAC
from src.env import RoyaltyEnv
from src.data import generate_synthetic_dataset
from src.train import evaluate_agent

tasks = generate_synthetic_dataset(num_tasks=500, seed=42)
env = RoyaltyEnv(tasks=tasks, seed=0)
model_path = os.path.join('results', 'dpm-sac_model.zip')
model = SAC.load(model_path, env=env)
avg_return, avg_fairness, avg_energy, avg_delay = evaluate_agent(model, env, episodes=10)
print('Return:', avg_return, 'Fairness:', avg_fairness)
```

### Understanding the Environment and Reward

At each time step the agent observes aggregate statistics of the
currently arrived tasks – mean usage, mean value, cluster weights
derived from the Dirichlet process mixture and the previous reward.
The action is a single scalar between 0 and 1 corresponding to the
royalty rate (the fraction of each task’s value paid to contributors).

The reward function is defined as:

```
R_t = platform_return_t + λ * fairness_measure_t – α * energy_t – β * delay_t

platform_return_t = Σ_i (value_i * (1 – royalty_rate))
fairness_measure_t = 1 – Gini(revenues of individual contributors)
energy_t ∝ number of tasks processed
delay_t ∝ number of tasks processed
```

Here, fairness is measured by the Gini coefficient over contributor
revenues; a higher value (closer to 1) indicates a more equal revenue
distribution.  The hyperparameters `λ`, `α` and `β` are configurable
through the environment and balance the trade‑off between platform
returns, fairness, energy consumption and delay.

### Expected Output

After training completes you will see output similar to the following:

```
=== Evaluation Results ===
Average return: 15.2371
Average fairness (1 – Gini): 0.8735
Average energy consumption: 9.8120
Average delay: 9.8120
Metrics saved to results/dpm-sac_metrics.txt
```

The exact values will depend on the random seed, the number of
generated tasks and the chosen algorithm.  Generally, the proposed
``dpm-sac`` should achieve higher returns and fairness than other
baselines for a fixed training budget, consistent with the
experimental findings reported in the paper.

### Troubleshooting

* **Long training times:** Reinforcement learning can be time consuming.
  To quickly validate the setup use a small number of timesteps (e.g.
  5 000) and a small dataset (e.g. 200 tasks).  The reported
  performance will be noisy but the pipeline should run end‑to‑end.
* **Package installation errors:** Ensure you have a C++ compiler and
  the Python headers for your version of Python.  On Linux you may
  need to install system packages such as `build‑essential` or
  `python3‑dev`.
* **GPU usage:** Stable‑Baselines3 uses PyTorch under the hood and
  automatically employs a GPU if one is available.  The problem in
  this repository is small enough to run comfortably on a CPU.
* **Stable‑Baselines3 version:** The API may change between versions.
  The code here targets Stable‑Baselines3 v1.7+.  If you encounter
  compatibility issues try upgrading/downgrading the package.

## Future Extensions

The current implementation focuses on capturing the core ideas of the
paper in an accessible form.  Potential avenues for further work
include:

* **Real‑world data:** Adapting the pipeline to ingest actual
  copyright transaction logs from a blockchain or royalty platform.
* **Alternative clustering methods:** Exploring more sophisticated
  non‑parametric Bayesian models (e.g. Hierarchical Dirichlet
  processes) or neural clustering algorithms.
* **Hierarchical reinforcement learning:** Implementing a dual timescale
  agent where a high‑level policy selects cluster‑specific pricing
  strategies and a low‑level policy executes allocations.
* **Economic and legal constraints:** Incorporating additional
  constraints reflecting legal frameworks or market dynamics, such as
  minimum royalty rates or budget caps.

We hope this codebase serves as a solid foundation for your own
experiments and encourages further exploration of fair and efficient
royalty mechanisms in digital ecosystems.