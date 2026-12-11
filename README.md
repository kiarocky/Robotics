# Epsilon-Greedy on the N-Armed Bandit

A reproducible simulation of the stationary **10-armed bandit** problem. It compares three epsilon-greedy policies and shows how exploration changes reward and the rate of selecting the best action.

## Other robotics examples

- [Move to Pose](Move_to_Pose/README.md) — a deterministic unicycle-model simulation using a proportional controller to reach a target position and heading.

## Results preview

The chart below is generated from 2,000 independent runs with a fixed random seed. Each run uses the **same randomly drawn bandit** for all three policies, so the comparison is not confounded by giving each policy an easier or harder set of actions.

![Epsilon-greedy reward and optimal-action comparison](results/epsilon_greedy_comparison.png)

For this fixed-seed run, the final-100-step mean rewards were **1.027** (`ε = 0`), **1.344** (`ε = 0.01`), and **1.377** (`ε = 0.1`). The optimal action was selected **35.4%**, **60.1%**, and **79.6%** of the time, respectively. The full values are in [`results/summary.csv`](results/summary.csv). These are results for the stated setup, not universal rankings: changing the reward distribution, horizon, or exploration schedule can change the outcome.

## What the simulation models

- Each run has 10 actions. The true value of each action is sampled from a normal distribution with mean 0 and standard deviation 1.
- After choosing action *a*, the agent receives a noisy reward sampled from a normal distribution centered on that action's true value, with reward standard deviation 1.
- The agent estimates action values using the incremental sample-average update: `Q(a) ← Q(a) + (R − Q(a)) / N(a)`.
- The three policies use `ε = 0`, `0.01`, and `0.1`. With probability `ε`, an action is chosen at random; otherwise, the current best estimated action is selected.
- Greedy ties are broken uniformly at random. This avoids always choosing the first action before any estimates have been observed.
- The output reports mean reward at each step and the percentage of runs in which the optimal action was selected. The summary table averages both measures over the final 100 steps.

## Run it

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies. In PowerShell, activate it with `.venv\Scripts\Activate.ps1`; on macOS or Linux, use `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
```

Run the notebook in Jupyter:

```bash
jupyter notebook N_Armed_Bandits.ipynb
```

Or run the same experiment from the command line:

```bash
python bandit_experiment.py
```

The default run uses 10 arms, 1,000 steps per run, 2,000 independent runs, and seed 42. The command writes `results/epsilon_greedy_comparison.png` and `results/summary.csv`.

The run size and seed can be changed without editing the code:

```bash
python bandit_experiment.py --arms 10 --steps 1000 --runs 5000 --seed 7 --output-dir results
```

## Repository contents

- `N_Armed_Bandits.ipynb` — explanation, configuration, executed experiment, table, and inline plots.
- `bandit_experiment.py` — reusable simulation and chart generation code.
- `results/` — committed example chart and summary from the default reproducible run.
- `requirements.txt` — Python dependencies.
