# Gridworld Reinforcement Learning

Implementation of **Value Iteration** and **Policy Iteration** for the 5×5 stochastic Gridworld in Alexandria University's Artificial Intelligence Assignment 4.

## Problem Overview

The agent operates in a 5×5 grid with two terminal states:

- **R1:** Top-left cell (1, 1).
- **R2:** Top-right cell (1, 5).

Rewards are received when leaving a state, not when entering it. Terminal states have an Exit action that collects their respective rewards and ends the episode.

The reward for non-terminal states depends on the column:

| Column | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Reward | 2 | 1 | 0 | -1 | -2 |

## Transition Model

The agent can choose four actions:

- Up
- Down
- Left
- Right

The transition probabilities are:
- 70% probability of moving in the intended direction.
- 10% probability of moving in each of the other three directions.

A collision with a wall results in no movement.

**Discount factor:** γ = 0.95

## Reward Configurations

Both algorithms are evaluated using all four required configurations:

| Case | R1 | R2 |
|---|---:|---:|
| 1 | 100 | 110 |
| 2 | 10 | 100 |
| 3 | 1 | 10 |
| 4 | 10 | 15 |

## Algorithms

### 1. Value Iteration

Value Iteration repeatedly applies the Bellman optimality update to all non-terminal states until convergence.

The implementation:
- Initializes terminal values using R1 and R2.
- Updates state values using the maximum expected action value.
- Uses a convergence threshold of 1e-10.
- Extracts the optimal policy from the converged values.

### 2. Policy Iteration (Bonus)

Policy Iteration starts with a randomly generated policy and alternates between:

1. **Policy Evaluation:** Calculates the value of the current policy until convergence.
2. **Policy Improvement:** Updates actions whenever a better action is available.

The algorithm terminates when the policy becomes stable.

The final results are compared against Value Iteration, including policy agreement and differences in state values.

## Repository Structure

```text
gridworld-reinforcement-learning/
│
├── gridworld.py
├── results.txt
├── report.pdf
└── README.md
```

## Requirements

- Python 3.8 or later
- No external libraries required.

## How to Run

Clone the repository:

```bash
git clone https://github.com/Nadine1818/gridworld-reinforcement-learning.git
cd gridworld-reinforcement-learning
```

Run the implementation:

```bash
python gridworld.py
```

To reproduce the random initial policies:

```bash
python gridworld.py --seed 42
```

## Results

For each reward configuration, the program displays:

- Converged state-value grid.
- Optimal policy represented using directional arrows.
- Number of Value Iteration iterations.
- Random initial policy used by Policy Iteration.
- Final optimal policy obtained through Policy Iteration.
- Policy agreement between both algorithms.
- Maximum difference between their state values.

The `results.txt` file contains the output of an example execution.

## Technologies

- Python
- Markov Decision Processes (MDPs)
- Value Iteration
- Policy Iteration
- Reinforcement Learning
