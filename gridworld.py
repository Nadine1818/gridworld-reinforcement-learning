import argparse  # reads command-line options such as --seed
import random    # generates the random starting policy (bonus)

# ---------------------------- Problem definition ----------------------------

# The grid has N rows and N columns.
N = 5
# Discount factor: a reward one step later is worth 95% of its value now.
GAMMA = 0.95
# Convergence threshold: stop when no value changes by this much or more.
THETA = 1e-10
# Every row has the same rewards, so the reward depends only on the column.
COLUMN_REWARD = [2, 1, 0, -1, -2]
# Each action is a (row change, column change). Row 0 is the top, so Up is -1.
ACTIONS = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
# The symbol printed for each action.
ARROWS = {"U": "↑", "D": "↓", "L": "←", "R": "→"}
# Terminal positions as (row, column): R1 is top-left, R2 is top-right.
R1_POS, R2_POS = (0, 0), (0, N - 1)
# All non-terminal states: every (row, column) pair...
STATES = [(r, c) for r in range(N) for c in range(N)
          # ...except the two terminals, which have no action to choose.
          if (r, c) not in (R1_POS, R2_POS)]
# The four (R1, R2) pairs required by the assignment.
CASES = [(100, 110), (10, 100), (1, 10), (10, 15)]


# ----------------------------- Transition model -----------------------------

def move(state, direction):
    """Deterministic move; hitting a wall leaves the agent in place."""
    # Add the direction's row and column change to the current position.
    r, c = state[0] + ACTIONS[direction][0], state[1] + ACTIONS[direction][1]
    # Return the new cell if it is inside the grid, otherwise stay in place.
    return (r, c) if 0 <= r < N and 0 <= c < N else state


def q_value(V, state, action):
    """Intended direction has probability 0.7, each other direction 0.1."""
    # Expected next value: probability of each direction * value of its cell.
    expected = sum((0.7 if d == action else 0.1) * V[move(state, d)]
                   # d is the direction the agent really moves in.
                   for d in ACTIONS)
    # Reward for leaving this state + discounted expected future value.
    return COLUMN_REWARD[state[1]] + GAMMA * expected


# ------------------------------ Shared helpers ------------------------------

def initial_values(r1, r2):
    """Starting values: 0 everywhere except the two terminals."""
    # Every non-terminal state starts at 0.
    V = {s: 0.0 for s in STATES}
    # Terminals get their own reward. They are not in STATES, so no update
    # loop ever changes them.
    V[R1_POS], V[R2_POS] = r1, r2
    # Return the dictionary {state: value}.
    return V


def greedy_policy(V):
    """Best action in every state according to the values V."""
    # In each state, pick the action with the largest Q-value.
    return {s: max(ACTIONS, key=lambda a: q_value(V, s, a)) for s in STATES}


def find_ties(V):
    """States where two or more actions are equally optimal."""
    # Will hold {state: list of tied best actions}.
    ties = {}
    # Check every non-terminal state.
    for s in STATES:
        # The Q-value of the best action in this state.
        best = max(q_value(V, s, a) for a in ACTIONS)
        # All actions that reach it (1e-8 allows for rounding errors).
        tied = [a for a in ACTIONS if best - q_value(V, s, a) < 1e-8]
        # More than one best action means a tie.
        if len(tied) > 1:
            # Remember the tied actions of this state.
            ties[s] = tied
    # Return the dictionary of ties (empty if there are none).
    return ties


def equally_good(V, policy_a, policy_b):
    """True if both policies choose the same or exactly tied actions."""
    # Compare Q-values, not arrows, because tied actions are equally optimal.
    return all(abs(q_value(V, s, policy_a[s]) - q_value(V, s, policy_b[s])) < 1e-8
               # Check every non-terminal state.
               for s in STATES)


# ------------------------------ Value iteration ------------------------------

def value_iteration(r1, r2):
    """Repeat the Bellman update until the values stop changing."""
    # Start from the initial values.
    V = initial_values(r1, r2)
    # Counts how many full sweeps over the grid were needed.
    iterations = 0
    # Repeat until the return statement below is reached.
    while True:
        # A new sweep starts.
        iterations += 1
        # Write into a copy, so the whole sweep reads only the OLD values.
        new_V = dict(V)
        # Update every non-terminal state.
        for s in STATES:
            # Bellman update: the value of the best action.
            new_V[s] = max(q_value(V, s, a) for a in ACTIONS)
        # The largest change in any state during this sweep.
        delta = max(abs(new_V[s] - V[s]) for s in STATES)
        # The new values become the current values.
        V = new_V
        # If almost nothing changed, the values have converged.
        if delta < THETA:
            # Return the values, the best policy for them, and the count.
            return V, greedy_policy(V), iterations


# -------------------------- Policy iteration (bonus) --------------------------

def evaluate_policy(policy, V):
    """Iterative policy evaluation: apply the fixed policy until V converges."""
    # Repeat until the return statement below is reached.
    while True:
        # Copy, so the whole sweep reads only the old values.
        new_V = dict(V)
        # Update every non-terminal state.
        for s in STATES:
            # No max here: use only the action the policy chooses.
            new_V[s] = q_value(V, s, policy[s])
        # The largest change in any state during this sweep.
        delta = max(abs(new_V[s] - V[s]) for s in STATES)
        # The new values become the current values.
        V = new_V
        # If almost nothing changed, V is the true value of this policy.
        if delta < THETA:
            # Return the values of the given policy.
            return V


def policy_iteration(r1, r2, rng):
    """Evaluate and improve a random policy until it stops changing."""
    # Random starting policy: any action in each state (bonus requirement).
    policy = {s: rng.choice(list(ACTIONS)) for s in STATES}
    # Keep a copy to print later, because policy is modified below.
    start = dict(policy)
    # Start from the initial values.
    V = initial_values(r1, r2)
    # Counts the evaluate + improve rounds.
    iterations = 0
    # Repeat until the policy is stable.
    while True:
        # A new round starts.
        iterations += 1
        # Step 1, evaluation: how good is the current policy?
        V = evaluate_policy(policy, V)
        # Assume the policy is stable until some action changes.
        stable = True
        # Step 2, improvement: check every state.
        for s in STATES:
            # The best action according to the current values.
            best = max(ACTIONS, key=lambda a: q_value(V, s, a))
            # Only switch on a real improvement, so ties cannot loop forever.
            if q_value(V, s, best) > q_value(V, s, policy[s]) + 1e-8:
                # Replace the old action with the better one.
                policy[s] = best
                # Something changed, so another round is needed.
                stable = False
        # No action changed in any state: the policy is optimal.
        if stable:
            # Return the values, final policy, count, and starting policy.
            return V, policy, iterations, start


# ---------------------------------- Output ----------------------------------

def print_policy(policy):
    """Print the policy as a 5x5 grid of arrows."""
    # Print one line per row.
    for r in range(N):
        # Join the cells of this row with spaces.
        print("  " + " ".join(
            # "R1" or "R2" for a terminal, otherwise the arrow (width 3).
            f"{'R1' if (r, c) == R1_POS else 'R2' if (r, c) == R2_POS else ARROWS[policy[r, c]]:>3}"
            # Go through the columns of this row.
            for c in range(N)))


def print_ties(ties):
    """Print each tied state, or "none"."""
    # Write each tie as "(row, column): arrows", counting from 1.
    text = [f"(row {r + 1}, column {c + 1}): " + " ".join(ARROWS[a] for a in tied)
            # Go through every tied state.
            for (r, c), tied in ties.items()]
    # Print them on one line.
    print("Exact ties between optimal actions:", "; ".join(text) or "none")


def print_values(V):
    """Print the values as a 5x5 grid."""
    # Print one line per row.
    for r in range(N):
        # Each value has width 8 and 2 decimal places.
        print("  " + " ".join(f"{V[r, c]:8.2f}" for c in range(N)))


# ------------------------------- Main program -------------------------------

def main():
    """Solve the four cases with both algorithms and print the results."""
    # Create the command-line reader.
    parser = argparse.ArgumentParser()
    # Optional --seed: the same seed gives the same random starting policies.
    parser.add_argument("--seed", type=int, default=None,
                        # Text shown by --help.
                        help="seed for the random initial policy")
    # Random generator that uses the given seed (random if there is none).
    rng = random.Random(parser.parse_args().seed)

    # Solve each (R1, R2) case.
    for r1, r2 in CASES:
        # Case title.
        print(f"\n===== R1 = {r1}, R2 = {r2} =====")
        # Run value iteration: values, policy, number of iterations.
        V, policy, n = value_iteration(r1, r2)
        # Show how many iterations it took.
        print(f"Value iteration: converged in {n} iterations\nValues:")
        # Show the final values.
        print_values(V)
        # Heading for the policy.
        print("Policy:")
        # Show the optimal policy as arrows.
        print_policy(policy)
        # Show states where another action is equally good.
        print_ties(find_ties(V))

        # Bonus: solve the same case with policy iteration.
        V2, policy2, n2, start = policy_iteration(r1, r2, rng)
        # Heading for the starting policy.
        print("Policy iteration, random initial policy:")
        # Show the random policy it started from.
        print_policy(start)
        # Show how many rounds it took.
        print(f"Final policy after {n2} iterations:")
        # Show the final policy.
        print_policy(policy2)
        # Check that both algorithms chose the same (or tied) actions.
        print("Same policy as value iteration (tied actions count as same):",
              equally_good(V, policy, policy2))
        # Check that both algorithms found (almost) the same values.
        print(f"Largest value difference: {max(abs(V[s] - V2[s]) for s in STATES):.1e}")


# Run main() only when this file is executed directly, not when imported.
if __name__ == "__main__":
    # Start the program.
    main()
