# Code Explanation: `main.py`

This file implements a Hidden Markov Model (HMM) for a robot moving in a 3-cell corridor:

- State `0`: Left
- State `1`: Middle
- State `2`: Right

The robot:

- Executes uncertain actions (`left`, `stay`, `right`)
- Receives noisy observations (`left wall`, `middle`, `right wall`)
- Maintains a belief distribution over where it might be
- Uses this belief to choose actions and reach a goal (Right cell)

---

## 1. Imports

- `numpy`: vector/matrix math and sampling probabilities.
- `matplotlib.pyplot`: plotting simulation results.
- `typing`: type hints (`List`, `Tuple`, `Dict`).
- `seaborn`: imported but not used in the current code.

---

## 2. Main Class: `RobotHMM`

This class encapsulates the HMM model and robot behavior.

### 2.1 Initialization (`__init__`)

It defines:

1. **State space**
   - `self.n_states = 3`
   - `self.states = ['Left', 'Middle', 'Right']`

2. **Transition model** `P(s' | s, a)`
   - `self.transitions` stores one 3x3 matrix per action (`left`, `stay`, `right`).
   - Each row corresponds to current state `s`, each column to next state `s'`.
   - Example: under action `left`, from state `Left`, there is 0.8 chance to remain `Left` and 0.2 to move to `Middle`.

3. **Observation model** `P(o | s)`
   - `self.observations` is a 3x3 matrix.
   - Rows = true state, columns = observed symbol.
   - Example: in true `Left`, robot observes `Left` with probability 0.8.

4. **Initial belief**
   - Uniform distribution: `[1/3, 1/3, 1/3]`.

5. **Goal state**
   - `self.goal_state = 2` (Right cell).

---

## 3. Bayesian Filtering: `forward_filter(observation, action)`

This method performs one HMM update step in two phases:

1. **Prediction**
   - `predicted_belief = self.belief @ transition_matrix`
   - Propagates belief through action uncertainty.

2. **Correction (Update)**
   - Multiplies by observation likelihood:
     - `likelihood = self.observations[:, observation]`
     - `new_belief = predicted_belief * likelihood`

3. **Normalization**
   - Ensures probabilities sum to 1.

Returned value is the updated belief for the new time step.

---

## 4. Decision Policy: `choose_action()`

Simple heuristic policy:

- If belief that robot is at goal (`Right`) is > 0.7, return `stay`.
- Otherwise pick action based on the most likely current state:
  - if state index is lower than goal, move `right`
  - if higher than goal, move `left`
  - if equal, `stay`

This is a greedy policy based on current belief only.

---

## 5. Environment Simulation: `simulate_step(true_state, action)`

Given actual state and chosen action, this simulates:

1. New true state sampled from transition probabilities for that action.
2. Observation sampled from observation probabilities of the new true state.

Returns:

- `new_true_state`
- `observation`

---

## 6. Full Episode Loop: `run_simulation(n_steps, verbose)`

Runs a complete robot episode:

1. Initializes random true state.
2. Saves initial belief and state into a `history` dictionary.
3. For each time step:
   - choose action from belief
   - simulate movement and observation
   - update belief using `forward_filter`
   - append action, observation, new belief, and new true state to history
4. Optional early stopping when:
   - true state is goal and
   - belief in goal > 0.85.

### History contents

- `beliefs`: list of probability vectors over time
- `true_states`: actual state trajectory
- `actions`: actions taken
- `observations`: sensor readings
- `reached_goal`: boolean flag

---

## 7. Visualization: `visualize_simulation(history)`

Creates a 3-panel figure:

1. **True state over time** (step plot + goal line).
2. **Belief heatmap** (state probability through time).
3. **Action sequence** (`left=-1`, `stay=0`, `right=1`).

This helps compare true trajectory, internal belief, and control decisions.

---

## 8. Tracking Accuracy: `compute_belief_error(history)`

Computes mean squared error (MSE) between:

- belief vector at each time step, and
- one-hot encoding of true state.

Lower MSE means the belief tracks the real state better.

---

## 9. Batch Experiments: `run_multiple_simulations(n_simulations, n_steps)`

Runs many independent episodes and aggregates metrics:

- `success_rate`: fraction of simulations where goal was reached at least once.
- `avg_time_to_goal`, `std_time_to_goal`: based on first goal hit.
- `avg_belief_error`, `std_belief_error`: belief quality statistics.

Useful for performance evaluation beyond a single run.

---

## 10. Script Entry Point (`if __name__ == "__main__":`)

The file runs three demonstrations:

1. **Single detailed simulation**
   - Prints step-by-step transitions.
   - Plots results.
   - Prints final MSE and goal status.

2. **Multiple simulations**
   - Runs 20 episodes.
   - Prints success rate, average time to goal, and average MSE.

3. **Different initial beliefs**
   - Tests behavior under:
     - known left start
     - known right start
     - uniform uncertainty
     - middle-biased belief

---

## 11. Notes and Possible Improvements

- `seaborn` is currently unused and can be removed.
- `history['reached_goal']` is only set in verbose printing path; if `verbose=False`, it may remain `False` even when goal is reached. Consider setting it independently of printing.
- The policy is heuristic; stronger alternatives include value iteration or POMDP planning.
- Reproducibility can be improved by setting a random seed.


