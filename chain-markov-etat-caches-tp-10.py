import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
import seaborn as sns

class RobotHMM:
    """
    HMM for a robot navigating a 3-cell corridor with uncertain actions and observations.
    States: 0 (left), 1 (middle), 2 (right)
    """
    
    def __init__(self):
        # States: 0=Left, 1=Middle, 2=Right
        self.n_states = 3
        self.states = ['Left', 'Middle', 'Right']
        
        # Transition probabilities P(s' | s, a)
        # For action: 0=Move Left, 1=Stay, 2=Move Right
        self.transitions = {
            'left': np.array([
                [0.8, 0.2, 0.0],  # From Left: 80% stay left, 20% move to middle
                [0.1, 0.8, 0.1],  # From Middle: 10% left, 80% stay, 10% right
                [0.0, 0.2, 0.8]   # From Right: 20% to middle, 80% stay right
            ]),
            'stay': np.array([
                [0.9, 0.1, 0.0],  # From Left: 90% stay, 10% to middle
                [0.05, 0.9, 0.05], # From Middle: 5% left, 90% stay, 5% right
                [0.0, 0.1, 0.9]   # From Right: 10% to middle, 90% stay
            ]),
            'right': np.array([
                [0.0, 0.8, 0.2],  # From Left: 80% to middle, 20% to right
                [0.1, 0.8, 0.1],  # From Middle: 10% left, 80% stay, 10% right
                [0.0, 0.2, 0.8]   # From Right: 20% to middle, 80% stay right
            ])
        }
        
        # Observation probabilities P(o | s)
        # Observations: 0=sees left wall, 1=sees middle, 2=sees right wall
        self.observations = np.array([
            [0.8, 0.15, 0.05],  # When in Left: 80% see left, 15% middle, 5% right
            [0.1, 0.8, 0.1],    # When in Middle: 10% left, 80% middle, 10% right
            [0.05, 0.15, 0.8]   # When in Right: 5% left, 15% middle, 80% right
        ])
        
        # Initial belief (uniform)
        self.belief = np.array([1/3, 1/3, 1/3])
        
        # Goal: retrieve charge at right cell (state 2)
        self.goal_state = 2
        
    def forward_filter(self, observation: int, action: str) -> np.ndarray:
        """
        Perform one step of Bayesian filtering (forward algorithm)
        
        Args:
            observation: observed sensor reading (0, 1, or 2)
            action: taken action ('left', 'stay', or 'right')
        
        Returns:
            new_belief: updated probability distribution over states
        """
        # Step 1: Prediction (apply action transition)
        trans_matrix = self.transitions[action]
        predicted_belief = self.belief @ trans_matrix
        
        # Step 2: Update (incorporate observation)
        likelihood = self.observations[:, observation]
        new_belief = predicted_belief * likelihood
        
        # Normalize
        new_belief = new_belief / (np.sum(new_belief) + 1e-10)
        
        return new_belief
    
    def choose_action(self) -> str:
        """
        Simple decision policy based on current belief
        Uses value of information heuristic
        
        Returns:
            chosen action
        """
        # Check if we're confident about being at the goal
        if self.belief[self.goal_state] > 0.7:
            return 'stay'  # Task completed
        
        # Policy: move towards where we think we are
        most_likely_state = np.argmax(self.belief)
        
        if most_likely_state < self.goal_state:
            return 'right'
        elif most_likely_state > self.goal_state:
            return 'left'
        else:
            return 'stay'
    
    def simulate_step(self, true_state: int, action: str) -> Tuple[int, int]:
        """
        Simulate one step of robot movement and observation
        
        Args:
            true_state: actual robot position
            action: action taken by robot
        
        Returns:
            (new_true_state, observation)
        """
        # Calculate new state based on transition probabilities
        trans_matrix = self.transitions[action]
        new_true_state = np.random.choice(self.n_states, p=trans_matrix[true_state])
        
        # Generate observation based on new state
        obs_probs = self.observations[new_true_state]
        observation = np.random.choice(self.n_states, p=obs_probs)
        
        return new_true_state, observation
    
    def run_simulation(self, n_steps: int = 20, verbose: bool = True) -> Dict:
        """
        Run complete simulation with decision-making
        
        Args:
            n_steps: number of time steps to simulate
            verbose: whether to print detailed output
        
        Returns:
            history dictionary with beliefs, true states, actions, observations
        """
        # Initialize
        true_state = np.random.choice(self.n_states)  # Start at random position
        history = {
            'beliefs': [self.belief.copy()],
            'true_states': [true_state],
            'actions': [],
            'observations': [],
            'reached_goal': False
        }
        
        if verbose:
            print("=" * 80)
            print("Robot Simulation - HMM with Decision Making")
            print("=" * 80)
            print(f"Initial state: {self.states[true_state]}")
            print(f"Initial belief: {self.belief}")
            print("-" * 80)
        
        for t in range(n_steps):
            # Choose action based on current belief
            action = self.choose_action()
            
            # Simulate robot movement and observation
            new_true_state, observation = self.simulate_step(true_state, action)
            
            # Update belief using HMM filtering
            self.belief = self.forward_filter(observation, action)
            
            # Record history
            history['actions'].append(action)
            history['observations'].append(observation)
            history['beliefs'].append(self.belief.copy())
            history['true_states'].append(new_true_state)
            
            if verbose:
                print(f"Step {t+1}:")
                print(f"  True state: {self.states[true_state]} -> Action: {action}")
                print(f"  New true state: {self.states[new_true_state]}")
                print(f"  Observation: {self.states[observation]}")
                print(f"  Updated belief: [{self.belief[0]:.3f}, {self.belief[1]:.3f}, {self.belief[2]:.3f}]")
                print(f"  Most likely: {self.states[np.argmax(self.belief)]}")
                
                if new_true_state == self.goal_state and not history['reached_goal']:
                    print(f"  *** REACHED GOAL (cell {self.states[self.goal_state]}) ***")
                    history['reached_goal'] = True
            
            true_state = new_true_state
            
            # Stop if we've reached goal and are confident
            if self.belief[self.goal_state] > 0.85 and new_true_state == self.goal_state:
                if verbose:
                    print(f"\n✅ Mission accomplished! Robot has retrieved the charge.")
                break
        
        return history
    
    def visualize_simulation(self, history: Dict):
        """
        Visualize the simulation results
        
        Args:
            history: dictionary from run_simulation
        """
        n_steps = len(history['true_states'])
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        
        # Plot 1: True states over time
        time = range(n_steps)
        true_states = history['true_states']
        axes[0].step(time, true_states, where='mid', linewidth=2, color='blue', label='True state')
        axes[0].axhline(y=self.goal_state, color='green', linestyle='--', alpha=0.7, label='Goal')
        axes[0].set_ylabel('State (0=Left, 1=Middle, 2=Right)')
        axes[0].set_title('True Robot Position Over Time')
        axes[0].set_yticks([0, 1, 2])
        axes[0].set_yticklabels(['Left', 'Middle', 'Right'])
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # Plot 2: Belief over time (as heatmap)
        beliefs = np.array(history['beliefs'])
        im = axes[1].imshow(beliefs.T, aspect='auto', cmap='Blues', 
                            extent=[0, n_steps, -0.5, 2.5], origin='lower')
        axes[1].set_xlabel('Time Step')
        axes[1].set_ylabel('State')
        axes[1].set_yticks([0, 1, 2])
        axes[1].set_yticklabels(['Left', 'Middle', 'Right'])
        axes[1].set_title('Belief Distribution Over Time')
        plt.colorbar(im, ax=axes[1], label='Probability')
        
        # Plot 3: Actions taken
        actions = history['actions']
        action_map = {'left': -1, 'stay': 0, 'right': 1}
        action_numeric = [action_map[a] for a in actions]
        axes[2].step(range(len(action_numeric)), action_numeric, where='mid', 
                    linewidth=2, color='red', marker='o', markersize=4)
        axes[2].set_xlabel('Time Step')
        axes[2].set_ylabel('Action')
        axes[2].set_title('Actions Taken by Robot')
        axes[2].set_yticks([-1, 0, 1])
        axes[2].set_yticklabels(['Move Left', 'Stay', 'Move Right'])
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def compute_belief_error(self, history: Dict) -> float:
        """
        Compute the mean squared error between belief and true state
        
        Args:
            history: dictionary from run_simulation
        
        Returns:
            mse: mean squared error
        """
        true_states = np.array(history['true_states'])
        beliefs = np.array(history['beliefs'])
        
        # Convert true states to one-hot encoding
        true_one_hot = np.zeros_like(beliefs)
        for i, state in enumerate(true_states):
            true_one_hot[i, state] = 1
        
        mse = np.mean((beliefs - true_one_hot) ** 2)
        return mse


def run_multiple_simulations(n_simulations: int = 10, n_steps: int = 30) -> Dict:
    """
    Run multiple simulations and aggregate statistics
    
    Args:
        n_simulations: number of simulations to run
        n_steps: maximum steps per simulation
    
    Returns:
        statistics dictionary
    """
    success_times = []
    belief_errors = []
    
    for sim in range(n_simulations):
        robot = RobotHMM()
        history = robot.run_simulation(n_steps=n_steps, verbose=False)
        
        # Check when goal was reached
        true_states = history['true_states']
        goal_reached_step = None
        for i, state in enumerate(true_states):
            if state == robot.goal_state:
                goal_reached_step = i
                break
        
        if goal_reached_step is not None:
            success_times.append(goal_reached_step)
        
        belief_errors.append(robot.compute_belief_error(history))
    
    return {
        'success_rate': len(success_times) / n_simulations,
        'avg_time_to_goal': np.mean(success_times) if success_times else np.inf,
        'std_time_to_goal': np.std(success_times) if success_times else 0,
        'avg_belief_error': np.mean(belief_errors),
        'std_belief_error': np.std(belief_errors)
    }


if __name__ == "__main__":
    # Example 1: Single detailed simulation
    print("\n" + "="*80)
    print("EXAMPLE 1: SINGLE ROBOT SIMULATION")
    print("="*80)
    
    robot = RobotHMM()
    history = robot.run_simulation(n_steps=15, verbose=True)
    
    # Visualize results
    robot.visualize_simulation(history)
    
    # Print statistics for this simulation
    mse = robot.compute_belief_error(history)
    print(f"\n📊 Simulation Statistics:")
    print(f"  - Mean squared error (belief vs true): {mse:.4f}")
    print(f"  - Final belief: {robot.belief}")
    print(f"  - Goal reached: {'✓' if history['reached_goal'] else '✗'}")
    
    # Example 2: Multiple simulations for statistical analysis
    print("\n" + "="*80)
    print("EXAMPLE 2: MULTIPLE SIMULATIONS (Statistical Analysis)")
    print("="*80)
    
    stats = run_multiple_simulations(n_simulations=20, n_steps=30)
    print(f"\n📈 Results over {20} simulations:")
    print(f"  - Success rate: {stats['success_rate']*100:.1f}%")
    print(f"  - Average time to goal: {stats['avg_time_to_goal']:.1f} steps (±{stats['std_time_to_goal']:.1f})")
    print(f"  - Average belief error (MSE): {stats['avg_belief_error']:.4f} (±{stats['std_belief_error']:.4f})")
    
    # Example 3: Test different initial conditions
    print("\n" + "="*80)
    print("EXAMPLE 3: TESTING DIFFERENT SCENARIOS")
    print("="*80)
    
    scenarios = [
        ("Known starting position (Left)", np.array([1.0, 0.0, 0.0])),
        ("Known starting position (Right)", np.array([0.0, 0.0, 1.0])),
        ("Uncertain (uniform)", np.array([1/3, 1/3, 1/3])),
        ("Biased (likely middle)", np.array([0.2, 0.6, 0.2]))
    ]
    
    for scenario_name, initial_belief in scenarios:
        robot = RobotHMM()
        robot.belief = initial_belief
        print(f"\n📌 Scenario: {scenario_name}")
        print(f"   Initial belief: {initial_belief}")
        
        # Run simulation until goal or max steps
        history = robot.run_simulation(n_steps=12, verbose=False)
        success = history['reached_goal']
        steps_to_goal = next((i for i, s in enumerate(history['true_states']) if s == robot.goal_state), None)
        
        if success:
            print(f"   ✓ Success! Reached goal at step {steps_to_goal}")
        else:
            print(f"   ✗ Did not reach goal within time limit")