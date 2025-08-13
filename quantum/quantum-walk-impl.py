"""
Quantum Walk with Stochastic Resetting
Ideal quantum walk simulation for benchmarking
"""

import numpy as np
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from scipy.linalg import expm


class QuantumWalk:
    """
    Discrete-time quantum walk on a cycle with absorbing boundaries and stochastic resetting.
    """
    
    def __init__(self, d: int, x0: int, coin_angle: float = np.pi/4, 
                 absorbing_sites: List[int] = None):
        """
        Initialize quantum walk.
        
        Args:
            d: Size of the cycle (number of sites)
            x0: Initial position
            coin_angle: Angle for coin operator (default: π/4 for Hadamard-like)
            absorbing_sites: List of absorbing boundary positions (default: [0])
        """
        self.d = d
        self.x0 = x0
        self.coin_angle = coin_angle
        self.absorbing_sites = absorbing_sites if absorbing_sites else [0]
        
        # Initialize state space: position ⊗ coin
        self.state_dim = 2 * d  # d positions × 2 coin states
        
        # Build operators
        self._build_operators()
        
    def _build_operators(self):
        """Build the coin and shift operators."""
        # Coin operator (acting on 2D coin space)
        theta = self.coin_angle
        self.coin_op = np.array([
            [np.cos(theta), np.sin(theta)],
            [-np.sin(theta), np.cos(theta)]
        ])
        
        # Build full unitary evolution operator
        self._build_evolution_operator()
        
    def _build_evolution_operator(self):
        """Build the complete evolution operator U = S(I ⊗ C)."""
        d = self.d
        
        # Evolution operator in position-coin basis
        # State ordering: |0,→⟩, |0,←⟩, |1,→⟩, |1,←⟩, ...
        U = np.zeros((2*d, 2*d), dtype=complex)
        
        # Apply coin to each position
        for x in range(d):
            idx = 2*x
            U[idx:idx+2, idx:idx+2] = self.coin_op
            
        # Apply shift operator
        # |x,→⟩ → |x+1,→⟩ and |x,←⟩ → |x-1,←⟩
        S = np.zeros((2*d, 2*d), dtype=complex)
        for x in range(d):
            # Right-moving coin state
            x_next = (x + 1) % d
            S[2*x_next, 2*x] = 1  # |x,→⟩ → |x+1,→⟩
            
            # Left-moving coin state  
            x_prev = (x - 1) % d
            S[2*x_prev + 1, 2*x + 1] = 1  # |x,←⟩ → |x-1,←⟩
            
        self.evolution_op = S @ U
        
    def _apply_absorption(self, state: np.ndarray) -> np.ndarray:
        """Apply absorption at boundary sites."""
        new_state = state.copy()
        
        # Zero out amplitudes at absorbing sites
        for site in self.absorbing_sites:
            new_state[2*site] = 0      # |site,→⟩
            new_state[2*site + 1] = 0  # |site,←⟩
            
        # Renormalize if needed (for partial absorption)
        norm = np.linalg.norm(new_state)
        if norm > 1e-10:
            new_state = new_state / norm
            
        return new_state
    
    def _check_absorption(self, state: np.ndarray) -> bool:
        """Check if walker has been absorbed."""
        prob_absorbed = 0
        for site in self.absorbing_sites:
            prob_absorbed += abs(state[2*site])**2 + abs(state[2*site + 1])**2
        
        # Consider absorbed if probability at boundaries > threshold
        return prob_absorbed > 0.99 or np.linalg.norm(state) < 0.01
    
    def initial_state(self, position: Optional[int] = None, 
                     coin_state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Create initial state.
        
        Args:
            position: Initial position (default: x0)
            coin_state: Initial coin state (default: |→⟩)
            
        Returns:
            Initial state vector
        """
        if position is None:
            position = self.x0
        if coin_state is None:
            coin_state = np.array([1, 0])  # |→⟩
            
        state = np.zeros(2 * self.d, dtype=complex)
        state[2*position] = coin_state[0]
        state[2*position + 1] = coin_state[1]
        
        return state / np.linalg.norm(state)
    
    def evolve_step(self, state: np.ndarray) -> np.ndarray:
        """Evolve state by one step with absorption."""
        # Apply evolution
        new_state = self.evolution_op @ state
        
        # Check and apply absorption
        prob_at_boundaries = 0
        for site in self.absorbing_sites:
            prob_at_boundaries += abs(new_state[2*site])**2 + abs(new_state[2*site + 1])**2
            
        # Remove absorbed probability
        for site in self.absorbing_sites:
            new_state[2*site] = 0
            new_state[2*site + 1] = 0
            
        return new_state
    
    def walk_until_absorption(self, max_steps: int = 10000) -> int:
        """
        Run quantum walk until absorption.
        
        Returns:
            Number of steps until absorption
        """
        state = self.initial_state()
        
        for step in range(1, max_steps + 1):
            state = self.evolve_step(state)
            
            # Check if absorbed (very small remaining probability)
            if np.linalg.norm(state) < 0.01:
                return step
                
        return max_steps
    
    def walk_with_reset(self, reset_prob: float, num_trials: int = 1000) -> float:
        """
        Run quantum walk with stochastic resetting.
        
        Args:
            reset_prob: Probability of reset at each step
            num_trials: Number of trials to average
            
        Returns:
            Mean hitting time
        """
        hitting_times = []
        
        for trial in range(num_trials):
            state = self.initial_state()
            initial_state = state.copy()
            steps = 0
            
            while steps < 100000:
                steps += 1
                
                # Check for reset
                if np.random.random() < reset_prob:
                    # Reset to initial state but keep norm
                    current_norm = np.linalg.norm(state)
                    state = initial_state * current_norm
                else:
                    # Normal evolution with absorption
                    state = self.evolve_step(state)
                
                # Check absorption
                if np.linalg.norm(state) < 0.01:
                    hitting_times.append(steps)
                    break
                    
        return np.mean(hitting_times) if hitting_times else 100000
    
    def compute_mht_curve(self, reset_probs: np.ndarray, num_trials: int = 1000) -> np.ndarray:
        """
        Compute MHT for different reset probabilities.
        
        Args:
            reset_probs: Array of reset probabilities
            num_trials: Number of trials per probability
            
        Returns:
            Array of mean hitting times
        """
        mht_values = []
        
        for r in reset_probs:
            if r == 0:
                # No reset case
                mht = np.mean([self.walk_until_absorption() for _ in range(num_trials)])
            else:
                mht = self.walk_with_reset(r, num_trials)
                
            mht_values.append(mht)
            print(f"r={r:.3f}, MHT={mht:.2f}")
            
        return np.array(mht_values)
    
    def plot_mht_curve(self, reset_probs: np.ndarray, mht_values: np.ndarray,
                       title: str = "Quantum Walk MHT vs Reset Probability"):
        """Plot MHT vs reset probability curve."""
        plt.figure(figsize=(10, 6))
        plt.plot(reset_probs, mht_values, 'r-', linewidth=2, label='Quantum')
        plt.xlabel('Reset Probability r', fontsize=12)
        plt.ylabel('Mean Hitting Time', fontsize=12)
        plt.title(title, fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()
        
        # Mark the minimum
        min_idx = np.argmin(mht_values)
        if 0 < min_idx < len(reset_probs) - 1:
            plt.axvline(reset_probs[min_idx], color='g', linestyle='--', 
                       label=f'Optimal r={reset_probs[min_idx]:.3f}')


# Example usage
if __name__ == "__main__":
    # Test quantum walk
    d = 8  # Cycle size
    x0 = 4  # Start from middle
    
    # Create quantum walker
    qwalker = QuantumWalk(d=d, x0=x0, coin_angle=np.pi/4)
    
    print(f"Quantum walk: d={d}, x0={x0}, coin_angle=π/4")
    
    # Test single walk
    print(f"Single walk steps: {qwalker.walk_until_absorption()}")
    
    # Compute MHT curve
    reset_probs = np.linspace(0, 0.1, 20)
    mht_values = qwalker.compute_mht_curve(reset_probs, num_trials=500)
    
    # Plot results
    qwalker.plot_mht_curve(reset_probs, mht_values,
                          title=f"Quantum Walk MHT (d={d}, x0={x0})")
    
    # Save data
    np.savez('quantum_mht_d8.npz',
             reset_probs=reset_probs,
             mht_values=mht_values,
             d=d, x0=x0)
