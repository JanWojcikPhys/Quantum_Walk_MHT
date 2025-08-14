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
        ], dtype=complex)
        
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
            coin_state = np.array([1, 0], dtype=complex)  # |→⟩
            
        state = np.zeros(2 * self.d, dtype=complex)
        state[2*position] = coin_state[0]
        state[2*position + 1] = coin_state[1]
        
        return state / np.linalg.norm(state)
    
    def evolution_with_absorption(self, psi: np.ndarray, t_max: int) -> np.ndarray:
        """
        Evolve quantum walk with absorption, tracking probability distribution over time.
        This matches your Julia implementation.
        
        Args:
            psi: Initial state
            t_max: Maximum time steps
            
        Returns:
            Array of shape (t_max, d) with probability at each position and time
        """
        data = np.zeros((t_max, self.d))
        
        for t in range(t_max):
            # Zero out amplitude at absorbing boundary (position 0)
            for site in self.absorbing_sites:
                psi[2*site] = 0
                psi[2*site + 1] = 0
            
            # Record probability distribution at this time
            for x in range(self.d):
                data[t, x] = abs(psi[2*x])**2 + abs(psi[2*x + 1])**2
            
            # Evolve one step
            psi = self.evolution_op @ psi
            
        return data
    
    def evolution_with_reset(self, reset_prob: float, t_max: int) -> np.ndarray:
        """
        Evolve quantum walk with stochastic resetting.
        Matches your Julia ewolucja function.
        
        Args:
            reset_prob: Probability of reset at each step
            t_max: Maximum time steps
            
        Returns:
            Array of shape (t_max, d) with probability distribution
        """
        psi = self.initial_state()
        psi_reset = psi.copy()
        reset_norm = np.linalg.norm(psi_reset)
        data = np.zeros((t_max, self.d))
        
        for t in range(t_max):
            # Zero out boundary
            for site in self.absorbing_sites:
                psi[2*site] = 0
                psi[2*site + 1] = 0
            
            # Record probability distribution
            for x in range(self.d):
                data[t, x] = abs(psi[2*x])**2 + abs(psi[2*x + 1])**2
            
            if np.random.random() < reset_prob:
                # Reset to initial state, preserving current norm
                current_norm = np.linalg.norm(psi)
                psi = psi_reset * (current_norm / reset_norm)
            else:
                # Normal evolution
                psi = self.evolution_op @ psi
                
        return data
    
    def compute_mht_from_absorption(self, data: np.ndarray) -> float:
        """
        Compute mean hitting time from probability absorption data.
        This matches your Julia calculation: sum of |P(t) - P(t+1)| * t
        
        Args:
            data: Probability distribution array from evolution
            
        Returns:
            Mean hitting time
        """
        t_max = len(data)
        absorbed_prob = np.zeros(t_max)
        
        # Calculate absorbed probability at each step
        for t in range(t_max - 1):
            # Probability absorbed = decrease in total probability
            total_t = np.sum(data[t, :])
            total_t1 = np.sum(data[t+1, :])
            absorbed_prob[t+1] = total_t - total_t1
        
        # Handle the first time step
        absorbed_prob[0] = 1.0 - np.sum(data[0, :])
        
        # Calculate MHT as expectation value: sum(t * P_absorbed(t))
        mht = 0
        for t in range(1, t_max):
            mht += t * absorbed_prob[t]
            
        # Add remaining probability at t_max
        remaining = np.sum(data[-1, :])
        if remaining > 1e-10:
            mht += t_max * remaining
            
        return mht
    
    def run_single_walk_with_reset(self, reset_prob: float, t_max: int = 5000) -> float:
        """
        Run a single instance of quantum walk with reset and compute MHT.
        
        Args:
            reset_prob: Reset probability
            t_max: Maximum time steps
            
        Returns:
            Mean hitting time for this run
        """
        data = self.evolution_with_reset(reset_prob, t_max)
        
        # Calculate MHT using the same method as your Julia code
        # sum of |sum(data[i,:]) - sum(data[i+1,:])| * i
        temp = 0
        for i in range(t_max - 1):
            diff = abs(np.sum(data[i, :]) - np.sum(data[i+1, :]))
            temp += diff * (i + 1)
        
        return temp
    
    def compute_mht_curve(self, reset_probs: np.ndarray, 
                         num_trials: int = 1000, t_max: int = 5000) -> np.ndarray:
        """
        Compute MHT for different reset probabilities.
        Matches your Julia data function.
        
        Args:
            reset_probs: Array of reset probabilities
            num_trials: Number of trials per probability
            t_max: Maximum time steps per trial
            
        Returns:
            Array of mean hitting times
        """
        np.random.seed(51)
        
        mht_values = []
        
        for r in reset_probs:
            temp_sum = 0
            
            for trial in range(num_trials):
                # Run single walk with reset
                data = self.evolution_with_reset(r, t_max)
                
                # Calculate contribution to MHT
                # This matches your t1 calculation
                for i in range(t_max - 1):
                    diff = abs(np.sum(data[i, :]) - np.sum(data[i+1, :]))
                    temp_sum += diff * (i + 1)
            
            # Average over trials
            mht = temp_sum / num_trials
            mht_values.append(mht)
            
            print(f"r={r:.3f}, MHT={mht:.2f}")
            
        return np.array(mht_values)
    
    def plot_mht_curve(self, reset_probs: np.ndarray, mht_values: np.ndarray,
                       title: str = "Quantum Walk MHT vs Reset Probability"):
        """Plot MHT vs reset probability curve."""
        plt.figure(figsize=(10, 6))
        plt.plot(reset_probs, mht_values, 'r.-', linewidth=2, label='Quantum')
        plt.xlabel('Reset Probability r', fontsize=12)
        plt.ylabel('Mean Hitting Time', fontsize=12)
        plt.title(title, fontsize=14)
        plt.grid(True, alpha=0.3)
        
        # Mark the minimum
        min_idx = np.argmin(mht_values)
        if 0 < min_idx < len(reset_probs) - 1:
            plt.axvline(reset_probs[min_idx], color='g', linestyle='--', alpha=0.5,
                       label=f'Optimal r={reset_probs[min_idx]:.3f}')
            plt.plot(reset_probs[min_idx], mht_values[min_idx], 'go', markersize=8)
            
        plt.legend()
        plt.show()



# Example usage
if __name__ == "__main__":
    # Test quantum walk with proper MHT calculation
    d = 8  # Cycle size
    x0 = 4  # Start from middle
    
    # Create quantum walker
    qwalker = QuantumWalk(d=d, x0=x0, coin_angle=np.pi/4)
    
    print(f"Quantum walk: d={d}, x0={x0}, coin_angle=π/4")
    
    # Compute MHT curve with proper absorption tracking
    reset_probs = np.linspace(0, 0.04, 20)
    mht_values = qwalker.compute_mht_curve(reset_probs, num_trials=1000, t_max=1000)
    
    # Plot results
    qwalker.plot_mht_curve(reset_probs, mht_values,
                          title=f"Quantum Walk MHT (d={d}, x0={x0})")
    
    
    
    # Save data
    np.savez('quantum_mht_corrected.npz',
             reset_probs=reset_probs,
             mht_values=mht_values,
             d=d, x0=x0)