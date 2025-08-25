"""
Classical Random Walk with Stochastic Resetting
Implementation for benchmarking quantum walks
"""

import numpy as np
from typing import List, Tuple
import matplotlib.pyplot as plt


class ClassicalWalk:
    """
    Classical random walk on a cycle with absorbing boundaries and stochastic resetting.
    """
    
    def __init__(self, d: int, x0: int, absorbing_sites: List[int] = None):
        """
        Initialize classical walk.
        
        Args:
            d: Size of the cycle (number of sites)
            x0: Initial position
            absorbing_sites: List of absorbing boundary positions (default: [0])
        """
        self.d = d
        self.x0 = x0
        self.absorbing_sites = absorbing_sites if absorbing_sites else [0]
        
    def single_step(self, position: int) -> int:
        """
        Perform a single step of the random walk.
        
        Args:
            position: Current position
            
        Returns:
            New position after step
        """
        # Random choice: left (-1) or right (+1) with equal probability
        step = np.random.choice([-1, 1])
        new_position = (position + step) % self.d
        return new_position
    
    def walk_until_absorption(self, start_pos: int = None, max_steps: int = 10000) -> int:
        """
        Run walk until absorption at boundary.
        
        Args:
            start_pos: Starting position (default: x0)
            max_steps: Maximum steps before timeout
            
        Returns:
            Number of steps until absorption
        """
        if start_pos is None:
            start_pos = self.x0
            
        position = start_pos
        steps = 0
        
        while steps < max_steps:
            if position in self.absorbing_sites:
                return steps
            position = self.single_step(position)
            steps += 1
            
        return max_steps  # Timeout
    
    def walk_with_reset(self, reset_prob: float, num_trials: int = 1000) -> float:
        """
        Run walk with stochastic resetting and compute mean hitting time.
        
        Args:
            reset_prob: Probability of reset at each step
            num_trials: Number of trials to average
            
        Returns:
            Mean hitting time
        """
        total_steps = []
        
        for _ in range(num_trials):
            position = self.x0
            steps = 0
            
            while position not in self.absorbing_sites:
                steps += 1
                
                # Check for reset
                if np.random.random() < reset_prob:
                    position = self.x0
                else:
                    position = self.single_step(position)
                    
                # Safety check
                if steps > 100000:
                    break
                    
            total_steps.append(steps)
            
        return np.mean(total_steps)
    
    def compute_mht_curve(self, reset_probs: np.ndarray, num_trials: int = 1000) -> np.ndarray:
        """
        Compute MHT for different reset probabilities.
        
        Args:
            reset_probs: Array of reset probabilities to test
            num_trials: Number of trials per probability
            
        Returns:
            Array of mean hitting times
        """
        np.random.seed(51)
        mht_values = []
        
        for r in reset_probs:
            if r == 0:
                # Special case: no reset
                mht = np.mean([self.walk_until_absorption() for _ in range(num_trials)])
            else:
                mht = self.walk_with_reset(r, num_trials)
            mht_values.append(mht)
            print(f"r={r:.3f}, MHT={mht:.2f}")
            
        return np.array(mht_values)
    
    def plot_mht_curve(self, reset_probs: np.ndarray, mht_values: np.ndarray, 
                       title: str = "Classical Walk MHT vs Reset Probability"):
        """
        Plot MHT vs reset probability curve.
        """
        plt.figure(figsize=(10, 6))
        plt.plot(reset_probs, mht_values, 'b-', linewidth=2, label='Classical')
        plt.xlabel('Reset Probability r', fontsize=12)
        plt.ylabel('Mean Hitting Time', fontsize=12)
        plt.title(title, fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()


# Example usage and testing
if __name__ == "__main__":
    # Test on a small cycle
    d = 16  # Cycle size
    x0 = 5  # Start from middle
    
    # Create walker
    walker = ClassicalWalk(d=d, x0=x0, absorbing_sites=[0])
    
    # Test single walk
    print(f"Cycle size: {d}, Starting position: {x0}")
    print(f"Single walk steps: {walker.walk_until_absorption()}")
    
    # Compute MHT curve
    reset_probs = np.linspace(0, 0.15, 10)
    mht_values = walker.compute_mht_curve(reset_probs, num_trials=10000)
    
    # Plot results
    walker.plot_mht_curve(reset_probs, mht_values, 
                          title=f"Classical Walk MHT (d={d}, x0={x0})")
    
    # Save data
    np.savez('classical_mht_d8.npz', 
             reset_probs=reset_probs, 
             mht_values=mht_values,
             d=d, x0=x0)
