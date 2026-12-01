import numpy as np
from typing import List, Tuple
import matplotlib.pyplot as plt


class ClassicalWalk:
    def __init__(self, d: int, x0: int, absorbing_sites: List[int] = None):
        self.d = d
        self.x0 = x0
        self.absorbing_sites = absorbing_sites if absorbing_sites else [0]
        
    def single_step(self, position: int) -> int:
        step = np.random.choice([-1, 1])
        new_position = (position + step) % self.d
        return new_position
    
    def walk_until_absorption(self, start_pos: int = None, max_steps: int = 10000) -> int:
        if start_pos is None:
            start_pos = self.x0
            
        position = start_pos
        steps = 0
        
        while steps < max_steps:
            if position in self.absorbing_sites:
                return steps
            position = self.single_step(position)
            steps += 1
            
        return max_steps
    
    def walk_with_reset(self, reset_prob: float, num_trials: int = 1000) -> float:
        total_steps = []
        
        for _ in range(num_trials):
            position = self.x0
            steps = 0
            
            while position not in self.absorbing_sites:
                steps += 1
                
                if np.random.random() < reset_prob:
                    position = self.x0
                else:
                    position = self.single_step(position)
                    
                if steps > 100000:
                    break
                    
            total_steps.append(steps)
            
        return np.mean(total_steps)
    
    def compute_mht_curve(self, reset_probs: np.ndarray, num_trials: int = 1000) -> np.ndarray:
        np.random.seed(51)
        mht_values = []
        
        for r in reset_probs:
            if r == 0:
                mht = np.mean([self.walk_until_absorption() for _ in range(num_trials)])
            else:
                mht = self.walk_with_reset(r, num_trials)
            mht_values.append(mht)
            
        return np.array(mht_values)
    
    def plot_mht_curve(self, reset_probs: np.ndarray, mht_values: np.ndarray, 
                       title: str = "Classical Walk MHT vs Reset Probability"):
        plt.figure(figsize=(10, 6))
        plt.plot(reset_probs, mht_values, 'b-', linewidth=2, label='Classical')
        plt.xlabel('Reset Probability r', fontsize=12)
        plt.ylabel('Mean Hitting Time', fontsize=12)
        plt.title(title, fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()


if __name__ == "__main__":
<<<<<<< HEAD:classical/classical_walk.py
    # Test on a small cycle
    d = 16  # Cycle size
    x0 = 5  # Start from middle
=======
    d = 16
    x0 = 5
>>>>>>> 34b2bf6b7d132ec5dcdd50cb22cefce2ea1e90b6:classical_walk.py
    
    walker = ClassicalWalk(d=d, x0=x0, absorbing_sites=[0])
    
<<<<<<< HEAD:classical/classical_walk.py
    # Test single walk
    print(f"Cycle size: {d}, Starting position: {x0}")
    print(f"Single walk steps: {walker.walk_until_absorption()}")
    
    # Compute MHT curve
=======
>>>>>>> 34b2bf6b7d132ec5dcdd50cb22cefce2ea1e90b6:classical_walk.py
    reset_probs = np.linspace(0, 0.15, 10)
    mht_values = walker.compute_mht_curve(reset_probs, num_trials=10000)
    
    walker.plot_mht_curve(reset_probs, mht_values, 
                          title=f"Classical Walk MHT (d={d}, x0={x0})")
    
    np.savez('classical_mht_d8.npz', 
             reset_probs=reset_probs, 
             mht_values=mht_values,
             d=d, x0=x0)
