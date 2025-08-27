"""
Standard Deviation Analysis for Quantum Walk
Simple calculation of position standard deviation over time.
"""

import numpy as np
import matplotlib.pyplot as plt

class SimpleQuantumWalk:
    def __init__(self, d: int, x0: int, coin_angle: float = np.pi/4):
        self.d = d
        self.x0 = x0
        self.coin_angle = coin_angle
        self._build_operators()
        
    def _build_operators(self):
        """Build quantum walk operators."""
        # Coin operator
        theta = self.coin_angle
        self.coin_op = np.array([
            [np.cos(theta), np.sin(theta)],
            [-np.sin(theta), np.cos(theta)]
        ], dtype=complex)
        
        # Evolution operator
        d = self.d
        U = np.zeros((2*d, 2*d), dtype=complex)
        
        # Apply coin to each position
        for x in range(d):
            idx = 2*x
            U[idx:idx+2, idx:idx+2] = self.coin_op
        
        # Shift operator
        S = np.zeros((2*d, 2*d), dtype=complex)
        for x in range(d):
            x_next = (x + 1) % d
            x_prev = (x - 1) % d
            S[2*x_next, 2*x] = 1      # Right movement
            S[2*x_prev + 1, 2*x + 1] = 1  # Left movement
            
        self.evolution_op = S @ U
        
    def initial_state(self) -> np.ndarray:
        """Create initial state at position x0 with coin state |0⟩."""
        psi = np.zeros(2 * self.d, dtype=complex)
        psi[2*self.x0] = 1  # |x0, 0⟩ state
        return psi / np.linalg.norm(psi)
    
    def get_position_probabilities(self, psi: np.ndarray) -> np.ndarray:
        """Get position probabilities from state vector."""
        prob_dist = np.zeros(self.d)
        for x in range(self.d):
            # Sum probabilities for both coin states at position x
            prob_dist[x] = abs(psi[2*x])**2 + abs(psi[2*x + 1])**2
        return prob_dist
    
    def compute_statistics(self, prob_dist: np.ndarray):
        """Compute mean and standard deviation of position."""
        positions = np.arange(self.d)
        
        # Handle periodic boundary conditions for mean calculation
        centered_positions = np.where(positions <= self.d//2, positions, positions - self.d)
        
        # Mean position
        mean_pos = np.sum(prob_dist * centered_positions)
        
        # Variance and standard deviation
        variance = np.sum(prob_dist * (centered_positions - mean_pos)**2)
        std_dev = np.sqrt(variance)
        
        return mean_pos, std_dev
    
    def run_evolution(self, t_max: int = 200):
        """Run quantum walk evolution and track statistics."""
        psi = self.initial_state()
        
        times = []
        means = []
        std_devs = []
        
        for t in range(t_max):
            # Get position probabilities
            prob_dist = self.get_position_probabilities(psi)
            
            # Compute statistics
            mean_pos, std_dev = self.compute_statistics(prob_dist)
            
            times.append(t)
            means.append(mean_pos)
            std_devs.append(std_dev)
            
            # Evolve state
            psi = self.evolution_op @ psi
        
        return np.array(times), np.array(means), np.array(std_devs)

def main():
    """Run standard deviation analysis."""
    # System parameters
    d = 200
    x0 = d // 2  # Start at center
    coin_angle = np.pi/4  # Hadamard-like
    
    # Create walker
    walker = SimpleQuantumWalk(d=d, x0=x0, coin_angle=coin_angle)
    
    # Run evolution
    times, means, std_devs = walker.run_evolution(t_max=150)
    
    # Plot results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Plot mean position
    ax1.plot(times, means, 'b-', linewidth=2, label='Mean Position')
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.5, label='Initial Position')
    ax1.set_xlabel('Time t')
    ax1.set_ylabel('Mean Position')
    ax1.set_title('Mean Position vs Time')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot standard deviation
    ax2.plot(times, std_devs, 'r-', linewidth=2, label='Standard Deviation')
    ax2.set_xlabel('Time t')
    ax2.set_ylabel('Standard Deviation')
    ax2.set_title('Position Standard Deviation vs Time')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Print final statistics
    print(f"System: d={d}, x0={x0}, coin_angle={coin_angle:.3f}")
    print(f"Final mean position: {means[-1]:.3f}")
    print(f"Final standard deviation: {std_devs[-1]:.3f}")
    print(f"Growth rate: {std_devs[-1]/len(times):.3f} per time step")

if __name__ == "__main__":
    main()