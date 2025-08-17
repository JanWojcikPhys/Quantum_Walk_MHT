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
    
    def initial_density_matrix(self, position: Optional[int] = None, 
                              coin_state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Create initial density matrix.
        
        Args:
            position: Initial position (default: x0)
            coin_state: Initial coin state (default: |→⟩)
            
        Returns:
            Initial density matrix
        """
        psi = self.initial_state(position, coin_state)
        return np.outer(psi, psi.conj())
    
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
    
    def apply_noise_channel(self, rho: np.ndarray, noise_strength: float = 0.1) -> np.ndarray:
        """
        Apply depolarizing noise to density matrix.
        
        Args:
            rho: Input density matrix
            noise_strength: Strength of depolarizing noise
            
        Returns:
            Noisy density matrix
        """
        dim = rho.shape[0]
        identity = np.eye(dim) / dim
        return (1 - noise_strength) * rho + noise_strength * identity
    
    def evolution_with_noisy_dynamics(self, p_reset: float, q_noise: float, 
                                     noise_strength: float = 0.1, 
                                     t_max: int = 1000) -> np.ndarray:
        """
        Evolve quantum walk with noisy dynamics using density matrices.
        
        At each step:
        - With probability p_reset: reset to initial state
        - With probability q_noise: apply noise channel
        - With probability 1-p_reset-q_noise: do normal unitary evolution
        Then apply absorption at position 0.
        
        Args:
            p_reset: Probability of reset
            q_noise: Probability of noise
            noise_strength: Strength of noise channel
            t_max: Maximum time steps
            
        Returns:
            Array of shape (t_max, d) with probability distribution
        """
        # Initialize with density matrix
        rho = self.initial_density_matrix()
        rho_reset = rho.copy()  # Store initial density matrix for resets
        
        data = np.zeros((t_max, self.d))
        
        for t in range(t_max):
            # Apply absorption FIRST (remove probability at absorbing sites)
            for site in self.absorbing_sites:
                # Zero out rows and columns corresponding to absorbing site
                rho[2*site, :] = 0
                rho[2*site + 1, :] = 0
                rho[:, 2*site] = 0
                rho[:, 2*site + 1] = 0
            
            # Record probability distribution AFTER absorption
            for x in range(self.d):
                data[t, x] = rho[2*x, 2*x].real + rho[2*x + 1, 2*x + 1].real
            
            # Probabilistic dynamics
            rand = np.random.random()
            
            if rand < p_reset:
                # Reset to initial state, preserving current trace
                current_trace = np.trace(rho).real
                rho = rho_reset * current_trace
            elif rand < p_reset + q_noise:
                # Apply noise channel
                rho = self.apply_noise_channel(rho, noise_strength)
            else:
                # Normal unitary evolution: ρ → U ρ U†
                rho = self.evolution_op @ rho @ self.evolution_op.conj().T
        
        return data
    
    def evolution_with_reset_density_matrix(self, reset_prob: float, t_max: int) -> np.ndarray:
        """
        Evolve quantum walk with stochastic resetting using density matrices.
        This should match evolution_with_reset but using density matrix formalism.
        
        Args:
            reset_prob: Probability of reset at each step
            t_max: Maximum time steps
            
        Returns:
            Array of shape (t_max, d) with probability distribution
        """
        rho = self.initial_density_matrix()
        rho_reset = rho.copy()
        reset_trace = np.trace(rho_reset).real
        data = np.zeros((t_max, self.d))
        
        for t in range(t_max):
            # Apply absorption (zero out boundary) - SAME AS ORIGINAL
            for site in self.absorbing_sites:
                rho[2*site, :] = 0
                rho[2*site + 1, :] = 0 
                rho[:, 2*site] = 0
                rho[:, 2*site + 1] = 0
            
            # Record probability distribution
            for x in range(self.d):
                data[t, x] = rho[2*x, 2*x].real + rho[2*x + 1, 2*x + 1].real
            
            if np.random.random() < reset_prob:
                # Reset to initial state, preserving current norm
                current_trace = np.trace(rho).real
                rho = rho_reset * (current_trace / reset_trace)
            else:
                # Normal evolution: ρ → U ρ U†
                rho = self.evolution_op @ rho @ self.evolution_op.conj().T
                
        return data
    
    def run_single_walk_with_noisy_dynamics(self, p_reset: float, q_noise: float,
                                           noise_strength: float = 0.1,
                                           t_max: int = 1000) -> float:
        """
        Run single instance with noisy dynamics and compute MHT.
        
        Args:
            p_reset: Reset probability
            q_noise: Noise probability  
            noise_strength: Noise channel strength
            t_max: Maximum time steps
            
        Returns:
            Mean hitting time
        """
        data = self.evolution_with_noisy_dynamics(p_reset, q_noise, noise_strength, t_max)
        
        # Calculate MHT from probability loss at each step
        mht = 0
        for i in range(t_max - 1):
            prob_loss = np.sum(data[i, :]) - np.sum(data[i+1, :])
            if prob_loss > 0:
                mht += prob_loss * (i + 1)
        
        # Add remaining probability at final time
        remaining = np.sum(data[-1, :])
        if remaining > 1e-10:
            mht += remaining * t_max
            
        return mht
    
    def compute_noisy_mht_curve(self, p_reset_values: np.ndarray, q_noise: float,
                               noise_strength: float = 0.1, num_trials: int = 100,
                               t_max: int = 1000) -> np.ndarray:
        """
        Compute MHT curve for different reset probabilities with noisy dynamics.
        
        Args:
            p_reset_values: Array of reset probabilities
            q_noise: Fixed noise probability
            noise_strength: Noise channel strength
            num_trials: Number of trials per probability
            t_max: Maximum time steps
            
        Returns:
            Array of mean hitting times
        """
        np.random.seed(51)
        mht_values = []
        
        for p in p_reset_values:
            if p + q_noise > 1.0:
                print(f"Warning: p_reset + q_noise = {p + q_noise:.3f} > 1.0, skipping")
                mht_values.append(np.nan)
                continue
                
            trial_mhts = []
            
            for trial in range(num_trials):
                mht = self.run_single_walk_with_noisy_dynamics(p, q_noise, noise_strength, t_max)
                trial_mhts.append(mht)
            
            avg_mht = np.mean(trial_mhts)
            mht_values.append(avg_mht)
            
            print(f"p_reset={p:.3f}, q_noise={q_noise:.3f}, MHT={avg_mht:.2f}")
        
        return np.array(mht_values)
    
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
    # Test quantum walk with noisy dynamics
    d = 16  # Cycle size
    x0 = 8  # Start from middle
    
    # Create quantum walker
    qwalker = QuantumWalk(d=d, x0=x0, coin_angle=np.pi/4)
    
    print(f"Quantum walk: d={d}, x0={x0}, coin_angle=π/4")
    print("Testing noisy dynamics with density matrices")
    
    # Test parameters for noisy dynamics (reduced for faster testing)
    p_reset_values = np.linspace(0, 0.15, 4)  # Reset probabilities
    q_noise = 0.00  # Fixed noise probability
    noise_strength = 0.0  # Depolarizing noise strength
    
    print(f"\\nNoisy dynamics parameters:")
    print(f"q_noise (noise probability): {q_noise}")
    print(f"noise_strength: {noise_strength}")
    print(f"1-p_reset-q_noise (evolution probability): varies")
    
    # First test direct comparison: density matrix vs state vector for same parameters
    print("\\nTesting density matrix vs state vector consistency...")
    np.random.seed(42)
    data_original = qwalker.evolution_with_reset(0.1, 100)  # Original state vector method
    
    np.random.seed(42)
    data_density = qwalker.evolution_with_reset_density_matrix(0.1, 100)  # New density matrix method
    
    print(f"Original (state vector) final probability: {np.sum(data_original[-1, :]):.6f}")
    print(f"Density matrix final probability: {np.sum(data_density[-1, :]):.6f}")
    print(f"Max difference: {np.max(np.abs(data_original - data_density)):.8f}")
    
    # Test noisy evolution with q_noise=0, noise_strength=0 (should match density matrix)
    print("\\nTesting noisy evolution with q_noise=0, noise_strength=0...")
    np.random.seed(42)
    data_noisy_zero = qwalker.evolution_with_noisy_dynamics(0.1, 0.0, 0.0, 100)
    
    print(f"Noisy (q=0, strength=0) final probability: {np.sum(data_noisy_zero[-1, :]):.6f}")
    print(f"Difference from density matrix: {np.max(np.abs(data_density - data_noisy_zero)):.8f}")
    
    # Test noise channel directly
    print("\\nTesting noise channel...")
    rho_initial = qwalker.initial_density_matrix()
    print(f"Initial purity: {np.trace(rho_initial @ rho_initial).real:.6f}")
    
    rho_noisy = qwalker.apply_noise_channel(rho_initial, 0.1)
    print(f"Noisy purity (strength=0.1): {np.trace(rho_noisy @ rho_noisy).real:.6f}")
    
    rho_very_noisy = qwalker.apply_noise_channel(rho_initial, 0.5)
    print(f"Very noisy purity (strength=0.5): {np.trace(rho_very_noisy @ rho_very_noisy).real:.6f}")
    
    # Test probability of applying noise
    print(f"\\nNoise application probability: {q_noise}")
    print(f"In 1000 steps, noise should be applied ~{1000*q_noise:.0f} times")
    
    # Now test with actual noise
    print("\\nTesting with actual noise...")
    data_test = qwalker.evolution_with_noisy_dynamics(0.1, q_noise, noise_strength, 100)
    print(f"Noisy evolution test completed. Final probability: {np.sum(data_test[-1, :]):.4f}")
    
    # Test with much stronger noise to see effect
    print("\\nTesting with stronger noise (q=0.1, strength=0.5)...")
    data_strong_noise = qwalker.evolution_with_noisy_dynamics(0.1, 0.1, 0.5, 100)
    print(f"Strong noise final probability: {np.sum(data_strong_noise[-1, :]):.4f}")
    
    # Test pure noise (no reset, no evolution)
    print("\\nTesting pure noise (p=0, q=0.5, strength=0.8)...")
    data_pure_noise = qwalker.evolution_with_noisy_dynamics(0.0, 0.5, 0.8, 100)
    print(f"Pure noise final probability: {np.sum(data_pure_noise[-1, :]):.4f}")
    
    # Only compute MHT if the basic tests pass
    if np.max(np.abs(data_density - data_noisy_zero)) < 1e-6:
        print("\\n✓ Consistency tests passed! Computing MHT curves...")
        
        # Compute MHT curve with noisy dynamics
        mht_noisy = qwalker.compute_noisy_mht_curve(
            p_reset_values, q_noise, noise_strength, 
            num_trials=100, t_max=200  # Reduced for testing
        )
        
        # Compare with original (non-noisy) implementation
        print("\\nComparing with original implementation (no noise):")
        mht_original = qwalker.compute_mht_curve(p_reset_values, num_trials=100, t_max=200)
    else:
        print("\\n✗ Consistency test failed! There's a bug in the implementation.")
        print("Skipping MHT computation.")
        mht_noisy = np.zeros_like(p_reset_values)
        mht_original = np.zeros_like(p_reset_values)
    
    # Plot comparison
    plt.figure(figsize=(12, 8))
    plt.plot(p_reset_values, mht_original, 'b.-', linewidth=2, label='Original (no noise)')
    plt.plot(p_reset_values, mht_noisy, 'r.-', linewidth=2, 
             label=f'Noisy (q={q_noise}, strength={noise_strength})')
    
    plt.xlabel('Reset Probability p', fontsize=12)
    plt.ylabel('Mean Hitting Time', fontsize=12)
    plt.title(f'Quantum Walk MHT: Original vs Noisy Dynamics (d={d})', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Mark minima
    min_idx_orig = np.argmin(mht_original)
    min_idx_noisy = np.argmin(mht_noisy)
    
    plt.axvline(p_reset_values[min_idx_orig], color='b', linestyle='--', alpha=0.5)
    plt.axvline(p_reset_values[min_idx_noisy], color='r', linestyle='--', alpha=0.5)
    
    plt.show()
    
    # Save results
    np.savez('quantum_mht_noisy_comparison.npz',
             p_reset_values=p_reset_values,
             mht_original=mht_original,
             mht_noisy=mht_noisy,
             q_noise=q_noise,
             noise_strength=noise_strength,
             d=d, x0=x0)
    
    print(f"\\nResults saved to quantum_mht_noisy_comparison.npz")
    print(f"Original optimal p: {p_reset_values[min_idx_orig]:.3f} (MHT: {mht_original[min_idx_orig]:.2f})")
    print(f"Noisy optimal p: {p_reset_values[min_idx_noisy]:.3f} (MHT: {mht_noisy[min_idx_noisy]:.2f})")