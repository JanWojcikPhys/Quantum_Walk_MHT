"""
Quantum Walk Circuit Implementation using Qiskit
For running on quantum computers and simulators with noise
"""

import numpy as np
from typing import List, Optional, Dict
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error
from qiskit.circuit.library import MCXGate
import matplotlib.pyplot as plt


class QuantumWalkCircuit:
    """
    Quantum walk implementation using Qiskit circuits.
    Designed for cycles of size 2^n to use n qubits for position encoding.
    """
    
    def __init__(self, n_position_qubits: int, coin_angle: float = np.pi/4):
        """
        Initialize quantum walk circuit.
        
        Args:
            n_position_qubits: Number of qubits for position (d = 2^n sites)
            coin_angle: Angle for coin operator
        """
        self.n_pos = n_position_qubits
        self.d = 2**n_position_qubits
        self.coin_angle = coin_angle
        
        # Calculate initial position (middle of cycle)
        self.x0 = self.d // 2
        
        # Setup quantum registers
        self.pos_reg = QuantumRegister(n_position_qubits, 'pos')
        self.coin_reg = QuantumRegister(1, 'coin')
        self.ancilla_reg = QuantumRegister(1, 'anc')
        
    def create_coin_operator(self, qc: QuantumCircuit):
        """Apply coin operator to coin qubit."""
        theta = self.coin_angle
        
        # Rotation Y gate implements the coin
        qc.ry(2 * theta, self.coin_reg[0])
        
    def create_shift_operator(self, qc: QuantumCircuit):
        """
        Create shift operator that moves position based on coin state.
        For simplicity with limited qubits, we use controlled increment/decrement.
        """
        # Increment position if coin is |0⟩ (right)
        # Decrement position if coin is |1⟩ (left)
        
        # This is simplified - full implementation would need arithmetic circuits
        # For now, we'll use a basic controlled operation
        
        # Right shift (coin = |0⟩)
        qc.x(self.coin_reg[0])  # Flip coin temporarily
        
        # Controlled increment on position register
        for i in range(self.n_pos):
            controls = [self.coin_reg[0]] + list(self.pos_reg[:i])
            if i == 0:
                qc.cx(self.coin_reg[0], self.pos_reg[0])
            else:
                # Multi-controlled X for carry propagation
                qc.mcx(controls, self.pos_reg[i])
        
        qc.x(self.coin_reg[0])  # Flip coin back
        
        # Left shift (coin = |1⟩) 
        # Controlled decrement
        for i in range(self.n_pos):
            controls = [self.coin_reg[0]] + list(self.pos_reg[:i])
            if i == 0:
                qc.cx(self.coin_reg[0], self.pos_reg[0])
            else:
                qc.mcx(controls, self.pos_reg[i])
                
    def check_absorption(self, qc: QuantumCircuit) -> QuantumCircuit:
        """
        Add measurement to check if position is at absorbing boundary (position 0).
        Uses ancilla qubit to detect absorption without collapsing position.
        """
        # Check if all position qubits are |0⟩ (position 0)
        # Use multi-controlled NOT on ancilla
        
        # First, flip all position qubits
        for i in range(self.n_pos):
            qc.x(self.pos_reg[i])
            
        # Multi-controlled X on ancilla (will be |1⟩ if at position 0)
        qc.mcx(list(self.pos_reg), self.ancilla_reg[0])
        
        # Flip position qubits back
        for i in range(self.n_pos):
            qc.x(self.pos_reg[i])
            
        return qc
    
    def create_walk_step(self) -> QuantumCircuit:
        """Create a single step of the quantum walk."""
        qc = QuantumCircuit(self.pos_reg, self.coin_reg, self.ancilla_reg)
        
        # Apply coin operator
        self.create_coin_operator(qc)
        
        # Apply shift operator
        self.create_shift_operator(qc)
        
        return qc
    
    def initialize_state(self, qc: QuantumCircuit, position: Optional[int] = None):
        """
        Initialize the quantum walk state.
        
        Args:
            qc: Quantum circuit
            position: Initial position (default: x0)
        """
        if position is None:
            position = self.x0
            
        # Encode position in binary
        for i in range(self.n_pos):
            if (position >> i) & 1:
                qc.x(self.pos_reg[i])
                
        # Initialize coin to |0⟩ (moving right)
        # Already in |0⟩ by default
        
    def run_single_walk(self, backend, max_steps: int = 100, 
                       reset_prob: float = 0.0, shots: int = 1) -> List[int]:
        """
        Run a single instance of quantum walk until absorption.
        
        Args:
            backend: Qiskit backend (simulator or real device)
            max_steps: Maximum number of steps
            reset_prob: Probability of reset at each step
            shots: Number of measurements
            
        Returns:
            List of hitting times for each shot
        """
        hitting_times = []
        
        for shot in range(shots):
            # Create circuit for this trial
            qc = QuantumCircuit(self.pos_reg, self.coin_reg, self.ancilla_reg)
            c_reg = ClassicalRegister(1, 'absorbed')
            qc.add_register(c_reg)
            
            # Initialize state
            self.initialize_state(qc)
            
            absorbed = False
            steps = 0
            
            while steps < max_steps and not absorbed:
                steps += 1
                
                # Check for reset
                if np.random.random() < reset_prob:
                    # Reset to initial state
                    qc.reset(self.pos_reg)
                    qc.reset(self.coin_reg)
                    self.initialize_state(qc)
                else:
                    # Normal walk step
                    walk_step = self.create_walk_step()
                    qc = qc.compose(walk_step)
                
                # Check absorption
                self.check_absorption(qc)
                qc.measure(self.ancilla_reg[0], c_reg[0])
                
                # Execute and check result
                job = backend.run(transpile(qc, backend), shots=1)
                result = job.result()
                counts = result.get_counts()
                
                # Check if absorbed (ancilla = 1)
                if '1' in counts:
                    absorbed = True
                    hitting_times.append(steps)
                    
                # Reset ancilla for next step
                qc.reset(self.ancilla_reg[0])
                
            if not absorbed:
                hitting_times.append(max_steps)
                
        return hitting_times
    
    def compute_mht_with_noise(self, reset_probs: np.ndarray, 
                               noise_strength: float = 0.0,
                               shots_per_point: int = 100) -> np.ndarray:
        """
        Compute MHT curve with specified noise level.
        
        Args:
            reset_probs: Array of reset probabilities to test
            noise_strength: Depolarizing noise strength (0 = ideal, 1 = maximum noise)
            shots_per_point: Number of trials per reset probability
            
        Returns:
            Array of mean hitting times
        """
        # Create simulator with noise model
        backend = self.create_noisy_backend(noise_strength)
        
        mht_values = []
        
        for r in reset_probs:
            hitting_times = self.run_single_walk(backend, 
                                                 reset_prob=r, 
                                                 shots=shots_per_point)
            mht = np.mean(hitting_times)
            mht_values.append(mht)
            print(f"r={r:.3f}, MHT={mht:.2f} (noise={noise_strength:.3f})")
            
        return np.array(mht_values)
    
    def create_noisy_backend(self, noise_strength: float = 0.01) -> AerSimulator:
        """
        Create a noisy quantum simulator backend.
        
        Args:
            noise_strength: Strength of depolarizing noise
            
        Returns:
            Configured AerSimulator with noise
        """
        if noise_strength == 0:
            # Ideal simulator
            return AerSimulator()
        
        # Create noise model
        noise_model = NoiseModel()
        
        # Add depolarizing error to all gates
        error_1q = depolarizing_error(noise_strength, 1)
        error_2q = depolarizing_error(noise_strength, 2)
        
        # Add errors to gates
        noise_model.add_all_qubit_quantum_error(error_1q, ['x', 'ry', 'reset'])
        noise_model.add_all_qubit_quantum_error(error_2q, ['cx', 'mcx'])
        
        # Create simulator with noise
        backend = AerSimulator(noise_model=noise_model)
        
        return backend


class QuantumWalkBenchmark:
    """
    Benchmark class to compare classical, quantum, and noisy quantum walks.
    """
    
    def __init__(self, n_qubits: int = 2):
        """
        Initialize benchmark.
        
        Args:
            n_qubits: Number of position qubits (d = 2^n sites)
        """
        self.n_qubits = n_qubits
        self.d = 2**n_qubits
        self.x0 = self.d // 2
        
    def run_benchmark(self, reset_probs: np.ndarray, 
                      noise_levels: List[float] = [0.0, 0.01, 0.05, 0.1],
                      trials: int = 100) -> Dict:
        """
        Run complete benchmark comparing different noise levels.
        
        Args:
            reset_probs: Array of reset probabilities
            noise_levels: List of noise strengths to test
            trials: Number of trials per configuration
            
        Returns:
            Dictionary with results for each noise level
        """
        results = {}
        
        # Classical walk
        from classical_walk import ClassicalWalk
        classical = ClassicalWalk(d=self.d, x0=self.x0)
        results['classical'] = classical.compute_mht_curve(reset_probs, trials)
        
        # Ideal quantum walk
        from quantum_walk import QuantumWalk
        quantum = QuantumWalk(d=self.d, x0=self.x0)
        results['quantum_ideal'] = quantum.compute_mht_curve(reset_probs, trials)
        
        # Noisy quantum walks
        qc = QuantumWalkCircuit(n_position_qubits=self.n_qubits)
        
        for noise in noise_levels:
            print(f"\nRunning benchmark with noise={noise:.3f}")
            results[f'quantum_noise_{noise}'] = qc.compute_mht_with_noise(
                reset_probs, noise_strength=noise, shots_per_point=trials
            )
            
        return results
    
    def plot_benchmark_results(self, reset_probs: np.ndarray, results: Dict):
        """
        Plot benchmark results comparing all noise levels.
        
        Args:
            reset_probs: Reset probability values
            results: Dictionary of MHT results
        """
        plt.figure(figsize=(12, 8))
        
        # Plot classical (should be monotonic)
        if 'classical' in results:
            plt.plot(reset_probs, results['classical'], 'b-', 
                    linewidth=2, label='Classical')
        
        # Plot ideal quantum (should have minimum)
        if 'quantum_ideal' in results:
            plt.plot(reset_probs, results['quantum_ideal'], 'r-', 
                    linewidth=2, label='Quantum (ideal)')
        
        # Plot noisy quantum (should interpolate between quantum and classical)
        colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, 10))
        color_idx = 0
        
        for key in sorted(results.keys()):
            if 'noise' in key:
                noise_val = float(key.split('_')[-1])
                plt.plot(reset_probs, results[key], '--', 
                        color=colors[color_idx], linewidth=1.5,
                        label=f'Quantum (noise={noise_val:.2f})')
                color_idx += 1
        
        plt.xlabel('Reset Probability r', fontsize=12)
        plt.ylabel('Mean Hitting Time (MHT)', fontsize=12)
        plt.title(f'Quantum Walk Benchmark (d={self.d}, x0={self.x0})', fontsize=14)
        plt.legend(loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
    def quantify_decoherence(self, reset_probs: np.ndarray, results: Dict) -> float:
        """
        Quantify decoherence by measuring shift from quantum to classical curve.
        
        Args:
            reset_probs: Reset probability values  
            results: Dictionary of MHT results
            
        Returns:
            Decoherence metric (0 = fully quantum, 1 = fully classical)
        """
        if 'classical' not in results or 'quantum_ideal' not in results:
            return None
            
        classical_curve = results['classical']
        quantum_curve = results['quantum_ideal']
        
        metrics = {}
        
        for key in results:
            if 'noise' in key:
                noisy_curve = results[key]
                
                # Calculate normalized distance from quantum to classical
                # Using L2 norm
                dist_to_quantum = np.linalg.norm(noisy_curve - quantum_curve)
                dist_to_classical = np.linalg.norm(noisy_curve - classical_curve)
                total_dist = np.linalg.norm(classical_curve - quantum_curve)
                
                # Normalize: 0 = quantum, 1 = classical
                if total_dist > 0:
                    decoherence = dist_to_quantum / total_dist
                    decoherence = min(1.0, max(0.0, decoherence))
                else:
                    decoherence = 0.5
                    
                noise_val = float(key.split('_')[-1])
                metrics[noise_val] = decoherence
                
        return metrics


# Example usage
if __name__ == "__main__":
    # Setup benchmark for d=4 (2 qubits)
    benchmark = QuantumWalkBenchmark(n_qubits=2)
    
    # Define reset probabilities to test
    reset_probs = np.linspace(0, 0.15, 20)
    
    # Run benchmark with different noise levels
    print("Running quantum walk benchmark...")
    results = benchmark.run_benchmark(
        reset_probs,
        noise_levels=[0.0, 0.001, 0.01, 0.05],
        trials=50
    )
    
    # Plot results
    benchmark.plot_benchmark_results(reset_probs, results)
    
    # Quantify decoherence
    decoherence_metrics = benchmark.quantify_decoherence(reset_probs, results)
    
    print("\nDecoherence metrics:")
    for noise, metric in decoherence_metrics.items():
        print(f"Noise={noise:.3f}: Decoherence={metric:.3f}")
    
    # Save results
    np.savez('benchmark_results.npz',
             reset_probs=reset_probs,
             **results,
             decoherence=decoherence_metrics)