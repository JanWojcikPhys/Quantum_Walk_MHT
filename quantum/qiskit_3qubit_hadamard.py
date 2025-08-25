"""
Optimized Quantum Walk Circuit Implementation for 3-qubit case with Hadamard coin
Focused on Mean Hitting Time (MHT) calculation with absorption detection
"""

import numpy as np
from typing import List, Optional, Dict, Tuple
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, phase_damping_error, pauli_error
from qiskit.quantum_info import Statevector
import matplotlib.pyplot as plt
import os


class OptimizedQuantumWalk4QubitHadamard:
    """
    Optimized quantum walk implementation for 4-qubit case with Hadamard coin.
    Uses ancilla qubit for absorption detection at position 15 (1111).
    """
    
    def __init__(self):
        """
        Initialize optimized 4-qubit quantum walk with Hadamard coin.
        Fixed parameters for optimization:
        - 4 position qubits (16 positions: 0000-1111)
        - Hadamard coin (π/4 angle)
        - Start at position 7 (0111)
        - Absorbing position 15 (1111)
        """
        self.n_pos = 4
        self.d = 16  # 2^4 positions
        self.x0 = 7  # Start at position 0111
        self.absorbing_position = 15  # Position 1111
        
        print(f"Optimized 4-qubit walk: 16 positions, start at 7, absorb at 15")
        
    def create_hadamard_coin(self, qc: QuantumCircuit, coin_qubit: int):
        """
        Apply Hadamard coin operator (optimized for π/4 rotation).
        """
        qc.h(coin_qubit)
        
    def create_optimized_shift(self, qc: QuantumCircuit, pos0: int, pos1: int, pos2: int, pos3: int, coin: int):
        """
        Optimized shift operator for 4 qubits:
        |x,0⟩ → |x+1,0⟩ (mod 16) and |x,1⟩ → |x-1,1⟩ (mod 16)
        """
        # Forward shift when coin=0 (controlled on NOT coin)
        qc.x(coin)  # Flip to make coin=0 → 1
        # Controlled increment for 4 qubits
        qc.cx(coin, pos0)  # Increment bit 0
        qc.ccx(coin, pos0, pos1)  # Carry to bit 1
        qc.mcx([coin, pos0, pos1], pos2)  # Carry to bit 2
        qc.mcx([coin, pos0, pos1, pos2], pos3)  # Carry to bit 3
        qc.x(coin)  # Flip back
        
        # Backward shift when coin=1 (controlled on coin)
        # Decrement = flip all, increment, flip all
        qc.cx(coin, pos0)
        qc.cx(coin, pos1) 
        qc.cx(coin, pos2)
        qc.cx(coin, pos3)
        # Increment
        qc.cx(coin, pos0)
        qc.ccx(coin, pos0, pos1)
        qc.mcx([coin, pos0, pos1], pos2)
        qc.mcx([coin, pos0, pos1, pos2], pos3)
        # Flip back
        qc.cx(coin, pos0)
        qc.cx(coin, pos1)
        qc.cx(coin, pos2)
        qc.cx(coin, pos3)
    
    def check_absorption_at_15(self, qc: QuantumCircuit, pos0: int, pos1: int, pos2: int, pos3: int, ancilla: int):
        """
        Optimized absorption check for position 15 (1111).
        Sets ancilla to 1 if all position qubits are 1.
        """
        # Alternative: Use MCX gate directly
        qc.reset(ancilla)  # Ensure clean start
        qc.mcx([pos0, pos1, pos2, pos3], ancilla)
    
    def create_mht_circuit(self, max_steps: int) -> QuantumCircuit:
        """
        Create optimized circuit for MHT calculation.
        
        Args:
            max_steps: Maximum number of steps
            
        Returns circuit that measures absorption at each step.
        """
        # Quantum registers
        pos0 = 0  # Position bit 0
        pos1 = 1  # Position bit 1  
        pos2 = 2  # Position bit 2
        pos3 = 3  # Position bit 3
        coin = 4  # Coin qubit
        ancilla = 5  # Absorption detection ancilla
        
        # Create circuit with 6 qubits and max_steps classical bits
        qc = QuantumCircuit(6, max_steps)
        
        # Initialize position to 0111 (position 7)
        qc.x(pos0)  # Set bit 0 to 1
        qc.x(pos1)  # Set bit 1 to 1  
        qc.x(pos2)  # Set bit 2 to 1
        # pos3 remains 0
        
        # Apply optimized quantum walk steps
        for step in range(max_steps):
            # Apply Hadamard coin
            self.create_hadamard_coin(qc, coin)
            
            # Apply optimized shift operator
            self.create_optimized_shift(qc, pos0, pos1, pos2, pos3, coin)
            
            qc.barrier()
            
            # Check for absorption at position 15 (1111)
            self.check_absorption_at_15(qc, pos0, pos1, pos2, pos3, ancilla)
            
            # Measure absorption ancilla
            qc.measure(ancilla, step)
            
            # Reset ancilla for next step
            qc.reset(ancilla)
            
            qc.barrier()
        
        return qc
    
    def run_single_trial(self, max_steps: int = 50, shots: int = 100,
                        backend: Optional[AerSimulator] = None) -> float:
        """
        Run optimized single trial for hitting time measurement.
        
        Args:
            max_steps: Maximum steps to simulate
            shots: Number of shots per trial
            backend: Quantum backend to use
            
        Returns:
            Average hitting time for this trial
        """
        if backend is None:
            backend = AerSimulator()
        
        # Create optimized circuit
        qc = self.create_mht_circuit(max_steps)
        
        # Execute circuit
        job = backend.run(transpile(qc, backend), shots=shots)
        result = job.result()
        counts = result.get_counts()
        
        hitting_times = []
        
        # Process results
        for bitstring, count in counts.items():
            # Find first absorption (first '1' from right)
            first_absorption = max_steps  # Default if no absorption
            
            for step in range(max_steps):
                if bitstring[-(step+1)] == '1':
                    first_absorption = step + 1
                    break
            
            # Add hitting times (no physicality constraint for optimized version)
            hitting_times.extend([first_absorption] * count)
        
        return np.mean(hitting_times) if hitting_times else max_steps
    
    def compute_mht(self, num_trials: int = 100, max_steps: int = 50,
                   noise_strength: float = 0.0) -> float:
        """
        Compute Mean Hitting Time with optimized parameters.
        
        Args:
            num_trials: Number of trials to average
            max_steps: Maximum steps per trial  
            noise_strength: Noise level (0 = ideal)
            
        Returns:
            Mean hitting time
        """
        # Setup backend
        if noise_strength > 0:
            backend = self.create_noisy_backend(noise_strength)
        else:
            backend = AerSimulator()
        
        hitting_times = []
        
        for trial in range(num_trials):
            if trial % 10 == 0:
                print(f"  Trial {trial}/{num_trials}")
            
            ht = self.run_single_trial(max_steps, shots=100, backend=backend)
            hitting_times.append(ht)
        
        mht = np.mean(hitting_times)
        std = np.std(hitting_times)
        
        print(f"MHT = {mht:.2f} ± {std:.2f} (4-qubit optimized)")
        return mht
    
    def create_noisy_backend(self, noise_strength: float) -> AerSimulator:
        """
        Create backend with depolarizing noise optimized for 4-qubit case.
        """
        noise_model = NoiseModel()
        
        # Optimized noise for 4-qubit operations
        error_1q = depolarizing_error(noise_strength, 1)
        error_2q = depolarizing_error(noise_strength, 2)
        error_3q = depolarizing_error(noise_strength, 3)
        error_4q = depolarizing_error(noise_strength, 4)
        
        # Apply to relevant gates
        noise_model.add_all_qubit_quantum_error(error_1q, ['h', 'x', 'reset'])
        noise_model.add_all_qubit_quantum_error(error_2q, ['cx'])
        noise_model.add_all_qubit_quantum_error(error_3q, ['ccx'])
        noise_model.add_all_qubit_quantum_error(error_4q, ['mcx'])
        
        return AerSimulator(noise_model=noise_model)
    
    def benchmark_optimized(self, noise_levels: List[float] = [0.0, 0.001, 0.01],
                           num_trials: int = 50, max_steps: int = 30) -> Dict:
        """
        Run optimized benchmark for different noise levels.
        """
        results = {}
        
        for noise in noise_levels:
            print(f"\nOptimized benchmark: noise = {noise:.3f}")
            mht = self.compute_mht(num_trials, max_steps, noise)
            results[f'noise_{noise:.3f}'] = mht
        
        return results
    
    def visualize_circuit(self, max_steps: int = 3):
        """
        Visualize the optimized circuit structure.
        """
        qc = self.create_mht_circuit(max_steps)
        print(f"Circuit depth: {qc.depth()}")
        print(f"Circuit size: {qc.size()}")
        
        # Save circuit diagram if possible
        try:
            from qiskit.visualization import circuit_drawer
            circuit_fig = circuit_drawer(qc, output='mpl', fold=20)
            os.makedirs('dataq/results', exist_ok=True)
            circuit_fig.savefig('dataq/results/optimized_4qubit_circuit.png', dpi=150)
            print("Circuit diagram saved to dataq/results/optimized_4qubit_circuit.png")
        except ImportError:
            print("Cannot save circuit diagram (matplotlib not available)")
        
        return qc
    
    def compare_with_original(self, original_qwalk, num_trials: int = 20):
        """
        Compare performance with original implementation.
        """
        print("\n" + "="*50)
        print("PERFORMANCE COMPARISON")
        print("="*50)
        
        # Optimized version
        print("\nOptimized 3-qubit version:")
        opt_mht = self.compute_mht(num_trials=num_trials, max_steps=30)
        
        # Original version (if provided)
        print("\nOriginal version:")
        orig_mht = original_qwalk.compute_mht(num_trials=num_trials, max_steps=30)
        
        print(f"\nComparison:")
        print(f"  Optimized: {opt_mht:.2f}")
        print(f"  Original:  {orig_mht:.2f}")
        print(f"  Difference: {abs(opt_mht - orig_mht):.2f}")
        
        return {"optimized": opt_mht, "original": orig_mht}


# Example usage and benchmark
if __name__ == "__main__":
    print("Optimized 4-Qubit Hadamard Quantum Walk")
    print("="*60)
    
    # Initialize optimized walker
    qwalk_opt = OptimizedQuantumWalk4QubitHadamard()
    
    # 1. Visualize circuit
    print("\n1. Circuit visualization:")
    qwalk_opt.visualize_circuit(max_steps=3)
    
    # 2. Quick MHT computation
    print("\n2. Quick MHT computation:")
    mht = qwalk_opt.compute_mht(num_trials=20, max_steps=25)
    
    # 3. Noise benchmark
    print("\n3. Noise level benchmark:")
    results = qwalk_opt.benchmark_optimized(
        noise_levels=[0.0, 0.005, 0.001],
        num_trials=1000,
        max_steps=500
    )
    
    # Print results
    print("\nBenchmark Results:")
    for key, mht_val in results.items():
        print(f"  {key}: MHT = {mht_val:.2f}")
    
    print("\n" + "="*60)
    print("Optimized benchmark complete!")