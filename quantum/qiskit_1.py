"""
Quantum Walk Circuit Implementation using Qiskit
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


class QuantumWalkMHTCircuit:
    """
    Quantum walk implementation focused on MHT calculation.
    Uses ancilla qubit for absorption detection at boundary.
    """
    
    def __init__(self, n_position_qubits: int = 3, coin_angle: float = np.pi/4):
        """
        Initialize quantum walk circuit for MHT calculation.
        
        Args:
            n_position_qubits: Number of qubits for position (default 3 for 8 positions)
            coin_angle: Angle for coin operator (default π/4 for Hadamard-like)
        """
        self.n_pos = n_position_qubits
        self.d = 2**n_position_qubits  # Total number of positions
        self.coin_angle = coin_angle
        
        # Initial position (middle of cycle)
        self.x0 = self.d // 2 -1#-3 # For 3 qubits: 4 (binary 100)
        
        # Absorbing position (e.g., 111 for 3 qubits = position 7)
        self.absorbing_position = self.d - 1  # Position 2^n - 1
        
        print(f"Initialized: {self.d} positions, starting at {self.x0}, absorbing at {self.absorbing_position}")
        
    def create_coin_operator(self, qc: QuantumCircuit, coin_qubit: int):
        """
        Apply coin operator: rotation by coin_angle.
        """
        qc.ry(2 * self.coin_angle, coin_qubit)
        
    
    def create_shift_operator(self, qc: QuantumCircuit, pos_qubits: List[int], 
                            coin_qubit: int):
        """
        Shift operator: |x,0⟩ → |x+1,0⟩ and |x,1⟩ → |x-1,1⟩
        """
        # When coin=0: increment (controlled on NOT coin)
        qc.x(coin_qubit)  # Flip to make coin=0 → 1
        # Controlled increment
        for i in range(len(pos_qubits)):
            if i == 0:
                qc.cx(coin_qubit, pos_qubits[0])
            else:
                ctrl = [coin_qubit] + pos_qubits[:i]
                if len(ctrl) == 2:
                    qc.ccx(ctrl[0], ctrl[1], pos_qubits[i])
                else:
                    qc.mcx(ctrl, pos_qubits[i])
        qc.x(coin_qubit)  # Flip back
        
        # When coin=1: decrement (controlled on coin)
        # Decrement = flip all, increment, flip all
        for q in pos_qubits:
            qc.cx(coin_qubit, q)
        for i in range(len(pos_qubits)):
            if i == 0:
                qc.cx(coin_qubit, pos_qubits[0])
            else:
                ctrl = [coin_qubit] + pos_qubits[:i]
                if len(ctrl) == 2:
                    qc.ccx(ctrl[0], ctrl[1], pos_qubits[i])
                else:
                    qc.mcx(ctrl, pos_qubits[i])
        for q in pos_qubits:
            qc.cx(coin_qubit, q)
    
    def create_absorption_check(self, qc: QuantumCircuit, pos_qubits: List[int], 
                               ancilla_absorb: int):
        """
        Check if walker is at absorbing position (all position qubits = 1).
        Sets ancilla_absorb to 1 if absorbed.
        
        For 3 qubits: checks if position = 111 (position 7)
        """
        
        qc.mcx(pos_qubits, ancilla_absorb)
    
    def reset_to_initial_state(self, qc: QuantumCircuit, pos_qubits: List[int], coin_qubit: int, ancilla_absorb: int):
        """
        Reset position and coin qubits to initial state.
        """
        # Reset all position qubits to |0⟩
        for q in pos_qubits:
            qc.reset(q)
        
        # Reset coin qubit to |0⟩
        qc.reset(coin_qubit)
        qc.reset(ancilla_absorb)
        
        # Set position to x0
        x0_binary = format(self.x0, f'0{self.n_pos}b')
        for i, bit in enumerate(x0_binary[::-1]):
            if bit == '1':
                qc.x(pos_qubits[i])
    
    def create_mht_circuit(self, max_steps: int, reset_prob: float = 0.0) -> QuantumCircuit:
        """
        Create circuit for single MHT trial.
        Walks until absorption or max_steps reached.
        
        Args:
            max_steps: Maximum number of steps
            reset_prob: Probability of resetting to initial position at each step
        
        Returns circuit that measures ancilla to check absorption at each step.
        """
        # Quantum registers
        pos_reg = QuantumRegister(self.n_pos, 'pos')
        coin_reg = QuantumRegister(1, 'coin')
        ancilla_absorb = QuantumRegister(1, 'anc_absorb')
        
        # Classical register for absorption measurement at each step
        creg = ClassicalRegister(max_steps, 'absorbed')
        
        # Create circuit
        qc = QuantumCircuit(pos_reg, coin_reg,  ancilla_absorb, creg)
        
        # Initialize position to x0 (middle)
        x0_binary = format(self.x0, f'0{self.n_pos}b')
        for i, bit in enumerate(x0_binary[::-1]):
            if bit == '1':
                qc.x(pos_reg[i])
        
        # Initialize coin (can start in |0⟩ or superposition)
        # qc.h(coin_reg[0])  # Optional: start in superposition
        
        # Apply quantum walk steps with absorption check
        for step in range(max_steps):
            # Probabilistic reset before each step (except first)
            if reset_prob > 0 and step > 0:
                if np.random.random() < reset_prob:
                    self.reset_to_initial_state(qc, list(pos_reg), coin_reg[0],ancilla_absorb[0])
                else:
            
                    # Apply coin operator
                    self.create_coin_operator(qc, coin_reg[0])
                    
                    # Apply shift operator
                    self.create_shift_operator(qc, list(pos_reg), coin_reg[0])
                    
                    qc.barrier()
                    
                    # Check for absorption (if at position 111 for 3 qubits)
                    self.create_absorption_check(qc, list(pos_reg), ancilla_absorb[0])
                    
                    # Measure absorption ancilla to dedicated classical bit for this step
                    qc.measure(ancilla_absorb[0], creg[step])
                    
                    # Reset absorption ancilla for next step (if not absorbed)
                    qc.reset(ancilla_absorb[0])
                    
                    qc.barrier()
            else:
            
                # Apply coin operator
                self.create_coin_operator(qc, coin_reg[0])
                
                # Apply shift operator
                self.create_shift_operator(qc, list(pos_reg), coin_reg[0])
                
                qc.barrier()
                
                # Check for absorption (if at position 111 for 3 qubits)
                self.create_absorption_check(qc, list(pos_reg), ancilla_absorb[0])
                
                # Measure absorption ancilla to dedicated classical bit for this step
                qc.measure(ancilla_absorb[0], creg[step])
                
                # Reset absorption ancilla for next step (if not absorbed)
                qc.reset(ancilla_absorb[0])
                
                qc.barrier()
        
        return qc
    
    def run_single_mht_trial(self, max_steps: int = 100, 
                            backend: Optional[AerSimulator] = None,
                            reset_prob: float = 0.0) -> float:
        """
        Run a single trial to measure hitting time.
        Returns the average hitting time across all shots.
        Applies physicality constraint: discard results where t <= d/2.
        """
        if backend is None:
            backend = AerSimulator()
        
        # Create circuit for full max_steps
        qc = self.create_mht_circuit(max_steps, reset_prob)
        
        # Execute circuit
        job = backend.run(transpile(qc, backend), shots=100)
        result = job.result()
        counts = result.get_counts()
        
        hitting_times = []
        min_physical_time = self.d // 2  # Physicality constraint: t > d/2
        
        # Process each shot outcome
        for bitstring, count in counts.items():
            # Find first '1' in bitstring (absorption step)
            first_absorption = max_steps  # Default if no absorption
            
            # Bitstring is in reverse order: rightmost bit is step 0
            for step in range(max_steps):
                if bitstring[-(step+1)] == '1':  # Check bit for this step
                    first_absorption = step + 1  # 1-indexed
                    break
            
            # Apply physicality constraint: only keep results where t > d/2
            if first_absorption > min_physical_time:
                # Add this hitting time 'count' number of times
                hitting_times.extend([first_absorption] * count)
        
        # Return average hitting time for this trial (only physical results)
        if len(hitting_times) > 0:
            return np.mean(hitting_times)
        else:
            # If all results were unphysical, return a large value
            return max_steps
    
    def compute_mht(self, reset_prob: float = 0.0, num_trials: int = 100, 
                   max_steps: int = 100, noise_strength: float = 0.0, 
                   error_type: str = 'depolarizing') -> float:
        """
        Compute Mean Hitting Time by averaging over multiple trials.
        
        Args:
            reset_prob: Probability of resetting to initial position
            num_trials: Number of trials to average
            max_steps: Maximum steps per trial
            noise_strength: Noise strength (0 = ideal)
            error_type: Type of error ('depolarizing', 'phase_damping', 'bit_flip')
            
        Returns:
            Mean hitting time
        """
        #np.random.seed(51)
        # Setup backend with or without noise
        if noise_strength > 0:
            backend = self.create_noisy_backend(noise_strength, error_type)
        else:
            backend = AerSimulator()
        #backend.set_options(seed_simulator=51)
        hitting_times = []
        
        for trial in range(num_trials):
            #np.random.seed(42 + trial)  
            if trial % 10 == 0:
                print(f"  Trial {trial}/{num_trials}")
            
            # Run trial with reset probability
            ht = self.run_single_mht_trial(max_steps, backend, reset_prob)
            
            hitting_times.append(ht)
        
        mht = np.mean(hitting_times)
        std = np.std(hitting_times)
        
        print(f"MHT = {mht:.2f} ± {std:.2f} (from {num_trials} trials)")
        return mht

    
    def compute_mht_curve(self, reset_probs: np.ndarray, num_trials: int = 100,
                         max_steps: int = 100, noise_strength: float = 0.0,
                         error_type: str = 'depolarizing') -> np.ndarray:
        """
        Compute MHT for different reset probabilities.
        
        Args:
            reset_probs: Array of reset probabilities to test
            num_trials: Number of trials per probability
            max_steps: Maximum steps per trial
            noise_strength: Noise level
            error_type: Type of error ('depolarizing', 'phase_damping', 'bit_flip')
            
        Returns:
            Array of MHT values
        """
        mht_values = []
        
        for r in reset_probs:
            print(f"\nComputing MHT for r={r:.3f}")
            mht = self.compute_mht(r, num_trials, max_steps, noise_strength, error_type)
            mht_values.append(mht)
        
        return np.array(mht_values)
    
    def create_noisy_backend(self, noise_strength: float, error_type: str = 'depolarizing') -> AerSimulator:
        """
        Create backend with specified noise type.
        
        Args:
            noise_strength: Noise strength parameter
            error_type: Type of error ('depolarizing', 'phase_damping', 'bit_flip')
        """
        noise_model = NoiseModel()
        
        if error_type == 'depolarizing':
            # Add depolarizing error
            error_1q = depolarizing_error(noise_strength, 1)
            error_2q = depolarizing_error(noise_strength, 2)
            error_3q = depolarizing_error(noise_strength, 3)
            
            noise_model.add_all_qubit_quantum_error(error_1q, ['x', 'ry', 'h'])
            noise_model.add_all_qubit_quantum_error(error_2q, ['cx'])
            noise_model.add_all_qubit_quantum_error(error_3q, ['ccx'])
            
        elif error_type == 'phase_damping':
            # Add phase damping error (only for 1-qubit gates)
            error_1q = phase_damping_error(noise_strength)
            
            noise_model.add_all_qubit_quantum_error(error_1q, ['x', 'ry', 'h'])
            # Phase damping doesn't directly apply to multi-qubit gates
            
        elif error_type == 'bit_flip':
            # Add bit flip error using pauli_error
            # Bit flip error: probability p of X gate, (1-p) of I gate
            error_1q = pauli_error([('X', noise_strength), ('I', 1 - noise_strength)])
            
            # Apply only to 1-qubit gates
            noise_model.add_all_qubit_quantum_error(error_1q, ['x', 'ry', 'h'])
            # For multi-qubit gates, we can apply depolarizing error as approximation
            # or skip them for pure bit-flip model
            # noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_strength, 2), ['cx'])
            # noise_model.add_all_qubit_quantum_error(depolarizing_error(noise_strength, 3), ['ccx'])
            
        else:
            raise ValueError(f"Unsupported error type: {error_type}")
        
        return AerSimulator(noise_model=noise_model)
    
    def visualize_walk_distribution(self, num_steps: int = 10, shots: int = 1):
        """
        Visualize position distribution after num_steps (without absorption).
        Just for verification that the walk works correctly.
        """
        # Create circuit without absorption check
        pos_reg = QuantumRegister(self.n_pos, 'pos')
        coin_reg = QuantumRegister(1, 'coin')
        creg = ClassicalRegister(self.n_pos, 'meas')
        
        qc = QuantumCircuit(pos_reg, coin_reg, creg)
        
        # Initialize position
        x0_binary = format(self.x0, f'0{self.n_pos}b')
        for i, bit in enumerate(x0_binary[::-1]):
            if bit == '1':
                qc.x(pos_reg[i])
        
        # Apply walk steps
        for _ in range(num_steps):
            self.create_coin_operator(qc, coin_reg[0])
            self.create_shift_operator(qc, list(pos_reg), coin_reg[0])
        
        # Measure position
        qc.measure(pos_reg, creg)
        
        # Run simulation
        backend = AerSimulator()
        job = backend.run(transpile(qc, backend), shots=shots)
        result = job.result()
        counts = result.get_counts()
        
        # Process results
        position_dist = {}
        for bitstring, count in counts.items():
            position = int(bitstring, 2)
            position_dist[position] = count / shots
        
        # Plot
        plt.figure(figsize=(10, 6))
        positions = list(range(self.d))
        probs = [position_dist.get(p, 0) for p in positions]
        
        plt.bar(positions, probs, color='blue', alpha=0.7)
        plt.axvline(self.absorbing_position, color='red', linestyle='--', 
                   label=f'Absorbing position ({self.absorbing_position})')
        plt.axvline(self.x0, color='green', linestyle='--', 
                   label=f'Initial position ({self.x0})')
        
        plt.xlabel('Position')
        plt.ylabel('Probability')
        plt.title(f'Quantum Walk Distribution after {num_steps} steps')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        os.makedirs('dataq/results', exist_ok=True)
        plt.savefig('dataq/results/walk_distribution.png', dpi=150)
        plt.show()
        
        return position_dist


class QuantumWalkMHTBenchmark:
    """
    Benchmark comparing MHT for different noise levels.
    """
    
    def __init__(self, n_qubits: int = 3):
        """
        Initialize benchmark.
        
        Args:
            n_qubits: Number of position qubits
        """
        self.n_qubits = n_qubits
        self.qwalk = QuantumWalkMHTCircuit(n_position_qubits=n_qubits)
        os.makedirs('dataq/results', exist_ok=True)
        
    def run_benchmark(self, reset_probs: np.ndarray = np.linspace(0, 0.1, 11),
                      noise_levels: List[float] = [0.0, 0.001, 0.01, 0.05],
                      num_trials: int = 100, max_steps: int = 100, 
                      error_type: str = 'depolarizing') -> Dict:
        """
        Run complete MHT benchmark.
        
        Args:
            error_type: Type of error ('depolarizing', 'phase_damping', 'bit_flip')
        
        Returns:
            Dictionary with MHT curves for each noise level
        """
        results = {}
        
        for noise in noise_levels:
            print(f"\n{'='*50}")
            print(f"Running benchmark with {error_type} noise={noise:.3f}")
            print(f"{'='*50}")
            
            mht_values = self.qwalk.compute_mht_curve(
                reset_probs, num_trials, max_steps, noise, error_type
            )
            
            results[f'noise_{noise}'] = {
                'reset_probs': reset_probs,
                'mht_values': mht_values,
                'noise_level': noise,
                'error_type': error_type
            }
            
            # Save intermediate results
            np.savez(f'dataq/results/mht_{error_type}_noise_{noise:.3f}.npz',
                    reset_probs=reset_probs,
                    mht_values=mht_values,
                    noise_level=noise,
                    error_type=error_type)
        
        return results
    
    def plot_mht_curves(self, results: Dict):
        """
        Plot MHT vs reset probability for different noise levels.
        """
        plt.figure(figsize=(12, 8))
        
        colors = plt.cm.viridis(np.linspace(0, 0.9, len(results)))
        
        for i, (key, data) in enumerate(results.items()):
            noise = data['noise_level']
            plt.plot(data['reset_probs'], data['mht_values'], 
                    'o-', color=colors[i], linewidth=2, 
                    label=f'Noise={noise:.3f}')
        
        plt.xlabel('Reset Probability r', fontsize=12)
        plt.ylabel('Mean Hitting Time (MHT)', fontsize=12)
        plt.title(f'Quantum Walk MHT Benchmark (d={2**self.n_qubits} positions)', 
                 fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Find and mark minima
        for key, data in results.items():
            if data['noise_level'] == 0:  # Only for ideal case
                min_idx = np.argmin(data['mht_values'])
                if min_idx > 0 and min_idx < len(data['reset_probs']) - 1:
                    plt.axvline(data['reset_probs'][min_idx], 
                              color='red', linestyle='--', alpha=0.5)
                    plt.text(data['reset_probs'][min_idx], 
                           plt.ylim()[1] * 0.9,
                           f'r₀={data["reset_probs"][min_idx]:.3f}',
                           rotation=90, ha='right')
        
        plt.tight_layout()
        plt.savefig('dataq/results/mht_curves_benchmark.png', dpi=150)
        plt.show()


# Example usage
if __name__ == "__main__":
    print("Quantum Walk MHT Circuit Implementation")
    print("="*60)
    
    # Initialize with 3 position qubits (8 positions: 000 to 111)
    qwalk = QuantumWalkMHTCircuit(n_position_qubits=4, coin_angle=np.pi/4)
    
    # 3. Run full benchmark
    print("\n3. Running full MHT benchmark...")
    benchmark = QuantumWalkMHTBenchmark(n_qubits=4)
    
    # Test with smaller parameter set for demonstration
    reset_probs = np.linspace(0, 0.1, 5)
    noise_levels = [0.001,0.005]  # Reduced for demo
    
    # Example: Run with phase damping error
    results = benchmark.run_benchmark(
        reset_probs=reset_probs,
        noise_levels=noise_levels,
        num_trials=1000,  # Reduced for faster demo
        max_steps=500,
        error_type='depolarizing'  # Change to 'bit_flip' or 'depolarizing'
    )
    
    # 4. Plot results
    print("\n4. Plotting MHT curves...")
    benchmark.plot_mht_curves(results)
    
    print("\n" + "="*60)
    print("MHT benchmark complete!")
    print("Results saved to dataq/results/")