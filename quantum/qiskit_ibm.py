"""
Quantum Walk Circuit Implementation using Qiskit with IBM Quantum Backend Support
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

# IBM Quantum imports
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.options import SamplerOptions
import time


class QuantumWalkMHTCircuitIBM:
    """
    Quantum walk implementation focused on MHT calculation with IBM Quantum support.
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
        self.x0 = self.d // 2 - 1  # For 3 qubits: 3 (binary 011)
        
        # Absorbing position (e.g., 111 for 3 qubits = position 7)
        self.absorbing_position = self.d - 1  # Position 2^n - 1
        
        print(f"Initialized: {self.d} positions, starting at {self.x0}, absorbing at {self.absorbing_position}")
        
    def setup_ibm_backend(self, token: Optional[str] = None, backend_name: str = 'ibm_brisbane'):
        """
        Setup IBM Quantum backend.
        
        Args:
            token: IBM Quantum API token (if None, uses saved credentials)
            backend_name: Name of IBM backend to use
        """
        try:
            if token:
                service = QiskitRuntimeService(channel="ibm_quantum", token=token)
                service.save_account(token=token, overwrite=True)
            else:
                service = QiskitRuntimeService(channel="ibm_quantum")
            
            # Get backend
            self.ibm_backend = service.backend(backend_name)
            print(f"Connected to IBM Quantum backend: {backend_name}")
            print(f"Backend status: {self.ibm_backend.status()}")
            
            # Setup sampler for IBM Quantum
            options = SamplerOptions()
            options.default_shots = 1024  # Adjust as needed
            self.sampler = SamplerV2(backend=self.ibm_backend, options=options)
            
            return True
            
        except Exception as e:
            print(f"Error connecting to IBM backend: {e}")
            print("Falling back to local simulator")
            return False
    
    def create_coin_operator(self, qc: QuantumCircuit, coin_qubit: int):
        """
        Apply coin operator: Hadamard gate.
        """
        qc.h(coin_qubit)
        
    def create_shift_operator(self, qc: QuantumCircuit, pos_qubits: List[int], 
                            coin_qubit: int):
        """
        Simplified shift operator for IBM hardware with limited connectivity.
        Uses fewer multi-controlled gates.
        """
        # When coin=0: increment (controlled on NOT coin)
        qc.x(coin_qubit)
        qc.cx(coin_qubit, pos_qubits[0])  # Simple increment for LSB
        qc.x(coin_qubit)
        
        # When coin=1: decrement (controlled on coin)
        qc.cx(coin_qubit, pos_qubits[0])  # Simple decrement for LSB
    
    def create_absorption_check(self, qc: QuantumCircuit, pos_qubits: List[int], 
                               ancilla_absorb: int):
        """
        Simplified absorption check for IBM hardware.
        Check if walker is at absorbing position (position 7 for 3 qubits).
        """
        # For 3 qubits, check if all position qubits are 1
        if len(pos_qubits) <= 3:
            if len(pos_qubits) == 1:
                qc.cx(pos_qubits[0], ancilla_absorb)
            elif len(pos_qubits) == 2:
                qc.ccx(pos_qubits[0], pos_qubits[1], ancilla_absorb)
            elif len(pos_qubits) == 3:
                # Use Toffoli decomposition for better hardware compatibility
                qc.ccx(pos_qubits[0], pos_qubits[1], ancilla_absorb)
                qc.ccx(pos_qubits[2], ancilla_absorb, ancilla_absorb)
    
    def create_simplified_mht_circuit(self, max_steps: int = 10) -> QuantumCircuit:
        """
        Create simplified circuit for IBM hardware with fewer qubits and steps.
        
        Args:
            max_steps: Maximum number of steps (reduced for real hardware)
        
        Returns simplified circuit for MHT measurement.
        """
        # Use fewer qubits for real hardware
        n_pos_hw = min(self.n_pos, 2)  # Limit to 2 position qubits for hardware
        
        # Quantum registers
        pos_reg = QuantumRegister(n_pos_hw, 'pos')
        coin_reg = QuantumRegister(1, 'coin')
        ancilla_absorb = QuantumRegister(1, 'anc_absorb')
        
        # Classical register for absorption measurement at each step
        creg = ClassicalRegister(max_steps, 'absorbed')
        
        # Create circuit
        qc = QuantumCircuit(pos_reg, coin_reg, ancilla_absorb, creg)
        
        # Initialize position to x0 (adjusted for fewer qubits)
        x0_hw = min(self.x0, 2**n_pos_hw - 2)  # Ensure valid position
        x0_binary = format(x0_hw, f'0{n_pos_hw}b')
        for i, bit in enumerate(x0_binary[::-1]):
            if bit == '1':
                qc.x(pos_reg[i])
        
        # Apply quantum walk steps with absorption check
        for step in range(max_steps):
            # Apply coin operator
            self.create_coin_operator(qc, coin_reg[0])
            
            # Apply simplified shift operator
            self.create_shift_operator(qc, list(pos_reg), coin_reg[0])
            
            qc.barrier()
            
            # Check for absorption
            self.create_absorption_check(qc, list(pos_reg), ancilla_absorb[0])
            
            # Measure absorption ancilla
            qc.measure(ancilla_absorb[0], creg[step])
            
            # Reset absorption ancilla for next step
            qc.reset(ancilla_absorb[0])
            
            qc.barrier()
        
        return qc
    
    def run_on_ibm_backend(self, max_steps: int = 10, shots: int = 1024) -> Dict:
        """
        Run quantum walk simulation on IBM Quantum backend.
        
        Args:
            max_steps: Number of walk steps
            shots: Number of measurements
            
        Returns:
            Dictionary with results and hitting time statistics
        """
        if not hasattr(self, 'sampler'):
            print("IBM backend not configured. Please run setup_ibm_backend() first.")
            return {}
        
        # Create simplified circuit for hardware
        qc = self.create_simplified_mht_circuit(max_steps)
        
        print(f"Circuit depth: {qc.depth()}")
        print(f"Circuit size: {qc.size()}")
        print(f"Number of qubits: {qc.num_qubits}")
        
        # Transpile for backend
        transpiled_qc = transpile(qc, backend=self.ibm_backend, optimization_level=3)
        print(f"Transpiled circuit depth: {transpiled_qc.depth()}")
        
        try:
            # Run on IBM backend using SamplerV2
            print(f"Submitting job to {self.ibm_backend.name}...")
            job = self.sampler.run([transpiled_qc], shots=shots)
            
            # Get results
            print("Waiting for job completion...")
            result = job.result()
            
            # Process results
            counts = result[0].data.meas.get_counts()
            
            # Calculate hitting times
            hitting_times = []
            
            for bitstring, count in counts.items():
                # Find first '1' in bitstring (first absorption)
                first_absorption = max_steps  # Default if no absorption
                
                for step in range(max_steps):
                    if bitstring[-(step+1)] == '1':
                        first_absorption = step + 1
                        break
                
                hitting_times.extend([first_absorption] * count)
            
            # Calculate statistics
            if hitting_times:
                mean_ht = np.mean(hitting_times)
                std_ht = np.std(hitting_times)
                
                results = {
                    'mean_hitting_time': mean_ht,
                    'std_hitting_time': std_ht,
                    'hitting_times': hitting_times,
                    'counts': counts,
                    'backend_name': self.ibm_backend.name,
                    'shots': shots,
                    'circuit_depth': transpiled_qc.depth(),
                    'job_id': job.job_id()
                }
                
                print(f"Mean hitting time: {mean_ht:.2f} ± {std_ht:.2f}")
                print(f"Job completed successfully. Job ID: {job.job_id()}")
                
                return results
            else:
                print("No valid results obtained")
                return {}
                
        except Exception as e:
            print(f"Error running job on IBM backend: {e}")
            return {}
    
    def run_comparison_study(self, max_steps: int = 10, shots: int = 1024) -> Dict:
        """
        Run comparison between IBM backend and local simulator.
        """
        results = {}
        
        # Run on IBM backend if available
        if hasattr(self, 'sampler'):
            print("Running on IBM Quantum backend...")
            ibm_results = self.run_on_ibm_backend(max_steps, shots)
            if ibm_results:
                results['ibm'] = ibm_results
        
        # Run on local simulator for comparison
        print("\nRunning on local simulator...")
        simulator_results = self.run_on_simulator(max_steps, shots)
        if simulator_results:
            results['simulator'] = simulator_results
        
        return results
    
    def run_on_simulator(self, max_steps: int = 10, shots: int = 1024) -> Dict:
        """
        Run on local simulator for comparison.
        """
        # Create circuit
        qc = self.create_simplified_mht_circuit(max_steps)
        
        # Run on simulator
        backend = AerSimulator()
        job = backend.run(transpile(qc, backend), shots=shots)
        result = job.result()
        counts = result.get_counts()
        
        # Calculate hitting times
        hitting_times = []
        
        for bitstring, count in counts.items():
            first_absorption = max_steps
            
            for step in range(max_steps):
                if bitstring[-(step+1)] == '1':
                    first_absorption = step + 1
                    break
            
            hitting_times.extend([first_absorption] * count)
        
        # Calculate statistics
        if hitting_times:
            mean_ht = np.mean(hitting_times)
            std_ht = np.std(hitting_times)
            
            results = {
                'mean_hitting_time': mean_ht,
                'std_hitting_time': std_ht,
                'hitting_times': hitting_times,
                'counts': counts,
                'backend_name': 'AerSimulator',
                'shots': shots
            }
            
            print(f"Simulator - Mean hitting time: {mean_ht:.2f} ± {std_ht:.2f}")
            return results
        
        return {}
    
    def plot_comparison(self, results: Dict):
        """
        Plot comparison between IBM backend and simulator results.
        """
        if len(results) < 2:
            print("Need results from both backends to plot comparison")
            return
        
        plt.figure(figsize=(12, 5))
        
        # Plot hitting time distributions
        plt.subplot(1, 2, 1)
        
        for backend_name, data in results.items():
            hitting_times = data['hitting_times']
            plt.hist(hitting_times, alpha=0.7, label=f"{backend_name.upper()}", bins=20)
        
        plt.xlabel('Hitting Time')
        plt.ylabel('Frequency')
        plt.title('Hitting Time Distribution Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot mean hitting times
        plt.subplot(1, 2, 2)
        
        backends = list(results.keys())
        means = [results[b]['mean_hitting_time'] for b in backends]
        stds = [results[b]['std_hitting_time'] for b in backends]
        
        plt.bar(backends, means, yerr=stds, alpha=0.7, capsize=5)
        plt.ylabel('Mean Hitting Time')
        plt.title('Mean Hitting Time Comparison')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        os.makedirs('dataq/results', exist_ok=True)
        plt.savefig('dataq/results/ibm_comparison.png', dpi=150)
        plt.show()


def main():
    """
    Main function to run quantum walk on IBM Quantum backend.
    """
    print("Quantum Walk on IBM Quantum Backend")
    print("="*50)
    
    # Initialize quantum walk (use fewer qubits for real hardware)
    qwalk = QuantumWalkMHTCircuitIBM(n_position_qubits=2)  # 2 qubits for 4 positions
    
    # Setup IBM backend
    print("\nSetting up IBM Quantum backend...")
    print("Please make sure you have:")
    print("1. An IBM Quantum account")
    print("2. Your API token")
    print("3. Access to a quantum backend")
    
    # You can either provide token here or use saved credentials
    # token = "YOUR_IBM_QUANTUM_TOKEN_HERE"  # Replace with your token
    token = None  # Use this if you have saved credentials
    
    backend_connected = qwalk.setup_ibm_backend(token=token, backend_name='ibm_brisbane')
    
    if backend_connected:
        # Run comparison study
        print("\nRunning comparison study...")
        results = qwalk.run_comparison_study(max_steps=8, shots=512)  # Reduced for demo
        
        if results:
            print("\n" + "="*50)
            print("RESULTS SUMMARY")
            print("="*50)
            
            for backend_name, data in results.items():
                print(f"\n{backend_name.upper()} Results:")
                print(f"  Mean Hitting Time: {data['mean_hitting_time']:.2f} ± {data['std_hitting_time']:.2f}")
                if 'job_id' in data:
                    print(f"  Job ID: {data['job_id']}")
                if 'circuit_depth' in data:
                    print(f"  Circuit Depth: {data['circuit_depth']}")
            
            # Plot comparison
            qwalk.plot_comparison(results)
            
            # Save results
            timestamp = int(time.time())
            np.savez(f'dataq/results/ibm_results_{timestamp}.npz', **results)
            print(f"\nResults saved to dataq/results/ibm_results_{timestamp}.npz")
        
    else:
        print("\nCould not connect to IBM backend. Running simulator only...")
        results = qwalk.run_on_simulator(max_steps=10, shots=1024)
        
        if results:
            print(f"Simulator Results:")
            print(f"  Mean Hitting Time: {results['mean_hitting_time']:.2f} ± {results['std_hitting_time']:.2f}")


if __name__ == "__main__":
    main()