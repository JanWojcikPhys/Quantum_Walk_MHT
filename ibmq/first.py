import numpy as np
from typing import List, Optional, Dict, Tuple
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit import transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit_ibm_runtime.options import SamplerOptions
from qiskit.quantum_info import Statevector
import json
import os
import time


class QuantumWalkMHTCircuit:
    
    def __init__(self, n_position_qubits: int = 3, coin_angle: float = np.pi/4, 
                 api_token: str = None, crn: str = None, backend_name: str = None):
        self.n_pos = n_position_qubits
        self.d = 2**n_position_qubits
        self.coin_angle = coin_angle
        self.x0 = self.d // 2 - 1
        self.absorbing_position = self.d - 1
        
        # Initialize IBM Quantum service with proper authentication
        if api_token and crn:
            # Use the latest IBM Quantum Platform channel
            service = QiskitRuntimeService(
                channel="ibm_quantum_platform",  # Latest channel name
                token=api_token,  # IBM Cloud API key
                instance=crn      # Cloud Resource Name
            )
        else:
            # Try to load saved credentials
            service = QiskitRuntimeService()
        
        # List available backends
        print("Available backends:")
        backends = service.backends()
        operational_backends = []
        for backend in backends:
            status = backend.status()
            pending = getattr(status, 'pending_jobs', 'N/A')
            operational = getattr(status, 'operational', True)
            if operational:
                operational_backends.append(backend)
                print(f"  ✓ {backend.name}: {pending} pending jobs")
            else:
                print(f"  ✗ {backend.name}: Not operational")
        
        # Select backend
        if backend_name:
            try:
                self.backend = service.backend(backend_name)
                if not self.backend.status().operational:
                    print(f"Warning: {backend_name} is not operational!")
            except Exception as e:
                print(f"Backend {backend_name} not available: {e}")
                print("Selecting least busy operational backend...")
                self.backend = service.least_busy(operational=True, simulator=False)
        else:
            # Auto-select least busy real backend
            if operational_backends:
                self.backend = service.least_busy(operational=True, simulator=False)
            else:
                raise Exception("No operational backends available")
        
        print(f"Selected backend: {self.backend.name}")
        status = self.backend.status()
        print(f"Backend status: {getattr(status, 'pending_jobs', 'N/A')} pending jobs")
        print(f"Operational: {getattr(status, 'operational', True)}")
        print(f"Initialized: {self.d} positions, starting at {self.x0}, absorbing at {self.absorbing_position}")
        
    def create_coin_operator(self, qc: QuantumCircuit, coin_qubit: int):
        qc.h(coin_qubit)
        
    def create_shift_operator(self, qc: QuantumCircuit, pos_qubits: List[int], 
                            coin_qubit: int):
        qc.x(coin_qubit)
        for i in range(len(pos_qubits)):
            if i == 0:
                qc.cx(coin_qubit, pos_qubits[0])
            else:
                ctrl = [coin_qubit] + pos_qubits[:i]
                if len(ctrl) == 2:
                    qc.ccx(ctrl[0], ctrl[1], pos_qubits[i])
                else:
                    qc.mcx(ctrl, pos_qubits[i])
        qc.x(coin_qubit)
        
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
        qc.mcx(pos_qubits, ancilla_absorb)
    
    def reset_to_initial_state(self, qc: QuantumCircuit, pos_qubits: List[int], 
                              coin_qubit: int, ancilla_absorb: int):
        for q in pos_qubits:
            qc.reset(q)
        qc.reset(coin_qubit)
        qc.reset(ancilla_absorb)
        x0_binary = format(self.x0, f'0{self.n_pos}b')
        for i, bit in enumerate(x0_binary[::-1]):
            if bit == '1':
                qc.x(pos_qubits[i])
    
    def create_mht_circuit(self, max_steps: int, reset_prob: float = 0.0) -> QuantumCircuit:
        pos_reg = QuantumRegister(self.n_pos, 'pos')
        coin_reg = QuantumRegister(1, 'coin')
        ancilla_absorb = QuantumRegister(1, 'anc_absorb')
        creg = ClassicalRegister(max_steps, 'absorbed')
        qc = QuantumCircuit(pos_reg, coin_reg, ancilla_absorb, creg)
        
        x0_binary = format(self.x0, f'0{self.n_pos}b')
        for i, bit in enumerate(x0_binary[::-1]):
            if bit == '1':
                qc.x(pos_reg[i])
        
        for step in range(max_steps):
            if reset_prob > 0 and step > 0:
                if np.random.random() < reset_prob:
                    self.reset_to_initial_state(qc, list(pos_reg), coin_reg[0], ancilla_absorb[0])
                else:
                    self.create_coin_operator(qc, coin_reg[0])
                    self.create_shift_operator(qc, list(pos_reg), coin_reg[0])
                    qc.barrier()
                    self.create_absorption_check(qc, list(pos_reg), ancilla_absorb[0])
                    qc.measure(ancilla_absorb[0], creg[step])
                    qc.reset(ancilla_absorb[0])
                    qc.barrier()
            else:
                self.create_coin_operator(qc, coin_reg[0])
                self.create_shift_operator(qc, list(pos_reg), coin_reg[0])
                qc.barrier()
                self.create_absorption_check(qc, list(pos_reg), ancilla_absorb[0])
                qc.measure(ancilla_absorb[0], creg[step])
                qc.reset(ancilla_absorb[0])
                qc.barrier()
        
        return qc
    
    def run_single_mht_trial_ibm(self, max_steps: int = 100, reset_prob: float = 0.0, 
                                shots: int = 100) -> Tuple[float, List[int]]:
        qc = self.create_mht_circuit(max_steps, reset_prob)
        
        # Transpile for IBM backend with high optimization
        transpiled_qc = transpile(qc, self.backend, optimization_level=3)
        
        print(f"    Circuit depth: {transpiled_qc.depth()}, gates: {transpiled_qc.num_nonlocal_gates()}")
        
        # Set up sampler options
        options = SamplerOptions()
        options.default_shots = shots
        
        # Create Sampler and run
        sampler = Sampler(self.backend, options=options)
        
        # Submit job
        job = sampler.run([transpiled_qc])
        print(f"    Job ID: {job.job_id()}")
        
        # Wait for results
        result = job.result()
        
        # Extract measurement results
        pub_result = result[0]  # First (and only) PUB result
        measurements = pub_result.data.absorbed.get_counts()
        
        hitting_times = []
        min_physical_time = self.d // 2
        
        for bitstring, count in measurements.items():
            first_absorption = max_steps
            
            # Find first '1' in bitstring (absorption step)
            for step in range(max_steps):
                if bitstring[-(step+1)] == '1':
                    first_absorption = step + 1
                    break
            
            if first_absorption > min_physical_time:
                hitting_times.extend([first_absorption] * count)
        
        if len(hitting_times) > 0:
            return np.mean(hitting_times), hitting_times
        else:
            return max_steps, []
    
    def save_trial_data(self, trial_data: Dict, filename: str):
        os.makedirs('dataq/ibm_results', exist_ok=True)
        with open(f'dataq/ibm_results/{filename}', 'w') as f:
            json.dump(trial_data, f, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    
    def run_ibm_experiment(self, reset_probs: List[float] = [0.0, 0.01, 0.02], 
                          num_trials: int = 50, max_steps: int = 100, shots: int = 100):
        experiment_data = {
            'backend': self.backend.name,
            'n_qubits': self.n_pos,
            'd_positions': self.d,
            'initial_position': self.x0,
            'absorbing_position': self.absorbing_position,
            'max_steps': max_steps,
            'shots_per_trial': shots,
            'num_trials': num_trials,
            'reset_probabilities': reset_probs,
            'results': {}
        }
        
        for reset_prob in reset_probs:
            print(f"\nRunning experiments for reset_prob = {reset_prob}")
            prob_results = {
                'reset_prob': reset_prob,
                'trials': []
            }
            
            for trial in range(num_trials):
                print(f"  Trial {trial+1}/{num_trials}")
                
                try:
                    start_time = time.time()
                    mht, hitting_times = self.run_single_mht_trial_ibm(max_steps, reset_prob, shots)
                    end_time = time.time()
                    
                    trial_data = {
                        'trial_number': trial,
                        'reset_prob': reset_prob,
                        'mean_hitting_time': float(mht),
                        'individual_hitting_times': hitting_times,
                        'num_valid_hits': len(hitting_times),
                        'execution_time': end_time - start_time,
                        'timestamp': time.time()
                    }
                    
                    prob_results['trials'].append(trial_data)
                    
                    trial_filename = f"trial_r{reset_prob:.3f}_t{trial:03d}.json"
                    self.save_trial_data(trial_data, trial_filename)
                    
                    print(f"    MHT: {mht:.2f}, Valid hits: {len(hitting_times)}")
                    
                    # Add delay between trials
                    time.sleep(5)
                    
                except Exception as e:
                    print(f"    Error in trial {trial}: {e}")
                    error_data = {
                        'trial_number': trial,
                        'reset_prob': reset_prob,
                        'error': str(e),
                        'timestamp': time.time()
                    }
                    prob_results['trials'].append(error_data)
            
            experiment_data['results'][f'reset_{reset_prob:.3f}'] = prob_results
            
            summary_filename = f"experiment_r{reset_prob:.3f}_summary.json"
            self.save_trial_data(prob_results, summary_filename)
        
        self.save_trial_data(experiment_data, "complete_experiment.json")
        
        summary_stats = {}
        for reset_prob in reset_probs:
            valid_mhts = []
            for trial in experiment_data['results'][f'reset_{reset_prob:.3f}']['trials']:
                if 'mean_hitting_time' in trial:
                    valid_mhts.append(trial['mean_hitting_time'])
            
            if valid_mhts:
                summary_stats[f'reset_{reset_prob:.3f}'] = {
                    'mean_mht': np.mean(valid_mhts),
                    'std_mht': np.std(valid_mhts),
                    'min_mht': np.min(valid_mhts),
                    'max_mht': np.max(valid_mhts),
                    'num_successful_trials': len(valid_mhts)
                }
        
        self.save_trial_data(summary_stats, "summary_statistics.json")
        
        print("\nExperiment completed!")
        print("Results saved in dataq/ibm_results/")
        return experiment_data, summary_stats


if __name__ == "__main__":
    print("IBM Quantum Walk MHT Experiment")
    print("="*50)
    
    # Initialize with your IBM Cloud credentials
    API_TOKEN = "BrIfahThf5XhcBhJ0S2GFJnPzCbnMrYwMxOjLjK8Wp0I"  # Replace with your IBM Cloud API key
    CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/2da63cbab85f48be9d846955ede535f8:90e90d43-8b1d-4b14-afb2-bf3e2ed4de2a::"  # Replace with your CRN
    
    # Alternative: Save credentials first (recommended)
    # QiskitRuntimeService.save_account(
    #     channel="ibm_quantum_platform",
    #     token=API_TOKEN,
    #     instance=CRN,
    #     set_as_default=True,
    #     overwrite=True
    # )
    # Then you can just use: qwalk = QuantumWalkMHTCircuit(n_position_qubits=3)
    
    qwalk = QuantumWalkMHTCircuit(
        n_position_qubits=4,  # Start with 3 qubits 
        coin_angle=np.pi/4,
        api_token=API_TOKEN,
        crn=CRN,
        backend_name=None  # Will auto-select least busy backend
    )
    
    # Run experiment with specified reset probabilities
    reset_probs = [0.0, 0.01, 0.02]
    
    experiment_data, summary_stats = qwalk.run_ibm_experiment(
        reset_probs=reset_probs,
        num_trials=80,  # Reduced for IBM quantum backend
        max_steps=250,   # Reduced circuit depth for better fidelity on real hardware
        shots=10       # Shots per trial
    )
    
    # Print summary
    print("\nSummary Statistics:")
    for key, stats in summary_stats.items():
        print(f"{key}: MHT = {stats['mean_mht']:.2f} ± {stats['std_mht']:.2f}")
    
    print("\nAll data saved to dataq/ibm_results/")
    print("Individual trial files: trial_rX.XXX_tXXX.json")
    print("Summary files: experiment_rX.XXX_summary.json")
    print("Complete experiment: complete_experiment.json")
    print("Statistics: summary_statistics.json")