import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Callable
import os
from scipy.linalg import sqrtm


class QuantumChannels:
    
    @staticmethod
    def get_depolarizing_kraus(p: float = 0.25):
        K0 = np.sqrt(1 - 3*p/4) * np.eye(2)
        K1 = np.sqrt(p/4) * np.array([[0, 1], [1, 0]])
        K2 = np.sqrt(p/4) * np.array([[0, -1j], [1j, 0]])
        K3 = np.sqrt(p/4) * np.array([[1, 0], [0, -1]])
        return [K0, K1, K2, K3]
    
    @staticmethod
    def get_amplitude_damping_kraus(p: float = 0.5):
        K0 = np.array([[1, 0], [0, np.sqrt(1-p)]])
        K1 = np.array([[0, np.sqrt(p)], [0, 0]])
        return [K0, K1]
    
    @staticmethod
    def get_phase_damping_kraus(p: float = 0.5):
        K0 = np.array([[1, 0], [0, np.sqrt(1-p)]])
        K1 = np.array([[0, 0], [0, np.sqrt(p)]])
        return [K0, K1]
    
    @staticmethod
    def get_bit_flip_kraus(p: float = 0.25):
        K0 = np.sqrt(1-p) * np.eye(2)
        K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]])
        return [K0, K1]
    
    @staticmethod
    def get_phase_flip_kraus(p: float = 0.25):
        K0 = np.sqrt(1-p) * np.eye(2)
        K1 = np.sqrt(p) * np.array([[1, 0], [0, -1]])
        return [K0, K1]
    
    @staticmethod
    def get_hadamard_kraus(p: float = 1.0):
        if p == 0:
            return [np.eye(2)]
        H = (1/np.sqrt(2)) * np.array([[1, 1], [1, -1]])
        K0 = np.sqrt(1-p) * np.eye(2)
        K1 = np.sqrt(p) * H
        return [K0, K1]


class KrausQuantumWalk:
    def __init__(self, d: int, x0: int, coin_angle: float = np.pi/4, 
                 absorbing_sites: List[int] = None):
        self.d = d
        self.x0 = x0
        self.coin_angle = coin_angle
        self.absorbing_sites = absorbing_sites if absorbing_sites else [0]
        self._build_operators()
        self.channel_methods = {
            'depolarizing': QuantumChannels.get_depolarizing_kraus,
            'amplitude_damping': QuantumChannels.get_amplitude_damping_kraus,
            'phase_damping': QuantumChannels.get_phase_damping_kraus,
            'bit_flip': QuantumChannels.get_bit_flip_kraus,
            'phase_flip': QuantumChannels.get_phase_flip_kraus,
            'hadamard': QuantumChannels.get_hadamard_kraus
        }
        
    def _build_operators(self):
        theta = self.coin_angle
        self.coin_op = np.array([[np.cos(theta), np.sin(theta)],
                                [-np.sin(theta), np.cos(theta)]], dtype=complex)
        d = self.d
        U = np.zeros((2*d, 2*d), dtype=complex)
        for x in range(d):
            idx = 2*x
            U[idx:idx+2, idx:idx+2] = self.coin_op
        S = np.zeros((2*d, 2*d), dtype=complex)
        for x in range(d):
            x_next = (x + 1) % d
            x_prev = (x - 1) % d
            S[2*x_next, 2*x] = 1
            S[2*x_prev + 1, 2*x + 1] = 1
        self.evolution_op = S @ U
        
    def initial_density_matrix(self, position: int = None, 
                              coin_state: np.ndarray = None) -> np.ndarray:
        if position is None:
            position = self.x0
        if coin_state is None:
            coin_state = np.array([1, 0], dtype=complex)
        psi = np.zeros(2 * self.d, dtype=complex)
        psi[2*position] = coin_state[0]
        psi[2*position + 1] = coin_state[1]
        psi = psi / np.linalg.norm(psi)
        return np.outer(psi, psi.conj())
    
    def apply_quantum_channel(self, rho: np.ndarray, channel_name: str, channel_prob: float) -> np.ndarray:
        kraus_ops_coin = self.channel_methods[channel_name](channel_prob)
        full_kraus_ops = []
        for K_coin in kraus_ops_coin:
            K_full = np.zeros((2*self.d, 2*self.d), dtype=complex)
            for x in range(self.d):
                idx = 2*x
                K_full[idx:idx+2, idx:idx+2] = K_coin
            full_kraus_ops.append(K_full)
        result = np.zeros_like(rho)
        for K in full_kraus_ops:
            result += K @ rho @ K.conj().T
        return result
    
    def measure_position(self, rho: np.ndarray, position: int) -> Tuple[float, np.ndarray]:
        P = np.zeros((2*self.d, 2*self.d))
        P[2*position, 2*position] = 1
        P[2*position + 1, 2*position + 1] = 1
        prob = np.real(np.trace(P @ rho))
        if prob > 1e-12:
            rho_post = P @ rho @ P / prob
        else:
            rho_post = rho
        return prob, rho_post
    
    def kraus_evolution_step(self, rho: np.ndarray, reset_prob: float, 
                           channel_prob: float, channel_name: str = 'depolarizing') -> Tuple[np.ndarray, float]:
        trace_initial = np.real(np.trace(rho))
        for site in self.absorbing_sites:
            idx = 2*site
            # Zero out entire rows and columns for absorbing site
            rho[idx:idx+2, :] = 0  # Zero rows
            rho[:, idx:idx+2] = 0  # Zero columns
        trace_after_absorption = np.real(np.trace(rho))
        absorbed_prob = trace_initial - trace_after_absorption
        if trace_after_absorption < 1e-12:
            return np.zeros_like(rho), absorbed_prob
        current_norm = trace_after_absorption
        if np.random.random() < reset_prob:
            rho_reset = self.initial_density_matrix()
            rho = rho_reset * current_norm
        else:
            rho = self.evolution_op @ rho @ self.evolution_op.conj().T
        rho = self.apply_quantum_channel(rho, channel_name, channel_prob)
        return rho, absorbed_prob
    
    def run_single_walk(self, reset_prob: float, channel_prob: float,
                       max_steps: int = 1000, channel_name: str = 'depolarizing') -> float:
        rho = self.initial_density_matrix()
        prob_traces = []
        
        for t in range(max_steps):
            # Apply absorption FIRST (like quantum_walk.py line 149-151)
            for site in self.absorbing_sites:
                idx = 2*site
                # Zero out entire rows and columns for absorbing site
                rho[idx:idx+2, :] = 0  # Zero rows
                rho[:, idx:idx+2] = 0  # Zero columns
            
            # Record total probability AFTER absorption (like quantum_walk.py line 154-155)
            current_trace = np.real(np.trace(rho))
            prob_traces.append(current_trace)
            
            # Check if fully absorbed
            if current_trace < 1e-12:
                break
                
            # Apply reset or evolution (like quantum_walk.py line 157-163)
            current_norm = current_trace
            if np.random.random() < reset_prob:
                rho_reset = self.initial_density_matrix()
                rho = rho_reset * current_norm
            else:
                rho = self.evolution_op @ rho @ self.evolution_op.conj().T
            
            # Apply noise channel
            rho = self.apply_quantum_channel(rho, channel_name, channel_prob)
        
        # Calculate MHT using same method as quantum_walk.py
        mht = 0.0
        for i in range(len(prob_traces) - 1):
            diff = abs(prob_traces[i] - prob_traces[i+1])
            mht += diff * (i + 1)
        
        return mht
    
    def compute_mht(self, reset_prob: float, channel_prob: float, num_trials: int = 500, 
                   max_steps: int = 1000, channel_name: str = 'depolarizing') -> float:
        mht_values = []
        for trial in range(num_trials):
            if trial % 50 == 0:
                print(f"  Trial {trial}/{num_trials}")
            mht = self.run_single_walk(reset_prob, channel_prob, max_steps, channel_name)
            mht_values.append(mht)
        mht_mean = np.mean(mht_values)
        mht_std = np.std(mht_values)
        print(f"  MHT = {mht_mean:.2f} ± {mht_std:.2f}")
        return mht_mean
    
    def benchmark_channels(self, reset_probs: np.ndarray = np.linspace(0, 0.05, 11),
                          channel_probs: np.ndarray = np.array([0.0, 0.01, 0.02, 0.05]),
                          num_trials: int = 200) -> Dict:
        results = {}
        for channel_name in self.channel_methods.keys():
            print(f"\n{'='*50}")
            print(f"Testing {channel_name.upper()} channel")
            print(f"{'='*50}")
            channel_results = {}
            for q in channel_probs:
                print(f"\nChannel probability q = {q:.3f}")
                mht_values = []
                for r in reset_probs:
                    print(f"  Reset prob r = {r:.3f}")
                    mht = self.compute_mht(r, q, num_trials, channel_name=channel_name)
                    mht_values.append(mht)
                channel_results[f'q_{q:.3f}'] = {
                    'reset_probs': reset_probs,
                    'mht_values': np.array(mht_values),
                    'channel_prob': q
                }
            results[channel_name] = channel_results
        return results
    
    def plot_channel_comparison(self, results: Dict, save_plots: bool = True):
        n_channels = len(results)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        for idx, (channel_name, channel_data) in enumerate(results.items()):
            ax = axes[idx]
            for i, (q_key, data) in enumerate(channel_data.items()):
                q_val = data['channel_prob']
                color = colors[i % len(colors)]
                ax.plot(data['reset_probs'], data['mht_values'], 'o-', color=color, 
                       linewidth=2, label=f'q={q_val:.3f}', alpha=0.8)
                if q_val >= 0:
                    min_idx = np.argmin(data['mht_values'])
                    if 0 < min_idx < len(data['reset_probs']) - 1:
                        ax.axvline(data['reset_probs'][min_idx], color=color, linestyle='--', alpha=0.5)
            ax.set_xlabel('Reset Probability p')
            ax.set_ylabel('Mean Hitting Time')
            ax.set_title(f'{channel_name.title()} Channel')
            ax.legend()
            ax.grid(True, alpha=0.3)
        for idx in range(n_channels, len(axes)):
            fig.delaxes(axes[idx])
        plt.suptitle(f'Quantum Walk MHT with Noise Channels (d={self.d})', fontsize=16)
        plt.tight_layout()
        if save_plots:
            os.makedirs('data/results', exist_ok=True)
            plt.savefig('data/results/kraus_channel_comparison.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def analyze_channel_effects(self, results: Dict) -> Dict:
        analysis = {}
        for channel_name, channel_data in results.items():
            channel_analysis = {}
            for q_key, data in channel_data.items():
                q_val = data['channel_prob']
                mht_vals = data['mht_values']
                reset_probs = data['reset_probs']
                min_idx = np.argmin(mht_vals)
                optimal_r = reset_probs[min_idx] if min_idx > 0 else 0
                min_mht = mht_vals[min_idx]
                no_reset_mht = mht_vals[0]
                improvement = (no_reset_mht - min_mht) / no_reset_mht * 100
                channel_analysis[q_key] = {
                    'optimal_reset_prob': optimal_r,
                    'min_mht': min_mht,
                    'no_reset_mht': no_reset_mht,
                    'improvement_percent': improvement,
                    'channel_prob': q_val
                }
            analysis[channel_name] = channel_analysis
        return analysis
if __name__ == "__main__":
    print("="*60)
    print("QUANTUM WALK WITH KRAUS EVOLUTION AND QUANTUM CHANNELS")
    print("="*60)
    d = 12
    x0 = d // 2
    qwalk = KrausQuantumWalk(d=d, x0=x0, coin_angle=np.pi/4)
    print(f"Quantum walk: d={d}, x0={x0}, absorbing at {qwalk.absorbing_sites}")
    print("\n1. Testing single configuration...")
    print("Verifying norm preservation...")
    qwalk_test = KrausQuantumWalk(d=4, x0=2, coin_angle=np.pi/4)
    rho = qwalk_test.initial_density_matrix()
    print(f"Initial trace: {np.real(np.trace(rho)):.6f}")
    for i in range(5):
        rho, absorbed = qwalk_test.kraus_evolution_step(rho, 0.1, 0.05, 'depolarizing')
        print(f"Step {i+1} trace: {np.real(np.trace(rho)):.6f}, absorbed: {absorbed:.6f}")
    print("\nRunning MHT calculation...")
    mht = qwalk.compute_mht(reset_prob=0.02, channel_prob=0.01, num_trials=100, channel_name='depolarizing')
    print(f"MHT = {mht:.2f}")
    print("\n2. Running full channel benchmark...")
    results = qwalk.benchmark_channels(reset_probs=np.linspace(0, 0.15, 9),
                                      channel_probs=np.array([0.0,0.05, 0.1, 0.2, 0.5, 1]),
                                      num_trials=1000)
    print("\n3. Plotting results...")
    qwalk.plot_channel_comparison(results)
    print("\n4. Analyzing channel effects...")
    analysis = qwalk.analyze_channel_effects(results)
    print("\n" + "="*60)
    print("CHANNEL EFFECTS SUMMARY")
    print("="*60)
    for channel_name, channel_analysis in analysis.items():
        print(f"\n{channel_name.upper()} CHANNEL:")
        for q_key, stats in channel_analysis.items():
            q_val = stats['channel_prob']
            if q_val > 0:
                print(f"  q={q_val:.3f}: optimal r={stats['optimal_reset_prob']:.3f}, "
                      f"improvement={stats['improvement_percent']:.1f}%")
    print("\n" + "="*60)
    print("Analysis complete! Results saved to data/results/")