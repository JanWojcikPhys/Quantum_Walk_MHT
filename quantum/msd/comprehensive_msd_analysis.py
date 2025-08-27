"""
Comprehensive MSD(t) Analysis for Quantum Walk with All 6 Kraus Noise Models
This file simulates quantum walks with all 6 noise models and generates detailed MSD(t) plots
comparing different noise levels for each model.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Tuple
import os
from scipy.linalg import sqrtm
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class QuantumChannels:
    """Kraus operator implementations for all 6 noise models."""
    
    @staticmethod
    def get_depolarizing_kraus(p: float = 0.25):
        """Depolarizing channel Kraus operators."""
        K0 = np.sqrt(1 - 3*p/4) * np.eye(2)
        K1 = np.sqrt(p/4) * np.array([[0, 1], [1, 0]])  # σ_x
        K2 = np.sqrt(p/4) * np.array([[0, -1j], [1j, 0]])  # σ_y
        K3 = np.sqrt(p/4) * np.array([[1, 0], [0, -1]])  # σ_z
        return [K0, K1, K2, K3]
    
    @staticmethod
    def get_amplitude_damping_kraus(p: float = 0.5):
        """Amplitude damping channel Kraus operators."""
        K0 = np.array([[1, 0], [0, np.sqrt(1-p)]])
        K1 = np.array([[0, np.sqrt(p)], [0, 0]])
        return [K0, K1]
    
    @staticmethod
    def get_phase_damping_kraus(p: float = 0.5):
        """Phase damping (dephasing) channel Kraus operators."""
        K0 = np.array([[1, 0], [0, np.sqrt(1-p)]])
        K1 = np.array([[0, 0], [0, np.sqrt(p)]])
        return [K0, K1]
    
    @staticmethod
    def get_bit_flip_kraus(p: float = 0.25):
        """Bit flip channel Kraus operators."""
        K0 = np.sqrt(1-p) * np.eye(2)
        K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]])  # σ_x
        return [K0, K1]
    
    @staticmethod
    def get_phase_flip_kraus(p: float = 0.25):
        """Phase flip channel Kraus operators."""
        K0 = np.sqrt(1-p) * np.eye(2)
        K1 = np.sqrt(p) * np.array([[1, 0], [0, -1]])  # σ_z
        return [K0, K1]
    
    @staticmethod
    def get_hadamard_kraus(p: float = 1.0):
        """Hadamard channel Kraus operators."""
        if p == 0:
            return [np.eye(2)]
        H = (1/np.sqrt(2)) * np.array([[1, 1], [1, -1]])
        K0 = np.sqrt(1-p) * np.eye(2)
        K1 = np.sqrt(p) * H
        return [K0, K1]


class ComprehensiveMSDAnalysis:
    """Comprehensive MSD analysis for quantum walks with 6 Kraus noise models."""
    
    def __init__(self, d: int, x0: int, coin_angle: float = np.pi/4):
        """
        Initialize the quantum walk system.
        
        Args:
            d: System size (number of positions)
            x0: Initial position
            coin_angle: Coin operator angle
        """
        self.d = d
        self.x0 = x0
        self.coin_angle = coin_angle
        
        # Build operators
        self._build_operators()
        
        # Define noise models
        self.noise_models = {
            'depolarizing': {
                'name': 'Depolarizing',
                'kraus_func': QuantumChannels.get_depolarizing_kraus,
                'color': 'red'
            },
            'amplitude_damping': {
                'name': 'Amplitude Damping', 
                'kraus_func': QuantumChannels.get_amplitude_damping_kraus,
                'color': 'blue'
            },
            'phase_damping': {
                'name': 'Phase Damping',
                'kraus_func': QuantumChannels.get_phase_damping_kraus,
                'color': 'green'
            },
            'bit_flip': {
                'name': 'Bit Flip',
                'kraus_func': QuantumChannels.get_bit_flip_kraus,
                'color': 'orange'
            },
            'phase_flip': {
                'name': 'Phase Flip',
                'kraus_func': QuantumChannels.get_phase_flip_kraus,
                'color': 'purple'
            },
            'hadamard': {
                'name': 'Hadamard',
                'kraus_func': QuantumChannels.get_hadamard_kraus,
                'color': 'brown'
            }
        }
        
    def _build_operators(self):
        """Build quantum walk operators."""
        # Coin operator
        theta = self.coin_angle
        self.coin_op = np.array([
            [np.cos(theta), np.sin(theta)],
            [-np.sin(theta), np.cos(theta)]
        ], dtype=complex)
        
        # Evolution operator: apply coin then shift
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
        
    def initial_density_matrix(self) -> np.ndarray:
        """Create initial density matrix at position x0 with coin state |0⟩."""
        psi = np.zeros(2 * self.d, dtype=complex)
        psi[2*self.x0] = 1  # |x0, 0⟩ state (right-moving)
        psi = psi / np.linalg.norm(psi)
        return np.outer(psi, psi.conj())
    
    def apply_kraus_channel(self, rho: np.ndarray, kraus_ops: List[np.ndarray]) -> np.ndarray:
        """Apply Kraus channel to density matrix."""
        # Extend Kraus operators to full system
        full_kraus_ops = []
        for K_coin in kraus_ops:
            K_full = np.zeros((2*self.d, 2*self.d), dtype=complex)
            for x in range(self.d):
                idx = 2*x
                K_full[idx:idx+2, idx:idx+2] = K_coin
            full_kraus_ops.append(K_full)
        
        # Apply channel: ρ → Σ_i K_i ρ K_i†
        result = np.zeros_like(rho)
        for K in full_kraus_ops:
            result += K @ rho @ K.conj().T
        
        return result
    
    def get_position_distribution(self, rho: np.ndarray) -> np.ndarray:
        """Extract position probability distribution from density matrix."""
        prob_dist = np.zeros(self.d)
        for x in range(self.d):
            # Sum probabilities for both coin states at position x
            prob_dist[x] = rho[2*x, 2*x].real + rho[2*x + 1, 2*x + 1].real
        return prob_dist
    
    def compute_msd(self, prob_dist: np.ndarray) -> float:
        """Compute Mean Square Displacement from probability distribution."""
        # Handle cyclic boundary conditions: map positions to [-d/2, d/2)
        msd= 0.0
        for x in range(self.d):
            msd += (x - self.x0)**2 * prob_dist[x]
        return msd
    
    def run_msd_evolution(self, noise_model: str, noise_level: float, 
                         t_max: int = 200, num_trials: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run MSD evolution for given noise model and level.
        
        Args:
            noise_model: Name of noise model
            noise_level: Noise strength (0 = no noise)
            t_max: Maximum time steps
            num_trials: Number of trials to average
            
        Returns:
            (time_array, msd_array): Time steps and corresponding MSD values
        """
        kraus_func = self.noise_models[noise_model]['kraus_func']
        msd_trials = []
        
            
        rho = self.initial_density_matrix()
        msd_values = []
        
        for t in range(t_max):
            # Get position distribution and compute MSD
            prob_dist = self.get_position_distribution(rho)
            msd = self.compute_msd(prob_dist)
            msd_values.append(msd)
            
            # Apply unitary evolution
            rho = self.evolution_op @ rho @ self.evolution_op.conj().T
            
            # Apply noise channel with probability
            if noise_level > 0:
                kraus_ops = kraus_func(noise_level)
                rho = self.apply_kraus_channel(rho, kraus_ops)
            
            # Renormalize
            trace = np.trace(rho).real
            if trace > 1e-12:
                rho = rho / trace
        
        msd_trials.append(msd_values)
        
        # Average over trials
        msd_trials = np.array(msd_trials)
        msd_mean = np.mean(msd_trials, axis=0)
        time_array = np.arange(t_max)
        
        return time_array, msd_mean
    
    def run_comprehensive_analysis(self, noise_levels: List[float], 
                                  t_max: int = 200, num_trials: int = 50) -> Dict:
        """
        Run comprehensive MSD analysis for all noise models and levels.
        
        Args:
            noise_levels: List of noise levels to test
            t_max: Maximum time steps
            num_trials: Number of trials per configuration
            
        Returns:
            Dictionary with results for each model and noise level
        """
        results = {}
        
        print(f"Running comprehensive MSD analysis...")
        print(f"System: d={self.d}, x0={self.x0}, coin_angle={self.coin_angle:.3f}")
        print(f"Noise levels: {noise_levels}")
        print(f"Time steps: {t_max}, Trials per config: {num_trials}")
        print("="*60)
        
        for model_name, model_info in self.noise_models.items():
            print(f"\nProcessing {model_info['name']} noise...")
            
            results[model_name] = {
                'name': model_info['name'],
                'color': model_info['color'],
                'data': {}
            }
            
            for noise_level in noise_levels:
                print(f"  Noise level: {noise_level:.3f}")
                
                time_array, msd_values = self.run_msd_evolution(
                    model_name, noise_level, t_max, num_trials
                )
                
                results[model_name]['data'][noise_level] = {
                    'time': time_array,
                    'msd': msd_values,
                    'final_msd': msd_values[-1]
                }
        
        print("\n" + "="*60)
        print("Analysis complete!")
        
        return results
    
    def plot_msd_comparison(self, results: Dict, noise_levels: List[float], 
                           save_path: str = None):
        """
        Create comprehensive MSD comparison plots.
        
        Args:
            results: Results from run_comprehensive_analysis
            noise_levels: Noise levels used in analysis
            save_path: Path to save the plot
        """
        # Create figure with 2x3 subplots for 6 noise models
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        axes = axes.flatten()
        
        # Color map for different noise levels
        colors = plt.cm.viridis(np.linspace(0, 1, len(noise_levels)))
        
        for idx, (model_name, model_data) in enumerate(results.items()):
            ax = axes[idx]
            
            # Plot MSD curves for each noise level
            for i, noise_level in enumerate(noise_levels):
                data = model_data['data'][noise_level]
                time_array = data['time']
                msd_values = data['msd']
                
                label = f'γ = {noise_level:.3f}' if noise_level > 0 else 'No noise'
                ax.plot(time_array, msd_values, color=colors[i], 
                       linewidth=2.5, label=label, alpha=0.8)
            
            ax.set_xlabel('Time t', fontsize=12)
            ax.set_ylabel('MSD(t)', fontsize=12)
            ax.set_title(f'{model_data["name"]} Channel', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.4)
            ax.legend(fontsize=10, loc='upper left')
            
            
        
        plt.suptitle(f'MSD(t) for Quantum Walk with Different Noise Models\n' +
                    f'System: d={self.d}, x₀={self.x0}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to: {save_path}")
        
        plt.show()
    
    def plot_noise_level_comparison(self, results: Dict, noise_levels: List[float],
                                   save_path: str = None):
        """
        Plot MSD at fixed time vs noise level for each model.
        
        Args:
            results: Results from analysis
            noise_levels: Noise levels used
            save_path: Path to save plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Fixed time points to analyze
        t_fixed = [50, 100, 150]
        
        for model_name, model_data in results.items():
            model_color = model_data['color']
            
            for t_val in t_fixed:
                msd_at_t = []
                for noise_level in noise_levels:
                    data = model_data['data'][noise_level]
                    if len(data['msd']) > t_val:
                        msd_at_t.append(data['msd'][t_val])
                    else:
                        msd_at_t.append(data['msd'][-1])
                
                alpha_val = 0.4 + 0.2 * (t_val / 150)  # Vary transparency
                ax1.plot(noise_levels, msd_at_t, 'o-', color=model_color,
                        alpha=alpha_val, linewidth=2, 
                        label=f'{model_data["name"]} (t={t_val})')
        
        ax1.set_xlabel('Noise Level γ', fontsize=12)
        ax1.set_ylabel('MSD(t)', fontsize=12)
        ax1.set_title('MSD vs Noise Level at Fixed Times', fontsize=14)
        ax1.grid(True, alpha=0.4)
        ax1.legend(fontsize=9)
        
        # Plot final MSD vs noise level
        for model_name, model_data in results.items():
            model_color = model_data['color']
            final_msds = [model_data['data'][nl]['final_msd'] for nl in noise_levels]
            
            ax2.plot(noise_levels, final_msds, 'o-', color=model_color,
                    linewidth=2.5, markersize=8, label=model_data['name'])
        
        ax2.set_xlabel('Noise Level γ', fontsize=12)
        ax2.set_ylabel('Final MSD', fontsize=12)
        ax2.set_title('Final MSD vs Noise Level', fontsize=14)
        ax2.grid(True, alpha=0.4)
        ax2.legend(fontsize=11)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Noise comparison plot saved to: {save_path}")
        
        plt.show()
    
    def generate_summary_table(self, results: Dict, noise_levels: List[float]) -> str:
        """Generate a summary table of results."""
        summary = "\n" + "="*80 + "\n"
        summary += "MSD ANALYSIS SUMMARY\n"
        summary += "="*80 + "\n"
        
        summary += f"System Parameters: d={self.d}, x0={self.x0}, coin_angle={self.coin_angle:.3f}\n"
        summary += f"Noise levels tested: {noise_levels}\n\n"
        
        for model_name, model_data in results.items():
            summary += f"{model_data['name'].upper()} NOISE:\n"
            summary += "-" * 40 + "\n"
            
            for noise_level in noise_levels:
                data = model_data['data'][noise_level]
                final_msd = data['final_msd']
                summary += f"  γ = {noise_level:.3f}: Final MSD = {final_msd:.2f}\n"
            
            # Compute noise effect
            no_noise_msd = model_data['data'][0]['final_msd']
            max_noise_msd = model_data['data'][noise_levels[-1]]['final_msd']
            reduction_pct = (1 - max_noise_msd/no_noise_msd) * 100
            
            summary += f"  Max reduction: {reduction_pct:.1f}% (at γ = {noise_levels[-1]:.3f})\n\n"
        
        summary += "="*80 + "\n"
        
        return summary


def main():
    """Main execution function."""
    print("Comprehensive MSD Analysis for Quantum Walk with 6 Kraus Noise Models")
    print("="*70)
    
    # System parameters
    d = 16              # System size
    x0 = d // 2        # Initial position (center)
    coin_angle = np.pi/4  # Hadamard-like coin
    
    # Noise levels to test
    noise_levels = [0.0,0.05, 0.1, 0.2, 0.5, 1]
    
    # Simulation parameters
    t_max = 8        # Time steps
    num_trials = 1    # Trials per configuration
    
    # Create analyzer
    analyzer = ComprehensiveMSDAnalysis(d=d, x0=x0, coin_angle=coin_angle)
    
    # Run comprehensive analysis
    results = analyzer.run_comprehensive_analysis(
        noise_levels=noise_levels,
        t_max=t_max,
        num_trials=num_trials
    )
    
    # Create output directory
    os.makedirs('data/msd_results', exist_ok=True)
    
    # Generate plots
    print("\nGenerating plots...")
    
    # Main MSD comparison plot
    analyzer.plot_msd_comparison(
        results, noise_levels,
        save_path='data/msd_results/comprehensive_msd_comparison.png'
    )
    
    # Noise level comparison plot
    analyzer.plot_noise_level_comparison(
        results, noise_levels,
        save_path='data/msd_results/noise_level_comparison.png'
    )
    
    # Generate and print summary
    summary = analyzer.generate_summary_table(results, noise_levels)
    print(summary)
    
    # Save summary to file
    with open('data/msd_results/analysis_summary.txt', 'w') as f:
        f.write(summary)
    
    print("Analysis complete! Results saved in data/msd_results/")
    print("Files generated:")
    print("- comprehensive_msd_comparison.png: Main MSD plots")
    print("- noise_level_comparison.png: Noise level analysis")
    print("- analysis_summary.txt: Numerical summary")


if __name__ == "__main__":
    main()