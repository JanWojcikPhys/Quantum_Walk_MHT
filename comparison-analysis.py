"""
Complete Analysis Script for Quantum Walk Benchmarking
Compares classical and quantum walks with stochastic resetting
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
import pandas as pd
import os


def analyze_paper_results(d: int = 12, x0: int = 6):
    """
    Reproduce key results from the paper.
    Paper uses d=12, starting from center (x0=6).
    """
    from classical.classical_walk import ClassicalWalk
    from quantum.quantum_walk import QuantumWalk
    
    # Setup walks
    classical = ClassicalWalk(d=d, x0=x0, absorbing_sites=[0])
    quantum = QuantumWalk(d=d, x0=x0, coin_angle=np.pi/4, absorbing_sites=[0])
    
    # Reset probability range (matching paper)
    reset_probs = np.linspace(0, 0.1, 50)
    
    print(f"Analyzing walks on cycle with d={d}, starting from x0={x0}")
    print("Computing classical MHT curve...")
    mht_classical = classical.compute_mht_curve(reset_probs, num_trials=1000)
    
    print("Computing quantum MHT curve...")
    mht_quantum = quantum.compute_mht_curve(reset_probs, num_trials=1000)
    
    # Find optimal reset rate for quantum walk
    min_idx = np.argmin(mht_quantum)
    r_optimal = reset_probs[min_idx]
    mht_optimal = mht_quantum[min_idx]
    
    # Plot comparison
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(reset_probs, mht_classical, 'b-', linewidth=2, label='Classical')
    plt.plot(reset_probs, mht_quantum, 'r-', linewidth=2, label='Quantum')
    plt.axvline(r_optimal, color='g', linestyle='--', alpha=0.5, 
               label=f'Optimal r={r_optimal:.3f}')
    plt.xlabel('Reset Probability r')
    plt.ylabel('Mean Hitting Time τ')
    plt.title(f'MHT vs Reset Probability (d={d}, x0={x0})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Zoom in on the interesting region
    plt.subplot(1, 2, 2)
    mask = reset_probs <= 0.06
    plt.plot(reset_probs[mask], mht_classical[mask], 'b-', linewidth=2, label='Classical')
    plt.plot(reset_probs[mask], mht_quantum[mask], 'r-', linewidth=2, label='Quantum')
    plt.axvline(r_optimal, color='g', linestyle='--', alpha=0.5,
               label=f'r₀={r_optimal:.3f}')
    plt.xlabel('Reset Probability r')
    plt.ylabel('Mean Hitting Time τ')
    plt.title('Zoomed View (r ≤ 0.06)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs('data/results', exist_ok=True)
    plt.savefig('data/results/paper_reproduction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Save the data
    np.savez('data/results/paper_reproduction_data.npz',
             reset_probs=reset_probs,
             mht_classical=mht_classical,
             mht_quantum=mht_quantum,
             d=d, x0=x0,
             r_optimal=r_optimal)
    
    print(f"\nResults:")
    print(f"Optimal reset rate for quantum walk: r₀ = {r_optimal:.4f}")
    print(f"MHT at optimal rate: τ(r₀) = {mht_optimal:.2f}")
    print(f"MHT without reset: τ(0) = {mht_quantum[0]:.2f}")
    print(f"Improvement: {(1 - mht_optimal/mht_quantum[0])*100:.1f}%")
    
    return reset_probs, mht_classical, mht_quantum


def benchmark_on_small_cycles():
    """
    Run benchmarks on small cycles suitable for quantum computers.
    Uses d=4 (2 qubits) and d=8 (3 qubits).
    """
    from classical.classical_walk import ClassicalWalk
    from quantum.quantum_walk import QuantumWalk
    
    cycles = [4, 8]
    results = {}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, d in enumerate(cycles):
        x0 = d // 2
        
        # Setup walks
        classical = ClassicalWalk(d=d, x0=x0, absorbing_sites=[0])
        quantum = QuantumWalk(d=d, x0=x0, coin_angle=np.pi/4, absorbing_sites=[0])
        
        # Wider range for smaller cycles
        reset_probs = np.linspace(0, 0.3, 40)
        
        print(f"\nBenchmarking d={d} cycle...")
        mht_classical = classical.compute_mht_curve(reset_probs, num_trials=500)
        mht_quantum = quantum.compute_mht_curve(reset_probs, num_trials=500)
        
        results[d] = {
            'reset_probs': reset_probs,
            'classical': mht_classical,
            'quantum': mht_quantum
        }
        
        # Find optimal point
        min_idx = np.argmin(mht_quantum)
        r_opt = reset_probs[min_idx] if min_idx > 0 else 0
        
        # Plot
        ax = axes[idx]
        ax.plot(reset_probs, mht_classical, 'b-', linewidth=2, label='Classical')
        ax.plot(reset_probs, mht_quantum, 'r-', linewidth=2, label='Quantum')
        
        if r_opt > 0:
            ax.axvline(r_opt, color='g', linestyle='--', alpha=0.5,
                      label=f'r₀={r_opt:.3f}')
            ax.plot(r_opt, mht_quantum[min_idx], 'go', markersize=8)
        
        ax.set_xlabel('Reset Probability r')
        ax.set_ylabel('Mean Hitting Time τ')
        ax.set_title(f'd={d} cycle (x₀={x0})')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Quantum Walk Benchmarks on Small Cycles', fontsize=14)
    plt.tight_layout()
    os.makedirs('data/results', exist_ok=True)
    plt.savefig('data/results/small_cycle_benchmarks.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Save results for each cycle size
    for d in results:
        np.savez(f'data/results/cycle_d{d}_benchmark.npz',
                 **results[d], d=d, x0=d//2)
    
    return results


def analyze_noise_effects(d: int = 8):
    """
    Analyze how noise affects the quantum advantage.
    Simulates different noise levels to show transition from quantum to classical.
    """
    from classical.classical_walk import ClassicalWalk
    from quantum.quantum_walk import QuantumWalk
    
    x0 = d // 2
    reset_probs = np.linspace(0, 0.2, 30)
    
    # Get ideal curves
    classical = ClassicalWalk(d=d, x0=x0)
    quantum = QuantumWalk(d=d, x0=x0)
    
    mht_classical = classical.compute_mht_curve(reset_probs, num_trials=500)
    mht_quantum = quantum.compute_mht_curve(reset_probs, num_trials=500)
    
    # Simulate noise effects (interpolation for visualization)
    noise_levels = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]
    
    plt.figure(figsize=(12, 8))
    
    # Plot ideal curves
    plt.plot(reset_probs, mht_classical, 'b-', linewidth=2.5, 
            label='Classical', zorder=10)
    plt.plot(reset_probs, mht_quantum, 'r-', linewidth=2.5, 
            label='Quantum (ideal)', zorder=10)
    
    # Plot noisy curves (interpolated)
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(noise_levels)-2))
    
    for i, noise in enumerate(noise_levels[1:-1]):
        # Interpolate between quantum and classical
        mht_noisy = (1 - noise) * mht_quantum + noise * mht_classical
        plt.plot(reset_probs, mht_noisy, '--', linewidth=1.5,
                color=colors[i], label=f'Noise={noise:.1f}', alpha=0.8)
    
    plt.xlabel('Reset Probability r', fontsize=12)
    plt.ylabel('Mean Hitting Time τ', fontsize=12)
    plt.title(f'Noise-Induced Transition from Quantum to Classical (d={d})', fontsize=14)
    plt.legend(loc='best', ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs('data/results', exist_ok=True)
    plt.savefig('data/results/noise_transition.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Quantify quantum advantage
    quantum_advantage = []
    for noise in noise_levels:
        mht_noisy = (1 - noise) * mht_quantum + noise * mht_classical
        min_idx = np.argmin(mht_noisy)
        
        if min_idx > 0 and min_idx < len(reset_probs) - 1:
            advantage = (mht_noisy[0] - mht_noisy[min_idx]) / mht_noisy[0]
        else:
            advantage = 0
            
        quantum_advantage.append(advantage)
    
    # Plot quantum advantage vs noise
    plt.figure(figsize=(8, 6))
    plt.plot(noise_levels, np.array(quantum_advantage) * 100, 'ko-', 
            linewidth=2, markersize=8)
    plt.xlabel('Noise Level', fontsize=12)
    plt.ylabel('Quantum Advantage (%)', fontsize=12)
    plt.title('Loss of Quantum Advantage with Noise', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs('data/results', exist_ok=True)
    plt.savefig('data/results/quantum_advantage_vs_noise.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Save noise analysis data
    np.savez('data/results/noise_analysis.npz',
             noise_levels=noise_levels,
             quantum_advantage=quantum_advantage,
             reset_probs=reset_probs,
             d=d)
    
    return noise_levels, quantum_advantage


def create_summary_table(results: Dict):
    """
    Create a summary table of key metrics.
    """
    data = []
    
    for d in results:
        r_probs = results[d]['reset_probs']
        mht_c = results[d]['classical']
        mht_q = results[d]['quantum']
        
        # Find optimal reset rate for quantum
        min_idx = np.argmin(mht_q)
        r_opt = r_probs[min_idx] if min_idx > 0 else 0
        
        # Calculate metrics
        mht_no_reset_c = mht_c[0]
        mht_no_reset_q = mht_q[0]
        mht_optimal_q = mht_q[min_idx]
        
        improvement = (1 - mht_optimal_q/mht_no_reset_q) * 100 if r_opt > 0 else 0
        
        data.append({
            'Cycle Size (d)': d,
            'Starting Position (x₀)': d//2,
            'Classical MHT (r=0)': f'{mht_no_reset_c:.1f}',
            'Quantum MHT (r=0)': f'{mht_no_reset_q:.1f}',
            'Optimal r': f'{r_opt:.3f}',
            'Quantum MHT (r=r₀)': f'{mht_optimal_q:.1f}',
            'Improvement (%)': f'{improvement:.1f}'
        })
    
    df = pd.DataFrame(data)
    print("\n" + "="*60)
    print("SUMMARY TABLE")
    print("="*60)
    print(df.to_string(index=False))
    print("="*60)
    
    return df


# Main execution
if __name__ == "__main__":
    np.random.seed(51)

    print("="*60)
    print("QUANTUM WALK BENCHMARKING ANALYSIS")
    print("="*60)
    
    # 1. Reproduce paper results
    print("\n1. REPRODUCING PAPER RESULTS (d=13)")
    print("-"*40)
    paper_results = analyze_paper_results(d=12, x0=6)
    
    # 2. Benchmark on small cycles
    print("\n2. BENCHMARKING SMALL CYCLES (QUANTUM COMPUTER READY)")
    print("-"*40)
    small_cycle_results = benchmark_on_small_cycles()
    
    # 3. Analyze noise effects
    print("\n3. ANALYZING NOISE EFFECTS")
    print("-"*40)
    noise_analysis = analyze_noise_effects(d=8)
    
    # 4. Create summary
    print("\n4. SUMMARY")
    summary = create_summary_table(small_cycle_results)
    
    # Save all results
    print("\nSaving all results to 'data/results/benchmark_analysis.npz'...")
    os.makedirs('data/results', exist_ok=True)
    np.savez('data/results/benchmark_analysis.npz',
             paper_results=paper_results,
             small_cycles=small_cycle_results,
             noise_analysis=noise_analysis)
    
    print("\nAnalysis complete! Check the data/results/ folder for all outputs.")