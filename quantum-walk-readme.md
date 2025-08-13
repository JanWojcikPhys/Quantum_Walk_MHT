# Quantum Walk Benchmarking on Quantum Computers

## Project Description

This project implements quantum walks with stochastic resetting to benchmark quantum computers. By comparing the mean hitting time (MHT) curves between ideal quantum walks and those run on noisy quantum computers, we can quantify the decoherence and noise levels of quantum hardware.

## Background

Based on the paper "Discrete-time walk on one-dimensional lattice under stochastic resetting: Advantage of quantum over classical scenario" by Chełminiak, Wójcik, and Wójcik (2025).

## Repository Structure

```
quantum-walk-benchmark/
├── README.md
├── requirements.txt
├── classical/
│   ├── classical_walk.py       # Classical random walk implementation
│   └── classical_analysis.py   # MHT analysis for classical walks
├── quantum/
│   ├── quantum_walk.py         # Ideal quantum walk simulation
│   ├── quantum_circuit.py      # Qiskit circuit implementation
│   └── quantum_analysis.py     # MHT analysis for quantum walks
├── benchmarks/
│   ├── simulator_benchmark.py  # Noisy simulator benchmarks
│   └── hardware_benchmark.py   # Real quantum hardware benchmarks
├── visualization/
│   ├── plot_mht_curves.py     # Plotting MHT vs reset probability
│   └── noise_analysis.py      # Noise characterization plots
├── data/
│   └── results/               # Experimental results
└── notebooks/
    ├── tutorial.ipynb         # Tutorial notebook
    └── analysis.ipynb         # Data analysis notebook
```

## Installation

```bash
git clone https://github.com/yourusername/quantum-walk-benchmark.git
cd quantum-walk-benchmark
pip install -r requirements.txt
```

## Quick Start

1. **Classical Random Walk Simulation**
```python
from classical.classical_walk import ClassicalWalk

walk = ClassicalWalk(d=8, x0=4)
mht_classical = walk.compute_mht_with_reset(reset_probs=np.linspace(0, 0.1, 50))
```

2. **Quantum Walk Simulation**
```python
from quantum.quantum_walk import QuantumWalk

qwalk = QuantumWalk(d=8, x0=4)
mht_quantum = qwalk.compute_mht_with_reset(reset_probs=np.linspace(0, 0.1, 50))
```

3. **Quantum Circuit Implementation**
```python
from quantum.quantum_circuit import QuantumWalkCircuit

circuit = QuantumWalkCircuit(n_position_qubits=3, coin_angle=np.pi/4)
mht_circuit = circuit.run_with_reset(reset_prob=0.05, shots=1000)
```

## Theory

### Classical Walk
- Random walk on a cycle with absorbing boundary
- Probability 1/2 to move left or right
- MHT increases monotonically with reset probability

### Quantum Walk
- Coherent superposition of position states
- Coin operator: Hadamard-like rotation
- Shows non-monotonic MHT curve with optimal reset rate

### Benchmarking Principle
The shift from quantum to classical MHT curve quantifies decoherence:
- Pure quantum: Non-monotonic curve with minimum
- Pure classical: Monotonic increasing curve
- Noisy quantum: Intermediate behavior

## Results

The benchmark produces:
1. MHT vs reset probability curves
2. Noise parameter estimation
3. Quantum advantage quantification

## References

Chełminiak, P., Wójcik, J., & Wójcik, A. (2025). Discrete-time walk on one-dimensional lattice under stochastic resetting: Advantage of quantum over classical scenario.

## Contact

[Your contact information]

## License

MIT License
