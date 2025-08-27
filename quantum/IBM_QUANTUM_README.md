# Running Quantum Walk on IBM Quantum Hardware

This directory contains scripts to run your quantum walk simulation on IBM Quantum processors.

## Files

- `qiskit_ibm.py` - Main quantum walk implementation with IBM backend support
- `setup_ibm.py` - Interactive setup script for IBM Quantum authentication
- `test_local_simulation.py` - Test script to verify implementation works locally
- `IBM_QUANTUM_README.md` - This file

## Quick Start

### 1. Prerequisites

- IBM Quantum account (free at https://quantum.ibm.com/)
- Python packages already installed:
  - qiskit
  - qiskit-aer
  - qiskit-ibm-runtime
  - qiskit-ibm-provider

### 2. Setup IBM Quantum Account

#### Option A: Using the setup script (recommended)
```bash
python3 quantum/setup_ibm.py
```
Follow the prompts to enter your IBM Quantum API token.

#### Option B: Manual setup
```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(
    channel='ibm_quantum', 
    token='YOUR_API_TOKEN_HERE',
    overwrite=True
)
```

### 3. Get Your API Token

1. Go to https://quantum.ibm.com/
2. Sign in to your account
3. Click on your profile (top right)
4. Go to "Account settings"
5. Copy your API token

### 4. Test Local Simulation First

```bash
python3 quantum/test_local_simulation.py
```

This will verify your quantum walk implementation works correctly before trying IBM hardware.

### 5. Run on IBM Hardware

```bash
python3 quantum/qiskit_ibm.py
```

This will:
- Connect to IBM Quantum backends
- Run your quantum walk simulation on real hardware
- Compare results with local simulation
- Save results to `dataq/results/`

## Configuration Options

### Backend Selection

You can specify different IBM backends:

```python
qwalk.setup_ibm_backend(backend_name='ibm_brisbane')  # Default
# or
qwalk.setup_ibm_backend(backend_name='ibm_kyoto')
# or any other available backend
```

### Circuit Parameters

For real hardware, the circuit is automatically simplified:
- Reduced to 2-3 qubits maximum
- Simplified shift operators
- Fewer quantum walk steps
- Optimized gate decomposition

### Shots and Steps

You can adjust the number of measurements and walk steps:

```python
results = qwalk.run_on_ibm_backend(max_steps=10, shots=1024)
```

## Understanding Results

The simulation returns:
- `mean_hitting_time`: Average time to reach absorbing boundary
- `std_hitting_time`: Standard deviation
- `hitting_times`: List of all measured hitting times
- `counts`: Raw measurement counts
- `job_id`: IBM job identifier for tracking

## Hardware Limitations

Real quantum hardware has limitations compared to simulators:

1. **Limited qubits**: Most backends have 5-127 qubits, but connectivity matters
2. **Gate errors**: ~0.1% error rate per gate
3. **Decoherence**: Quantum states decay over time
4. **Queue wait times**: Popular backends may have queues
5. **Shot limits**: Maximum ~100,000 shots per job

## Troubleshooting

### Common Issues

1. **Authentication errors**
   ```
   AccountNotFoundError: Unable to find account
   ```
   Solution: Run setup script again with correct API token

2. **Backend unavailable**
   ```
   Backend 'ibm_xxx' is not available
   ```
   Solution: Check available backends with `setup_ibm.py`

3. **Circuit too complex**
   ```
   Circuit depth exceeds backend limits
   ```
   Solution: Reduce `max_steps` or `n_position_qubits`

4. **Job timeout**
   ```
   Job timed out
   ```
   Solution: Use fewer shots or try less busy backend

### Getting Help

- Check IBM Quantum documentation: https://docs.quantum.ibm.com/
- Qiskit community: https://github.com/Qiskit/qiskit/discussions
- IBM Quantum Network: https://quantum-network.ibm.com/

## Expected Results

For a 2-qubit quantum walk (4 positions):
- Simulator: Very consistent results, low variance
- Real hardware: Higher variance due to noise, similar mean

The quantum walk should show:
- Starting position: 1 (binary: 01)
- Absorbing position: 3 (binary: 11)  
- Mean hitting time: ~6-10 steps (varies with noise)

## Cost Considerations

IBM Quantum offers:
- **Free tier**: Limited monthly runtime seconds
- **Pay-as-you-go**: Charged per runtime second
- **Premium plans**: For heavy usage

Monitor your usage in the IBM Quantum dashboard.