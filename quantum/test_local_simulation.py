"""
Test script to verify the quantum walk implementation works locally before trying IBM hardware.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from qiskit_ibm import QuantumWalkMHTCircuitIBM
import numpy as np

def test_local_simulation():
    """
    Test the quantum walk implementation on local simulator.
    """
    print("Testing Quantum Walk Implementation (Local Simulator)")
    print("=" * 60)
    
    # Initialize with minimal qubits for testing
    qwalk = QuantumWalkMHTCircuitIBM(n_position_qubits=2)
    
    print(f"Quantum walk initialized:")
    print(f"  Positions: {qwalk.d}")
    print(f"  Starting position: {qwalk.x0}")
    print(f"  Absorbing position: {qwalk.absorbing_position}")
    print()
    
    # Test circuit creation
    print("Testing circuit creation...")
    circuit = qwalk.create_simplified_mht_circuit(max_steps=5)
    print(f"✓ Circuit created successfully")
    print(f"  Qubits: {circuit.num_qubits}")
    print(f"  Depth: {circuit.depth()}")
    print(f"  Operations: {circuit.size()}")
    print()
    
    # Test simulation
    print("Testing local simulation...")
    results = qwalk.run_on_simulator(max_steps=8, shots=1024)
    
    if results:
        print("✓ Simulation completed successfully!")
        print(f"  Mean Hitting Time: {results['mean_hitting_time']:.2f} ± {results['std_hitting_time']:.2f}")
        print(f"  Backend: {results['backend_name']}")
        print(f"  Shots: {results['shots']}")
        
        # Show some statistics
        hitting_times = results['hitting_times']
        print(f"  Min hitting time: {min(hitting_times)}")
        print(f"  Max hitting time: {max(hitting_times)}")
        print(f"  Median hitting time: {np.median(hitting_times):.2f}")
        
        return True
    else:
        print("✗ Simulation failed!")
        return False

def main():
    """
    Main test function.
    """
    success = test_local_simulation()
    
    print("\n" + "=" * 60)
    if success:
        print("✓ LOCAL SIMULATION TEST PASSED!")
        print()
        print("Next steps to run on IBM Quantum hardware:")
        print("1. Get your IBM Quantum API token from https://quantum.ibm.com/")
        print("2. Run: python3 quantum/setup_ibm.py")
        print("3. Enter your API token when prompted")
        print("4. Run: python3 quantum/qiskit_ibm.py")
        print()
        print("Or manually save your token with:")
        print("from qiskit_ibm_runtime import QiskitRuntimeService")
        print("QiskitRuntimeService.save_account(channel='ibm_quantum', token='YOUR_TOKEN')")
    else:
        print("✗ LOCAL SIMULATION TEST FAILED!")
        print("Please check the quantum walk implementation.")

if __name__ == "__main__":
    main()