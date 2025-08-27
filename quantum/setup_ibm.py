"""
Setup script for IBM Quantum authentication and backend configuration.
"""

from qiskit_ibm_runtime import QiskitRuntimeService
import os

def setup_ibm_account():
    """
    Interactive setup for IBM Quantum account.
    """
    print("IBM Quantum Account Setup")
    print("="*40)
    print()
    print("To use IBM Quantum backends, you need:")
    print("1. An IBM Quantum account (https://quantum.ibm.com/)")
    print("2. Your API token from your IBM Quantum dashboard")
    print()
    
    # Check if account already exists
    try:
        service = QiskitRuntimeService()
        print("✓ Found existing IBM Quantum credentials")
        print("Current account details:")
        print(f"  Channel: {service.channel}")
        
        # List available backends
        backends = service.backends()
        print(f"  Available backends: {len(backends)}")
        for backend in backends[:5]:  # Show first 5
            print(f"    - {backend.name} (status: {backend.status().operational})")
        if len(backends) > 5:
            print(f"    ... and {len(backends) - 5} more")
        
        return True
        
    except Exception as e:
        print("No existing IBM Quantum credentials found")
        print(f"Error: {e}")
        print()
        
        # Prompt for token
        token = input("Enter your IBM Quantum API token: ").strip()
        
        if not token:
            print("No token provided. Exiting...")
            return False
        
        try:
            # Save account
            QiskitRuntimeService.save_account(
                channel="ibm_quantum",
                token=token,
                overwrite=True
            )
            
            # Test connection
            service = QiskitRuntimeService()
            backends = service.backends()
            
            print("✓ Successfully saved IBM Quantum credentials!")
            print(f"✓ Found {len(backends)} available backends")
            
            return True
            
        except Exception as e:
            print(f"✗ Error saving credentials: {e}")
            return False

def list_backends():
    """
    List all available IBM Quantum backends.
    """
    try:
        service = QiskitRuntimeService()
        backends = service.backends()
        
        print(f"\nAvailable IBM Quantum Backends ({len(backends)} total):")
        print("-" * 60)
        
        for backend in backends:
            status = backend.status()
            config = backend.configuration()
            
            print(f"Name: {backend.name}")
            print(f"  Status: {'✓ Operational' if status.operational else '✗ Down'}")
            print(f"  Queue: {status.pending_jobs} jobs")
            print(f"  Qubits: {config.n_qubits}")
            
            if hasattr(config, 'quantum_volume'):
                print(f"  Quantum Volume: {config.quantum_volume}")
            
            print()
            
    except Exception as e:
        print(f"Error listing backends: {e}")

def test_backend_connection(backend_name: str = 'ibm_brisbane'):
    """
    Test connection to a specific backend.
    """
    try:
        service = QiskitRuntimeService()
        backend = service.backend(backend_name)
        
        print(f"\nTesting connection to {backend_name}...")
        print("-" * 40)
        
        status = backend.status()
        config = backend.configuration()
        
        print(f"✓ Connection successful!")
        print(f"Backend: {backend.name}")
        print(f"Status: {'Operational' if status.operational else 'Down'}")
        print(f"Pending jobs: {status.pending_jobs}")
        print(f"Qubits: {config.n_qubits}")
        
        if hasattr(config, 'max_shots'):
            print(f"Max shots: {config.max_shots}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error connecting to {backend_name}: {e}")
        return False

def main():
    """
    Main setup function.
    """
    print("IBM Quantum Setup and Configuration")
    print("=" * 50)
    
    # Setup account
    if setup_ibm_account():
        print("\n" + "=" * 50)
        
        # List backends
        list_backends()
        
        # Test connection to default backend
        test_backend_connection('ibm_brisbane')
        
        print("\n" + "=" * 50)
        print("Setup complete! You can now run quantum walks on IBM hardware.")
        print("Use the qiskit_ibm.py script to run your simulations.")
        
    else:
        print("Setup failed. Please check your IBM Quantum credentials.")

if __name__ == "__main__":
    main()