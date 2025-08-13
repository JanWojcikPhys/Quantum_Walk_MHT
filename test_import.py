"""Test that all modules can be imported"""
try:
    import classical
    import quantum
    import benchmarks
    import visualization
    print("✓ All modules found")
except ImportError as e:
    print(f"✗ Import error: {e}")
