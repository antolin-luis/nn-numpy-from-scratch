"""
Neural Networks from Scratch — Full Lecture
=============================================

Run all examples in sequence:
  python main.py               ← everything
  python main.py 1             ← example 01 only
  python main.py 1 2           ← examples 01 and 02
  python examples/02_xor.py    ← run a single example directly
"""

import sys
import os
import runpy

EXAMPLES = {
    '1': 'examples/01_single_neuron.py',
    '2': 'examples/02_xor.py',
    '3': 'examples/03_regression.py',
    '4': 'examples/04_mnist.py',
}

TITLES = {
    '1': 'Single Neuron — Forward, Backward, Gradient Check',
    '2': 'XOR Problem — Why Hidden Layers Matter',
    '3': 'Sine Regression — MSE, Tanh, Batch Normalization',
    '4': 'MNIST Classification — Full Pipeline (~98% accuracy)',
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Determine which examples to run
requested = sys.argv[1:] if len(sys.argv) > 1 else list(EXAMPLES.keys())
to_run    = [k for k in requested if k in EXAMPLES]

if not to_run:
    print(f"Unknown example(s): {sys.argv[1:]}")
    print(f"Valid options: {list(EXAMPLES.keys())}")
    sys.exit(1)

print()
print("╔══════════════════════════════════════════════════════════════╗")
print("║         Neural Networks from Scratch  (NumPy only)          ║")
print("╠══════════════════════════════════════════════════════════════╣")
for k in to_run:
    print(f"║  Example {k}: {TITLES[k]:<50}║")
print("╚══════════════════════════════════════════════════════════════╝")
print()

for k in to_run:
    path = os.path.join(BASE_DIR, EXAMPLES[k])
    print()
    print("─" * 65)
    print(f"  Running {EXAMPLES[k]}")
    print("─" * 65)
    print()
    runpy.run_path(path, run_name='__main__')
    print()

print()
print("─" * 65)
print("  All examples complete.")
print("─" * 65)
