import numpy as np
import sys
sys.path.append('/Users/janwojcik/Documents/quantum-walk-benchmark')
from classical_walk import ClassicalWalk

d = 10
x0 = 5  
absorbing_site = 0

walker = ClassicalWalk(d=d, x0=x0, absorbing_sites=[absorbing_site])

reset_probs = np.linspace(0, 0.15, 100)

mht_values = walker.compute_mht_curve(reset_probs, num_trials=100000)

np.savez('article/figure/fig3/classical_d12.npz',
         reset_probs=reset_probs,
         mht_values=mht_values,
         d=d, x0=x0)

