
# Written by Bella Kramme
# 12/2/2025
# MTH/CSC 421
# Dr. Ngoc Do

import time
import numpy as np
from scipy.stats import qmc     # for Halton


"""
1. Explain the principle of Monte Carlo integration.
2. Compute the exact value for the given integral.
3. Estimate the above integral using pseudo-random (np.random.uniform) and 
quasirandom (halton.random) samples with sizes: 100, 1,000, 10,000, 100,000.
For each sample size, repeat the experiment 10 times. Report average 
absolute errors in table format and report variability (max-min) between 
trials for the same sample size. Make sure to use different random seeds 
for each trial.
"""



EXACT_VAL = 2 / 3



def f(x, y):
    return x**2 + y**2


def monte_carlo(f, n, x0, x1, y0, y1, pseudo_random=True):
    randomness = 'pseudo' if pseudo_random else 'quasi'
    rand_xy = []
    sum = 0

    # getting random uniform points
    if pseudo_random:   # use np.random.uniform (pseudo-random)
        rand_xy = [(rng.uniform(x0, x1), rng.uniform(y0, y1)) for _ in range(n*3)]
        if len(rand_xy) > n:
            rand_xy = rand_xy[:n]
    else:   # use Halton (quasi-random)
        sampler = qmc.Halton(d=2, scramble=True)    # scramble=True means Halton is randomly seeded
        rand_xy = sampler.random(n=n)
        
    # summation
    for pt in rand_xy:
        sum = sum + f(pt[0], pt[1])
    
    # dividing by size of each square
    sum = sum * ((y1 - y0) * (x1 - x0)) / n
    
    print(f'Estimated value with {n} {randomness}-randomly generated points: {sum:.4f}')
    return sum
  

def simulate_once():
    """
    Simulates this experiment only once.
    """
    
    print('\nOne simulation: Integrating f(x) = x^2 + y^2 over a [0, 1]*[0, 1] square. Using Monte Carlo estimation with different sample sizes.\n')
    print(f'Exact value: {EXACT_VAL:.4f}')

    # pseudo-random (np.random.uniform)
    monte_carlo(f, 100, 0, 1, 0, 1, True)
    monte_carlo(f, 1000, 0, 1, 0, 1, True)
    monte_carlo(f, 10000, 0, 1, 0, 1, True)
    monte_carlo(f, 100000, 0, 1, 0, 1, True)

    # quasi-random (qmc.Halton)
    monte_carlo(f, 100, 0, 1, 0, 1, False)
    monte_carlo(f, 1000, 0, 1, 0, 1, False)
    monte_carlo(f, 10000, 0, 1, 0, 1, False)
    monte_carlo(f, 100000, 0, 1, 0, 1, False)

    print()


def simulate_n_times(num_iter):
    """
    Simulates this experiment num_iter times, calculates average values obtained and
    variability and prints everything in a nice table.
    """
    
    print(f'\n{num_iter} Simulations: Integrating f(x) = x^2 + y^2 over a [0, 1]*[0, 1] square. Using Monte Carlo estimation with different sample sizes.\n')
    print(f'Exact value: {EXACT_VAL:.4f}')

    pseudo_100 = pseudo_1000 = pseudo_10000 = pseudo_100000 = []
    quasi_100 = quasi_1000 = quasi_10000 = quasi_100000 = []
    for i in range(num_iter):
        # pseudo-random (np.random.uniform)
        pseudo_100.append(monte_carlo(f, 100, 0, 1, 0, 1, True))
        pseudo_1000.append(monte_carlo(f, 1000, 0, 1, 0, 1, True))
        pseudo_10000.append(monte_carlo(f, 10000, 0, 1, 0, 1, True))
        pseudo_100000.append(monte_carlo(f, 100000, 0, 1, 0, 1, True))

        # quasi-random (qmc.Halton)
        quasi_100.append(monte_carlo(f, 100, 0, 1, 0, 1, False))
        quasi_1000.append(monte_carlo(f, 1000, 0, 1, 0, 1, False))
        quasi_10000.append(monte_carlo(f, 10000, 0, 1, 0, 1, False))
        quasi_100000.append(monte_carlo(f, 100000, 0, 1, 0, 1, False))

    print()
    
    
    
rng = np.random.default_rng(int(time.time()))   # random seeding for np.random.uniform
simulate_once()
simulate_n_times(10)
