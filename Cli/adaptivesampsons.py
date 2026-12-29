
# Written by Bella Kramme
# 12/2/2025
# MTH/CSC 421
# Dr. Ngoc Do

from scipy import integrate
import math


"""
1. Briefly describe how Adaptive Simpson's Rule improves on the basic
Simpson's method.
2. Use Adaptive Simpson rule to approximate the given integral with
tolerance 10e-4.
3. Compare your result with scipy.integrate.quad.
4. Report a) number of function evaluations, b) absolute error, and c)
graph of function sin(x^2) with adaptive mesh used in the integration
interval [0, pi].
5. Does the observed adaptive mesh align with your expectations? Explain.
"""



A=0; B=math.pi; TOL = 10e-4



def f(x):
    return math.sin(x ** 2)


def adaptive_simpson(f, a, b, tol, i, mesh=None, f_cache=None):
    """
    Taken from Jonathan Senning's adaptive Simpson's method code:
    https://www.math-cs.gordon.edu/courses/mat342/python/adaptive_simpson.py
    Modified to keep track of adaptive mesh and number of function evaluations.
    Returns approximation, mesh, # of function evaluations.
    f_cache stores previously computed values.
    """
    
    # create mesh list on the top-level call
    if mesh is None:
        mesh = []
    if f_cache is None:
        f_cache = {}   # dictionary for memoized f(x) values
    if i is None:
        i = [0]

    # memoized function wrapper
    def f_memo(x):
        if x not in f_cache:
            f_cache[x] = f(x)
            i[0] += 1   # count only unique evaluations
        return f_cache[x]

    # record left endpoint
    mesh.append(a)

    tol_factor = 10.0
    h = 0.5 * (b - a)

    x0 = a
    x1 = a + 0.5 * h
    x2 = a + h
    x3 = a + 1.5 * h
    x4 = b

    # evaluate using memoized wrapper
    f0 = f_memo(x0)
    f1 = f_memo(x1)
    f2 = f_memo(x2)
    f3 = f_memo(x3)
    f4 = f_memo(x4)

    s0 = h * (f0 + 4*f2 + f4) / 3.0
    s1 = h * (f0 + 4*f1 + 2*f2 + 4*f3 + f4) / 6.0

    if abs(s0 - s1) >= tol_factor * tol:
        left_val, _, _ = adaptive_simpson(f, x0, x2, 0.5 * tol, i, mesh, f_cache)
        right_val, _, _ = adaptive_simpson(f, x2, x4, 0.5 * tol, i, mesh, f_cache)
        s = left_val + right_val
    else:
        s = s1 + (s1 - s0) / 15.0

    return s, mesh, i[0]



print('\nApproximating the area under the curve f(x) = sin(x^2), integrating from 0 to π.')

scipy_approx, scipy_err = integrate.quad(f, 0, math.pi)
adaptive_simpsons_approx, mesh, num_evaluations = adaptive_simpson(f, A, B, TOL, [0])

# making mesh look nice
mesh.append(math.pi)    # the final endpoint of the adaptive mesh, because the function only records left endpoints
formatted_mesh = list(set([float(f'{x:.4f}') for x in mesh]))  # nice formatting for mesh list, & removes duplicates
formatted_mesh.sort()

# x-distance of each subinterval
mesh_diffs = [abs(formatted_mesh[i+1] - formatted_mesh[i]) for i in range(0, len(formatted_mesh)-1)]
formatted_mesh_diffs = [float(f'{x:.4f}') for x in mesh_diffs]

print(f'\nApproximation by scipy.integrate.quad:')
print(f'Value: {scipy_approx:.4e}')
print(f'Absolute error: {scipy_err:.4e}')
print(f'\nApproximation by Simpson\'s rule:')
print(f'Value: {adaptive_simpsons_approx:.4e}')
print(f'Difference between Simpson\'s approx and scipy (error): {abs(adaptive_simpsons_approx - scipy_approx):.4e}')
print(f'Number of function evaluations: {num_evaluations}')
print(f'Adaptive mesh (list of endpoints): {formatted_mesh}')
print(f'Differences between subintervals in mesh: {formatted_mesh_diffs}')

print()
