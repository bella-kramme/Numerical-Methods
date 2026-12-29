
# Written by Bella Kramme
# 12/2/2025
# MTH/CSC 421
# Dr. Ngoc Do

import math
from scipy import integrate
from scipy.special import roots_legendre


"""
1. Explain why Gaussian quadrature is often more efficient than equally 
spaced rules in terms of accuracy.
2. Use 2-point, 3-point, and 5-point Gauss-Legendre quadrature to 
approximate the integral from x=-1 to x=1 of f(x) = e^(-x^2).
3. Compare your results with scipy.integrate.quad.
4. Discuss accuracy vs. number of nodes.
"""



def f(x):
    return math.e ** (-1 * (x ** 2))



scipy_approx, scipy_err = integrate.quad(f, -1, 1)

roots2, weights2 = roots_legendre(2)
roots3, weights3 = roots_legendre(3)
roots5, weights5 = roots_legendre(5)

gl2_approx = (f(roots2) * weights2).sum()
gl3_approx = (f(roots3) * weights3).sum()
gl5_approx = (f(roots5) * weights5).sum()

print()
print(f"Approximation by scipy.integrate.quad:\t\t\t{scipy_approx:.6f}")
print(f"Approximation by 2-point Gauss-Legendre quadrature:\t{gl2_approx:.6f}")
print(f"Approximation by 3-point Gauss-Legendre quadrature:\t{gl3_approx:.6f}")
print(f"Approximation by 5-point Gauss-Legendre quadrature:\t{gl5_approx:.6f}")

print()
