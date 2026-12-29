# Written by Bella Kramme
# 11/4/25
# CSC 421
# Prof. Ngoc Do

import math
import numpy as np
from scipy.interpolate import lagrange
from scipy.interpolate import interp1d
from scipy.interpolate import CubicSpline
import random

"""
a. Generate data from f(x) at the 7 equally spaced points: xi = 0, 
π/6, π/3, π/2, 2π/3, 5π/6, π. Assume the values at x = π 3 and 
x = 2π 3 are missing. Using the remaining 5 known data points, 
estimate the missing values by interpolation.

b. Construct the interpolating polynomial using both: 
• Lagrange interpolation, and 
• Newton's divided difference interpolation. 
Verify that the two methods produce the same polynomial (up to 
rounding error).

c. Plot the interpolated function together with the exact function 
f(x) = sin(x) on [0,π]. Compute and plot the interpolation error 
E(x) = |f(x) - P(x)|.

d. Repeat the reconstruction using: 
• Quadratic spline interpolation, and 
• Cubic spline interpolation (both natural and not-a-knot 
versions). 
Compare the spline results to the global polynomial interpolation.

e. Sensitivity test: Slightly perturb the given data values by 
adding small random noise (for example, up to ±0.01 to each 
f(xi)). Repeat the interpolation using both polynomial and spline 
methods. Observe and comment on: 
• How the polynomial interpolation behaves (oscillation, error 
amplification), 
• How quadratic and cubic splines respond to the same 
perturbation.

f. Summarize your findings: 
• Which methods produce the most stable reconstruction under noisy 
or unevenly spaced data, 
• How the smoothness of splines affects the overall approximation 
quality.
"""



def print_quadratic_interp1d(f):
    x = f.x
    y = f.y

    # For quadratic interpolation, each piece uses 3 consecutive points
    for i in range(len(x) - 2):
        xi = x[i:i+3]
        yi = y[i:i+3]

        # Fit a quadratic polynomial: y = a*x^2 + b*x + c
        coeffs = np.polyfit(xi, yi, 2)
        a, b, c = coeffs

        print(f"Interval {i+1}: [{xi[0]:.6g}, {xi[-1]:.6g}]")
        print(f"  S(x) = {a:.6g}·x^2 + {b:.6g}·x + {c:.6g}")


def print_ppoly(ppoly: CubicSpline.PPoly):
    c = ppoly.c  # shape (order, n_intervals)
    x = ppoly.x  # breakpoints

    order, n_intervals = c.shape
    degree = order - 1

    for i in range(n_intervals):
        coeffs = c[:, i]
        x0 = x[i]
        x1 = x[i + 1]

        print(f"Interval {i + 1}: [{x0:.6g}, {x1:.6g}]")
        print("  S(x) = ", end="")

        # print polynomial in (x - x_i) form
        terms = []
        for j, a in enumerate(coeffs):
            power = degree - j
            term = f"{a:.6g}"
            if power > 0:
                term += f" * (x - {x0:.6g})"
                if power > 1:
                    term += f"**{power}"
            terms.append(term)

        print(" + ".join(terms))


def estimate_pts(x_data, y_data, poly, x_pts_to_estimate, correct_missing_y_values, polynomial_type):
    # estimating y-values of missing x points given polynomial
    print('Estimating points:', x_pts_to_estimate)
    estimated_y_vals = []
    for pt in x_pts_to_estimate:
        estimated_y_vals.append(poly(pt))
    
    # for printing calculated values nicely
    final_pts = []
    for i in range(len(x_pts_to_estimate)):
        final_pts.append((round(float(x_pts_to_estimate[i]), 4), round(float(estimated_y_vals[i]), 4)))
    
    print(f'Values (x, y) obtained by {polynomial_type} interpolating polynomial:', final_pts)
    
    # calculating average error
    avg_err = 0
    for i in range(len(estimated_y_vals)):
        avg_err = avg_err + (correct_missing_y_values[i] - estimated_y_vals[i])
    avg_err = avg_err / len(estimated_y_vals)
    
    print(f'Average error: {avg_err:.4e}')    
    
    
    def combine_and_sort_points(x, y, x_pts_to_estimate, estimated_y_values):
        # combine all points into a single list of tuples
        all_points = list(zip(x, y)) + list(zip(x_pts_to_estimate, estimated_y_values))
        
        # sort by x (the first element of each tuple)
        all_points.sort(key=lambda pt: pt[0])
        
        # separate back into two lists
        final_x, final_y = zip(*all_points)
        
        return list(final_x), list(final_y)
    
    
    final_pts = combine_and_sort_points(x_data.tolist(), y_data.tolist(), x_pts_to_estimate.tolist(), estimated_y_vals)
    return final_pts


def lagrange_interpolation(x_data, y_data, x_pts_to_estimate, correct_missing_y_values):
    print(f'\nRunning Lagrange interpolation ...')
    poly = lagrange(x_data, y_data)
    print('Polynomial obtained:')
    print(poly)
    return estimate_pts(x_data, y_data, poly, x_pts_to_estimate, correct_missing_y_values, 'Lagrange')


def newton_divided_difference_interpolation(x_data, y_data, x_pts_to_estimate, correct_missing_y_values):
    print(f'\nRunning Newton w/ divided differences interpolation ...')
    
    def construct_newton_polynomial(x, y):
        n = len(x)
        
        # create divided differences table
        coef = np.copy(y).astype(float)
        for j in range(1, n):
            coef[j:n] = (coef[j:n] - coef[j-1:n-1]) / (x[j:n] - x[0:n-j])

        # build the polynomial
        poly = np.poly1d([coef[0]])
        for i in range(1, n):
            term = np.poly1d([1, -x[i-1]])  # (x - x_i-1)
            for j in range(1, i):
                term *= np.poly1d([1, -x[j-1]])
            poly += coef[i] * term
        return poly
    
    poly = construct_newton_polynomial(x_data, y_data)
    print('Polynomial obtained:')
    print(poly)
    return estimate_pts(x_data, y_data, poly, x_pts_to_estimate, correct_missing_y_values, 'Newton')


def quadratic_spline_interpolation(x_data, y_data, x_pts_to_estimate, correct_missing_y_values):
    print(f'\nRunning quadratic spline interpolation with given points ...')
    poly = interp1d(x_data, y_data, kind='quadratic')
    print('Polynomial obtained:')
    print_quadratic_interp1d(poly)
    return estimate_pts(x_data, y_data, poly, x_pts_to_estimate, correct_missing_y_values, 'quadratic spline')


def natural_cubic_spline_interpolation(x_data, y_data, x_pts_to_estimate, correct_missing_y_values):
    print(f'\nRunning natural cubic spline interpolation with given points ...')
    poly = CubicSpline(x_data, y_data, bc_type='natural')
    print('Polynomial obtained:')
    print_ppoly(poly)
    return estimate_pts(x_data, y_data, poly, x_pts_to_estimate, correct_missing_y_values, 'natural cubic spline')


def not_a_knot_cubic_spline_interpolation(x_data, y_data, x_pts_to_estimate, correct_missing_y_values):
    print(f'\nRunning not-a-knot cubic spline interpolation with given points ...')
    poly = CubicSpline(x_data, y_data, bc_type='not-a-knot')
    print('Polynomial obtained:')
    print_ppoly(poly)
    return estimate_pts(x_data, y_data, poly, x_pts_to_estimate, correct_missing_y_values, 'not-a-knot cubic spline')



# the given correct data points
x_pts = np.array([0, (math.pi)/6, (math.pi)/2, 5*(math.pi)/6, math.pi])
y_pts = np.array([0, 0.5, 1, 0.5, 0])

# perturbed data
y_perturb = []
for i in range(5):
    y_perturb.append(random.uniform(-0.01, 0.01))
y_perturb = np.array(y_perturb) + y_pts

# the missing x values to be estimated
missing_x_pts = np.array([(math.pi)/3, 2*(math.pi)/3])

# the full correct points & their values
full_x_pts = np.array([0, (math.pi)/6, (math.pi)/3, (math.pi)/2, 2*(math.pi)/3, 5*(math.pi)/6, math.pi])
full_y_pts = np.array([0, 0.5, math.sin((math.pi)/3), 1, math.sin(2*(math.pi)/3), 0.5, 0])

# the exact values of pi/3 and 2pi/3
correct_missing_y_values = np.array([math.sin((math.pi)/3), math.sin(2*(math.pi)/3)])

print('\n\nf(x): sin(x), for x in [0, pi]')

print('\n\nNormal given data:')
lagrange_pts = lagrange_interpolation(x_pts, y_pts, missing_x_pts, correct_missing_y_values)
newton_pts = newton_divided_difference_interpolation(x_pts, y_pts, missing_x_pts, correct_missing_y_values)
quadratic_pts = quadratic_spline_interpolation(x_pts, y_pts, missing_x_pts, correct_missing_y_values)
natural_pts = natural_cubic_spline_interpolation(x_pts, y_pts, missing_x_pts, correct_missing_y_values)
not_a_knot_pts = not_a_knot_cubic_spline_interpolation(x_pts, y_pts, missing_x_pts, correct_missing_y_values)

print('\n\nPerturbed data:')
lagrange_pts = lagrange_interpolation(x_pts, y_perturb, missing_x_pts, correct_missing_y_values)
newton_pts = newton_divided_difference_interpolation(x_pts, y_perturb, missing_x_pts, correct_missing_y_values)
quadratic_pts = quadratic_spline_interpolation(x_pts, y_perturb, missing_x_pts, correct_missing_y_values)
natural_pts = natural_cubic_spline_interpolation(x_pts, y_perturb, missing_x_pts, correct_missing_y_values)
not_a_knot_pts = not_a_knot_cubic_spline_interpolation(x_pts, y_perturb, missing_x_pts, correct_missing_y_values)

print()
