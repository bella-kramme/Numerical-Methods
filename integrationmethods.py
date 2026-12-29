# Written by Bella Kramme
# 11/4/25
# CSC 421
# Prof. Ngoc Do

import math
import numpy as np
from scipy import integrate

"""
Consider integrating the function f(x) = sin(x) on [0, pi].

a. Compute the integral using the following methods: Left-hand
rule, Right-hand rule, Midpoint rule, Trapezoidal rule, Simpson's
rule, & Romberg integration.

b. For each method, record the approximate integral and absolute
error compared to the exact value (2) as n (# of subintervals)
doubles successively (e.g. n = 2, 4, 8, 16, 32, 64).

c. Is your finding comparable to the theoretical order of accuracy
for the last 3 rules?
"""



a = 0
b = math.pi
n = 8
ABSOLUTE_SUM = 2    # given



def f(x):
    return math.sin(x)


def left_hand_rule(f, n, a, b, true_sum):
    print(f'\nRunning left-hand rule with a={a:.4f}, b={b:.4f}, n={n} ...')
    h = (b - a) / n
    
    # summing up all values
    x_left = np.linspace(a, (b - h), n)
    temp = []
    for i in range(n):
        temp.append(f(x_left[i]))
    fx_left = np.array(temp)
    
    sum = np.sum(fx_left * h)
    
    # print(x_left)
    # print(fx_left)
    print(f'Approximated value: {sum}')
    print(f'Error: {abs(true_sum - sum):.4e}')
    return sum


def right_hand_rule(f, n, a, b, true_sum):
    print(f'\nRunning right-hand rule with a={a:.4f}, b={b:.4f}, n={n} ...')
    h = (b - a) / n
    
    # summing up all values
    x_right = np.linspace((a + h), b, n)
    temp = []
    for i in range(n):
        temp.append(f(x_right[i]))
    fx_right = np.array(temp)
    
    sum = np.sum(fx_right * h)
    
    # print(x_right)
    # print(fx_right)
    print(f'Approximated value: {sum}')
    print(f'Error: {abs(true_sum - sum):.4e}')
    return sum


def midpoint_rule(f, n, a, b, true_sum):
    print(f'\nRunning midpoint rule with a={a:.4f}, b={b:.4f}, n={n} ...')
    h = (b - a) / n
    
    # summing up all values
    x_mid = np.linspace((a + (h / 2)), (b - (h / 2)), n)
    temp = []
    for i in range(n):
        temp.append(f(x_mid[i]))
    fx_mid = np.array(temp)
    
    sum = np.sum(fx_mid * h)
    
    # print(x_right)
    # print(fx_right)
    print(f'Approximated value: {sum}')
    print(f'Error: {abs(true_sum - sum):.4e}')
    return sum


def composite_trapezoid_rule(f, n, a, b, true_sum):
    print(f'\nRunning composite trapezoid rule with a={a:.4f}, b={b:.4f}, n={n} ...')
    h = (b - a) / n   # delta x
    total = f(a) + f(b)   # endpts

    # summing up all values (using CTR)
    for i in range(1, n):   # middle pts
        x_i = a + i * h   # xi next subinterval
        total += 2 * f(x_i)   # composite rule
    
    sum = (h / 2) * total
    print(f'Approximated value: {sum}')
    print(f'Error: {abs(true_sum - sum):.4e}')
    return sum


def simpsons_rule(f, n, a, b, true_sum):
    print(f'\nRunning Simpson\'s rule with a={a:.4f}, b={b:.4f}, n={n} ...')
    x_vals = np.linspace(a, b, num=n)
    y_vals = []
    for x in x_vals:
        y_vals.append(f(x))
    y_vals = np.array(y_vals)
    sum = integrate.simpson(y_vals, x=x_vals)
    print(f'Approximated value: {sum}')
    print(f'Error: {abs(true_sum - sum):.4e}')
    return sum
    

def romberg_integration(f, n, a, b, true_sum):
    print(f'\nRunning Romberg integration with a={a:.4f}, b={b:.4f}, n={n} ...')
    x_vals = np.linspace(a, b, num=(2**n)+1)
    y_vals = []
    for x in x_vals:
        y_vals.append(f(x))
    y_vals = np.array(y_vals)
    sum = integrate.romb(y_vals, dx=x_vals[1] - x_vals[0], show=True)
    print(f'Approximated value: {sum}')
    print(f'Error: {abs(true_sum - sum):.4e}')
    return sum



print('\n\nf(x) = sin(x)')
print(f'Absolute value of the integral of sin(x) from 0 to pi: {ABSOLUTE_SUM}')

left_hand_rule(f, n, 0, math.pi, ABSOLUTE_SUM)
right_hand_rule(f, n, 0, math.pi, ABSOLUTE_SUM)
midpoint_rule(f, n, 0, math.pi, ABSOLUTE_SUM)
composite_trapezoid_rule(f, n, 0, math.pi, ABSOLUTE_SUM)
simpsons_rule(f, n, 0, math.pi, ABSOLUTE_SUM)
romberg_integration(f, n, 0, math.pi, ABSOLUTE_SUM)

print()
