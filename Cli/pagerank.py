
# Written by Bella Kramme
# 12/2/2025
# MTH/CSC 421
# Dr. Ngoc Do

import numpy as np
import math


"""
[Given picture of graph]
1. Explain the PageRank idea and its connection to eigenvectors.
2. Normalize the scores and interpret which page is most important.
3. Delete the outlink from 4 to 1 and see how rankings change.
"""



A = [ [0, 0, 0, 1],
      [1, 0, 1, 0],
      [1, 1, 0, 1],
      [1, 0, 0, 0] ]
B = [ [0, 0, 0, 1],
      [1, 0, 1, 0],
      [1, 1, 0, 1],
      [0, 0, 0, 0] ]



def print_matrix(matrix):
    for i in range(len(matrix)):
        str = f''
        for j in range(len(matrix)):
            str = str + f'{round(matrix[i][j], 2)}\t'
        print(str)


def pagerank_alg(M, num_iter):
    """
    M must be a square (n x n) link matrix with either 0s or 1s in every row.
    """
    
    n = len(M) 
    v = [1] * n
    
    print('\nLink matrix representation of given graph:')
    print_matrix(M)
    
    # making the matrix stochastic & primitive
    for i in range(n):
        rowsum = 0
        for j in range(n):
            rowsum = rowsum + M[i][j]
        if rowsum == 0:
            for j in range(n):
                M[i][j] = 1 / n
        elif rowsum != 1:
            for j in range(n):
                M[i][j] = M[i][j] / rowsum
                
    print('\nStochastic matrix:')
    print_matrix(M)
                
    # making the matrix irreducible
    # add perturbation - not necessary for simple interpretation
    
    # iterative formula: v_k+1 = M * v_k
    for idx in range(num_iter):
        # v = M * v
        for i in range(n):
            colsum = 0
            for j in range(n):
                colsum = colsum + v[i] * M[j][i]
            v[i] = colsum
            
    print(f'\nPageRank vector after {num_iter} iterations:')
    print([round(v[i], 2) for i in range(n)])
    print(f'\nDominant page: Page {v.index(max(v)) + 1}')
    print()
    return v
    
    
print()
print('\nFirst graph (given graph):')
pagerank_alg(A, 5)
print('\nSecond graph (after deleting outlink from page 4 to page 1:')
pagerank_alg(B, 5)

print()
