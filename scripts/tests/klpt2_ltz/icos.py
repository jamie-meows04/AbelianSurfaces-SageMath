"""
Check that Aut H (from ``model.py``) is the binary icosahedral group: print
the element orders, the dimension of its ℚ-span in M₂(B), and the
golden-ratio relation for ``Z + Z⁻¹`` with ``Z`` of order 5. Reuses the first
part of ``model.py``.

Usage::

    sage tests/klpt2_ltz/icos.py p

- ``p``: a small a prime p ≡ 3 mod 4 with p ≡ 2, 3 mod 5, e.g. 7.
"""

# ****************************************************************************
#       Copyright (C) 2026 Jamie Low Jiaqi <m230143@e.ntu.edu.sg>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#                  https://www.gnu.org/licenses/
# ****************************************************************************

import sys
sys.argv = ['model.py', sys.argv[1]]
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model.py')).read().split('# orbits on t')[0])
from collections import Counter
I2 = identity_matrix(B, 2)
def order(g):
    h = g
    for n in range(1, 61):
        if h == I2:
            return n
        h = h * g
print("element orders:", sorted(Counter(order(g) for g in aut).items()))
# Q-span of Aut inside M2(B) = Q^16
def vec(g):
    return vector(QQ, sum([list(e.coefficient_tuple()) for e in g.list()], []))
V = matrix(QQ, [vec(g) for g in aut])
print("dim of Q-span:", V.rank())
z5 = next(g for g in aut if order(g) == 5)
s = z5 + z5**4
print("(z+z^-1)^2 + (z+z^-1) - 1 == 0:", s * s + s - I2 == 0)
