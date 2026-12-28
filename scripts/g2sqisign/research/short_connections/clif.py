"""
Check which product of ``adj`` matrices realises the composition of two
reflections ``r_v r_w`` of a Hermitian matrix over (−1, −103).

Usage::

    sage g2sqisign/research/short_connections/clif.py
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
from sage.all import ZZ, QQ, QuaternionAlgebra, matrix, randint, set_random_seed
B = QuaternionAlgebra(QQ, -1, -103)
i, j, k = B.gens()
def rq(): return B([randint(-5, 5) for _ in range(4)])
def herm(): 
    a, d, b = randint(-5, 5), randint(-5, 5), rq()
    return matrix(B, 2, 2, [a, b, b.conjugate(), d])
def CT(M): return matrix(B, 2, 2, [x.conjugate() for x in M.transpose().list()])
def det(h): return QQ(h[0,0]) * QQ(h[1,1]) - h[0,1].reduced_norm()
def adj(h): return matrix(B, 2, 2, [h[1,1], -h[0,1], -h[1,0], h[0,0]])
def bil(h, v): return (det(h + v) - det(h) - det(v)) / 2
def refl(v, h): return h - 2 * bil(h, v) / det(v) * v
set_random_seed(1)
v, w, h = herm(), herm(), herm()
target = refl(v, refl(w, h))
for name, X in [("adj(w) v", adj(w) * v), ("v adj(w)", v * adj(w)), ("adj(v) w", adj(v) * w), ("w adj(v)", w * adj(v))]:
    Y = CT(X) * h * X
    # find c with Y = c * target
    c = QQ(Y[0, 0]) / QQ(target[0, 0]) if target[0, 0] else None
    print(name, Y == c * target, c, det(v) * det(w))
