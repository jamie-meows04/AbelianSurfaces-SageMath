"""
Matrix model checks at small p: find one H in 𝓗_p, its automorphism
group in GL₂(O₀) and its mass ``1/|Aut H|`` against ``(p²−1)/5760``, and
the orbits of ``t ∈ P¹(F_{p⁴}) − P¹(F_{p²})`` under ``Aut H``.

Usage::

    sage tests/klpt2_ltz/model.py p

- ``p``: a small a prime p ≡ 3 mod 4, e.g. 7.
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
from sage.all import *

p = ZZ(sys.argv[1])
B = QuaternionAlgebra(QQ, -1, -p, names='i,j,k')
i, j, k = B.gens()
O = B.quaternion_order([B(1), i, (i + j) / 2, (1 + k) / 2])
Ob = O.basis()
R2 = PolynomialRing(GF(p), 'X'); X = R2.gen()
F2 = GF(p**2, 'w', modulus=X**2 + 1); w = F2.gen()
F4 = F2.extension(2, 'b')

def rho(x):
    a, b, c, d = x.coefficient_tuple()
    return F2(a) + F2(b) * w

def conj(M):
    return matrix(B, 2, 2, [M[1, 0].conjugate() if (r, s) == (0, 1) else
                            M[0, 1].conjugate() if (r, s) == (1, 0) else
                            M[r, s].conjugate() for r in range(2) for s in range(2)]).transpose().transpose()

def dag(M):
    return matrix(B, 2, 2, [M[s, r].conjugate() for r in range(2) for s in range(2)])

# H = [[p a, j c'], [c'bar jbar, p b]] with a = 1, p b - n(c') = 1
def find_H():
    for x in range(p):
        for y in range(p):
            if (x * x + y * y + 1) % p == 0:
                cp = B(x) + y * i
                b = (cp.reduced_norm() + 1) / p
                c = j * cp
                return matrix(B, 2, 2, [p, c, c.conjugate(), p * b])
H = find_H()
print("H =", H.list())
assert H[0, 0] * H[1, 1] - H[0, 1].reduced_norm() == p

basis8 = [vector(B, [b, 0]) for b in Ob] + [vector(B, [0, b]) for b in Ob]
def Bform(x, y):
    return (x[0].conjugate() * (H[0, 0] * y[0] + H[0, 1] * y[1]) +
            x[1].conjugate() * (H[1, 0] * y[0] + H[1, 1] * y[1])).reduced_trace() / 2
G = matrix(QQ, 8, 8, [Bform(x, y) for x in basis8 for y in basis8])
G4 = (4 * G).change_ring(ZZ)
print("det K/p (scaled):", (G / p).det())
bound = max(H[0, 0], H[1, 1])
res = pari(G4).qfminim(4 * bound, 10**6, 2)
vecs = []
for col in res[2]:
    v = vector(ZZ, list(col))
    for s in (1, -1):
        x = sum((s * v[m]) * basis8[m] for m in range(8))
        vecs.append(x)
def K(x):
    return Bform(x, x)
cols1 = [x for x in vecs if K(x) == H[0, 0]]
cols2 = [x for x in vecs if K(x) == H[1, 1]]
print("vectors of value H11:", len(cols1), " H22:", len(cols2))
aut = []
for x in cols1:
    for y in cols2:
        g = matrix(B, 2, 2, [x[0], y[0], x[1], y[1]])
        if dag(g) * H * g == H:
            aut.append(g)
print("|Aut(H)| =", len(aut), " mass 1/|Aut| =", 1 / ZZ(len(aut)),
      " (p^2-1)/5760 =", (p**2 - 1) / ZZ(5760))
# orbits on t
def rhoM(g):
    return matrix(F2, 2, 2, [rho(e) for e in g.list()])
ms = [rhoM(g) for g in aut]
pts = set()
b = F4.gen()
F2in4 = F4  # F2 embeds by coercion
elts = [z for z in F4 if z not in [F4(u) for u in F2]] if p < 12 else None
seen = set()
orbits = []
for tau in elts:
    if tau in seen:
        continue
    orb = set()
    for m in ms:
        a_, b_, c_, d_ = [F4(e) for e in m.list()]
        # action on t=(tau:1): g^{-1} t
        den = c_ * tau + d_
        img = (a_ * tau + b_) / den
        orb.add(img)
    seen |= orb
    orbits.append(len(orb))
from collections import Counter
print("number of t:", len(elts), " orbits:", len(orbits), Counter(orbits))
