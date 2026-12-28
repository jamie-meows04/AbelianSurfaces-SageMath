"""BFS of the supersingular non-superspecial (2,2)-component over F_{p^4}.

Checks: every vertex's sextic splits over F_{p^4}, out-degree 15, no
products (delta != 0), vertex count, multigraph symmetry.

Usage::

    sage g2cgl/ltz_bfs.py p

- ``p``: 7, 11 or 13 (larger p ≡ 2, 3 mod 5 work, but the graph has Θ(p⁶) vertices).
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

from __future__ import annotations

import sys
from collections.abc import Iterator
from itertools import combinations
from collections import Counter, deque
from sage.all import GF, PolynomialRing, matrix, HyperellipticCurve
from sage.rings.finite_rings.element_base import FiniteRingElement
from sage.rings.polynomial.polynomial_element import Polynomial

p = int(sys.argv[1])
F = GF(p**4, 'z')
R = PolynomialRing(F, 'x')
x = R.gen()

if p % 5 in (2, 3):
    f0 = x**5 - 1
else:
    f0 = R([4, 5, 5, 9, 3, 2, 10])  # LTZ example over F_11
    assert p == 11


def sextic(f: Polynomial) -> Polynomial:
    """Return a degree-6 model of y^2 = f."""
    if f.degree() == 6:
        return f
    s = next(a for a in F if f(a) != 0)
    return sum(f[i] * (s*x + 1)**i * x**(6 - i) for i in range(6))


def monic_roots(f: Polynomial) -> list[FiniteRingElement]:
    return [r for r, e in f.roots() for _ in range(e)]


def ic_label(f: Polynomial) -> tuple[FiniteRingElement, ...]:
    I2, I4, I6, I10 = HyperellipticCurve(f).igusa_clebsch_invariants()
    assert I10 != 0
    exps = [(5, 0, 0), (0, 5, 0), (0, 0, 5), (3, 1, 0), (1, 2, 0),
            (2, 0, 1), (1, 0, 3), (0, 1, 1)]
    return tuple(I2**a * I4**b * I6**c / I10**((2*a + 4*b + 6*c) // 10)
                 for a, b, c in exps)


def pairings(rs: list) -> Iterator[list[tuple]]:
    if not rs:
        yield []
        return
    a = rs[0]
    for i in range(1, len(rs)):
        rest = rs[1:i] + rs[i+1:]
        for q in pairings(rest):
            yield [(a, rs[i])] + q


def neighbours(f: Polynomial) -> list[Polynomial | None] | None:
    f = sextic(f)
    rs = monic_roots(f)
    if len(rs) != 6:
        return None  # 2-torsion not rational
    out = []
    for pr in pairings(list(range(6))):
        G = [(x - rs[i]) * (x - rs[j]) for i, j in pr]
        G[0] *= f.leading_coefficient()
        δ = matrix(F, [[g[k] for k in range(3)] for g in G]).det()
        if δ == 0:
            out.append(None)  # product codomain
            continue
        H = [(G[1].derivative()*G[2] - G[1]*G[2].derivative()),
             (G[2].derivative()*G[0] - G[2]*G[0].derivative()),
             (G[0].derivative()*G[1] - G[0]*G[1].derivative())]
        out.append(H[0] * H[1] * H[2])
    return out


start = ic_label(f0)
model = {start: f0}
adj = {}
nonsplit = products = 0
queue = deque([start])
while queue:
    v = queue.popleft()
    nb = neighbours(model[v])
    if nb is None:
        nonsplit += 1
        adj[v] = Counter()
        continue
    c = Counter()
    for g in nb:
        if g is None:
            products += 1
            continue
        w = ic_label(g)
        c[w] += 1
        if w not in model:
            model[w] = g
            queue.append(w)
    adj[v] = c

V = list(adj)
degs = Counter(sum(adj[v].values()) for v in V)
asym = sum(1 for v in V for w in adj[v] if adj[w][v] != adj[v][w])
loops = sum(1 for v in V if adj[v][v])
print(f"p={p}: vertices={len(V)} non-split sextics={nonsplit} "
      f"product codomains={products}")
print(f"out-degree distribution={dict(degs)} loops at {loops} vertices")
print(f"asymmetric ordered pairs={asym}")
print("start vertex neighbour multiplicities:", sorted(adj[start].values()))
odd = [v for v in V if any(adj[w][v] != adj[v][w] for w in adj[v])]
print("vertices touching asymmetric edges:", len(odd))
if p == 7:
    print("Frobenius poly of start curve over F_7^4:",
          HyperellipticCurve(f0).frobenius_polynomial().factor())
