"""
Compute ``|Aut H₀|`` in GL₂(O₀) and the stabiliser of ``t₀`` for the LTZ
start vertex by enumerating short vectors (qfminim). Expected: 120 and 10.
Only for small p.

Usage::

    sage tests/klpt2_ltz/t_aut.py p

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
from sage.all import *
from klpt2.iko import IKO
from klpt2.cdklpt import KLPT2
from klpt2.unified_model import UnifiedModel
from klpt2.klpt2_unified import KLPT2Unified
from klpt2.start_vertex import ltz_start_vertex, fixed_point
p = ZZ(sys.argv[1]); L = KLPT2Unified(UnifiedModel(p))
O0 = [L.Hp(1), L.i, (L.i + L.j) / 2, (1 + L.k) / 2]
H, Z = ltz_start_vertex(L.Hp, O0)
Q = L.K2._gram_matrix(H)
basis8 = [(b, L.Hp(0)) for b in O0] + [(L.Hp(0), b) for b in O0]
_, _, vecs = pari(Q).qfminim(2 * max(L.model.scalar(H[0, 0]), L.model.scalar(H[1, 1])), 10**6, 2)
cols = [(L.K2.from_coordinates(c[:4]), L.K2.from_coordinates(c[4:])) for c in matrix(ZZ, vecs).columns()]
cols = [(a, c) for a, c in cols] + [(-a, -c) for a, c in cols]
c1 = [x for x in cols if KLPT2.top_left(*x, H) == L.model.scalar(H[0, 0])]
c2 = [x for x in cols if KLPT2.top_left(*x, H) == L.model.scalar(H[1, 1])]
aut = [g for x in c1 for y in c2 for g in [L.model.matrix(x[0], y[0], x[1], y[1])] if IKO.CT(g) * H * g == H]
t0 = fixed_point(L.model.rho_matrix(Z), L.F4, p)
stab = [g for g in aut if L.model.act(L.model.rho_matrix(g), t0) == t0]
print("p =", p, "|Aut H0| =", len(aut), " |Stab(t0)| =", len(stab))
