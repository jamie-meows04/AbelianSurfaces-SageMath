"""
Check the LTZ start vertex ``(H₀, t₀)`` of y² = x⁵ − 1: ``H₀`` is a
vertex matrix, the order-5 automorphism ``Z`` lies in M₂(O₀), satisfies
``Z⁵ = 1`` and ``Z† H₀ Z = H₀``, and fixes ``t₀``. With a second argument,
also connect the start vertex to a random vertex.

Usage::

    sage tests/klpt2_ltz/t_sv.py p [x]

- ``p``: a prime p ≡ 3 mod 4 with p ≡ 2, 3 mod 5, e.g. 7, 23, 43.
- ``x``: anything; if given, also run ``KLPT2Unified.connect`` from the start vertex.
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
import time
from sage.all import *
from klpt2.iko import IKO
from klpt2.cdklpt import KLPT2
from klpt2.unified_model import UnifiedModel
from klpt2.klpt2_unified import KLPT2Unified
from klpt2.start_vertex import ltz_start_vertex, fixed_point
p = ZZ(sys.argv[1]); L = KLPT2Unified(UnifiedModel(p))
t = time.time()
O0 = [L.Hp(1), L.i, (L.i + L.j) / 2, (1 + L.k) / 2]
H0, Z = ltz_start_vertex(L.Hp, O0)
t0 = fixed_point(L.model.rho_matrix(Z), L.F4, p)
print("p =", p, "time %.1fs" % (time.time() - t), "vertex matrix:", L.model.is_vertex_matrix(H0),
      "Z in M2(O0):", L.model.in_order(Z), "Z^5 = 1:", Z ** 5 == 1, "Z^dag H0 Z = H0:", IKO.CT(Z) * H0 * Z == H0,
      "t0 fixed:", L.model.act(L.model.rho_matrix(Z), t0) == t0)
if len(sys.argv) > 2:
    H2, t2 = L.model.random_hermitian(), L.model.random_t(2)
    γ, e, st = L.connect(H0, t0, H2, t2)
    print("connect from start: e =", e, "checks:", L.check(γ, e, H0, t0, H2, t2))
