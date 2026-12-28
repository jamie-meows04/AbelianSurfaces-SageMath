"""
Kernel shape of the KLPT²-LTZ endomorphism of the start vertex: connect
``(H₀, t₀)`` to itself, strip factors of 2, and print the 2-adic exponents
of the kernel (shape ``Z/2^{B+C} × Z/2^B × Z/2^C``) and the checks.

Usage::

    sage tests/klpt2_ltz/t_shape.py p [trials]

- ``p``: a prime p ≡ 3 mod 4 with p ≡ 2, 3 mod 5, e.g. 23.
- ``trials``: number of endomorphisms (default 2).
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
from klpt2.shape import two_adic_rep, shape
p = ZZ(sys.argv[1]); L = KLPT2Unified(UnifiedModel(p))
O0 = [L.Hp(1), L.i, (L.i + L.j) / 2, (1 + L.k) / 2]
H0, Z = ltz_start_vertex(L.Hp, O0)
t0 = fixed_point(L.model.rho_matrix(Z), L.F4, p)
for trial in range(int(sys.argv[2]) if len(sys.argv) > 2 else 2):
    γ, e, st = L.connect(H0, t0, H0, t0)
    # strip factors of 2
    γ, e = L.strip(γ, e)
    rep, repM = two_adic_rep(L, e + 10)
    print("e =", e, "e1,e2,k =", st['e11'], (st['e21'], st['e22']), st['k'],
          "shape (2-adic exps of ker):", shape(γ, repM, e + 10),
          "checks:", L.check(γ, e, H0, t0, H0, t0))
