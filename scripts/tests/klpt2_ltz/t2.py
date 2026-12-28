"""
Check the level-invariant formula of the unified KLPT² (d = 2): for residue-prescribed
first columns on side 2, ``δ(v)^(p+1)`` must equal
``KLPT2Unified.predicted_level_factor`` times the expected power of 𝓁. Prints the ratio and ``True`` for each column.

Usage::

    sage tests/klpt2_ltz/t2.py p

- ``p``: a prime p ≡ 3 mod 4, e.g. 6143.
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
set_random_seed(2)
L = KLPT2Unified(UnifiedModel(ZZ(sys.argv[1])))
p = L.p
H1, H2 = L.model.random_hermitian(), L.model.random_hermitian()
t1, t2 = L.model.random_t(2), L.model.random_t(2)
cols2 = L.first_columns(H2)
print("candidate columns:", len(cols2))
U1, h1, s1 = L.reduce_side(H1)
# check the formula for delta(v)^(p+1) on a few columns of side 2
for (a, c, s) in cols2[:3]:
    U2, h2, s2 = L.reduce_side(H2, cols=[(a, c, s)])
    e2 = max(L.e2_needed(h1, s1), L.e2_needed(h2, s2))
    V2, g2 = L.top_left_step(h2, s2, e2)
    u2 = U2 * V2
    sig, v = L.level_data(u2, g2, t2)
    lhs = L.model.delta(v) ** (p + 1)
    rhs = L.predicted_level_factor(a, c, s, t2)
    ratio = lhs / rhs
    # N(u2) = 𝓁^(e_klpt + e0): completion in reduce_side, then Phase B
    print("ratio", ratio, ratio == L.F4(L.ell) ** (L.K2.e_klpt + L.e0 - 2 * e2))
