"""
Check the two-digit elements of the unified KLPT²: for random ``X, Y`` in F_{p²},
``KLPT2Unified.elt_two_digits`` must return ``q`` in O₀ with ``n(q) = 2^k``,
``ρ(q) = X`` and ``digit₂(q) = Y``. Prints three ``True`` per trial.

Usage::

    sage tests/klpt2_ltz/t4.py p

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
set_random_seed(4)
L = KLPT2Unified(UnifiedModel(ZZ(sys.argv[1]))); p = L.p; F2 = L.F2
k = ZZ(p ** 18 * 2 ** 40).exact_log(2) + 1
for _ in range(3):
    X = F2.random_element()
    # make N(X) = 2^k mod p
    lam2 = GF(p)(2) ** k / GF(p)(L.model.norm(X))
    if not lam2.is_square():
        k += 1; lam2 = GF(p)(2) ** k / GF(p)(L.model.norm(X))
    if not lam2.is_square(): continue
    X *= F2(lam2.sqrt())
    Y = F2.random_element()
    q = L.element_two_digits(X, Y, k)
    print("ok", q.reduced_norm() == 2 ** k, L.model.rho(q) == X, L.model.digit2(q) == Y, "log2 n =", k)
