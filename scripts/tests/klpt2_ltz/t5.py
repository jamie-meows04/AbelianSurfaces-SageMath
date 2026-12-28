"""
Run ``KLPT2Unified.connect`` end to end on random pairs of vertices
``(H, t)`` with levels of degree ``d`` (in one component), and print the degree exponent ``e``,
``log_p(2^e)``, the statistics and the three checks (in M₂(O₀),
polarisation, level).

Usage::

    sage tests/klpt2_ltz/t5.py p [seed] [trials] [d]

- ``p``: a prime p ≡ 3 mod 4, e.g. 6143 or 2305843009213693967.
- ``seed``: random seed (default 5).
- ``trials``: number of random pairs (default 2).
- ``d``: degree of the levels (default 2).

This script ran the original KLPT²-LTZ, which the unified KLPT² replaced;
the logs ``logs/run*.log`` other than ``run_opt.log`` are from that version.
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
set_random_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
L = KLPT2Unified(UnifiedModel(ZZ(sys.argv[1]))); p = L.p
for trial in range(int(sys.argv[3]) if len(sys.argv) > 3 else 2):
    H1, H2 = L.model.random_hermitian(), L.model.random_hermitian()
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    t1, t2 = L.model.random_t(d), L.model.random_t(d)
    while not L.model.same_component(t1, t2):
        t2 = L.model.random_t(d)
    t0 = time.time()
    γ, e, st = L.connect(H1, t1, H2, t2)
    print("trial", trial, "time %.1fs" % (time.time() - t0), "e =", e,
          "log_p(2^e) = %.1f" % float(e * log(2) / log(p)), st)
    print("  checks (in M2(O0), polarisation, level):", L.check(γ, e, H1, t1, H2, t2))
