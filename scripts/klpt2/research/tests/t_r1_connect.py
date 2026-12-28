r"""
Run :meth:`KLPT2Unified.connect` with full levels (the R₁ components) on random pairs
of vertices with the same ``chi``, and print ``e``, ``log_p(ell^e)``, the
statistics and the three checks. With ``cross`` it instead checks that two
vertices with different ``chi`` are never connected: every side-1 attempt
then fails on the square class.

Usage::

    sage klpt2/research/tests/t_r1_connect.py p [seed] [trials] [ell] [cross]

- ``p``: a prime p ≡ 3 mod 4, e.g. 6143, 2147483867 or
  2305843009213693967.
- ``seed``: random seed (default 1).
- ``trials``: number of random pairs (default 3).
- ``ell``: 2 (default) or 3.
- ``cross``: pass the word ``cross`` for the different-chi check.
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
from itertools import islice
from sage.all import ZZ, log, set_random_seed
from klpt2.unified_model import UnifiedModel
from klpt2.klpt2_unified import KLPT2Unified

p = ZZ(sys.argv[1])
set_random_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
trials = int(sys.argv[3]) if len(sys.argv) > 3 else 3
ell = ZZ(sys.argv[4]) if len(sys.argv) > 4 else 2
K = KLPT2Unified(UnifiedModel(p), ell=ell)
M = K.model
if len(sys.argv) > 5 and sys.argv[5] == 'cross':
    H1, x1 = M.random_hermitian(), M.random_level(chi=1)
    H2, x2 = M.random_hermitian(), M.random_level(chi=-1)
    M.same_component = lambda x, y: True  # disable the up-front check
    side1 = K.side1_candidates
    K.side1_candidates = lambda H: islice(side1(H), 40)
    try:
        K.connect(H1, x1, H2, x2)
        print("connected: the chi invariant is wrong")
    except RuntimeError as err:
        print("not connected, as predicted:", err)
    sys.exit()
for trial in range(trials):
    H1, x1 = M.random_hermitian(), M.random_level()
    H2, x2 = M.random_hermitian(), M.random_level(chi=M.chi(x1))
    t0 = time.time()
    γ, e, st = K.connect(H1, x1, H2, x2)
    print("trial", trial, "time %.1fs" % (time.time() - t0), "e =", e,
          "log_p(ell^e) = %.1f" % float(e * log(ell) / log(p)), st)
    print("  checks (in M2(O0), polarisation, full level):",
          M.check(γ, e, H1, x1, H2, x2, ell=ell))
