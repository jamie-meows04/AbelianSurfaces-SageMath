r"""
Run :meth:`KLPT2Unified.connect` for each degree ``d`` of the level on
random pairs of vertices in one component, and print ``e``,
``log_p(ell^e)``, the statistics and the three checks.

For ``d >= 3`` the second level is ``t2 = g·t1`` with a random ``g`` of
``chi = 1`` (a random ``t2`` of degree ``d >= 4`` is almost never in the
orbit of ``t1``). For ``d = 1`` one of the pairs uses ``t = ∞``.

Usage::

    sage klpt2/research/tests/t_unified_connect.py p [seed] [trials] [ds]

- ``p``: a prime p ≡ 3 mod 4, e.g. 6143 or 2305843009213693967.
- ``seed``: random seed (default 1).
- ``trials``: pairs per degree (default 3).
- ``ds``: comma-separated degrees (default ``1,2,3,4``).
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
from sage.all import ZZ, log, set_random_seed, Infinity
from klpt2.unified_model import UnifiedModel
from klpt2.klpt2_unified import KLPT2Unified

p = ZZ(sys.argv[1])
set_random_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
trials = int(sys.argv[3]) if len(sys.argv) > 3 else 3
ds = [int(d) for d in (sys.argv[4] if len(sys.argv) > 4
                       else '1,2,3,4').split(',')]
M = UnifiedModel(p)
K = KLPT2Unified(M)
for d in ds:
    for trial in range(trials):
        H1, t1 = M.random_vertex(d)
        H2, t2 = M.random_vertex(d)
        if d == 1 and trial == 0:
            t1 = Infinity
        if d >= 3:
            t2 = M.act(M.random_level(chi=1), t1)
        t0 = time.time()
        γ, e, st = K.connect(H1, t1, H2, t2)
        print("d = %d trial %d: %.1fs e = %d log_p(ell^e) = %.1f checks %s"
              % (d, trial, time.time() - t0, e,
                 float(e * log(K.ell) / log(p)),
                 M.check(γ, e, H1, t1, H2, t2)), st, flush=True)
