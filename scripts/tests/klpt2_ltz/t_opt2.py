"""
Run ``KLPT2Unified.connect`` with explicit tuning parameters, catching failures
(used for ``logs/run_opt.log``).

Usage::

    sage tests/klpt2_ltz/t_opt2.py p seed n margin conic_bits e0_slack [candidates]

- ``p``: a prime p ≡ 3 mod 4.
- ``seed``: random seed.
- ``n``: number of random pairs.
- ``margin``: extra bits for the prescribed-residue elements (default in the class: 8).
- ``conic_bits``: extra bits for the Phase B conic (12).
- ``e0_slack``: KLPT exponent is log(p³·2^e0_slack) (28).
- ``candidates``: side-2 candidates tried (default 12).
- Example: ``sage tests/klpt2_ltz/t_opt2.py 2305843009213693967 7 6 8 12 28``.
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
p0, seed, n, margin, cb, es = [int(x) for x in sys.argv[1:7]]
set_random_seed(seed)
cand = int(sys.argv[7]) if len(sys.argv) > 7 else 12
L = KLPT2Unified(UnifiedModel(ZZ(p0)), margin=margin, conic_bits=cb, e0_slack=es,
                candidates=cand)
p = L.p
for trial in range(n):
    H1, H2 = L.model.random_hermitian(), L.model.random_hermitian()
    t1, t2 = L.model.random_t(2), L.model.random_t(2)
    t0 = time.time()
    try:
        γ, e, st = L.connect(H1, t1, H2, t2)
    except Exception as ex:
        print("trial", trial, "FAILED", repr(ex)); continue
    print("trial", trial, "time %.1fs" % (time.time() - t0), "e =", e,
          "log_p = %.1f" % float(e * log(2) / log(p)), st,
          "checks", L.check(γ, e, H1, t1, H2, t2))
