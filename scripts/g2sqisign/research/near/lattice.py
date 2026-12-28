"""Recover a short connection between nearby polarisations by enumeration.

Walk d steps from (A0, I) to (A0, mu).  A connection gamma with
gamma^* mu gamma = N I has columns v of mu-norm v^* mu v = N, so for
2^d well below sqrt(p) the walk is among the few vectors of mu-norm 2^d
(KLPT2.short_first_columns); pair two mu-orthogonal ones.

Usage::

    sage g2sqisign/research/near/lattice.py [p]

- ``p``: prime, read by ``near.py`` (default 5·2²⁴⁸ − 1).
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

import time
from sage.all import ZZ, set_random_seed
from near import iko, K, I2, walk, IKO  # noqa: E402

set_random_seed(1)
for d in [1, 4, 16, 32, 64, 96, 110, 120, 125, 130]:
    γw, μ = walk(d)
    t = time.time()
    N = ZZ(2)**d
    try:
        cols = [(a, c) for a, c, s in K.short_first_columns(μ, N, 2000)
                if s == N]
    except Exception as err:
        print(f"d = {d}: enumeration failed ({type(err).__name__})")
        continue
    found = None
    for i, (a1, c1) in enumerate(cols):
        for a2, c2 in cols[i + 1:]:
            γ = iko.matrix(a1, a2, c1, c2)
            if IKO.CT(γ) * μ * γ == N * I2:
                found = γ
                break
        if found is not None:
            break
    print(f"d = {d}: {len(cols)} vectors of mu-norm 2^d, "
          f"connection of degree 2^{d} found: {found is not None} "
          f"({time.time() - t:.1f}s)", flush=True)
