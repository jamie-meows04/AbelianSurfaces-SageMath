"""GPS-style identification over SPC keys: the short response leaks the key.

Public key μ with secret walk φ: I2 -> μ of degree 2^n. A round commits to
a random walk ψ: I2 -> ν of degree 2^m. On challenge 1 the prover must
show a connection μ -> ν of degree at most 2^(n+m); the only one it can
build is χ = ψ φ^†, where φ^† = 2^n φ^{-1} goes back from μ to I2.

The attacker splits χ into (2,2)-steps with IKO.factor_matrix22 (no torsion
needed) and tests, for every prefix P_k, whether its codomain is isomorphic
to the public base I2 (a connection of degree 1, found by SPC.connections).
At k = n it is, and 2^n P_n^{-1} U is a connection I2 -> μ of degree 2^n:
an SPC solution, i.e. the key.

Usage::

    python spcsign/gps_leak.py p m [trials]

- ``p``: prime congruent to 3 mod 4.
- ``m``: commitment walks have m steps.
- ``trials``: number of key pairs (default 3).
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
from sage.all import ZZ, set_random_seed
from klpt2.iko import IKO
from spcsign.spc_sign import SPC


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    m = int(sys.argv[2])
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    spc = SPC(iko, n, base=iko.I2)
    print(f"p = {p}, n = {n}, m = {m}", flush=True)
    for tr in range(trials):
        set_random_seed(tr)
        μ, φ = spc.keygen()
        ψ, ν = spc.random_walk(iko.I2, m)
        χ = ψ * (2 ** n * IKO.inverse(φ))
        assert IKO.CT(χ) * ν * χ == 2 ** (n + m) * μ
        t0 = time.time()
        factors = iko.factor_matrix22(χ, μ)
        P, λ = iko.I2, μ
        hits = []
        for k, γ in enumerate(factors, 1):
            P = γ * P
            λ = IKO.codomain(γ, λ)
            isos = spc.connections(λ, 1, first=True)
            if isos:
                U = isos[0]               # U* λ U = I2
                rec = 2 ** k * IKO.inverse(P) * U
                ok = (spc.is_connection(rec, μ, bound=2 ** k)
                      if k <= n else False)
                hits.append((k, ok))
        print(f"trial {tr}: response of {len(factors)} steps; prefixes "
              f"whose codomain is the base: {[k for k, _ in hits]}; "
              f"key recovered: {any(ok for _, ok in hits)}; "
              f"{time.time() - t0:.1f}s", flush=True)
