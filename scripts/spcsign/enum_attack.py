"""Exhaustive-search attack on SPC: cost as p grows.

For each prime, build key pairs with secret walks of n (2,2)-steps, where
2^n is the largest power of 2 with 2^n <= p/8, from the base vertex I2, and
run the exhaustive search of SPC.connections twice: once listing every
connection of degree 2^n, once stopping at the first one. Reports the number
of lattice vectors enumerated (ball), the candidate first columns (shell),
the distinct connections (divided by |Aut(E0^2)| = 32 here), whether the
secret walk is among them, and the times.

Usage::

    python spcsign/enum_attack.py [trials] p1 p2 ...

- ``trials``: key pairs per prime (default 3).
- ``p1 p2 ...``: primes congruent to 3 mod 4 (default 103 251 499 1019 2039).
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
from sage.all import ZZ, pari, set_random_seed
from klpt2.iko import IKO
from spcsign.spc_sign import SPC


def is_secret(φ, γ, iko):
    """Return whether γ = φ a with a an automorphism of the base."""
    a = IKO.inverse(φ) * γ
    return all(x in iko.O0 for x in a.list()) and IKO.deg(a) == 1


if __name__ == '__main__':
    pari.allocatemem(6 * 10 ** 9, silent=True)
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    primes = [int(x) for x in sys.argv[2:]] or [103, 251, 499, 1019, 2039]
    print("p | n | 2^n/p | ball | shell | distinct | secret found | "
          "t_all (s) | t_first (s) | tried_first", flush=True)
    for p in primes:
        iko = IKO(ZZ(p))
        n = (ZZ(p) // 8).nbits() - 1
        spc = SPC(iko, n, base=iko.I2)
        for tr in range(trials):
            set_random_seed(1000 * p + tr)
            μ, φ = spc.keygen()
            st = {}
            t0 = time.time()
            sols = spc.connections(μ, 2 ** n, stats=st)
            t1 = time.time() - t0
            found = any(is_secret(φ, γ, iko) for γ in sols)
            assert all(spc.is_connection(γ, μ) for γ in sols)
            st1 = {}
            t0 = time.time()
            first = spc.connections(μ, 2 ** n, first=True, stats=st1)
            t2 = time.time() - t0
            assert first and spc.is_connection(first[0], μ)
            print(f"{p} | {n} | {2 ** n / p:.3f} | {st['ball']} | "
                  f"{st['shell']} | {len(sols) // 32} | {found} | "
                  f"{t1:.1f} | {t2:.1f} | {st1['tried']}", flush=True)
