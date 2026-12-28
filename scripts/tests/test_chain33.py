r"""
Random walks of `(3,3)`-isogenies through Jacobians and products of
elliptic curves.

Each step picks a random kernel among the `40` maximal isotropic subgroups of
the `3`-torsion of the current surface and computes the isogeny with
``isogeny33``, which may be a Jacobian isogeny, a splitting, a gluing, a
product of `3`-isogenies or an anti-isometry. Every step must kill its kernel
and be a homomorphism. The composite is checked to be a homomorphism, and its
dual to compose with it to `[3^n]`.

The walks start from `y^2 = x^6 + 1`, which is superspecial for `p \equiv 11
\bmod 12`, and from `E \times E` with `E: y^2 = x^3 + x`, so that the
`3`-torsion is rational at every step.

Usage::

    sage tests/test_chain33.py [quick]

- ``quick``: shorter walks at one prime.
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

from sage.all import (ZZ, EllipticCurve, next_prime, randrange,
                      set_random_seed)

from abelian_surface.abelian_surface import EllipticProduct
from abelian_surface.abelian_surface_hom import AbelianSurfaceHom_composite
from test_isogenies import field
from test_isogenies33 import kernel_check, superspecial

QUICK = 'quick' in sys.argv
FAILURES = []


def check(name, ok, detail=''):
    """Record and print the result of one check."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def prime_11_mod_12(bits):
    r"""Return the smallest prime `p \equiv 11 \bmod 12` with ``bits`` bits."""
    p = next_prime(ZZ(2) ** (bits - 1))
    while p % 12 != 11:
        p = next_prime(p)
    return p


def walk(A, steps, name):
    """Walk ``steps`` random `(3,3)`-isogenies from ``A`` and check them."""
    factors, kinds, ok_steps = [], {}, 0
    # cached, and passed on to the codomains over the same field
    A.frobenius_polynomial()
    t = time.time()
    for _ in range(steps):
        Ks = A.max_iso_33_subgroup_gens()
        K = Ks[randrange(len(Ks))]
        φ = A.isogeny33(K)
        kind = type(φ[-1]).__name__
        kinds[kind] = kinds.get(kind, 0) + 1
        P, Q = A.random_element(), A.random_element()
        ok_steps += kernel_check(φ, K) and φ(P + Q) == φ(P) + φ(Q)
        factors.append(φ)
        A = φ.codomain()
    t = time.time() - t
    check(f"{name}: every step", ok_steps == steps,
          f"{ok_steps}/{steps}, {kinds}, {t / steps * 1000:.0f} ms per step")
    φ = AbelianSurfaceHom_composite.from_factors(factors, ())
    B = φ.domain()
    P, Q = B.random_element(), B.random_element()
    check(f"{name}: composite is a homomorphism", φ(P + Q) == φ(P) + φ(Q))
    t = time.time()
    φ̂ = φ.dual()
    ok = φ̂(φ(P)) == 3 ** steps * P
    check(f"{name}: dual composes to [3^{steps}]", ok,
          f"({time.time() - t:.1f}s)")


def run():
    set_random_seed(2026)
    primes = [227] if QUICK else [227, prime_11_mod_12(64)]
    steps = 10 if QUICK else 30
    for p in primes:
        print(f"\n=== p = {p} ===")
        walk(superspecial(p), steps, f"walk from a Jacobian, p={p}")
        F = field(p)
        E = EllipticCurve(F, [1, 0])
        E.set_order((p + 1) ** 2)
        walk(EllipticProduct(E, E), steps, f"walk from E x E, p={p}")
    print(f"\n{len(FAILURES)} failures", FAILURES)


if __name__ == '__main__':
    t = time.time()
    run()
    print(f"time {time.time() - t:.1f}s")
    sys.exit(1 if FAILURES else 0)
