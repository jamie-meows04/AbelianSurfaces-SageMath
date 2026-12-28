r"""
Randomised tests for ``qt_klpt2.py`` and ``qt_unified.py``.

For several primes `\ell` and sizes of `p`, this checks that
:meth:`~klpt2.qt_klpt2.QtKLPT2.connect` returns integral connecting matrices
of the expected degree (including the `E_0^2` detour and the identity case),
and that :meth:`~klpt2.qt_unified.QtKLPT2Unified.connect` returns valid
unified isogenies for levels of degree 1, and falls back to
:class:`~klpt2.klpt2_unified.KLPT2Unified` otherwise.

Usage::

    sage tests/test_qt_klpt2.py [quick]

- ``quick``: shorter run with fewer random cases.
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

from sage.all import RR, ZZ, log, next_prime, set_random_seed

from klpt2.iko import IKO
from klpt2.qt_klpt2 import QtKLPT2
from klpt2.qt_unified import QtKLPT2Unified
from klpt2.unified_model import UnifiedModel

QUICK = 'quick' in sys.argv
FAILURES = []


def check(name, ok, detail=''):
    """Record and print the result of one check."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def prime(bits):
    """Return the first prime `p > 2^{bits}` with `p \\equiv 7 \\bmod 8`."""
    p = next_prime(ZZ(2) ** bits)
    while p % 8 != 7:
        p = next_prime(p)
    return p


def integral(iko, γ):
    """Return whether all entries of ``γ`` lie in `O_0`."""
    return all(x in iko.O0 for x in γ.list())


def test_superspecial():
    cases = [(2, 20), (2, 64), (3, 20), (5, 32)]
    if not QUICK:
        cases += [(2, 128), (3, 64), (7, 32)]
    n = 2 if QUICK else 4
    for ell, bits in cases:
        iko = IKO(prime(bits))
        Q = QtKLPT2(iko, ell=ell)
        ok, worst = True, 0
        t = time.time()
        for s in range(n):
            set_random_seed(s)
            λ, μ = iko.random_polarisation(), iko.random_polarisation()
            for (a, b) in ((λ, μ), (λ, iko.I2), (iko.I2, μ)):
                γ, e, _ = Q.connect(a, b)
                ok &= IKO.CT(γ) * b * γ == ell ** e * a
                ok &= integral(iko, γ)
                worst = max(worst, RR(e / log(iko.p, ell)))
        check(f"QtKLPT2.connect ell={ell} {bits} bits", ok,
              f"max log_p(degree) {worst:.2f}, {time.time() - t:.1f}s")
    iko = IKO(prime(20))
    γ, e, _ = QtKLPT2(iko).connect(iko.I2, iko.I2)
    check("QtKLPT2.connect identity", e == 0 and γ == iko.I2)


def test_unified():
    cases = [(2, 6143), (2, prime(31)), (3, 6143)]
    if not QUICK:
        cases += [(2, prime(61)), (3, prime(31))]
    n = 2 if QUICK else 4
    for ell, p in cases:
        M = UnifiedModel(p)
        K = QtKLPT2Unified(M, ell=ell)
        ok, methods = True, set()
        t = time.time()
        for s in range(n):
            set_random_seed(s)
            H1, t1 = M.random_vertex(1)
            H2, t2 = M.random_vertex(1)
            γ, e, stats = K.connect(H1, t1, H2, t2)
            ok &= M.check(γ, e, H1, t1, H2, t2, ell=ell) == (True,) * 3
            methods.add(stats['method'])
        check(f"QtKLPT2Unified.connect d=1 ell={ell} p={p}",
              ok and methods == {'qt'}, f"{time.time() - t:.1f}s")
    M = UnifiedModel(6143)
    K = QtKLPT2Unified(M)
    set_random_seed(1)
    H1, t1 = M.random_vertex(2)
    H2, t2 = M.random_vertex(2)
    while not M.same_component(t1, t2):
        H2, t2 = M.random_vertex(2)
    γ, e, stats = K.connect(H1, t1, H2, t2)
    check("QtKLPT2Unified.connect d=2 falls back",
          M.check(γ, e, H1, t1, H2, t2) == (True,) * 3
          and stats['method'] == 'klpt2_unified')


if __name__ == '__main__':
    test_superspecial()
    test_unified()
    print(f"\n{len(FAILURES)} failure(s) {FAILURES}")
    sys.exit(1 if FAILURES else 0)
