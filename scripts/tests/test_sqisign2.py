r"""
Tests for the genus-2 SQIsign protocol files ``sqisign2_no_response.py``
and ``sqisign2_toy.py``.

The toy protocol with the direct response is run end to end: honest
responses are accepted, and wrong ones (a different kernel, the wrong
degree, a backtracking kernel, the wrong challenge surface) are rejected by
:meth:`SQIsign2.verify_isogeny`. The leak of the direct response is checked
with ``recover_secret_key``.

Usage::

    sage tests/test_sqisign2.py [quick]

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

from sage.all import Integer, set_random_seed

from klpt2.iko import IKO
from g2sqisign.sqisign2_no_response import SQIsign2
from g2sqisign.sqisign2_toy import DirectResponseSQIsign2

QUICK = 'quick' in sys.argv
FAILURES = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def run_toy(p, exponents, trials):
    iko = IKO(Integer(p))
    Σ = DirectResponseSQIsign2(iko, *exponents)
    for trial in range(trials):
        label = (f"{Integer(p).nbits()}-bit p, (e_sk, e_com, e_chl) = "
                 f"{exponents}, {trial}")
        t = time.time()
        pk, sk = Σ.keygen()
        φ_com, S_com = Σ.commit(sk)
        φ_chl, λ_chl, A_chl = Σ.challenge(φ_com)
        φ_rsp, gens, A_rsp = Σ.respond(sk, S_com, φ_chl)
        ok = Σ.verify(pk, A_chl, gens)
        check(f"{label}: honest response accepted", ok,
              f"({time.time() - t:.1f}s)")
        check(f"{label}: response codomain is the challenge surface",
              A_rsp.is_isomorphic(A_chl))
        check(f"{label}: wrong degree rejected",
              not Σ.verify(pk, A_chl, tuple(2 * R for R in gens)))
        check(f"{label}: wrong challenge surface rejected",
              not Σ.verify(pk, pk, gens))
        φ = Σ.recover_secret_key(φ_com, φ_chl, φ_rsp)
        check(f"{label}: one transcript reveals the secret isogeny",
              iko.matrix_to_isogeny(φ).codomain().is_isomorphic(pk))


def test_verify_isogeny():
    iko = IKO(Integer(6143))
    A0 = iko.A0
    P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(Integer(2) ** 4)
    K1 = (P1 + Q2, P2 + Q1 + 3 * Q2)
    f = A0.isogeny(K1)
    R1, R2, S1, S2 = f.codomain().symplectic_torsion_basis(Integer(2) ** 4)
    K2 = (R1 + S1 + S2, R2 + S1 + 5 * S2)
    B = f.codomain().isogeny(K2).codomain()
    check("two blocks accepted",
          SQIsign2.verify_isogeny(A0, B, [K1, K2], degree=2**8))
    check("two blocks, wrong degree rejected",
          not SQIsign2.verify_isogeny(A0, B, [K1, K2], degree=2**7))
    check("non-isotropic kernel rejected",
          not SQIsign2.verify_isogeny(A0, B, [(P1, P2 + Q1)]))
    back = tuple(f(T) for T in (P1, P2))
    C = f.codomain().isogeny(back).codomain()
    check("backtracking rejected",
          not SQIsign2.verify_isogeny(A0, C, [K1, back]))
    check("backtracking accepted with primitive=False",
          SQIsign2.verify_isogeny(A0, C, [K1, back], primitive=False))
    Σ = SQIsign2(iko, 3, 4, 4)
    check("SQIsign2.verify on a valid isogeny",
          Σ.verify(A0, B, [K1, K2], degree=2**8))


if __name__ == '__main__':
    set_random_seed(0)
    t0 = time.time()
    test_verify_isogeny()
    run_toy(6143, (3, 4, 4), 1 if QUICK else 3)
    if not QUICK:
        run_toy(5 * 2**248 - 1, (20, 20, 20), 1)
    print(f"\n{len(FAILURES)} failures {FAILURES}")
    print(f"time {time.time() - t0:.1f}s")
    sys.exit(1 if FAILURES else 0)
