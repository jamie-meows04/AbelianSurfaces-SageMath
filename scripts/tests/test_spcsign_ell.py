r"""
Randomised tests for SPC-Sign with `(\ell,\ell)`-walks, `\ell = 2, 3, 5, 7`.

For each prime `\ell` and characteristic `p` this checks:

- the step matrices of :class:`~spcsign.spc_ell.SPCEll`: one of reduced
  degree `\ell` for each of the `(\ell^2 + 1)(\ell^2 + \ell + 1)` kernels,
  of which `(\ell^2 + 1)(\ell + 1)` give a principally polarised codomain;
- the degree bound: the walk length `k` is the largest with
  `\ell^k \le p / 8`;
- key generation: `\varphi^* \mu \varphi = \ell^k \mu_0`, `\varphi` is not
  divisible by `\ell` (no backtracking), and `\ell \varphi` is rejected at
  the default bound;
- the witness bound: the witness coordinates are below the public bound
  and below `2^{B-1}`;
- signatures (:class:`~spcsign.voleith_z.IntSign`): a valid signature
  verifies; a wrong message, a wrong witness, a witness correct only modulo
  the check prime, a tampered correction and a changed counter are all
  rejected; the witness of a key for another prime `\ell'` does not sign
  for `\ell`;
- at the toy prime, the exhaustive search
  :meth:`~spcsign.spc_sign.SPC.connections` finds the secret, and the number of
  connections of degree `\ell^k` is small.

Usage::

    sage tests/test_spcsign_ell.py [quick]

- ``quick``: only the toy prime `p = 1019`; otherwise also `p = 2^{61} - 1`
  and `p = 2^{127} - 1`.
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
from spcsign.spc_ell import SPCEll, StatementEll, public_bound_ell
from spcsign.voleith_z import IntSign

QUICK = 'quick' in sys.argv
FAILURES = []
ELLS = (2, 3, 5, 7)
TOY = 1019


def check(name, ok, detail=''):
    """Record and print the result of one check."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def instance(p, ell, seed=0):
    """Return ``(spc, μ, φ, st, w, S)`` for a key of a new instance."""
    iko = IKO(ZZ(p))
    set_random_seed(seed)
    spc = SPCEll(iko, ell, base=iko.I2)
    μ, φ = spc.keygen()
    st = StatementEll(spc, μ)
    w = st.x_of(φ)
    B = int(public_bound_ell(st)).bit_length() + 1
    S = IntSign(st, B)
    return spc, μ, φ, st, w, S


def test_steps(p, ell, spc):
    q = ell
    M = spc.steps
    iko = spc.iko
    check(f"p={p} ℓ={ell}: number of kernels", len(M) ==
          (q ** 2 + 1) * (q ** 2 + q + 1), f"{len(M)}")
    check(f"p={p} ℓ={ell}: reduced degree ℓ",
          all(IKO.degrd(β) == ell for β in M))
    good = sum(iko.is_polarisation(IKO.codomain(β, iko.I2)) for β in M)
    check(f"p={p} ℓ={ell}: principal neighbours of I2",
          good == (q ** 2 + 1) * (q + 1), f"{good}")


def test_key(p, ell, spc, μ, φ, st, w, S):
    k, N = spc.k, spc.degree
    check(f"p={p} ℓ={ell}: degree bound ℓ^k ≤ p/8 < ℓ^(k+1)",
          N <= ZZ(p) // 8 < N * ell, f"k={k}")
    check(f"p={p} ℓ={ell}: φ* μ φ = ℓ^k μ0",
          IKO.CT(φ) * μ * φ == N * spc.base and spc.is_connection(φ, μ))
    check(f"p={p} ℓ={ell}: φ primitive (no backtracking)",
          not all(x / ell in spc.iko.O0 for x in φ.list()))
    check(f"p={p} ℓ={ell}: ℓφ rejected at the default bound",
          not spc.is_connection(ell * φ, μ))
    check(f"p={p} ℓ={ell}: integer witness", st.check_integer(w))
    wmax = max(abs(c) for c in w)
    bnd = public_bound_ell(st)
    check(f"p={p} ℓ={ell}: witness bound",
          wmax <= bnd and wmax < 2 ** (S.B - 1),
          f"|w| {wmax.bit_length()} bits, public bound "
          f"{bnd.bit_length()} bits, B = {S.B}")


def test_sign(p, ell, S, w, other_w):
    t = time.time()
    sig = S.sign(b'msg', w)
    check(f"p={p} ℓ={ell}: valid signature", S.verify(b'msg', sig),
          f"{time.time() - t:.2f}s, {sig['attempts']} attempt(s)")
    check(f"p={p} ℓ={ell}: wrong message rejected",
          not S.verify(b'other', sig))
    bad = list(w)
    bad[0] += 1
    check(f"p={p} ℓ={ell}: wrong witness rejected",
          not S.verify(b'msg', S.sign(b'msg', bad, zk=False)))
    fake = [w[0] + S.ell] + list(w[1:])
    check(f"p={p} ℓ={ell}: witness correct only mod check prime rejected",
          not S.verify(b'msg', S.sign(b'msg', fake, zk=False)))
    sig2 = dict(sig, ct=[list(r) for r in sig['ct']])
    sig2['ct'][0][0] += 1
    check(f"p={p} ℓ={ell}: tampered correction rejected",
          not S.verify(b'msg', sig2))
    check(f"p={p} ℓ={ell}: changed counter rejected",
          not S.verify(b'msg', dict(sig, ctr=sig['ctr'] + 1)))
    if other_w is not None:
        lab, ow = other_w
        check(f"p={p} ℓ={ell}: witness of an ℓ={lab} key rejected",
              not S.verify(b'msg', S.sign(b'msg', ow, zk=False)))


def test_search(p, ell, spc, μ, φ):
    t = time.time()
    sols = spc.connections(μ, spc.degree)
    found = any(γ == φ for γ in sols)
    check(f"p={p} ℓ={ell}: exhaustive search finds the secret", found,
          f"{len(sols)} connections (with automorphisms), "
          f"{time.time() - t:.1f}s")


if __name__ == '__main__':
    primes = [TOY] if QUICK else [TOY, 2 ** 61 - 1, 2 ** 127 - 1]
    t0 = time.time()
    for p in primes:
        keys = {}
        for ell in ELLS:
            t = time.time()
            spc, μ, φ, st, w, S = instance(p, ell)
            print(f"--- p = {p}, ℓ = {ell}, k = {spc.k} "
                  f"(setup {time.time() - t:.1f}s)", flush=True)
            keys[ell] = (spc, μ, φ, st, w, S)
            test_steps(p, ell, spc)
            test_key(p, ell, spc, μ, φ, st, w, S)
        for ell in ELLS:
            spc, μ, φ, st, w, S = keys[ell]
            # a key for another prime on the same base, read in this
            # instance's coordinates: it is a connection to another vertex
            other = ELLS[(ELLS.index(ell) + 1) % len(ELLS)]
            test_sign(p, ell, S, w, (other, [int(c) for c in
                                             st.x_of(keys[other][2])]))
            if p == TOY:
                test_search(p, ell, spc, μ, φ)
    print(f"\n{len(FAILURES)} failure(s) in {time.time() - t0:.0f}s",
          flush=True)
    for name in FAILURES:
        print(f"  {name}")
    sys.exit(1 if FAILURES else 0)
