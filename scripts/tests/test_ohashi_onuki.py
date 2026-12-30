r"""
Tests for the Ohashi--Onuki attack on the CDS hash
(``OhashiOnukiAttack`` in ``cgl2_attacks.py``).

Checks:

- the endomorphisms `i, j` of `E_0` satisfy `i^2 = -3`, `j^2 = -p`,
  `ij = -ji`, and :meth:`represent_integer` has the right norm;
- the graph of :meth:`chain_matrix` is killed by the gluing and the padding
  steps of the hash, and the graph of the matrix plus `2^d` times anything
  nonzero is not;
- the Kani isogeny of a found endomorphism ends at a product of elliptic
  curves, and its walk starts with the padding digits;
- the two messages hash to the same value, the first is a prefix of the
  second, for several seeds and paddings;
- the attack at the 128-bit prime of [OO2025]_, Section 6 (not in quick mode).

Usage::

    sage tests/test_ohashi_onuki.py [quick]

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

from sage.all import Integer, ZZ, matrix, set_random_seed

from abelian_surface.elliptic_product import EllipticProduct
from g2cgl.cgl2_attacks import OhashiOnukiAttack
from g2cgl.cgl2_hash import CDSHash

QUICK = 'quick' in sys.argv
FAILURES = []
P_SMALL = Integer(786431)                         # 3 * 2^18 - 1
P_128 = Integer(2) ** 86 * 3 * 6397 * 229172347 - 1


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def kills_graph(attack, M, d):
    r"""
    Return whether the gluing and the ``d`` padding steps kill the graph of
    the integer matrix ``M`` on `E_0[2^{d+1}]`.
    """
    _, steps = attack._chain()
    e = attack._e
    ιa, ιb = attack._ι
    G = [2 ** (e - d - 1) * attack._P0, 2 ** (e - d - 1) * attack._Q0]
    for k in range(2):
        a, c = M.column(k)
        X = attack._B(ιa(G[k]), ιb(a * G[0] + c * G[1]))
        for φ in steps:
            X = φ(X)
        if X != steps[-1].codomain()():
            return False
    return True


def test_endomorphisms():
    H = CDSHash.castryck_decru_smith(P_SMALL, padding=2)
    attack = OhashiOnukiAttack(H)
    i = attack.endomorphism((0, 1, 0, 0))
    j = attack.endomorphism((0, 0, 1, 0))
    k = attack.endomorphism((0, 0, 0, 1))
    ok = True
    for _ in range(5):
        P = attack._E0.random_point()
        ok &= i(i(P)) == -3 * P and j(j(P)) == -P_SMALL * P
        ok &= i(j(P)) == k(P) == -j(i(P))
    check("endomorphisms: i^2 = -3, j^2 = -p, ij = -ji = k", ok)
    N1, N2 = attack.degrees()
    ok = True
    for _ in range(5):
        x, y, z, w = attack.represent_integer(N1 * N2)
        ok &= x ** 2 + 3 * y ** 2 + P_SMALL * (z ** 2 + 3 * w ** 2) == N1 * N2
    check("represent_integer: norm N1 N2", ok)


def test_chain_matrix():
    for d in (1, 2, 3):
        H = CDSHash.castryck_decru_smith(P_SMALL, padding=d)
        attack = OhashiOnukiAttack(H)
        M = attack.chain_matrix().change_ring(ZZ)
        ok = kills_graph(attack, M, d)
        others = [M + 2 ** d * matrix(ZZ, 2, 2, [a, b, c, f])
                  for a in range(2) for b in range(2) for c in range(2)
                  for f in range(2) if a or b or c or f]
        unique = not any(kills_graph(attack, N, d) for N in others)
        check(f"chain_matrix d={d}: graph killed by the padding, uniquely",
              ok and unique)


def test_kani(d=2, seed=0):
    H = CDSHash.castryck_decru_smith(P_SMALL, padding=d)
    attack = OhashiOnukiAttack(H)
    set_random_seed(seed)
    α, σ = attack.find_endomorphism()
    K = attack.kani_kernel(α, σ)
    product = isinstance(attack._B.isogeny(K).codomain(), EllipticProduct)
    digits, φs = attack.kani_walk(K)
    check(f"kani d={d} seed={seed}: product codomain, padding digits, "
          f"length e - 2",
          product and digits[:d] == [0] * d
          and len(digits) == attack._e - 2,
          f"samples={attack._samples}")


def test_collisions(p, ds, seeds):
    for d in ds:
        H = CDSHash.castryck_decru_smith(p, padding=d)
        attack = OhashiOnukiAttack(H)
        for seed in seeds:
            set_random_seed(seed)
            t = time.time()
            m1, m2 = attack.collision()
            ok = (m2[:len(m1)] == m1 and len(m2) == len(m1) + 2
                  and m1[:d] == (0,) * d and H(m1) == H(m2))
            check(f"collision p~2^{p.nbits()} d={d} seed={seed}", ok,
                  f"samples={attack._samples} "
                  f"time={time.time() - t:.1f}s")


if __name__ == '__main__':
    t0 = time.time()
    test_endomorphisms()
    test_chain_matrix()
    test_kani()
    if QUICK:
        test_collisions(P_SMALL, (2,), range(2))
    else:
        test_kani(3, 1)
        test_collisions(P_SMALL, (1, 2, 3), range(4))
        test_collisions(Integer(51539607551), (4,), range(2))
        test_collisions(P_128, (2, 3), range(1))
    print(f"\n{len(FAILURES)} failures in {time.time() - t0:.1f}s")
    sys.exit(1 if FAILURES else 0)
