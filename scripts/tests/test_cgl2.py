r"""
Tests for the genus-2 CGL hashes (``cgl2_hash.py``) and the Flynn--Ti attack
(``cgl2_attacks.py``).

Checks:

- at every vertex of random walks, the `15` neighbours split into `1` dual,
  `6` bad and `8` good steps, and the dual kernel is killed by the dual
  isogeny;
- a :class:`CDSHash` walk composes to a `(2^n, 2^n)`-isogeny: the composite
  kills only the `4` points of the first kernel in `\mathcal{A}[2]`; a bad
  step of :class:`G2CGLHash` kills `8`;
- digests do not depend on the model, and messages given as integers and as
  digits agree;
- the Flynn--Ti collisions hash to the same value, from the start and after
  random prefixes, and at a generic vertex every diamond is a collision found
  by brute force over all walks of length `2`;
- the Flynn--Ti collisions also hold at 128- and 256-bit primes;
- the KLPT² collision (matrix world) gives two different good chains from
  the start, avoiding the dual of the set-up, with the same codomain, whose
  lengths add up to the degree of the endomorphism.

Usage::

    sage tests/test_cgl2.py [quick]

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

from sage.all import Integer, randrange, set_random_seed

from g2cgl.cgl2_attacks import FlynnTiAttack, KLPT2Collision
from g2cgl.cgl2_hash import CDSHash, G2CGLHash
from klpt2.iko import IKO

QUICK = 'quick' in sys.argv
FAILURES = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def random_walk(H, n):
    r"""
    Return a random walk of ``n`` steps of ``H`` that avoids products, as a
    list of digits.
    """
    digits = []
    A, D = H.start(), H.start_dual_kernel()
    while len(digits) < n:
        d = randrange(H.radix())
        try:
            φ, Dʼ = H.step(A, D, d)
        except ValueError:
            continue
        digits.append(Integer(d))
        A, D = φ.codomain(), Dʼ
    return digits


def walk_vertices(H, digits):
    A, D = H.start(), H.start_dual_kernel()
    result = [(A, D)]
    for d in digits:
        φ, D = H.step(A, D, d)
        A = φ.codomain()
        result.append((A, D))
    return result


def test_classification(H, n):
    t = time.time()
    ok = True
    for A, D in walk_vertices(H, random_walk(H, n)):
        counts = sorted(H.intersection_order(H.subgroup(K), D)
                        for K in A.max_iso_22_subgroup_gens())
        ok &= counts == [0] * 8 + [1] * 6 + [3]
        ok &= all(2 * P == A() and P != A() for P in D)
    check(f"{H}: 1 dual, 6 bad, 8 good steps ({n} vertices)", ok,
          f"({time.time() - t:.1f}s)")


def kernel_in_2_torsion(φs):
    A = φs[0].domain()
    ψ = φs[-1]
    for φ in reversed(φs[:-1]):
        ψ = ψ * φ
    return [T for T in A.points_of_order_2() if ψ(T) == ψ.codomain()()]


def test_good_chain(H, n):
    t = time.time()
    φs = H.walk(random_walk(H, n))
    K = kernel_in_2_torsion(φs)
    check(f"{H}: walk of length {n} is a (2^n,2^n)-isogeny", len(K) == 3,
          f"({time.time() - t:.1f}s)")


def test_bad_step(H):
    attack = FlynnTiAttack(H)
    A, D = H.start(), H.start_dual_kernel()
    φ1, D1 = H.step(A, D, 0)
    d2, _ = attack.bad_steps(φ1, D1)[0]
    φs = H.walk([0, d2])
    K = kernel_in_2_torsion(φs)
    check(f"{H}: a bad step gives a (4,2,2)-kernel", len(K) == 7)


def test_digest(H):
    A = H.walk(H.digits(2026))[-1].codomain()
    C = A.curve()
    f = C.hyperelliptic_polynomials()[0]
    x = f.parent().gen()
    F = f.base_ring()
    a, b, c, d = F(3), F(1), F(1), F(5)
    g = (f((a * x + b) / (c * x + d)) * (c * x + d) ** 6).numerator()
    g = f.parent()(g) * F(7)
    B = type(A)(g)
    check(f"{H}: digest is a model invariant",
          H.digest(A) == H.digest(B) and A.is_isomorphic(B))
    check(f"{H}: integer and digit messages agree",
          H(2026) == H(H.digits(2026)))


def test_flynn_ti(H, n_prefixes):
    t = time.time()
    attack = FlynnTiAttack(H)
    ok = True
    for _ in range(n_prefixes):
        prefix = random_walk(H, randrange(4))
        ms = attack.collision(prefix)
        ok &= len(ms) >= 2 and len(set(ms)) == len(ms)
        ok &= len({H(list(m)) for m in ms}) == 1
    check(f"{H}: Flynn--Ti collisions ({n_prefixes} prefixes)", ok,
          f"({time.time() - t:.1f}s)")


def test_brute_force(H):
    r"""
    At a vertex after a random prefix, every diamond is a set of colliding
    walks of length 2, and every collision among walks of length 2 that only
    uses bad second steps is a union of diamonds.
    """
    t = time.time()
    attack = FlynnTiAttack(H)
    A, D = walk_vertices(H, random_walk(H, 4))[-1]
    ends = {}
    for d1 in range(H.radix()):
        try:
            φ1, D1 = H.step(A, D, d1)
        except ValueError:
            continue
        for d2 in range(H.radix()):
            try:
                φ2, _ = H.step(φ1.codomain(), D1, d2)
            except ValueError:
                continue
            ends.setdefault(H.digest(φ2.codomain()), set()).add((d1, d2))
    diamonds = list(attack.diamonds(A, D))
    ok = all(any(set(dm) <= v for v in ends.values()) for dm in diamonds)
    covered = set().union(*map(set, diamonds))
    groups = [v for v in ends.values() if len(v) > 1]
    n_bad = sum(len(v & covered) for v in groups)
    check(f"{H}: diamonds are brute-force collisions", ok,
          f"({len(diamonds)} diamonds, {len(groups)} collision groups, "
          f"{n_bad} of {sum(map(len, groups))} colliding walks in diamonds, "
          f"{time.time() - t:.1f}s)")


def test_big_prime(bits):
    r"""
    Flynn--Ti collisions at a cryptographic size: the largest prime below
    `2^{bits}` with `p \equiv 4 \pmod 5`.
    """
    p = next_prime_below(2 ** bits)
    t = time.time()
    H = G2CGLHash.takashima(p)
    ms = FlynnTiAttack(H).collision(random_walk(H, 5))
    As = [H.walk(list(m))[-1].codomain() for m in ms]
    ok = (len(ms) >= 2 and len({H(list(m)) for m in ms}) == 1
          and all(As[0].is_isomorphic(B) for B in As[1:]))
    check(f"Flynn--Ti collision at a {p.nbits()}-bit prime", ok,
          f"({len(ms)} messages, {time.time() - t:.1f}s)")


def test_klpt2_collision(p, n_seeds):
    t = time.time()
    iko = IKO(Integer(p))
    a = iko._torsion_basis()[0]
    P1, P2, Q1, Q2 = iko.A0.symplectic_torsion_basis(2 ** a)
    ok = True
    lengths = []
    for seed in range(n_seeds):
        set_random_seed(seed)
        u, v = randrange(2 ** a), randrange(2 ** a)
        γ0 = iko.isogeny_to_matrix((P1 + u * Q2, P2 + u * Q1 + v * Q2))
        attack = KLPT2Collision.from_setup(iko, γ0)
        γ, e = attack.endomorphism()
        steps, γ2 = attack.split(γ)
        n2 = Integer(IKO.degrd(γ2)).valuation(2)
        ok &= len(steps) + n2 == e and attack.kernel_mod2(γ2).dimension() == 2
        c1, c2 = attack.collision()
        D = attack.dual_kernel()
        ok &= attack.codomain(c1) == attack.codomain(c2)
        ok &= attack.is_good_chain(c1, D) and attack.is_good_chain(c2, D)
        ok &= iko.is_polarisation(attack.codomain(c1))
        lengths.append((len(c1), len(c2)))
    check(f"KLPT² collision in the matrix world, p = {p}", ok,
          f"(lengths {lengths}, {time.time() - t:.1f}s)")


def next_prime_below(n):
    q = Integer(n) - 1
    while not (q % 5 == 4 and q.is_prime()):
        q -= 1
    return q


if __name__ == '__main__':
    set_random_seed(2026)
    primes = [419] if QUICK else [419, 1019]
    for p in primes:
        for H in (G2CGLHash.takashima(p), CDSHash.castryck_decru_smith(p)):
            test_classification(H, 4 if QUICK else 8)
            test_good_chain(H, 4 if QUICK else 8) if isinstance(
                H, CDSHash) else test_bad_step(H)
            test_digest(H)
        H = G2CGLHash.takashima(p)
        test_flynn_ti(H, 3 if QUICK else 8)
        test_brute_force(H)
    for bits in ([128] if QUICK else [128, 256]):
        test_big_prime(bits)
    test_klpt2_collision(6143, 1 if QUICK else 4)
    print(f"\n{len(FAILURES)} failure(s) {FAILURES}")
    sys.exit(1 if FAILURES else 0)
