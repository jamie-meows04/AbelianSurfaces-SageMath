r"""
Tests for the `(2^n, 2^n)`- and `(2^e, 2^{e-f}, 2^f)`-isogeny chains
(the ``isogeny`` methods in ``abelian_surface.py``).

Oracle (Kani's lemma): for an isogeny `\sigma: E \to E'` of degree `d` and an
endomorphism `\gamma` of `E` of degree `2^n - d`, the subgroup
`\{(\sigma(P), \gamma(P)) : P \in E[2^n]\}` of `E' \times E` is maximal
isotropic and the quotient is again a product of elliptic curves. A random
maximal isotropic kernel almost never has a product quotient, so the chain
must pass through Jacobians and still split at the very end. Every chain is
also checked to kill its kernel and to be a homomorphism.

Usage::

    sage tests/test_chain.py [quick]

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

from sage.all import GF, EllipticCurve, Integer, polygen, set_random_seed

from abelian_surface.abelian_surface import AbelianSurface
from abelian_surface.elliptic_product import EllipticProduct
from test_isogenies import random_divisor

QUICK = 'quick' in sys.argv
FAILURES = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def two_squares(m):
    """Return (a, b) with a^2 + b^2 = m, or None."""
    a = 0
    while a * a <= m:
        b2 = m - a * a
        b = Integer(b2).isqrt()
        if b * b == b2:
            return a, b
        a += 1
    return None


def hom_ok(φ, A, pts):
    return all(φ(S + T) == φ(S) + φ(T) for S, T in zip(pts, pts[1:]))


def random_points(A, k):
    E1, E2 = A.cartesian_factors()
    return [A(E1.random_point(), E2.random_point()) for _ in range(k)]


def run():
    set_random_seed(2026)
    p = 6143  # p + 1 = 2^11 * 3
    Fp = GF(p)
    F = GF((p, 2), 'ω', modulus=polygen(Fp) ** 2 + 1)
    ω = F.gen()
    # E: y^2 = x^3 - x has the automorphism i: (x, y) -> (-x, ω y)
    E = EllipticCurve(F, [-1, 0])

    def i(P):
        return E(0) if P.is_zero() else E(-P[0], ω * P[1])

    T3 = [T for T in E(0).division_points(3) if T][0]
    σ = E.isogeny(T3)
    E3 = σ.codomain()

    # (2^n, 2^n): Kani kernels on E3 x E, which must split at the end
    ns = [1, 2, 3, 5, 7] if QUICK else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    for n in ns:
        ab = two_squares(2 ** n - 3)
        if ab is None:
            continue
        a, b = ab

        def γ(P):
            return a * P + b * i(P)
        P, Q = E.torsion_basis(2 ** n)
        A = EllipticProduct(E3, E)
        K = (A(σ(P), γ(P)), A(σ(Q), γ(Q)))
        t = time.time()
        φ = A.isogeny(K)
        t = time.time() - t
        kinds = [type(ψ.codomain()).__name__.split('_')[0][:4]
                 for ψ in φ.list()]
        check(f"Kani n={n}: degree", φ.degrd() == 2 ** n)
        check(f"Kani n={n}: kernel", all(φ(G) == φ.codomain()() for G in K))
        check(f"Kani n={n}: codomain splits",
              isinstance(φ.codomain(), EllipticProduct),
              f"{''.join(k[0] for k in kinds)}  {t:.2f}s")
        check(f"Kani n={n}: hom", hom_ok(φ, A, random_points(A, 4)))
        # not too small: some 2^n-torsion point outside the kernel survives
        check(f"Kani n={n}: (0, P) not in kernel",
              φ(A(E3(0), P)) != φ.codomain()())

        # Start from a Jacobian: glue first, then J.isogeny on the images
        if n >= 2:
            γ1 = A.isogeny22(tuple(2 ** (n - 1) * G for G in K))
            J = γ1.codomain()
            if not isinstance(J, EllipticProduct):
                KJ = tuple(γ1(G) for G in K)
                ψ = J.isogeny(KJ)
                pts = [random_divisor(J) for _ in range(4)]
                check(f"Jacobian start n={n}: splits",
                      isinstance(ψ.codomain(), EllipticProduct))
                check(f"Jacobian start n={n}: kernel",
                      all(ψ(G) == ψ.codomain()() for G in KJ))
                check(f"Jacobian start n={n}: hom", hom_ok(ψ, J, pts))
                χ = γ1.post_compose(ψ, K)
                check(f"Jacobian start n={n}: same codomain as A.isogeny",
                      sorted(e.j_invariant() for e in
                             χ.codomain().cartesian_factors()) ==
                      sorted(e.j_invariant() for e in
                             φ.codomain().cartesian_factors()))

    # Product kernel: codomain is E/<P> x E3/<Q> (Sage's isogenies)
    n = 6
    P, Q = E.torsion_basis(2 ** n)
    R, S = E3.torsion_basis(2 ** n)
    A = EllipticProduct(E, E3)
    φ = A.isogeny((A(P, E3(0)), A(E(0), S)))
    E1ʼ, E2ʼ = φ.codomain().cartesian_factors()
    check("product kernel: codomain j-invariants",
          (E1ʼ.j_invariant(), E2ʼ.j_invariant()) ==
          (E.isogeny(P).codomain().j_invariant(),
           E3.isogeny(S).codomain().j_invariant()))

    # Generic isotropic kernels (no oracle): kernel, hom, 3 generators
    for e, f in ([(4, 1), (6, 3)] if QUICK else
                 [(3, 1), (4, 1), (6, 3), (8, 2), (11, 5), (11, 11),
                  (11, 0)]):
        P1, Q1 = E.torsion_basis(2 ** e)
        P2, Q2 = E3.torsion_basis(2 ** e)
        e1 = P1.weil_pairing(Q1, 2 ** e)
        e2 = P2.weil_pairing(Q2, 2 ** e)
        c = (~e1).log(e2)
        A = EllipticProduct(E, E3)
        X, Y, Z = A(P1, P2), A(Q1, c * Q2), A(P1, E3(0))
        K = (X, 2 ** f * Y, 2 ** (e - f) * Z)
        orders = [AbelianSurface.two_power_order_exponent(G) for G in K]
        check(f"3 gens ({e},{e - f},{f}): orders", orders == [e, e - f, f])
        φ = A.isogeny(K)
        check(f"3 gens ({e},{e - f},{f}): degree", φ.degrd() == 2 ** e)
        check(f"3 gens ({e},{e - f},{f}): kernel",
              all(φ(G) == φ.codomain()() for G in K))
        check(f"3 gens ({e},{e - f},{f}): hom",
              hom_ok(φ, A, random_points(A, 4)))
        check(f"3 gens ({e},{e - f},{f}): Y survives" if f else
              f"3 gens ({e},{e},0): trivial R", f == 0 or
              φ(Y) != φ.codomain()())

    # Non-rational kernel: E over F_p, kernel only defined over F_{p^2}
    Ep = EllipticCurve(Fp, [-1, 0])
    E3p = Ep.isogeny([T for T in Ep(0).division_points(3) if T][0]).codomain()
    Ap = EllipticProduct(E3p, Ep)
    AF = Ap.change_ring(F)
    n = 5
    a, b = two_squares(2 ** n - 3)
    P, Q = E.torsion_basis(2 ** n)
    T3p = [T for T in Ep(0).division_points(3) if T][0]
    σF = E.isogeny(E(T3p))  # σp over F, same Vélu codomain
    assert σF.codomain() == AF.cartesian_factors()[0]
    K = tuple(AF(σF(G), a * G + b * i(G)) for G in (P, Q))
    check("non-rational: kernel not rational",
          any(G[0][0] not in Fp or G[0][1] not in Fp for G in K))
    φ = Ap.isogeny(K)
    check("non-rational: codomain splits",
          isinstance(φ.codomain(), EllipticProduct))
    check("non-rational: kernel", all(φ(G) == φ.codomain()() for G in K))
    pts = [Ap(E3p.random_point(), Ep.random_point()) for _ in range(4)]
    check("non-rational: hom on rational points", hom_ok(φ, Ap, pts))

    # Anti-isometry detection: the affine x-coordinate test agrees with a
    # search through all isomorphisms E1 -> E2, on every non-product kernel
    for E1, E2 in [(E, E), (E, E.change_weierstrass_model(2, 1, 0, 0)),
                   (E3, E3), (E, E3)]:
        A = EllipticProduct(E1, E2)
        isos = E1.change_ring(F.extension(2, 'ζ')).isomorphisms(
            E2.change_ring(F.extension(2, 'ζ'))) if E1.j_invariant() == \
            E2.j_invariant() else []
        agree = tot = 0
        for K in A.isogeny22_kernels():
            if A._product_kernel(K) is not None:
                continue
            (P1, Q1), (P2, Q2) = K
            slow = any(γ(P1).xy() == Q1.xy() and γ(P2).xy() == Q2.xy()
                       for γ in isos)
            agree += slow == A._is_anti_isometry_kernel(K)
            tot += 1
            φ = A.isogeny22(K)
            ok = (isinstance(φ.codomain(), EllipticProduct) == slow
                  and all(φ(G) == φ.codomain()() for G in K))
            check(f"anti-isometry j={E1.j_invariant()}: isogeny22", ok)
        check(f"anti-isometry test j={E1.j_invariant()}/{E2.j_invariant()}",
              agree == tot, f"{agree}/{tot}")

    # Isotropy: check=True rejects non-isotropic kernels; is_isotropic on a
    # Jacobian (via the checked chain) agrees with Weil pairings on E x E3
    A = EllipticProduct(E, E3)
    n = 4
    P1, Q1 = E.torsion_basis(2 ** n)
    P2, Q2 = E3.torsion_basis(2 ** n)
    e1, e2 = P1.weil_pairing(Q1, 2 ** n), P2.weil_pairing(Q2, 2 ** n)
    c = (~e1).log(e2)
    rejected = agree = tot = 0
    for k in range(2 ** n):
        K = (A(P1, P2), A(Q1, k * Q2))
        iso = A.is_isotropic(K)
        check(f"is_isotropic k={k}", iso == ((k - c) % 2 ** n == 0))
        if not iso:
            try:
                A.isogeny(K)
            except ValueError:
                rejected += 1
            tot += 1
    check("check=True rejects non-isotropic kernels", rejected == tot,
          f"{rejected}/{tot}")
    # on the Jacobian after a gluing step
    K = (A(P1, P2), A(Q1, c * Q2))
    γ = A.isogeny22(tuple(2 ** (n - 1) * G for G in K))
    J = γ.codomain()
    for k in [c, c + 2, c + 4, c + 8]:
        KJ = (γ(A(P1, P2)), γ(A(Q1, k * Q2)))
        if any(AbelianSurface.two_power_order_exponent(G) != n - 1
               for G in KJ):
            continue
        tot = A.is_isotropic((A(P1, P2), A(Q1, k * Q2)))
        check(f"Jacobian is_isotropic k-c={k - c}",
              J.is_isotropic(KJ) == tot, f"expected {tot}")
    # cost of the check
    K = (A(P1, P2), A(Q1, c * Q2))
    t = time.time()
    for _ in range(5):
        A.isogeny(K, check=False)
    t0 = time.time() - t
    t = time.time()
    for _ in range(5):
        A.isogeny(K)
    t1 = time.time() - t
    print(f"      isogeny 5x: check=False {t0:.3f}s, check=True {t1:.3f}s")

    # Errors
    A = EllipticProduct(E, E3)
    P1, Q1 = E.torsion_basis(8)
    for bad, msg in [((A(P1, E3(0)), A(2 * Q1, E3(0))), "same order"),
                     ((A(P1, E3(0)),), "two or three")]:
        try:
            A.isogeny(bad)
            check(f"error: {msg}", False, "no error raised")
        except ValueError as err:
            check(f"error: {msg}", msg in str(err), str(err))


if __name__ == '__main__':
    t = time.time()
    run()
    print(f"\n{len(FAILURES)} failures {FAILURES}")
    print(f"time {time.time() - t:.1f}s")
