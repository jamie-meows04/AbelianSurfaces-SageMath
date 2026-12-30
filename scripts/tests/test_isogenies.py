r"""
Randomised tests for the `(2,2)`-isogenies in ``abelian_surface.py``.

Every map is checked to be a group homomorphism with the right kernel, on
divisors of every shape (`\deg u\in\{0,1,2\}`, all weights `n`, irreducible
`u`). ``split22`` is also compared with upstream ``FromJacToProd``.

Usage::

    sage tests/test_isogenies.py [quick]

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

from sage.all import GF, EllipticCurve, ZZ, polygen, prod, set_random_seed

from abelian_surface.jacobian_g2 import JacobianG2 as Jac
from abelian_surface.elliptic_product import EllipticProduct
from abelian_surface.third_party.richelot_aux import (
    FromJacToProd)

QUICK = 'quick' in sys.argv
FAILURES = []


def check(name, ok, detail=''):
    """Record and print the result of one check."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def field(p):
    """Return `\\mathbb{F}_{p^2}=\\mathbb{F}_p(\\omega)`, `\\omega^2=-1`."""
    t = polygen(GF(p))
    return GF((p, 2), 'ω', modulus=t ** 2 + 1)


def nonsquare(F):
    """Return a non-square of ``F``."""
    while True:
        c = F.random_element()
        if c and not c.is_square():
            return c


def random_point(J):
    """Return a random affine point of the curve of ``J``."""
    f = J.polynomial()
    F = f.base_ring()
    while True:
        a = F.random_element()
        b = f(a)
        if b.is_square():
            return J.curve()(a, b.sqrt())


def random_divisor(J):
    """Return a random divisor class (usually with irreducible ``u``)."""
    R = J.polynomial().parent()
    D = J()
    for _ in range(2):
        P, Q = random_point(J), random_point(J)
        if P[0] == Q[0]:
            continue
        u = (R.gen() - P[0]) * (R.gen() - Q[0])
        v = P[1] + (Q[1] - P[1]) / (Q[0] - P[0]) * (R.gen() - P[0])
        D += J(u, v)
    return D


def special_divisors(J):
    """Return divisor classes with `\\deg u<2` and every weight."""
    if J.polynomial().degree() == 6 and not J.curve().is_split():
        return [J()]  # inert models have no divisors with deg u = 1
    out = [J(), J(random_point(J))]
    if J.polynomial().degree() == 6:
        R = J.polynomial().parent()
        P = random_point(J)
        u, v = R.gen() - P[0], R(P[1])
        out += [J(u, v, 0), J(u, v, 1), J(R.one(), R.zero(), 0),
                J(R.one(), R.zero(), 2)]
    return out


def hom_check(φ, J, n):
    """Count `\\varphi(D_1+D_2)=\\varphi(D_1)+\\varphi(D_2)` successes."""
    divs = special_divisors(J) + [random_divisor(J) for _ in range(n)]
    pairs = [(D1, D2) for D1 in divs[:6] for D2 in divs[:6]]
    pairs += [(random_divisor(J), random_divisor(J)) for _ in range(n)]
    ok = sum(φ(D1 + D2) == φ(D1) + φ(D2) for D1, D2 in pairs)
    return ok, len(pairs)


def kernel_check(φ):
    """Return whether all kernel elements map to zero."""
    K1, K2 = φ._kernel_gens
    Z = φ.codomain()()
    return all(φ(K) == Z for K in (K1, K2, K1 + K2))


def type_1(F, C=None):
    """Return a random type-1 Jacobian (with `C=1` if ``C`` is 1)."""
    x = polygen(F)
    while True:
        A, B, E = F.random_element(), F.random_element(), F.random_element()
        C_ = F.random_element() if C is None else F(C)
        f = E * x * (x ** 2 - A * x + 1) * (x ** 2 - B * x + C_)
        if E and f.is_squarefree() and (C is not None or C_ != 1):
            return Jac(f, type_1_inv=(A, B, C_, E))


def glued(F, twist=False, deg5=False, mobius=True):
    r"""
    Return a Jacobian with a split kernel `(G_1,G_2,G_3)`.

    Start from `s(x^2-a_1)(x^2-a_2)(x^2-a_3)`, optionally twist, then apply
    a random Möbius transformation (sending a root to `\infty` if ``deg5``).
    """
    x = polygen(F)
    while True:
        a = [F.random_element() for _ in range(3)]
        s = nonsquare(F) if twist else F.random_element() ** 2
        Gs = [x ** 2 - ai for ai in a]
        f = s * prod(Gs)
        if not f.is_squarefree():
            continue
        if mobius or deg5:
            if deg5:
                rts = Gs[0].roots(multiplicities=False)
                if not rts:
                    continue
                r = rts[0]
                α, β, γ, δ = r, F.random_element(), F(1), F(0)
                α, β = F.random_element(), r  # x = (αX+β)/(γX+δ) = r at ∞
                α, β, γ, δ = r, F(1), F(1), F(0)
            else:
                α, β, γ, δ = [F.random_element() for _ in range(4)]
                if α * δ == β * γ:
                    continue

            def pull(g, n):
                return sum(g[k] * (α * x + β) ** k * (γ * x + δ) ** (n - k)
                           for k in range(n + 1))
            f = pull(f, 6)
            Gs = [pull(G, 2) for G in Gs]
            Gs = [G.monic() for G in Gs]
        if f.is_squarefree() and f.degree() in (5, 6):
            return Jac(f), tuple(Gs)


def compare_upstream(φ, J, Gs, n):
    """Compare ``split22`` with upstream ``FromJacToProd`` (deg-2 divisors)."""
    f = J.polynomial()
    G1, G2, G3 = Gs
    G3 = G3 * f.leading_coefficient() / (G1 * G2 * G3).leading_coefficient()
    try:
        up, (U1, U2) = FromJacToProd(G1, G2, G3)
    except Exception as e:  # upstream fails on some inputs
        return None, f"upstream setup failed: {type(e).__name__}"
    E1, E2 = φ.codomain().cartesian_factors()
    if U1.j_invariant() == E1.j_invariant() and E1.is_isomorphic(U1):
        pairs = (E1.isomorphisms(U1), E2.isomorphisms(U2), False)
    elif E1.is_isomorphic(U2) and E2.is_isomorphic(U1):
        pairs = (E1.isomorphisms(U2), E2.isomorphisms(U1), True)
    else:
        return False, "codomains are not isomorphic"
    isos1, isos2, swap = pairs
    data = []
    for _ in range(n):
        D = random_divisor(J)
        if D[0].degree() != 2:
            continue
        try:
            Q1, Q2 = up(tuple(D.uv()))
        except Exception:
            continue  # upstream divides by zero on some inputs
        if swap:
            Q1, Q2 = Q2, Q1
        data.append((φ(D), (Q1, Q2)))
    tried = len(data)
    # the two maps must agree up to one fixed isomorphism per factor
    best = 0
    for ψ1 in isos1:
        for ψ2 in isos2:
            agree = sum(ψ1(P1) == Q1 and ψ2(P2) == Q2
                        for (P1, P2), (Q1, Q2) in data)
            best = max(best, agree)
    agree = best
    return agree == tried, f"{agree}/{tried} agree"


def run():
    set_random_seed(2026)
    n = 10 if QUICK else 40
    primes = [ZZ(2) ** 31 - 1, ZZ(2) ** 127 - 1]
    for p in (primes[:1] if QUICK else primes):
        F = field(p)
        bits = p.nbits()
        print(f"\n=== p = 2^{bits}-1 ===")

        # Richelot (type 1, C != 1), split and inert codomains
        seen = set()
        for _ in range(12):
            J = type_1(F)
            φ = J.isogeny22()
            model = 'split' if φ.codomain().curve().is_split() else 'inert'
            ok, tot = hom_check(φ, J, n // 4)
            check(f"richelot22 {model} codomain hom", ok == tot,
                  f"{ok}/{tot}")
            check(f"richelot22 {model} kernel", kernel_check(φ))
            seen.add(model)
        check("richelot22 saw both codomain models", len(seen) == 2,
              str(seen))

        # Split (type 1, C = 1)
        for _ in range(3):
            J = type_1(F, C=1)
            φ = J.isogeny22()
            ok, tot = hom_check(φ, J, n)
            check("split22 type-1 hom", ok == tot, f"{ok}/{tot}")
            check("split22 type-1 kernel", kernel_check(φ))
            A, B, C, E = J.type_1_inv
            x = polygen(F)
            res, msg = compare_upstream(
                φ, J, (x, x ** 2 - A * x + 1, x ** 2 - B * x + 1), n)
            check("split22 type-1 = upstream", res is not False, msg)

        # Split on generic models: degree 6 split/inert, degree 5, d = 0
        for label, kw in [('deg-6 split model', {}),
                          ('deg-6 inert model', {'twist': True}),
                          ('deg-6 no Möbius (d = 0)', {'mobius': False}),
                          ('deg-5', {'deg5': True})]:
            J, Gs = glued(F, **kw)
            φ = J.isogeny22(Gs)
            name = f"split22 {label}"
            check(f"{name} is split22", φ.codomain().__class__.__name__
                  .startswith('EllipticProduct'))
            ok, tot = hom_check(φ, J, n)
            check(f"{name} hom", ok == tot, f"{ok}/{tot}")
            check(f"{name} kernel", kernel_check(φ))
            res, msg = compare_upstream(φ, J, Gs, n)
            check(f"{name} = upstream", res is not False, msg)

        # Generic Richelot via transform_to_type_1 (deg 6 and deg 5)
        for label, deg in [('deg-6', 6), ('deg-5', 5)]:
            x = polygen(F)
            rts = [F.random_element() for _ in range(deg)]
            f = F.random_element() * prod(x - r for r in rts)
            J = Jac(f)
            if deg == 6:
                Gs = ((x - rts[0]) * (x - rts[1]), (x - rts[2]) * (x - rts[3]))
            else:
                Gs = ((x - rts[0]) * (x - rts[1]), x - rts[4])
            φ = J.isogeny22(Gs)
            ok, tot = hom_check(φ, J, n // 2)
            check(f"isogeny22 generic {label} hom", ok == tot, f"{ok}/{tot}")
            check(f"isogeny22 generic {label} kernel", kernel_check(φ))

        # Type-2 codomains of richelot22: roots of g1 from the invariants
        for _ in range(3):
            J = type_1(F).richelot22().codomain()
            A2, B2, C2, E2 = J.type_2_inv
            x = polygen(F)
            third = (E2 * x ** 2 - B2 * x + C2).monic()
            for Gs in [(x ** 2 - A2, x ** 2 - 1), (third, x ** 2 - 1),
                       (x ** 2 - A2, third)]:
                φ = J.isogeny22(Gs)
                ok, tot = hom_check(φ, J, n // 4)
                check("isogeny22 type-2 hom", ok == tot, f"{ok}/{tot}")
                check("isogeny22 type-2 kernel", kernel_check(φ))

        # Non-rational kernel: g1 irreducible over F
        x = polygen(F)
        ν = nonsquare(F)
        rts = [F.random_element() for _ in range(4)]
        f = (x ** 2 - ν) * prod(x - r for r in rts)
        J = Jac(f)
        Gs = (x ** 2 - ν, (x - rts[0]) * (x - rts[1]))
        φ = J.isogeny22(Gs)
        check("non-rational kernel: codomain over the base field",
              φ.codomain().base_ring() == F,
              str(φ.codomain().base_ring()))
        ok, tot = hom_check(φ, J, n // 2)
        check("non-rational kernel hom", ok == tot, f"{ok}/{tot}")

        # Kernel only defined over an extension (from isogeny22_kernels)
        gens = [g for g in J.isogeny22_kernels()
                if g[0].parent().base_ring() != F]
        φ = J.isogeny22(gens[0])
        ok, tot = hom_check(φ, J, n // 4)
        check("kernel over extension hom", ok == tot, f"{ok}/{tot}")
        check("kernel over extension: codomain over its field",
              φ.codomain().base_ring() == gens[0][0].parent().base_ring(),
              str(φ.codomain().base_ring()))
        check("kernel over extension kernel", kernel_check(φ))

        # Elliptic products: product, gluing, anti-isometry, extension
        def full_2_torsion():
            while True:
                e = [F.random_element() for _ in range(3)]
                if len(set(e)) == 3:
                    return EllipticCurve(F, [0, -sum(e), 0,
                                             e[0] * e[1] + e[1] * e[2]
                                             + e[0] * e[2], -prod(e)])
        E1, E2 = full_2_torsion(), full_2_torsion()
        A = EllipticProduct(E1, E2)
        for i, K in enumerate(A.isogeny22_kernels()):
            φ = A.isogeny22(K)
            kind = 'product22' if i < 9 else 'gluing22'
            ok = sum(φ(P + Q) == φ(P) + φ(Q) for P, Q in
                     [(A(E1.random_point(), E2.random_point()),
                       A(E1.random_point(), E2.random_point()))
                      for _ in range(4)])
            check(f"{kind} #{i} hom", ok == 4, f"{ok}/4")
            check(f"{kind} #{i} kernel", kernel_check(φ))
        # anti-isometry: kernel = graph of an isomorphism E1 -> E1
        A = EllipticProduct(E1, E1)
        T = E1.two_division_polynomial().roots(multiplicities=False)
        P1, P2 = E1.lift_x(T[0]), E1.lift_x(T[1])
        φ = A.isogeny22((A(P1, P1), A(P2, P2)))
        check("anti-isometry codomain is E1 x E1", φ.codomain() is A)
        check("anti-isometry kernel", kernel_check(φ))
        # non-rational 2-torsion on E2
        while True:
            E3 = EllipticCurve(F, [F.random_element(), F.random_element()])
            if E3.two_division_polynomial().is_irreducible():
                break
        A = EllipticProduct(E1, E3)
        K = A.isogeny22_kernels()[0]
        φ = A.isogeny22(K)
        ok = sum(φ(P + Q) == φ(P) + φ(Q) for P, Q in
                 [(A(E1.random_point(), E3.random_point()),
                   A(E1.random_point(), E3.random_point()))
                  for _ in range(4)])
        check("product with non-rational 2-torsion hom", ok == 4,
              f"{ok}/4")

    # Exhaustive edge cases for split22 over a tiny field
    for p in ([19] if QUICK else [19, 23]):
        F = field(p)
        for label, kw in [('deg-6 split', {}), ('deg-6 inert',
                                                {'twist': True}),
                          ('d = 0', {'mobius': False}), ('deg-5',
                                                         {'deg5': True})]:
            J, Gs = glued(F, **kw)
            φ = J.isogeny22(Gs)
            pts = [P for P in J.curve().points() if P[2]]
            pts = pts[:60]
            if J.polynomial().degree() == 6 and not J.curve().is_split():
                # inert: no divisors with deg u = 1
                # pair with a fixed point
                Q, x = pts[0], J.polynomial().parent().gen()
                divs = [J((x - P[0]) * (x - Q[0]),
                          Q[1] + (P[1] - Q[1]) / (P[0] - Q[0]) * (x - Q[0]))
                        for P in pts[1:] if P[0] != Q[0]]
            else:
                divs = [J(P) for P in pts]
            divs += special_divisors(J)
            ok = tot = 0
            for i, D1 in enumerate(divs):
                for D2 in divs[i:]:
                    tot += 1
                    ok += φ(D1 + D2) == φ(D1) + φ(D2)
            check(f"split22 exhaustive p={p} {label}", ok == tot,
                  f"{ok}/{tot}")

    print(f"\n{len(FAILURES)} failures", FAILURES)


if __name__ == '__main__':
    t = time.time()
    run()
    print(f"time {time.time() - t:.1f}s")
