r"""
Tests for the group-structure functions of ``abelian_surface.py``.

Covers ``weil_pairing``, ``_ramified_model``, ``random_element``,
``frobenius_polynomial``/``cardinality``, ``abelian_group``,
``torsion_basis``, ``symplectic_torsion_basis``, ``division_points``,
``halve``, ``is_superspecial``, ``is_isomorphic``, ``swap``,
``matrix_on_subgroup``, ``jacobian_from_invariants`` and ``kummer_surface``, on
degree-5, split degree-6 and inert degree-6 models, models without rational
roots, and products of elliptic curves.

Usage::

    sage tests/test_surface_functions.py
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

import time

from sage.all import (GF, EllipticCurve, Integer, ZZ, Zmod, identity_matrix,
                      matrix, polygen, set_random_seed)

from abelian_surface.jacobian_g2 import JacobianG2 as Jac
from abelian_surface.elliptic_product import EllipticProduct
from abelian_surface.abelian_surface_hom import AbelianSurfaceIsomorphism
from test_isogenies import field, special_divisors

FAILURES = []
Ω = matrix(ZZ, [[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])


def check(name, ok, detail=''):
    """Record and print the result of one check."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def mobius_model(J, inert=None, deg5=False):
    r"""
    Return an `F`-isomorphic model `(γX+δ)^6 f((αX+β)/(γX+δ))` of ``J``, with
    the same Frobenius polynomial, and inert or split as asked.
    """
    f = J.polynomial()
    F = f.base_ring()
    x = f.parent().gen()
    while True:
        if deg5:
            r = f.roots()[0][0]
            α, β, γ, δ = r, F(1), F(1), F(0)
        else:
            α, β, γ, δ = [F.random_element() for _ in range(4)]
            if α * δ == β * γ:
                continue
        g = sum(f[k] * (α * x + β) ** k * (γ * x + δ) ** (6 - k)
                for k in range(7))
        if g.degree() != (5 if deg5 else 6):
            continue
        if inert is not None and g.leading_coefficient().is_square() == inert:
            continue
        J2 = Jac(g)
        J2.frobenius_polynomial.set_cache(J.frobenius_polynomial())
        return J2


def superspecial_setup(p=6143):
    """Return ``E``, ``E3``, ``E x E3`` and a gluing ``E x E -> J``."""
    F = field(p)
    E = EllipticCurve(F, [-1, 0])
    T = [T for T in E(0).division_points(3) if T][0]
    E3 = E.isogeny(T).codomain()
    A = EllipticProduct(E, E)
    A.frobenius_polynomial()
    γ = A.isogeny22(A.isogeny22_kernels()[-1])
    return F, E, E3, A, γ


def pairing_axioms(S, n, label, k=4):
    """Check bilinearity, alternation and values in `μ_n` on ``S[n]``."""
    B = S.torsion_basis(n)
    F = S.base_ring()
    ok = True
    for _ in range(k):
        a, b, c = ([ZZ.random_element(n) for _ in range(4)]
                   for _ in range(3))
        P = sum((ai * Bi for ai, Bi in zip(a, B)), S())
        Q = sum((bi * Bi for bi, Bi in zip(b, B)), S())
        R = sum((ci * Bi for ci, Bi in zip(c, B)), S())
        e = S.weil_pairing(P, Q, n)
        ok &= e in F and e ** n == 1
        ok &= S.weil_pairing(P + R, Q, n) == e * S.weil_pairing(R, Q, n)
        ok &= S.weil_pairing(P, Q + R, n) == e * S.weil_pairing(P, R, n)
        ok &= S.weil_pairing(Q, P, n) == ~e
        ok &= S.weil_pairing(P, P, n) == 1
    # nondegenerate: some pairing of the basis is primitive
    ζs = [S.weil_pairing(X, Y, n) for X in B for Y in B]
    ok &= any(z.multiplicative_order() == n for z in ζs)
    check(f"weil_pairing axioms on {label}, n = {n}", ok)


def compatibility(φ, n, label, k=3):
    """Check `e'(φP, φQ) = e(P, Q)^d` for ``φ`` of reduced degree `d`."""
    A, J = φ.domain(), φ.codomain()
    d = φ.reduced_degree()
    B = A.torsion_basis(n)
    ok = True
    for _ in range(k):
        a, b = ([ZZ.random_element(n) for _ in range(4)] for _ in range(2))
        P = sum((ai * Bi for ai, Bi in zip(a, B)), A())
        Q = sum((bi * Bi for bi, Bi in zip(b, B)), A())
        ok &= (J.weil_pairing(φ(P), φ(Q), n)
               == A.weil_pairing(P, Q, n) ** d)
    check(f"e'(φP, φQ) = e(P, Q)^{d} through {label}, n = {n}", ok)


def symplectic(S, n, label):
    """Check the relations of ``symplectic_torsion_basis``."""
    n = Integer(n)
    B = S.symplectic_torsion_basis(n)
    G = matrix(ZZ, 4, 4, lambda i, j: (S.weil_pairing(B[i], B[j], n)
                                       .log(S.base_ring().zeta(n), n)
                                       if i != j else 0))
    ok = (G - Ω) % n == 0
    check(f"symplectic_torsion_basis on {label}, n = {n}", ok)
    return B


def run():
    set_random_seed(20261024)
    F, E, E3, A, γ = superspecial_setup()
    J = γ.codomain()
    x = polygen(F)

    # --- models with known group: split/inert degree 6, degree 5 ---
    J_inert = mobius_model(J, inert=True)
    J_split = mobius_model(J, inert=False)
    J5 = mobius_model(J, deg5=True)
    models = [('glued J', J), ('split model', J_split),
              ('inert model', J_inert), ('degree-5 model', J5)]
    check("models: inert/split/degree 5 as asked",
          not J_inert.curve().is_split() and J_split.curve().is_split()
          and J5.polynomial().degree() == 5)

    # random_element and cardinality
    for label, S in models + [('E x E', A)]:
        Ds = [S.random_element() for _ in range(5)]
        N = S.cardinality()
        check(f"random_element killed by cardinality on {label}",
              N == 6144 ** 4 and all(N * D == S() for D in Ds))

    # _ramified_model: homomorphism on random and special divisors
    for label, S in models:
        ι = S._ramified_model()
        divs = special_divisors(S) + [S.random_element() for _ in range(6)]
        ok = all(ι(D1 + D2) == ι(D1) + ι(D2) for D1 in divs for D2 in divs)
        ok &= ι(S()) == ι.codomain()()
        check(f"_ramified_model is a homomorphism on {label}",
              ok and ι.codomain().polynomial().degree() == 5,
              f"{len(divs) ** 2} pairs")

    # Weil pairing axioms
    for label, S in models + [('E x E', A)]:
        for n in (2, 8, 3, 2 ** 11):
            pairing_axioms(S, n, label, k=2 if n == 2 ** 11 else 4)
    T2 = J.points_of_order_2()
    check("weil_pairing(., ., 2) agrees with _weil_pairing_2",
          all(J.weil_pairing(G, H, 2) == J._weil_pairing_2(G, H)
              for G in T2 for H in T2))

    # Weil pairing on models without rational roots (small field)
    Fs = field(103)
    xs = polygen(Fs)
    found = 0
    while found < 2:
        f = xs ** 6 + sum(Fs.random_element() * xs ** i for i in range(6))
        if not f.is_squarefree() or f.roots():
            continue
        found += 1
        S = Jac(f)
        N = S.cardinality()
        ℓ = max(N.prime_factors())
        ok = True
        for _ in range(3):
            P, Q, R = ((N // ℓ) * S.random_element() for _ in range(3))
            e = S.weil_pairing(P, Q, ℓ)
            ok &= e in Fs and e ** ℓ == 1
            ok &= S.weil_pairing(P + R, Q, ℓ) == e * S.weil_pairing(R, Q, ℓ)
            ok &= S.weil_pairing(Q, P, ℓ) * e == 1
        deg = S._ramified_model().codomain().base_ring().degree()
        check(f"weil_pairing on model without rational roots, ℓ = {ℓ}",
              ok, f"ramified model over degree {deg} extension")

    # compatibility through gluing, Richelot, splitting and chains
    compatibility(γ, 8, "gluing")
    kinds = set()
    for G in J.isogeny22_kernels():
        ψ = J.isogeny22(G)
        kind = type(ψ).__name__
        names = [type(ρ).__name__ for ρ in ψ.factors()]
        if 'RichelotIsogeny22' in names:
            kind = 'RichelotIsogeny22'
        if kind not in kinds and ψ.codomain().base_ring() is F:
            kinds.add(kind)
            compatibility(ψ, 8, kind)
    check("Richelot and splitting steps both tested",
          kinds == {'RichelotIsogeny22', 'SplittingIsogeny22'}, f"{kinds}")
    T = [T for T in E(0).division_points(3) if T][0]
    A3 = EllipticProduct(E, E3)
    P1, Q1 = E.torsion_basis(2 ** 6)
    P2, Q2 = E3.torsion_basis(2 ** 6)
    c = (~P1.weil_pairing(Q1, 2 ** 6)).log(P2.weil_pairing(Q2, 2 ** 6))
    K = (A3(P1, P2), A3(Q1, c * Q2))
    χ = A3.isogeny((4 * K[0], 4 * K[1]))
    compatibility(χ, 8, "a (16,16)-chain")
    _ = T

    # symplectic bases and matrices
    for label, S in [('glued J', J), ('inert model', J_inert),
                     ('E x E', A)]:
        for n in (8, 24, 2 ** 11):
            symplectic(S, n, label)
    n = 2 ** 5
    BA = A.symplectic_torsion_basis(n)
    for label, ψ in [('gluing', A.isogeny22((16 * BA[0], 16 * BA[1]))),
                     ('(4,4)-chain', A.isogeny((8 * BA[0], 8 * BA[1])))]:
        C = ψ.codomain()
        BC = C.symplectic_torsion_basis(n)
        M = ψ.matrix_on_subgroup(BA, BC)
        d = ψ.reduced_degree()
        MZ = M.lift()
        ok = (MZ.transpose() * Ω * MZ - d * Ω) % n == 0
        a = vector_mod(n)
        P = sum((ai * Bi for ai, Bi in zip(a, BA)), A())
        b = M * matrix(Zmod(n), 4, 1, a)
        ok &= ψ(P) == sum((ZZ(bi) * Bi for bi, Bi in zip(b.list(), BC)),
                          C())
        check(f"matrix_on_subgroup of {label}: M^T Ω M = {d} Ω and "
              "M maps coordinates", ok)
    ι = AbelianSurfaceIsomorphism(J, J, lambda P: -P)
    BJ = J.symplectic_torsion_basis(8)
    check("matrix_on_subgroup of -1 is -I",
          ι.matrix_on_subgroup(BJ) == -identity_matrix(Zmod(8), 4))

    # division points and halving
    for label, S in [('glued J', J), ('inert model', J_inert),
                     ('E x E', A)]:
        ok = True
        for n, count in ((2, 16), (4, 256), (3, 81), (6, 1296), (5, 1)):
            P = S.random_element()
            Qs = S.division_points(n * P, n)
            ok &= len(Qs) == count and P in Qs
            ok &= all(n * Q == n * P for Q in Qs)
        P = S.random_element()
        halves = S.halve(P)
        ok &= all(2 * Q == P for Q in halves)
        ok &= len(halves) in (0, 16)
        ok &= len(S.halve(2 * P)) == 16
        check(f"division_points / halve on {label}", ok)

    # abelian_group on a small Jacobian
    Fs = GF(101)
    xs = polygen(Fs)
    S = Jac(xs ** 5 + 3 * xs + 1)
    G = S.abelian_group()
    P = S.random_element()
    ok = G.order() == S.cardinality()
    ok &= P == sum((a * g.element() for a, g in
                    zip(G.discrete_log(P), G.gens())), S())
    check("abelian_group: order and discrete_log", ok,
          f"invariants {G.invariants()}")
    G = A._primary_subgroup(2)
    check("primary 2-subgroup of E x E", G.invariants() == (2048,) * 4)
    try:
        J.torsion_basis(5)
        check("torsion_basis(5) raises", False)
    except ValueError:
        check("torsion_basis(5) raises", True)

    # Frobenius polynomial against point counts (small field)
    S = Jac(xs ** 6 + 2 * xs ** 5 + 7 * xs + 1)
    χ = S.frobenius_polynomial()
    C = S.curve()
    N1, N2 = C.count_points(2)
    q = 101
    a1 = q + 1 - N1
    s2 = q ** 2 + 1 - N2
    a2 = (a1 ** 2 - s2) // 2
    t = χ.parent().gen()
    χ2 = t ** 4 - a1 * t ** 3 + a2 * t ** 2 - a1 * q * t + q ** 2
    check("frobenius_polynomial agrees with point counts", χ == χ2)
    φ = S.isogeny22(S.isogeny22_kernels()[0])
    if φ.codomain().base_ring() is S.base_ring():
        check("frobenius_polynomial passed on by an isogeny",
              φ.codomain().frobenius_polynomial.cache is χ)

    # superspecial
    ok = J.is_superspecial() and J_inert.is_superspecial()
    ok &= J5.is_superspecial() and A.is_superspecial()
    ok &= Jac(x ** 5 - x).is_superspecial()
    for _ in range(5):
        f = x ** 6 + sum(F.random_element() * x ** i for i in range(6))
        if f.is_squarefree():
            S = Jac(f)
            ok &= (S.is_superspecial()
                   == (S._ramified_model().codomain().curve().a_number()
                       == 2))
    ok &= not EllipticProduct(E, EllipticCurve(F, [1, 1])).is_superspecial()
    check("is_superspecial (against a_number)", ok)

    # isomorphisms and Mestre
    ok = all(J.is_isomorphic(S) for _, S in models)
    ok &= not J.is_isomorphic(Jac(x ** 6 + x + 1)) and not J.is_isomorphic(A)
    E2 = EllipticCurve(F, [1, 1])
    A2 = EllipticProduct(E, E2)
    ok &= A2.is_isomorphic(EllipticProduct(E2.quadratic_twist(), E))
    ok &= not A2.is_isomorphic(A) and not A.is_isomorphic(J)
    check("is_isomorphic (models, twists, swapped factors)", ok)
    ok = True
    for _ in range(5):
        f = x ** 6 + sum(F.random_element() * x ** i for i in range(6))
        if f.is_squarefree():
            S = Jac(f)
            S2 = Jac.jacobian_from_invariants(
                S.curve().igusa_clebsch_invariants())
            ok &= S2.is_isomorphic(S)
    check("jacobian_from_invariants round trip", ok)
    try:
        Jac.jacobian_from_invariants(J.curve().igusa_clebsch_invariants())
        check("jacobian_from_invariants: extra automorphisms reported", False)
    except NotImplementedError:
        check("jacobian_from_invariants: extra automorphisms reported", True)

    # swap
    σ = A3.swap()
    B3 = A3.torsion_basis(8)
    P = B3[0] + 3 * B3[3]
    ok = σ.codomain().E1 is E3 and (σ.codomain().swap() * σ)(P) == P
    ok &= all(σ.codomain().weil_pairing(σ(X), σ(Y), 8)
              == A3.weil_pairing(X, Y, 8) for X in B3 for Y in B3)
    check("swap: involution, preserves the Weil pairing", ok)

    # Kummer surface (Sage)
    for label, S in [('degree-5 model', J5), ('glued J', J)]:
        try:
            K = S.kummer_surface()
            check(f"kummer_surface on {label}", True,
                  f"{len(K.defining_polynomials())} quartic")
        except Exception as e:  # report Sage's limitation
            check(f"kummer_surface on {label}", label == 'glued J',
                  f"{type(e).__name__}: {e}")


def vector_mod(n):
    """Return four random residues modulo ``n``."""
    return [Integer(ZZ.random_element(n)) for _ in range(4)]


if __name__ == '__main__':
    t = time.time()
    run()
    print(f"\n{len(FAILURES)} failures {FAILURES}")
    print(f"time {time.time() - t:.1f}s")
