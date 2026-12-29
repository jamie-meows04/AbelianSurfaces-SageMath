r"""
Tests for the dual isogenies (``dual`` methods in ``abelian_surface_hom.py``).

For every kind of `(2,2)`-isogeny (Richelot, splitting, gluing, product,
anti-isometry), for isogenies computed over an extension and for
`(2^n, 2^n)`-chains, the dual `\hat\varphi` is checked to satisfy
`\hat\varphi \circ \varphi = [d]` and `\varphi \circ \hat\varphi = [d]` on
random points, to kill its stored kernel, and to have dual `\varphi`. The
dual kernels saved by the constructors are also checked to lie in
`\varphi(\mathcal{A}[2])`.

Usage::

    sage tests/test_dual.py [quick]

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

from sage.all import (GF, EllipticCurve, Integer, polygen, prod, randrange,
                      set_random_seed)

from abelian_surface.abelian_surface import (
    EllipticProduct, HyperellipticJacobian_g2_generic)

QUICK = 'quick' in sys.argv
FAILURES = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def check_dual(φ, name, n_points=3):
    t = time.time()
    φdual = φ.dual()
    t = time.time() - t
    A, B = φ.domain(), φ.codomain()
    d = φ.reduced_degree()
    ok = (φdual.domain() is B and φdual.reduced_degree() == d
          and all(φdual(φ(P)) == d * P
                  for P in (A.random_element() for _ in range(n_points)))
          and all(φ(φdual(Q)) == d * Q
                  for Q in (B.random_element() for _ in range(n_points)))
          and φdual.dual() is φ
          and all(φdual(G) == A() for G in φdual.kernel_gens()))
    check(name, ok, f"({t:.2f}s)")


def check_saved_kernel(φ, name):
    for ψ in φ.factors():
        K = ψ._dual_ingredients.get('kernel')
        if K is None:
            continue
        images = [ψ(T) for T in ψ.domain().points_of_order_2()]
        check(f"{name}: saved dual kernel of {type(ψ).__name__}",
              K[0] != K[1] and all(G in images for G in K))


def test_small_field():
    F = GF((6143, 2), modulus=[1, 0, 1], names='ω')
    ω = F.gen()
    x = polygen(F)

    A, B, C, E = F(3), F(5), F(7), F(1)
    J = HyperellipticJacobian_g2_generic(
        E * x * (x**2 - A * x + 1) * (x**2 - B * x + C),
        type_1_inv=(A, B, C, E))
    φ = J.richelot22()
    check_saved_kernel(φ, "richelot")
    check_dual(φ, "richelot")

    J = HyperellipticJacobian_g2_generic((x**2 - 2) * (x**2 - 3) * (x**2 - 5))
    φ = J.split22((x**2 - 2, x**2 - 3, x**2 - 5))
    check_saved_kernel(φ, "splitting")
    check_dual(φ, "splitting")

    J = HyperellipticJacobian_g2_generic(x**5 - x)
    check_dual(J.isogeny22((x, x**2 - 1)), "degree-5 model")

    J = HyperellipticJacobian_g2_generic(x**6 + 2 * x**5 + 3 * x + 7)
    for i, K in enumerate(J.max_iso_22_subgroup_gens()[:2 if QUICK else 6]):
        check_dual(J.isogeny22(K), f"Jacobian over an extension {i}")

    E1 = EllipticCurve(F, [-1, 0])
    E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
    AA = EllipticProduct(E1, E2)
    for i, K in enumerate(AA.max_iso_22_subgroup_gens()):
        φ = AA.isogeny22(K)
        check_saved_kernel(φ, f"product kernel {i}")
        check_dual(φ, f"product kernel {i} "
                   f"({type(φ.factors()[0]).__name__})")

    E = EllipticCurve(F, [-1, 0])
    A2 = EllipticProduct(E, E)
    P1, P2, _ = A2.E1_points_of_order_2()
    check_dual(A2.anti_isometry22((A2(P1, P1), A2(P2, P2))), "anti-isometry")

    E3 = EllipticCurve(F, [ω, 1])
    A3 = EllipticProduct(E1, E3)
    for i, K in enumerate(A3.max_iso_22_subgroup_gens()[:2 if QUICK else 6]):
        check_dual(A3.isogeny22(K), f"product over an extension {i}")


def test_large_field():
    p = 2**127 - 1
    F = GF((p, 2), modulus=[1, 0, 1], names='ω')
    x = polygen(F)
    for trial in range(1 if QUICK else 3):
        f = prod(x - F.random_element() for _ in range(6))
        J = HyperellipticJacobian_g2_generic(f)
        check_dual(J.isogeny22(J.max_iso_22_subgroup_gens()[0]),
                   f"random Jacobian, p = 2^127 - 1, {trial}")
        f = prod(x**2 - F.random_element() * x + F.random_element()
                 for _ in range(3))
        J = HyperellipticJacobian_g2_generic(f)
        check_dual(J.isogeny22(J.max_iso_22_subgroup_gens()[0]),
                   f"irreducible quadratics, p = 2^127 - 1, {trial}")


def test_chains():
    p = 2**10 * 3**3 * 5 - 1
    F = GF((p, 2), modulus=[1, 0, 1], names='ω')
    E = EllipticCurve(F, [1, 0])
    A = EllipticProduct(E, E)
    n = 6
    P1, P2, Q1, Q2 = A.symplectic_torsion_basis(Integer(2)**n)
    for trial in range(1 if QUICK else 3):
        a, b, c = (randrange(2**n) for _ in range(3))
        K = (P1 + a * Q1 + b * Q2, P2 + b * Q1 + c * Q2)
        check_dual(A.isogeny(K), f"(2^{n}, 2^{n})-chain {trial}",
                   n_points=2)


if __name__ == '__main__':
    set_random_seed(0)
    test_small_field()
    test_large_field()
    test_chains()
    print(f"\n{len(FAILURES)} failure(s)")
    sys.exit(1 if FAILURES else 0)
