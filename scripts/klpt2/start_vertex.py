r"""
Start vertex of the LTZ graph, y^2 = x^5 - 1, in the matrix model.

For p = 3 mod 4 and p = 2, 3 mod 5, the icosian algebra
A = (-1, -1)_F, F = Q(sqrt 5), contains B = (-1, -p)_Q. The lattice
Lambda = I O0 (I the icosian ring) is a left I-, right O0-module, and

    h(x, y) = (id_B (x) Tr_{F/Q})(z xbar y),   z = phi / sqrt 5,

is a B-hermitian form invariant under the binary icosahedral group 2I of
norm-one icosians. In an O0-basis of Lambda, a rational multiple of the
Gram matrix of h lies in H_p (entries in P = j O0, det p); by
[Ibu89, Corollary 4.3] it is the unique class with Aut/{+-1} = A5, and a
fixed point t0 of an order-5 automorphism gives the vertex with
automorphism group Z/10, i.e. Jac(y^2 = x^5 - 1) [Ibu20, Section 4].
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

from __future__ import annotations

import itertools

from sage.algebras.quatalg.quaternion_algebra import QuaternionAlgebra_ab
from sage.rings.finite_rings.element_base import FiniteRingElement
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.rational import Rational
from sage.structure.element import Matrix, RingElement

from abelian_surface.abelian_surface import Int, Mat
from sage.all import (QQ, ZZ, QuadraticField, QuaternionAlgebra, polygen,
                      matrix, vector, identity_matrix, pari, choice, GF)


def _sc(q: RingElement | Int | Rational) -> Rational:
    if hasattr(q, 'coefficient_tuple'):
        return QQ(q.coefficient_tuple()[0])
    return QQ(q)


def icosian_units(A: QuaternionAlgebra_ab, phi: RingElement
                  ) -> list[RingElement]:
    """The 120 norm-one icosians in A = (-1, -1)_F."""
    units = [A([QQ(c) / 2 for c in sg])
             for sg in itertools.product((1, -1), repeat=4)]
    for m in range(4):
        for sg in (1, -1):
            v = [0] * 4
            v[m] = sg
            units.append(A(v))
    evens = [(0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2), (1, 0, 3, 2),
             (1, 2, 0, 3), (1, 3, 2, 0), (2, 0, 1, 3), (2, 1, 3, 0),
             (2, 3, 0, 1), (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0)]
    for perm in evens:
        for sg in itertools.product((1, -1), repeat=3):
            base = [0, sg[0], sg[1] * (phi - 1), sg[2] * phi]
            v = [0] * 4
            for a, b in zip(perm, base):
                v[a] = b / 2
            units.append(A(v))
    units = list(set(units))
    assert len(units) == 120
    return units


def ltz_start_vertex(Bq: QuaternionAlgebra_ab, O0: list, tries: int = 200
                     ) -> tuple[Mat, Mat]:
    r"""
    Return ``(H0, Z)`` with ``H0`` in H_p and ``Z`` in GL_2(O0) of order 5
    with ``Z^dag H0 Z = H0``.

    ``Bq`` is the quaternion algebra (-1, -p) over QQ with generators
    i, j, k and ``O0`` the basis [1, i, (i+j)/2, (1+k)/2].
    """
    p = ZZ(-Bq.invariants()[1])
    if p % 4 != 3 or p % 5 not in (2, 3):
        raise ValueError("needs p = 3 mod 4 and p = 2, 3 mod 5")
    F = QuadraticField(5, 's')
    s = F.gen()
    phi = (1 + s) / 2
    A = QuaternionAlgebra(F, -1, -1, names='I,J,K')
    I, J, K = A.gens()
    # B -> A : i -> I, j -> x J + y K with x^2 + y^2 = p
    Kx = F.extension(polygen(F) ** 2 + 1, 'a')
    ok, nrm = F(p).is_norm(Kx, element=True)
    assert ok
    x, y = [F(c) for c in nrm.list()]
    iB, jB = I, x * J + y * K
    kB = iB * jB
    Bb = [Bq(1), Bq.gen(0), Bq.gen(1), Bq.gen(2)]

    def toA(b):
        c = b.coefficient_tuple()
        return c[0] + c[1] * iB + c[2] * jB + c[3] * kB

    Abasis = [b * f for f in (1, phi) for b in (A(1), iB, jB, kB)]
    Mbas_inv = matrix(QQ, [sum([list(c) for c in a.coefficient_tuple()], [])
                           for a in Abasis]).inverse()

    def coords(a):
        return vector(QQ, sum([list(c) for c in a.coefficient_tuple()],
                              [])) * Mbas_inv

    def piB(a):                                   # id_B (x) Tr_{F/Q}
        c = coords(a)
        return Bq(list(2 * c[:4] + c[4:]))

    z = phi / s
    assert z.is_totally_positive()

    def h(a, b):
        return piB(z * a.conjugate() * b)

    units = icosian_units(A, phi)
    L = matrix(QQ, [coords(u * toA(o)) for u in units for o in O0])
    den = L.denominator()
    Lz = (den * L).change_ring(ZZ).echelon_form()[:8] / den
    Lb = [sum(c * b for c, b in zip(r, Abasis)) for r in Lz.rows()]
    covol = abs(Lz.det())
    Omat = matrix(QQ, [list(b.coefficient_tuple()) for b in O0])

    def ideal_generator(Jb):
        n = (abs(matrix(QQ, [list(b.coefficient_tuple()) for b in Jb]).det())
             / abs(Omat.det())).sqrt()
        G = matrix(QQ, 4, 4, [(a.conjugate() * b).reduced_trace()
                              for a in Jb for b in Jb])
        d = G.denominator()
        vecs = pari((G * d).change_ring(ZZ)).qfminim(2 * n * d, 50, 2)[2]
        for c in matrix(ZZ, vecs).columns():
            al = sum(ci * b for ci, b in zip(c, Jb))
            if al.reduced_norm() == n:
                return al
        return None

    # O0-basis: split Lambda = J + gamma I2 along a right B-basis (1, gamma)
    e = None
    for _ in range(tries):
        g = choice(units) + choice(units)
        Mg = matrix(QQ, [coords(toA(b)) for b in Bb] +
                    [coords(g * toA(b)) for b in Bb])
        if Mg.rank() < 8:
            continue
        C = Lz * Mg.inverse()
        P2 = C[:, 4:]
        d2 = P2.denominator()
        P2z = (d2 * P2).change_ring(ZZ)
        E, U = P2z.echelon_form(transformation=True)
        I2 = [Bq(list(r / d2)) for r in E.rows()[:4]]
        Kz = P2z.left_kernel().basis_matrix()
        Jb = [Bq(list(r)) for r in (Kz * C[:, :4]).rows()]
        if len(Jb) != 4:
            continue
        a1, a2 = ideal_generator(Jb), ideal_generator(I2)
        if a1 is None or a2 is None:
            continue
        yv = E[:4].transpose().solve_right(
            d2 * vector(QQ, a2.coefficient_tuple()))
        if not all(c in ZZ for c in yv):
            continue
        sol = vector(ZZ, list(yv) + [0] * 4) * U
        e = [toA(a1), sum(c * b for c, b in zip(sol, Lb))]
        S = matrix(QQ, [coords(ee * toA(o)) for ee in e for o in O0])
        if abs(S.det()) == covol:
            break
        e = None
    if e is None:
        raise RuntimeError("no O0-basis of the icosian lattice found")

    def gram(e):
        return matrix(Bq, 2, 2, [h(e[r], e[c]) for r in range(2)
                                 for c in range(2)])

    H = gram(e)
    c2 = p / _sc(H[0, 0] * H[1, 1] - H[0, 1].reduced_norm())
    c = c2.sqrt()
    assert c in QQ
    # Gauss reduction by unipotents and swaps in GL2(O0)
    Ob = O0
    for _ in range(500):
        H = c * gram(e)
        q = H[0, 1] / H[0, 0]
        al = sum(ZZ(round(ci)) * b for ci, b in
                 zip(vector(QQ, q.coefficient_tuple()) * Omat.inverse(), Ob))
        e = [e[0], e[1] - e[0] * toA(al)]
        H = c * gram(e)
        if _sc(H[1, 1]) < _sc(H[0, 0]):
            e = [e[1], e[0]]
        elif al == 0:
            break
    H = c * gram(e)
    Sb = matrix(QQ, [coords(ee * toA(b)) for ee in e for b in Bb]).inverse()

    def gmat(g):
        cols = []
        for t in range(2):
            v = coords(g * e[t]) * Sb
            cols.append([Bq(list(v[:4])), Bq(list(v[4:]))])
        return matrix(Bq, 2, 2, [cols[0][0], cols[1][0],
                                 cols[0][1], cols[1][1]])

    zeta = next(g for g in units if g != 1 and g ** 5 == 1)
    return H, gmat(zeta)


def fixed_point(R: Matrix, F4: FiniteField, p: Int) -> FiniteRingElement:
    """A fixed point in F_{p^4} - F_{p^2} of the Moebius map of R."""
    a, b, c, d = [F4(x) for x in R.list()]
    T = polygen(F4)
    roots = (c * T ** 2 + (d - a) * T - b).roots(multiplicities=False)
    return [r for r in roots if r ** (p ** 2) != r][0]
