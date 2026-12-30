r"""
Tests of the point-at-infinity convention through every `(2,2)`-isogeny.

Convention. On a split degree-6 model, `\infty_\pm=(1:\pm\alpha:0)` with
`\alpha<-\alpha` (Sage comparison), and `(u,v:w)` is the class of
`D_0+w\infty_++(2-\deg u-w)\infty_--\infty_+-\infty_-`, where `D_0` is the
affine divisor cut out by `(u,v)`. So `(1,0:1)` is zero and `(1,0:2)` is
`[\infty_+-\infty_-]`.

The anchor is independent of Sage's internal weight: if `h` is the cubic
with leading coefficient `\alpha` and `\deg(f-h^2)\le 2`, then
`\mathrm{div}(y-h)=P_1+P_2+\infty_+-3\infty_-`, where `P_1,P_2` are the
affine zeros. Hence `(u_h,v_h)=-2\,(1,0:2)` with `u_h` the monic `f-h^2` and
`v_h=h\bmod u_h`, which distinguishes `\infty_+` from `\infty_-`.

Every map is then checked on divisors built from every affine point over a
small field (so every special position is hit: Weierstrass points, the
points sent to infinity, the poles of the homographies) and from the points
at infinity, in all weights.

Usage::

    sage tests/test_infinity.py [quick]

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

from sage.all import ZZ, EllipticCurve, polygen, prod, set_random_seed

from abelian_surface.jacobian_g2 import JacobianG2 as Jac
from abelian_surface.elliptic_product import EllipticProduct
from test_isogenies import (check, field, glued, nonsquare,
                            type_1, FAILURES)

QUICK = 'quick' in sys.argv


def is_split6(J):
    """Return whether ``J`` is a split degree-6 model."""
    return J.polynomial().degree() == 6 and J.curve().is_split()


def h_divisor(J):
    r"""
    Return `(u_h,v_h)=[P_1+P_2-\infty_+-\infty_-]=-2[\infty_+-\infty_-]`,
    or ``None`` if `\deg(f-h^2)<2`.
    """
    f = J.polynomial()
    α = J.curve().roots_at_infinity()[0]
    x = f.parent().gen()
    h3 = α
    h2 = f[5] / (2 * α)
    h1 = (f[4] - h2 ** 2) / (2 * α)
    h0 = (f[3] - 2 * h1 * h2) / (2 * α)
    h = h3 * x ** 3 + h2 * x ** 2 + h1 * x + h0
    r = f - h ** 2
    assert r.degree() <= 2
    if r.degree() < 2:
        return None
    u = r.monic()
    return J(u, h % u)


def affine_points(J, limit=None):
    """Return the affine points of the curve of ``J`` (all, or ``limit``)."""
    F = J.base_ring()
    if F.cardinality() > 10 ** 4:
        # too large to enumerate: random points
        f, C, pts = J.polynomial(), J.curve(), []
        while len(pts) < (limit or 12):
            a = F.random_element()
            if f(a).is_square():
                pts.append(C(a, f(a).sqrt()))
        return pts
    pts = [P for P in J.curve().points() if P[2]]
    if limit is not None and len(pts) > limit:
        # keep every Weierstrass point, then a spread of the others
        W = [P for P in pts if not P[1]]
        rest = [P for P in pts if P[1]]
        pts = W + rest[::max(1, len(rest) // (limit - len(W)))]
    return pts


def anchor(J, name):
    """Check the convention on ``J`` itself (no isogeny involved)."""
    if not is_split6(J):
        return
    C = J.curve()
    R = J.polynomial().parent()
    x = R.gen()
    al = C.roots_at_infinity()
    check(f"{name}: α+ < -α+", al[0] < al[1] and al[1] == -al[0],
          str(al))
    check(f"{name}: roots_at_infinity sorted", tuple(al) == tuple(sorted(al)))
    Z, Ipm = J(R.one(), R.zero(), 1), J(R.one(), R.zero(), 2)
    check(f"{name}: (1,0:1) is zero", Z == J())
    check(f"{name}: (1,0:0) = -(1,0:2)", J(R.one(), R.zero(), 0) == -Ipm)
    Dh = h_divisor(J)
    if Dh is not None:
        check(f"{name}: (u_h,v_h) = -2(1,0:2)", Dh == -2 * Ipm)
        check(f"{name}: anchor distinguishes ∞±", 4 * Ipm != J())
    Ip, Im = J.points_at_infinity()
    check(f"{name}: points_at_infinity = (∞+, ∞-)",
          Ip == C(1, al[0], 0) and Im == C(1, al[1], 0))
    # __call__ with points, and support
    P = affine_points(J, 5)[-1]
    u, v = x - P[0], R(P[1])
    PmI, PpI = J(u, v, 1), J(u, v, 0)  # [P - ∞-], [P - ∞+]
    check(f"{name}: (u,v:1) - (u,v:0) = (1,0:2)", PmI - PpI == Ipm)
    check(f"{name}: (P,Q) + (ιP,Q) weight 1 sum = (1,0:2)",
          J(u, v, 1) + J(u, -v, 1) == Ipm)
    check(f"{name}: J(P) = [P - ∞-]", J(P) == PmI)
    check(f"{name}: J(P, 0) = [P - ∞+]", J(P, 0) == PpI)
    check(f"{name}: J(P, ∞+) = [P - ∞+]", J(P, Ip) == PpI)
    check(f"{name}: J(∞+, P) = [∞+ - P]", J(Ip, P) == -PpI)
    check(f"{name}: J(∞+, ∞-) = (1,0:2)", J(Ip, Im) == Ipm)
    # J(∞±) = [2∞± - D∞]
    check(f"{name}: J(∞+) = [∞+ - ∞-]", J(Ip) == Ipm)
    check(f"{name}: J(∞-) = [∞- - ∞+]", J(Im) == -Ipm, f"got {J(Im)}")
    check(f"{name}: J(∞±, ∞±) = 0", J(Ip, Ip) == J() and J(Im, Im) == J())
    check(f"{name}: J(∞-, ∞+) = [∞- - ∞+]", J(Im, Ip) == -Ipm)
    check(f"{name}: J(P, ∞-) = [P - ∞-]", J(P, Im) == PmI)
    check(f"{name}: J(∞-, 0) = [∞- - ∞+]", J(Im, 0) == -Ipm)
    Q = affine_points(J, 5)[-2]
    check(f"{name}: J(P, Q) = J(P) - J(Q)", J(P, Q) == J(P) - J(Q))
    check(f"{name}: support of (1,0:2)",
          J.support(Ipm) == {Ip: 1, Im: -1}, str(J.support(Ipm)))


def jac_divisors(J, pts):
    r"""
    Return divisor classes supported on every point of ``pts`` and at
    infinity, in every weight, keyed by a description.
    """
    R = J.polynomial().parent()
    x = R.gen()
    out = {'0': J()}
    if is_split6(J):
        out['∞+ - ∞-'] = J(R.one(), R.zero(), 2)
        out['∞- - ∞+'] = J(R.one(), R.zero(), 0)
        Dh = h_divisor(J)
        if Dh is not None:
            out['h'] = Dh
        for P in pts:
            u, v = x - P[0], R(P[1])
            out[f'{P} - ∞-'] = J(u, v, 1)
            out[f'{P} - ∞+'] = J(u, v, 0)
    elif J.polynomial().degree() == 5:
        for P in pts:
            out[f'{P} - ∞'] = J(x - P[0], R(P[1]))
    else:
        # inert: only degree-2 divisors
        # pair each point with a fixed one
        Q = pts[0]
        for P in pts[1:]:
            if P[0] == Q[0]:
                continue
            u = (x - P[0]) * (x - Q[0])
            v = Q[1] + (P[1] - Q[1]) / (P[0] - Q[0]) * (x - Q[0])
            out[f'{P} + {Q} - ∞+ - ∞-'] = J(u, v)
    return out


def check_map(φ, J, name, pts, partners=3):
    """Check ``φ`` on every divisor of :func:`jac_divisors`."""
    divs = jac_divisors(J, pts)
    img = {k: φ(D) for k, D in divs.items()}
    Z = φ.codomain()()
    bad = []
    if is_split6(J):
        Iφ = img['∞+ - ∞-']
        if img['∞- - ∞+'] != -Iφ:
            bad.append('φ(∞- - ∞+) != -φ(∞+ - ∞-)')
        if 'h' in img and img['h'] != -2 * Iφ:
            bad.append('φ(u_h, v_h) != -2 φ(∞+ - ∞-)')
        for P in pts:
            if img[f'{P} - ∞-'] - img[f'{P} - ∞+'] != Iφ:
                bad.append(f'φ(P - ∞-) - φ(P - ∞+) != φ(∞+ - ∞-), P = {P}')
    # homomorphism on sums whose reduction moves weight at infinity
    keys = list(divs)
    some = keys[:2 + partners] + keys[-partners:]
    for k1 in keys:
        for k2 in some:
            D = divs[k1] + divs[k2]
            if φ(D) != img[k1] + img[k2]:
                bad.append(f'φ({k1} + {k2})')
    check(f"{name}: {len(keys)} divisors, ∞ convention + hom",
          not bad, f"{len(bad)} bad: {bad[:3]}" if bad else '')
    if hasattr(φ.codomain(), 'curve'):
        anchor(φ.codomain(), f"{name} codomain")
    return Z


class Chain:
    """The composite ``ψ ∘ φ``."""

    def __init__(self, φ, ψ):
        self.φ, self.ψ = φ, ψ

    def codomain(self):
        return self.ψ.codomain()

    def __call__(self, D):
        return self.ψ(self.φ(D))


def product_points(A, limit):
    """Return points of ``A`` with one coordinate zero, plus a few others."""
    E1, E2 = A.cartesian_factors()
    P1 = [P for P in E1.points()][:limit]
    P2 = [P for P in E2.points()][:limit]
    return ([A(P, E2(0)) for P in P1] + [A(E1(0), P) for P in P2]
            + [A(P, Q) for P, Q in zip(P1[1:], P2[1:])])


def run():
    set_random_seed(2026)
    primes = [19] if QUICK else [19, 23]
    limit = 20 if QUICK else 60
    for p in primes:
        F = field(p)
        x = polygen(F)
        print(f"\n=== p = {p} (all points) ===")

        # Domains and codomains: anchors on several split models
        for i in range(3):
            J, _ = glued(F)
            anchor(J, f"glued #{i}")
            K = F.extension(2, 'ζ')
            anchor(J.change_ring(K), f"glued #{i} over F_p^4")

        # Richelot: deg-5 domain, codomains with points at infinity
        seen = set()
        for i in range(8):
            J = type_1(F)
            φ = J.isogeny22()
            kind = 'split' if φ.codomain().curve().is_split() else 'inert'
            if kind in seen and i > 3:
                continue
            seen.add(kind)
            check_map(φ, J, f"richelot22 ({kind} codomain)",
                      affine_points(J, limit))

        # split22 on split degree-6, degree-5 and type-1 models
        for label, kw in [('deg-6 split', {}), ('d = 0', {'mobius': False}),
                          ('deg-5', {'deg5': True})]:
            J, Gs = glued(F, **kw)
            check_map(J.split22(Gs), J, f"split22 {label}",
                      affine_points(J, limit))
        J = type_1(F, C=1)
        check_map(J.split22(), J, "split22 type-1", affine_points(J, limit))

        # transform_to_type_1 and generic isogeny22 on split deg-6 models
        for i in range(3):
            while True:
                rts = [F.random_element() for _ in range(6)]
                c = F.random_element() ** 2
                f = c * prod(x - r for r in rts)
                if f.is_squarefree():
                    break
            J = Jac(f)
            Gs = ((x - rts[0]) * (x - rts[1]), (x - rts[2]) * (x - rts[3]))
            pts = affine_points(J, limit)
            check_map(J.transform_to_type_1(Gs), J,
                      f"transform_to_type_1 #{i}", pts)
            φ = J.isogeny22(Gs)
            check_map(φ, J, f"isogeny22 deg-6 #{i}", pts)
            # chain: one more step from the type-2 codomain
            J2 = φ.codomain()
            if is_split6(J2):
                ψ = J2.isogeny22()
                check_map(ψ, J2, f"isogeny22 deg-6 #{i} step 2",
                          affine_points(J2, limit))
                check_map(Chain(φ, ψ), J, f"isogeny22 deg-6 #{i} chain of 2",
                          pts[:20])

        # Kernel over an extension (base change of weights)
        while True:
            ν = nonsquare(F)
            rts = [F.random_element() for _ in range(4)]
            f = (x ** 2 - ν) * prod(x - r for r in rts)
            if f.is_squarefree():
                break
        J = Jac(f)
        if is_split6(J):
            Gs = (x ** 2 - ν, (x - rts[0]) * (x - rts[1]))
            check_map(J.isogeny22(Gs), J, "isogeny22 non-rational g1",
                      affine_points(J, limit))

        # Gluing: codomain is a split or inert Jacobian
        def full_2_torsion():
            while True:
                e = [F.random_element() for _ in range(3)]
                if len(set(e)) == 3:
                    return EllipticCurve(F, [0, -sum(e), 0,
                                             e[0] * e[1] + e[1] * e[2]
                                             + e[0] * e[2], -prod(e)])
        for i in range(3):
            E1, E2 = full_2_torsion(), full_2_torsion()
            A = EllipticProduct(E1, E2)
            φ = A.gluing22(A.isogeny22_kernels()[-1])
            JC = φ.codomain()
            anchor(JC, f"gluing22 #{i} codomain")
            pts = product_points(A, 20 if QUICK else 60)
            Z = JC()
            bad = [(P, Q) for P in pts for Q in pts[:8] + pts[-8:]
                   if φ(P + Q) != φ(P) + φ(Q)]
            # R = (t2, ±t1 α) maps to (1, 0 : 2) or (1, 0 : 0)
            hits = [P for P in pts if φ(P)[0].degree() == 0 and φ(P) != Z]
            check(f"gluing22 #{i}: hom on {len(pts)} points incl. images "
                  f"of ∞± ({len(hits)} hit)", not bad, str(bad[:2]))
            # chain: gluing then Richelot/split from the glued Jacobian
            if is_split6(JC):
                ψ = JC.isogeny22()
                check_map(ψ, JC, f"gluing22 #{i} then isogeny22",
                          affine_points(JC, limit))

    # Random checks at cryptographic size
    p = ZZ(2) ** 127 - 1
    F = field(p)
    print("\n=== p = 2^127-1 (random points) ===")

    def some_points(J, n=12):
        f = J.polynomial()
        out = []
        while len(out) < n:
            a = F.random_element()
            if f(a).is_square():
                out.append(J.curve()(a, f(a).sqrt()))
        return out
    for i in range(2):
        J, Gs = glued(F)
        anchor(J, f"127-bit glued #{i}")
        check_map(J.split22(Gs), J, f"127-bit split22 #{i}", some_points(J))
        J1 = type_1(F)
        φ = J1.isogeny22()
        check_map(φ, J1, f"127-bit richelot22 #{i}", some_points(J1))
        J2 = φ.codomain()
        if is_split6(J2):
            check_map(J2.isogeny22(), J2, f"127-bit type-2 step #{i}",
                      some_points(J2))

    print(f"\n{len(FAILURES)} failures", FAILURES)


if __name__ == '__main__':
    t = time.time()
    run()
    print(f"time {time.time() - t:.1f}s")
