r"""
Tests for ``support`` and ``positive_support`` of
``HyperellipticJacobian_g2_generic``.

For every divisor class `P` (all shapes: `\deg u \in \{0, 1, 2\}`, every
weight, `u` split, a square or irreducible) on degree-5, split degree-6 and
inert degree-6 models, the dictionary returned must

- ``support``: be a divisor of degree `0` whose class is `P`;
- ``positive_support``: be effective, of degree `2` on degree-6 models (of
  degree `\deg u` on degree-5 models, where `\infty` is left out), with
  ``positive_support - D_\infty`` (resp. ``- 2\infty``) of class `P`, and
  agreeing with ``support`` away from infinity.

Usage::

    sage tests/test_support.py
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

import contextlib
import io
import time

from sage.all import GF, polygen, set_random_seed

from abelian_surface.abelian_surface import (
    HyperellipticJacobian_g2_generic as Jac)
from test_isogenies import (nonsquare, random_divisor,
                            random_point, special_divisors)

FAILURES = []


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def class_of(J, divisor):
    """Return the class of the degree-0 divisor ``divisor`` (a dict)."""
    pts = list(divisor)
    if not pts:
        return J(), J
    K = max((P.scheme().base_ring() for P in pts), key=lambda K: K.order())
    JK = J if K == J.base_ring() else J.change_ring(K)
    if J.polynomial().degree() == 5:
        return sum((m * JK(JK.curve()(*P)) for P, m in divisor.items()),
                   JK()), JK
    # JK is split (inert models only occur with points over the extension)
    O2 = JK.curve()(*JK.points_at_infinity()[-1])
    total = JK()
    for P, m in divisor.items():
        total += m * JK(JK.curve()(*P), O2)
    return total, JK


def mumford_of(points, R):
    """Return the Mumford pair of an effective divisor of affine points."""
    x = R.gen()
    u = R.one()
    for P in points:
        u *= x - P[0]
    xs = [P[0] for P in points]
    v = R.lagrange_polynomial([(P[0], P[1]) for P in points]) \
        if len(set(xs)) == len(xs) else None
    return u, v


def run(p=101):
    set_random_seed(2026)
    F = GF(p)
    x = polygen(F)
    ν = nonsquare(F)
    models = [('deg 5', (x - 1) * (x - 2) * (x - 5) * (x ** 2 - ν)),
              ('deg 6 split', 4 * (x - 1) * (x - 3) * (x ** 2 - ν)
               * (x ** 2 + 3 * x + 7)),
              ('deg 6 inert', ν * (x - 1) * (x - 3) * (x ** 2 - ν)
               * (x ** 2 + 3 * x + 7))]
    for label, f in models:
        J = Jac(f)
        divs = special_divisors(J)
        # u irreducible and u a square
        for _ in range(40):
            divs.append(random_divisor(J))
        divs.append(J())
        if f.degree() == 5 or J.curve().is_split():
            P = random_point(J)
            divs.append(2 * J(P) if f.degree() == 5 else J(P) + J(P))
        stats = {'ok': 0, 'tot': 0, 'shapes': set()}
        for D in divs:
            u, v = D.uv()
            shape = (u.degree(), getattr(D, '_n', None),
                     len(u.roots()) if u.degree() else 0,
                     u.is_squarefree() if u.degree() else True)
            stats['shapes'].add(shape)
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out):
                    S = J.support(D)
                    S2 = J.positive_support(D)
            except Exception as e:
                check(f"{label} {shape}: runs", False,
                      f"{type(e).__name__}: {e}")
                continue
            ok = True
            # support: degree 0, class P
            ok &= sum(S.values()) == 0
            c, JK = class_of(J, S)
            ok &= c == JK.base_change_point(D) if JK is not J else c == D
            # positive support minus D_inf (resp. deg u * inf) has class P
            if f.degree() == 6 and S2:
                Pt = next(iter(S2))
                K = Pt.scheme().base_ring()
                if K == F and not J.curve().is_split():
                    K = F.extension(2, 'ζ')
                JK = J if K == F else J.change_ring(K)
                Dinf = {JK.curve()(*pt): 1 for pt in JK.points_at_infinity()}
                diff = {Q: S2.get(Q, 0) - Dinf.get(Q, 0)
                        for Q in set(S2) | set(Dinf)}
                c, JK = class_of(J, {Q: m for Q, m in diff.items() if m})
                ok &= c == JK.base_change_point(D) if JK is not J else c == D
            # positive support: effective of the right degree
            ok &= all(m > 0 for m in S2.values())
            deg = sum(S2.values())
            ok &= deg == (u.degree() if f.degree() == 5 else 2)
            # the affine points of the positive support give back (u, v)
            aff = [P for P, m in S2.items() if P[2] != 0 for _ in range(m)]
            if aff:
                K = aff[0].scheme().base_ring()
                RK = u.parent().change_ring(K)
                uu, vv = mumford_of(aff, RK)
                ok &= uu == RK(u)
                if vv is not None:
                    ok &= (vv - RK(v)) % uu == 0
            # agrees with support away from infinity
            # (coordinates compared over the larger field: the support may
            # need the extension for the points at infinity only)
            pts = list(S) + list(S2)
            if pts:
                K = max((Q.scheme().base_ring() for Q in pts),
                        key=lambda K: K.order())
                fin, fin2 = ({(K(Q[0]), K(Q[1])): m for Q, m in T.items()
                              if Q[2] != 0} for T in (S, S2))
                ok &= fin == fin2
            stats['tot'] += 1
            stats['ok'] += ok
            if not ok:
                print('   mismatch', shape, D, S, S2)
        check(f"{label}: support / positive_support",
              stats['ok'] == stats['tot'], f"{stats['ok']}/{stats['tot']}"
              f" divisors, shapes {sorted(stats['shapes'], key=str)}")


if __name__ == '__main__':
    t = time.time()
    run()
    print(f"\n{len(FAILURES)} failures {FAILURES}")
    print(f"time {time.time() - t:.1f}s")
