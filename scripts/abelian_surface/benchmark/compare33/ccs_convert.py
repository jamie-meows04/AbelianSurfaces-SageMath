r"""
From a genus-2 Jacobian to a fast Kummer surface.

A SageMath port of ``KummerFromCurve`` and ``JtoK`` from the Magma file
``section4/functions.m`` of https://github.com/mariascrs/KummerIsogenies
(Corte-Real Santos, Costello and Smith), extended to quintic models and to
divisors given on the original curve rather than its Rosenhain model.

The fast Kummer surface needs the six branch points to be rational and the
squared theta constants `a^2, b^2, c^2, d^2` to be squares. Only the class
of a point up to sign survives: :func:`jacobian_to_kummer` uses `v_0^2`.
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
#
# KummerFromCurve and JtoK are ported from section4/functions.m of
# https://github.com/mariascrs/KummerIsogenies, which is distributed under
# the following licence:
#
# MIT License
#
# Copyright (c) 2024 Maria Corte-Real Santos
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ****************************************************************************

from sage.all import Infinity


def _branch_points(f):
    r"""
    Return the six branch points of `y^2 = f(x)`, with `\infty` for a
    quintic.
    """
    rts = [r for r, m in f.roots() for _ in range(m)]
    if f.degree() == 5:
        rts.append(Infinity)
    if len(rts) != 6:
        raise ValueError("the 2-torsion is not rational")
    return rts


def _moebius_coeffs(r1, r2, r3):
    r"""
    Return `(\alpha, \beta, \gamma, \delta)` of the Möbius map sending `r_1,
    r_2, r_3` to `0, \infty, 1`.
    """
    if r1 is Infinity:
        return 0, r3 - r2, 1, -r2
    if r2 is Infinity:
        return 1, -r1, 0, r3 - r1
    if r3 is Infinity:
        return 1, -r1, 1, -r2
    return r3 - r2, -r1 * (r3 - r2), r3 - r1, -r2 * (r3 - r1)


def _apply(M, r):
    """Return the image of ``r`` under the Möbius map ``M``."""
    α, β, γ, δ = M
    if r is Infinity:
        return α / γ
    return (α * r + β) / (γ * r + δ)


class FastKummer:
    r"""
    The fast Kummer surface of the Jacobian of `y^2 = f(x)`.

    INPUT:

    - ``f`` -- a quintic or sextic with six rational branch points

    ``self.K`` is the list ``[[E, F, G, H], [a, b, c, d], K3, K4]`` of the
    KummerIsogenies code, ``self.rosen`` the Rosenhain invariants `(\lambda,
    \mu, \nu)` and ``self.M`` the Möbius map from `f` to the Rosenhain
    model.
    """

    def __init__(self, f):
        from ccs.kummer_arithmetic import Hadamard, Invert4Constants
        self.f = f
        rts = _branch_points(f)
        F = f.base_ring()
        found = None
        n = len(rts)
        for i1 in range(n):
            for i2 in range(n):
                for i3 in range(n):
                    if len({i1, i2, i3}) < 3:
                        continue
                    M = _moebius_coeffs(rts[i1], rts[i2], rts[i3])
                    others = [rts[k] for k in range(n)
                              if k not in (i1, i2, i3)]
                    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0),
                                 (2, 0, 1), (2, 1, 0)):
                        λ, μ, ν = [_apply(M, others[k]) for k in perm]
                        c2s = λ * μ / ν
                        b2s = μ * (μ - 1) * (λ - ν) / (ν * (ν - 1) * (λ - μ))
                        if not (c2s.is_square() and b2s.is_square()):
                            continue
                        for sc in (1, -1):
                            for sb in (1, -1):
                                c2 = sc * c2s.sqrt()
                                b2 = sb * b2s.sqrt()
                                a2 = b2 * c2 * ν / μ
                                if a2.is_square() and b2.is_square() \
                                        and c2.is_square():
                                    found = (M, (λ, μ, ν), (a2, b2, c2, F(1)))
                                    break
                            if found:
                                break
                        if found:
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        if found is None:
            raise ValueError("no Rosenhain model with square theta constants")
        self.M, self.rosen, sq = found
        a, b, c, d = [s.sqrt() for s in sq]
        E = (a * b * c * d * (a**2 + b**2 + c**2 + d**2)
             * (d**2 - a**2 + b**2 - c**2) * (d**2 - a**2 - b**2 + c**2)
             * (d**2 + a**2 - b**2 - c**2) / (a**2 * d**2 - b**2 * c**2)
             / (b**2 * d**2 - a**2 * c**2) / (c**2 * d**2 - a**2 * b**2))
        Fc = (a**4 + d**4 - b**4 - c**4) / (a**2 * d**2 - b**2 * c**2)
        G = (b**4 + d**4 - a**4 - c**4) / (b**2 * d**2 - a**2 * c**2)
        H = (c**4 + d**4 - a**4 - b**4) / (c**2 * d**2 - a**2 * b**2)
        self.K = [[E, Fc, G, H], [a, b, c, d], Invert4Constants([a, b, c, d]),
                  Invert4Constants(Hadamard(list(sq)))]
        # κ² with Y = κ y / (γ x + δ)^3 on the Rosenhain model
        λ, μ, ν = self.rosen
        α, β, γ, δ = self.M
        x0 = F.random_element()
        X0 = (α * x0 + β) / (γ * x0 + δ)
        fR = X0 * (X0 - 1) * (X0 - λ) * (X0 - μ) * (X0 - ν)
        self.κ2 = fR * (γ * x0 + δ) ** 6 / f(x0)

    def rosenhain_divisor(self, u, v):
        r"""
        Return `(q, r, t^2)` for the image `(x^2 + q x + r, s x + t)` of the
        divisor `(u, v)` on the Rosenhain model.
        """
        α, β, γ, δ = self.M
        x = u.parent().gen()
        den_inv = (γ * x + δ).inverse_mod(u)
        m = ((α * x + β) * den_inv) % u
        rr = (v * den_inv ** 3) % u
        m0, m1 = m[0], m[1]
        r0, r1 = rr[0], rr[1]
        w1 = r1 / m1
        w0 = r0 - w1 * m0
        # u_new(X) = u((X - m0)/m1) m1^2, monic
        u0, u1 = u[0], u[1]
        q = u1 * m1 - 2 * m0
        r = u0 * m1 ** 2 - u1 * m1 * m0 + m0 ** 2
        return q, r, self.κ2 * w0 ** 2

    def jacobian_to_kummer(self, u, v):
        r"""
        Return the fast Kummer image of twice the divisor `(u, v)`.

        Port of ``JtoK``.
        """
        from ccs.kummer_arithmetic import (FourWayMult, Hadamard, Squaring,
                                           normalise)
        K = self.K
        a2, b2, c2, d2 = [θ ** 2 for θ in K[1]]
        λ, μ, ν = self.rosen
        q, r, t2 = self.rosenhain_divisor(u, v)
        X = a2 * (r * (μ - r) * (λ + q + ν) - t2)
        Y = b2 * (r * (ν * λ - r) * (1 + q + μ) - t2)
        Z = c2 * (r * (ν - r) * (λ + q + μ) - t2)
        T = d2 * (r * (μ * λ - r) * (1 + q + ν) - t2)
        P = Hadamard([X, Y, Z, T])
        P = Squaring(P)
        P = FourWayMult(P, K[3])
        P = Hadamard(P)
        P = FourWayMult(P, K[2])
        return normalise(P)
