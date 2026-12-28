r"""
`\mathrm{qt}\text{-}\mathrm{KLPT}^2`: short connecting matrices between
principal polarisations of `\mathcal{A}_0 = \mathcal{E}_0^2`

Given principal polarisations `\lambda, \mu` of `\mathcal{A}_0` (Hermitian
matrices in `\mathrm{M}_2(\mathcal{O}_0)` of determinant `1`, see
:meth:`~klpt2.iko.IKO.is_polarisation`), :meth:`QtKLPT2.connect` finds
`\gamma \in \mathrm{M}_2(\mathcal{O}_0)` with

.. MATH::

    \gamma^* \mu \gamma = \ell^e \lambda, \qquad \ell^e = \widetilde{O}(p^4),

that is, a polarised isogeny `(\mathcal{A}_0, \lambda) \to (\mathcal{A}_0,
\mu)` of reduced degree `\ell^e`. This is the algorithm of
Invernizzi--Komada Eriksen--Vercauteren [IKV2026]_; the
`\mathrm{KLPT}^2` of [CDKLPT2025]_ (:class:`~klpt2.cdklpt.KLPT2`) gives
`\ell^e \approx p^{25}`.

.. RUBRIC:: The algorithm

A polarisation `\lambda` is the unimodular Hermitian module `M = \mathcal{O}_0^2`
(row vectors) with `H(u, v) = u \lambda v^*` and `q(v) = H(v, v)`
(:class:`HermitianModule`). An `n`-similitude `M_2 \to M_1`, `u \mapsto u
\Gamma`, is a matrix `\Gamma` with `\Gamma \lambda_1 \Gamma^* = n \lambda_2`.

1. *Splitting* (:meth:`QtKLPT2.split`): a primitive `v \in M` with `q(v) =
   \ell^{e_i}` splits `M` into `\mathcal{O}_0 v \oplus v^\perp`, an
   `\ell^{e_i}`-isogeny to a product `\mathcal{E}_0 \times E_i`. Writing `v
   = \xi j m_1 + \gamma x + w` for a short `x` of odd norm `s \approx
   \sqrt p`, `w \in x^\perp` and `\xi, \gamma \in \ZZ[i]`, `q(v) =
   \ell^{e_i}` is a congruence modulo `s` (a closest vector problem in rank
   `4`) and a sum of two squares, so `\ell^{e_i} \approx p^{5/4}`.

2. *Middle step* (:meth:`QtKLPT2.middle`): with `v_i^\perp \cong R_i`, a left
   `\mathcal{O}_0`-ideal of prime norm `N_i \approx \sqrt p`
   (:meth:`QtKLPT2.complement_ideals`), a Kani diagram with Gaussian sides
   gives an `\ell^{e_3}`-similitude `\Phi: \mathcal{O}_0 \oplus R_2 \to
   \mathcal{O}_0 \oplus R_1`, `\ell^{e_3} \approx p^{3/2}`.

3. *Composition* (:meth:`QtKLPT2.compose`) and removal of factors `\ell`
   (:meth:`QtKLPT2.strip`).

If one polarisation is `I_2`, its splitting is replaced by a diagonal detour
`\mathcal{E}_0^2 \to \mathcal{E}_0 \times E_1` of degree about `p^{1/4}`
(:meth:`QtKLPT2.detour`), and `\ell^e \approx p^3`.

Every output passes through the products `\mathcal{E}_0 \times E_1` and
`\mathcal{E}_0 \times E_2`.

EXAMPLES::

    sage: from klpt2.iko import IKO
    sage: from klpt2.qt_klpt2 import QtKLPT2
    sage: iko = IKO(6143)
    sage: Q = QtKLPT2(iko)
    sage: set_random_seed(1)
    sage: λ, μ = iko.random_polarisation(), iko.random_polarisation()
    sage: γ, e, stats = Q.connect(λ, μ)
    sage: IKO.CT(γ) * μ * γ == 2^e * λ, all(x in iko.O0 for x in γ.list())
    (True, True)
    sage: e < 5 * 13
    True

REFERENCES:

- [IKV2026]_ R. Invernizzi, J. Komada Eriksen and F. Vercauteren,
  *qt-KLPT*`^2`*: Shorter isogeny chains in dimension two from
  Qlapoti-type norm equations*, 2026. Reference implementation:
  https://github.com/KULeuven-COSIC/qt-KLPT2 (MIT licence, reproduced in
  the header of this file).

- [CDKLPT2025]_ W. Castryck, T. Decru, P. Kutas, A. Laval, C. Petit and Y. B.
  Ti, *KLPT*`^2`*: Algebraic pathfinding in dimension two and applications*.
  https://ia.cr/2025/372

AUTHORS:

- Jamie Low Jiaqi (2026): initial version, a port of the reference
  implementation of [IKV2026]_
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
# This file is a port of https://github.com/KULeuven-COSIC/qt-KLPT2 (by
# R. Invernizzi, J. Komada Eriksen and F. Vercauteren), which is
# distributed under the following licence:
#
# MIT License
#
# Copyright (c) 2026 KU Leuven - COSIC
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

from __future__ import annotations

from collections.abc import Iterator
from typing import TypeAlias

from sage.arith.misc import gcd, kronecker, power_mod
from sage.libs.pari import pari
from sage.matrix.constructor import matrix
from sage.matrix.matrix_integer_dense import Matrix_integer_dense
from sage.misc.mrange import cartesian_product_iterator
from sage.misc.prandom import randint
from sage.modules.free_module import FreeModule
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.integer_mod_ring import Integers
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.number_field.order import GaussianIntegers
from sage.rings.real_mpfr import RR
from sage.rings.rational_field import QQ
from sage.structure.element import Vector
from sage.structure.sage_object import SageObject

from abelian_surface.abelian_surface import Int, Mat

try:
    from .iko import IKO, Quaternion
except ImportError:
    from klpt2.iko import IKO, Quaternion

#: an element `(a, b)` of `\mathcal{O}_0^2`, a row vector
ModuleVector: TypeAlias = tuple[Quaternion, Quaternion]
#: a complement `(w, N, R)`: `w \in v^\perp` and the ideal `R` of norm `N`
Complement: TypeAlias = tuple[ModuleVector, Integer, object]
#: the entries `(A, B, C, D)` of a middle similitude
MiddleMatrix: TypeAlias = tuple[Quaternion, Quaternion, Quaternion,
                                Quaternion]


class HermitianModule(SageObject):
    r"""
    The unimodular Hermitian module `(\mathcal{O}_0^2, H)` of a principal
    polarisation ``λ``, with `H(u, v) = u \lambda v^*` on row vectors.

    The attributes are ``iko``, ``λ``, ``p``, the `\ZZ`-basis ``zbasis`` of
    `\mathcal{O}_0^2` (the basis `1, i, \zeta, \xi` of `\mathcal{O}_0` in
    each coordinate) and the Gram matrix ``G`` of `\operatorname{trd} H` in
    this basis (so `x^T G x = 2q`).

    INPUT:

    - ``iko`` -- an :class:`~klpt2.iko.IKO`

    - ``λ`` -- a principal polarisation

    EXAMPLES::

        sage: from klpt2.iko import IKO
        sage: from klpt2.qt_klpt2 import HermitianModule
        sage: iko = IKO(6143)
        sage: M = HermitianModule(iko, iko.I2)
        sage: M.G.det() == 6143^4, M
        (True, Hermitian module of [1 0]
        [0 1])
    """

    iko: IKO
    λ: Mat
    p: Integer
    zbasis: list
    G: Matrix_integer_dense

    def __init__(self, iko: IKO, λ: Mat):
        r"""
        Initialise ``self``.

        See :class:`HermitianModule` for the input.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: HermitianModule(iko, iko.matrix(1, 1, 1, 1))
            Traceback (most recent call last):
            ...
            ValueError: λ must be a principal polarisation
        """
        if not iko.is_polarisation(λ):
            raise ValueError("λ must be a principal polarisation")
        self.iko, self.λ, self.p = iko, λ, iko.p
        zero = iko.Hp(0)
        basis = iko.O0.basis()
        self.zbasis = ([(b, zero) for b in basis]
                       + [(zero, b) for b in basis])
        self.G = matrix(ZZ, 8, 8, lambda m, n: self.H(
            self.zbasis[m], self.zbasis[n]).reduced_trace())

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: HermitianModule(iko, iko.I2)
            Hermitian module of [1 0]
            [0 1]
        """
        return f"Hermitian module of {self.λ}"

    @staticmethod
    def coordinates(z: Quaternion) -> tuple:
        r"""
        Return the coordinates of ``z`` in the basis `1, i, \zeta = (i +
        j)/2, \xi = (1 + k)/2` of `\mathcal{O}_0`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: _, i, j, k = IKO(6143).Hp.basis()
            sage: HermitianModule.coordinates((1 + k) / 2 + 3 * i)
            (0, 3, 0, 1)
        """
        a, b, c, d = z.coefficient_tuple()
        return (a - d, b - c, 2 * c, 2 * d)

    def from_coordinates(self, c: Vector | list) -> Quaternion:
        r"""
        Return the element of `\mathcal{O}_0 \otimes \QQ` with coordinates
        ``c`` (see :meth:`coordinates`).

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: M = HermitianModule(iko, iko.I2)
            sage: M.from_coordinates([0, 3, 0, 1])
            1/2 + 3*i + 1/2*k
        """
        a, b, c2, d2 = (QQ(x) for x in c)
        return self.iko.Hp([a + d2 / 2, b + c2 / 2, c2 / 2, d2 / 2])

    def H(self, u: ModuleVector, v: ModuleVector) -> Quaternion:
        r"""
        Return `H(u, v) = u \lambda v^*`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: _, i, j, k = iko.Hp.basis()
            sage: M = HermitianModule(iko, iko.I2)
            sage: M.H((i, 1), (1, j))
            i - j
        """
        λ = self.λ
        return sum((u[a] * λ[a, b] * v[b].conjugate()
                    for a in range(2) for b in range(2)), self.iko.Hp(0))

    def q(self, v: ModuleVector) -> Integer:
        r"""
        Return the norm `q(v) = H(v, v)`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: _, i, j, k = iko.Hp.basis()
            sage: HermitianModule(iko, iko.I2).q((i, 1 + j))
            6145
        """
        return ZZ(self.H(v, v))

    def from_zcoords(self, c: Vector) -> ModuleVector:
        r"""
        Return the vector with coordinates ``c`` in :attr:`zbasis`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: M = HermitianModule(iko, iko.I2)
            sage: M.from_zcoords(M.zcoords((iko.Hp(2), iko.O0.gen(3))))
            (2, 1/2 + 1/2*k)
        """
        return (self.from_coordinates(c[0:4]),
                self.from_coordinates(c[4:8]))

    def zcoords(self, v: ModuleVector) -> Vector:
        r"""
        Return the coordinates of ``v`` in :attr:`zbasis`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: M = HermitianModule(iko, iko.I2)
            sage: M.zcoords((iko.Hp(2), iko.O0.gen(3)))
            (2, 0, 0, 0, 0, 0, 0, 1)
        """
        return vector(QQ, list(self.coordinates(v[0]))
                      + list(self.coordinates(v[1])))

    @staticmethod
    def add(*vs: ModuleVector) -> ModuleVector:
        r"""
        Return the sum of the vectors ``vs``.

        EXAMPLES::

            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: HermitianModule.add((1, 2), (3, 4), (5, 6))
            (9, 12)
        """
        return (sum(v[0] for v in vs), sum(v[1] for v in vs))

    @staticmethod
    def smul(a: Quaternion, v: ModuleVector) -> ModuleVector:
        r"""
        Return the left multiple `av`.

        EXAMPLES::

            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: HermitianModule.smul(2, (3, 4))
            (6, 8)
        """
        return (a * v[0], a * v[1])

    def is_primitive(self, v: ModuleVector) -> bool:
        r"""
        Return whether `\mathcal{O}_0 v` is a primitive submodule, that is,
        `v_1 \mathcal{O}_0 + v_2 \mathcal{O}_0 = \mathcal{O}_0`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: M = HermitianModule(iko, iko.I2)
            sage: M.is_primitive((iko.Hp(2), iko.Hp(3))), M.is_primitive(
            ....:     (iko.Hp(2), iko.Hp(4)))
            (True, False)
        """
        return self.iko.O0.right_ideal(list(v)).norm() == 1

    def orthogonal_complement(self, v: ModuleVector) -> Matrix_integer_dense:
        r"""
        Return a `\ZZ`-basis, as the rows of a `4 \times 8` matrix in
        :attr:`zbasis` coordinates, of `v^\perp = \{m : H(m, v) = 0\}`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: M = HermitianModule(iko, iko.I2)
            sage: K = M.orthogonal_complement((iko.Hp(1), iko.Hp(0)))
            sage: K.nrows(), all(r[:4] == 0 for r in K.rows())
            (4, True)
        """
        rows = [self.coordinates(self.H(e, v)) for e in self.zbasis]
        return matrix(ZZ, rows).left_kernel().basis_matrix()

    def short_vectors(self, bound: Int, count: int
                      ) -> list[tuple[Integer, ModuleVector]]:
        r"""
        Return at most ``count`` pairs `(q(v), v)` with `q(v) \le` ``bound``,
        up to sign, sorted by `q(v)`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import HermitianModule
            sage: iko = IKO(6143)
            sage: M = HermitianModule(iko, iko.I2)
            sage: [s for s, _ in M.short_vectors(1, 100)]
            [1, 1, 1, 1]
        """
        U = self.G.LLL_gram()
        Gr = U.transpose() * self.G * U
        res = pari(Gr).qfminim(2 * bound, count, 2)
        out = []
        for col in res[2].sage().columns():
            c = U * vector(ZZ, col)
            out.append((c * self.G * c // 2, self.from_zcoords(c)))
        out.sort(key=lambda t: t[0])
        return out


class CongruenceLattice(SageObject):
    r"""
    The coset of solutions `w \in x^\perp` of the congruence
    `\lambda_\xi(w) \equiv N - c_\xi \pmod s` of the splitting step, for
    one admissible `\xi \in \ZZ[i]` (Lemma 3.7 of [IKV2026]_).

    Here `v_0 = \xi j m_1`, `\lambda_\xi(w) = \operatorname{trd} H(w, v_0)`
    and `c_\xi = q(v_0)`; the solutions form a coset of `\Lambda_\xi =
    \ker(\lambda_\xi \bmod s)`, of index `s` in `x^\perp`.

    INPUT:

    - ``M`` -- a :class:`HermitianModule`

    - ``x`` -- a primitive vector of ``M`` with `s = q(x)` prime to `p`

    - ``xperp`` -- the output ``(B, m1, G)`` of :meth:`QtKLPT2.complement`

    - ``ξ`` -- a pair `(\xi_1, \xi_2)` with `\gcd(\xi_1, \xi_2, s) = 1`

    EXAMPLES::

        sage: from klpt2.iko import IKO
        sage: from klpt2.qt_klpt2 import QtKLPT2, CongruenceLattice
        sage: iko = IKO(6143); Q = QtKLPT2(iko)
        sage: set_random_seed(2)
        sage: M = Q.module(iko.random_polarisation())
        sage: x = Q.short_primitive(M)
        sage: L = CongruenceLattice(M, x, Q.complement(M, x), (1, 0))
        sage: L.qmin == 6143 / M.q(x)
        True
    """

    def __init__(self, M: HermitianModule, x: ModuleVector, xperp: tuple,
                 ξ: tuple):
        r"""
        Initialise ``self``.

        See :class:`CongruenceLattice` for the input.

        TESTS::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2, CongruenceLattice
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(2)
            sage: M = Q.module(iko.random_polarisation())
            sage: x = Q.short_primitive(M)
            sage: s = M.q(x)
            sage: CongruenceLattice(M, x, Q.complement(M, x), (s, 0))
            Traceback (most recent call last):
            ...
            ValueError: ξ is not admissible
        """
        basis, m1, G = xperp
        self.M, self.G, self.ξ = M, G, ξ
        self.s = s = M.q(x)
        Hp = M.iko.Hp
        ξj = Hp([0, 0, ξ[0], ξ[1]])
        self.v0 = M.smul(ξj, m1)
        self.q0 = M.q(self.v0)
        self.L = L = basis * M.G * M.zcoords(self.v0)
        L = vector(ZZ, L)
        if gcd(list(L) + [s]) != 1:
            raise ValueError("ξ is not admissible")
        Ls = matrix(ZZ, 5, 1, list(L) + [s])
        B0 = Ls.left_kernel().basis_matrix()[:, :4]
        U = (B0 * G * B0.transpose()).LLL_gram()
        self.B = B = U.transpose() * B0
        coef = QtKLPT2.integral_solution(Ls, vector(ZZ, [1]))
        self.w0 = vector(ZZ, [c % s for c in coef[:4]])
        # the real minimum of q(v0 + w) over w in x^perp (x) Q
        tstar = -G.change_ring(QQ).inverse() * L
        self.qmin = self.q0 + L * tstar / 2
        Binv = B.change_ring(QQ).inverse()
        self._w0B, self._tB = self.w0 * Binv, tstar * Binv
        # B G B^T = sum_i d_i (y_i + sum_{j > i} m_ij y_j)^2
        GB = B * G * B.transpose()
        d = [None] * 4
        m = [[QQ(0)] * 4 for _ in range(4)]
        for a in range(4):
            d[a] = GB[a, a] - sum(m[c][a] ** 2 * d[c] for c in range(a))
            for b in range(a + 1, 4):
                m[a][b] = (GB[a, b] - sum(m[c][a] * m[c][b] * d[c]
                                          for c in range(a))) / d[a]
        self._d, self._m = d, m

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2, CongruenceLattice
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: M = Q.module(iko.I2)
            sage: x = Q.short_primitive(M)
            sage: CongruenceLattice(M, x, Q.complement(M, x), (1, 0))
            Congruence lattice for ξ = (1, 0) and s = 1
        """
        return f"Congruence lattice for ξ = {self.ξ} and s = {self.s}"

    def closest(self, N: Integer, K: int) -> list[tuple[Integer, Vector]]:
        r"""
        Return the (at most) ``K`` pairs `(q(v_0 + w), t)` with `w = t B`
        (`B` the basis of :attr:`M`'s `x^\perp`) a solution of the
        congruence for the target ``N``, with `q(v_0 + w) \le N` smallest.

        This is a Fincke--Pohst enumeration around the real minimum.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2, CongruenceLattice
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(2)
            sage: M = Q.module(iko.random_polarisation())
            sage: x = Q.short_primitive(M)
            sage: L = CongruenceLattice(M, x, Q.complement(M, x), (1, 0))
            sage: s = M.q(x)
            sage: sols = L.closest(2^20, 5)
            sage: all(qv <= 2^20 and (2^20 - qv) % s == 0 for qv, _ in sols)
            True
        """
        s, p, G = self.s, self.M.p, self.G
        full = 2 * (N - self.qmin)
        if full < 0:
            return []
        cN = (N - self.q0) % s
        y0 = cN * self._w0B - self._tB
        tp = cN * self.w0
        # a radius with about 3K points by the Gaussian heuristic
        R = min(full, QQ((6 * K * s ** 3 * p).isqrt() * 7 // 22 + 1))
        d, m, B = self._d, self._m, self.B
        while True:
            pts = []
            c = [0] * 4
            y = [QQ(0)] * 4

            def enumerate_level(a, rem):
                if a < 0:
                    t = tp + vector(ZZ, c) * B
                    pts.append((self.q0 + self.L * t + (t * G * t) // 2, t))
                    return
                centre = y0[a] + sum(m[a][b] * y[b] for b in range(a + 1, 4))
                r = ZZ((rem / d[a]).ceil()).isqrt() + 1
                for ca in range((-centre - r).ceil(),
                                (-centre + r).floor() + 1):
                    za = ca + centre
                    left = rem - d[a] * za * za
                    if left < 0:
                        continue
                    c[a] = ca
                    y[a] = ca + y0[a]
                    enumerate_level(a - 1, left)

            enumerate_level(3, R)
            if len(pts) >= K or R >= full:
                break
            R = min(full, 4 * R)
        pts.sort(key=lambda u: u[0])
        return pts[:K]


class QtKLPT2(SageObject):
    r"""
    `\mathrm{qt}\text{-}\mathrm{KLPT}^2` [IKV2026]_ for principal
    polarisations of `\mathcal{A}_0` and a prime `\ell`.

    See :mod:`klpt2.qt_klpt2` for the algorithm. The attributes are ``iko``,
    ``p``, ``ell``, ``Hp``, ``O0`` and the parameters below.

    INPUT:

    - ``iko`` -- an :class:`~klpt2.iko.IKO`

    - ``ell`` -- (default: `2`) a prime `\ell \ne p`

    - ``T`` -- (default: `256`) the number of Gaussian integers `\xi` tried
      in the splitting step

    - ``K`` -- (default: `16`) the number of congruence solutions tried for
      each `\xi`

    - ``shortcut`` -- boolean (default: ``True``); whether the splitting
      step first looks for a primitive `v` with `q(v) = \ell^e \le
      2\sqrt{p}` (see :meth:`split`). With ``False`` the random choices
      are those of the reference implementation for `\ell = 2`.

    EXAMPLES::

        sage: from klpt2.iko import IKO
        sage: from klpt2.qt_klpt2 import QtKLPT2
        sage: QtKLPT2(IKO(6143))
        qt-KLPT² for 𝓁 = 2 and p = 6143

    TESTS::

        sage: QtKLPT2(IKO(6143), ell=6)
        Traceback (most recent call last):
        ...
        ValueError: 𝓁 must be a prime different from p
    """

    def __init__(self, iko: IKO, ell: Int = 2, T: int = 256, K: int = 16,
                 shortcut: bool = True):
        r"""
        Initialise ``self``.

        See :class:`QtKLPT2` for the input.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: Q = QtKLPT2(IKO(6143), ell=3)
            sage: Q.ell, Q.T, Q.K, Q.shortcut
            (3, 256, 16, True)
        """
        ell = ZZ(ell)
        if not ell.is_prime() or ell == iko.p:
            raise ValueError("𝓁 must be a prime different from p")
        self.iko, self.p, self.ell = iko, ZZ(iko.p), ell
        self.Hp, self.O0 = iko.Hp, iko.O0
        self.T, self.K, self.shortcut = T, K, shortcut

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: QtKLPT2(IKO(6143), ell=3)
            qt-KLPT² for 𝓁 = 3 and p = 6143
        """
        return f"qt-KLPT² for 𝓁 = {self.ell} and p = {self.p}"

    # ------------------------------------------------------------------
    # Quaternion lattices
    # ------------------------------------------------------------------

    def gaussian(self, a: Int, b: Int) -> Quaternion:
        r"""
        Return `a + bi \in \ZZ[i] \subset \mathcal{O}_0`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: QtKLPT2(IKO(6143)).gaussian(2, -1)
            2 - i
        """
        return self.Hp([a, b, 0, 0])

    def _bits(self, n: Integer):
        r"""
        Return `\log_\ell 2^b`, where `b` is the bit length of ``n``.

        This is exactly `b` for `\ell = 2`, so that the exponent windows are
        those of the reference implementation of [IKV2026]_.

        This is used by :meth:`split`, :meth:`middle` and :meth:`parts`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: QtKLPT2(IKO(6143))._bits(6143)
            13
            sage: QtKLPT2(IKO(6143), ell=3)._bits(6143)  # abs tol 1e-10
            8.20208679642895
        """
        b = ZZ(n).nbits()
        if self.ell == 2:
            return QQ(b)
        return RR(b) * RR(2).log() / RR(self.ell).log()

    @staticmethod
    def integral_solution(A: Matrix_integer_dense, b: Vector) -> Vector:
        r"""
        Return an integer vector `c` with `cA = b`.

        A rational solution of a system over `\ZZ` need not be integral; if
        the one found by Sage is not, this goes through the Hermite normal
        form `UA = H` of `A`.

        EXAMPLES::

            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: A = matrix(ZZ, 3, 1, [6, 10, 15])
            sage: c = QtKLPT2.integral_solution(A, vector(ZZ, [1])); c * A
            (1)
            sage: c.base_ring()
            Integer Ring

        TESTS::

            sage: QtKLPT2.integral_solution(matrix(ZZ, 2, 1, [2, 4]),
            ....:                           vector(ZZ, [1]))
            Traceback (most recent call last):
            ...
            ValueError: no integral solution
        """
        y = A.solve_left(b)
        if all(a in ZZ for a in y):
            # usually integral already
            return vector(ZZ, y)
        H, U = A.hermite_form(transformation=True)
        r = A.rank()
        H0 = H[:r]
        try:
            y = H0.solve_left(b)
        except ValueError:
            raise ValueError("no integral solution")
        if any(a not in ZZ for a in y):
            raise ValueError("no integral solution")
        c = vector(ZZ, list(y) + [0] * (A.nrows() - r)) * U
        assert c * A == b
        return c

    @staticmethod
    def two_squares(n: Int, bound: int = 2000) -> tuple | None:
        r"""
        Return `(a, b)` with `a, b \ge 0` and `a^2 + b^2 = n`, or ``None``.

        Only integers ``bound``-smooth times `1` or a pseudoprime are
        handled. The representation is the one of the reference
        implementation of [IKV2026]_ (a product of Cornacchia solutions in
        `\ZZ[i]`), so that the outputs agree with it.

        EXAMPLES::

            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: QtKLPT2.two_squares(65), QtKLPT2.two_squares(21)
            ((4, 7), None)
            sage: QtKLPT2.two_squares(2 * 9 * (2^61 - 1)) is None
            True
            sage: a, b = QtKLPT2.two_squares(8 * (2^127 + 45))
            sage: a^2 + b^2 == 8 * (2^127 + 45)
            True
        """
        n = ZZ(n)
        if n < 0:
            return None
        if n == 0:
            return (ZZ(0), ZZ(0))
        e2 = n.valuation(2)
        m = n >> e2
        if m % 4 == 3:
            return None
        c = ZZ(1)
        factors = []
        while m > 1:
            q = m.trial_division(bound)
            if q == m:
                break
            e = m.valuation(q)
            m //= q ** e
            if q % 4 == 3:
                if e % 2:
                    return None
                c *= q ** (e // 2)
            else:
                factors.append((q, e))
        if m > 1:
            if m % 4 == 3 or not m.is_pseudoprime():
                return None
            factors.append((m, 1))
        ZI = GaussianIntegers()
        res = c * ZI([1, 1]) ** e2
        for q, e in factors:
            g = ZZ(2)
            while kronecker(g, q) != -1:
                g += 1
            x = power_mod(g, (q - 1) // 4, q)
            a, b = q, x
            while b * b > q:
                a, b = b, a % b
            r = (q - b * b).isqrt()
            assert b * b + r * r == q
            res *= ZI([b, r]) ** e
        assert res.norm() == n
        return (abs(ZZ(res[0])), abs(ZZ(res[1])))

    @staticmethod
    def _in_lattice(I, x: Quaternion) -> bool:
        r"""
        Return whether ``x`` lies in the lattice ``I`` (an ideal or order).

        This is used by :meth:`middle` and :meth:`detour`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143)
            sage: I = iko.O0.left_ideal([iko.Hp(5)])
            sage: QtKLPT2._in_lattice(I, iko.Hp(10)), QtKLPT2._in_lattice(
            ....:     I, iko.Hp(1))
            (True, False)
        """
        c = vector(QQ, x.coefficient_tuple()) * I.basis_matrix().inverse()
        return all(ci in ZZ for ci in c)

    def short_elements(self, els: list, count: int, scale: Int = 1
                       ) -> list[Quaternion]:
        r"""
        Return at least ``count`` elements of the lattice with `\ZZ`-basis
        ``els``, up to sign, sorted by reduced norm.

        The enumeration uses the form `\operatorname{nrd} /` ``scale``.

        This is used by :meth:`middle`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: [x.reduced_norm() for x in Q.short_elements(
            ....:     iko.O0.basis(), 3)][:3]
            [1, 1, 2]
        """
        G = matrix(QQ, 4, 4, lambda a, b: (
            els[a] * els[b].conjugate()).reduced_trace() / scale)
        G = (G * G.denominator()).change_ring(ZZ)
        U = G.LLL_gram()
        Gr = U.transpose() * G * U
        bound = Gr[0, 0]
        while True:
            res = pari(Gr).qfminim(bound, 4 * count, 2)
            if len(res[2].sage().columns()) >= count:
                break
            bound *= 2
        out = []
        for col in res[2].sage().columns():
            c = U * vector(ZZ, col)
            out.append(sum((ci * e for ci, e in zip(c, els)), self.Hp(0)))
        out.sort(key=lambda z: z.reduced_norm())
        return out

    # ------------------------------------------------------------------
    # The splitting step
    # ------------------------------------------------------------------

    def module(self, λ: Mat) -> HermitianModule:
        r"""
        Return the :class:`HermitianModule` of ``λ``.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143)
            sage: QtKLPT2(iko).module(iko.I2).λ == iko.I2
            True
        """
        return HermitianModule(self.iko, λ)

    def short_primitive(self, M: HermitianModule) -> ModuleVector:
        r"""
        Return a short primitive `x \in M` with `q(x)` prime to `\ell p`
        (Step 1 of SplittingModule of Page--Robert--Soumier).

        This is a shortest such vector with `q(x) \le 2\sqrt p`, if there is
        one. Otherwise (for modules close to a product, whose short vectors
        all have norms divisible by `\ell`) it is the shortest such vector
        with coordinates in `\{-1, 0, 1\}` in an LLL-reduced basis.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: M = Q.module(iko.random_polarisation())
            sage: x = Q.short_primitive(M)
            sage: M.is_primitive(x), M.q(x) % 2, M.q(x)^2 < 4 * 6143
            (True, 1, True)

        A module whose vectors of norm below `2\sqrt p` all have even norm::

            sage: M = Q.module(iko.matrix(2, 1, 1, 1))
            sage: x = Q.short_primitive(M); M.q(x) % 2
            1
        """
        for s, y in M.short_vectors(2 * self.p.isqrt(), 100000):
            if s % self.ell and s % self.p and M.is_primitive(y):
                return y
        U = M.G.LLL_gram()
        best = None
        for c in cartesian_product_iterator([(-1, 0, 1)] * 8):
            if not any(c):
                continue
            z = U * vector(ZZ, c)
            s = z * M.G * z // 2
            if s % self.ell == 0 or s % self.p == 0:
                continue
            if best is not None and s >= best[0]:
                continue
            y = M.from_zcoords(z)
            if M.is_primitive(y):
                best = (s, y)
        if best is None:
            raise RuntimeError("no short primitive vector of norm prime "
                               "to 𝓁p")
        return best[1]

    def short_splitting(self, M: HermitianModule
                        ) -> tuple[ModuleVector, Integer] | None:
        r"""
        Return `(v, e)` for a shortest primitive `v \in M` with `q(v) =
        \ell^e \le 2\sqrt p`, or ``None``.

        Such a vector, when it exists, splits `M` at a much smaller cost
        than :meth:`split_target`; it does for modules close to a product.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: M = Q.module(iko.matrix(2, 1, 1, 1))
            sage: v, e = Q.short_splitting(M); e, M.q(v)
            (1, 2)
            sage: Q.short_splitting(Q.module(iko.random_polarisation()))
        """
        for s, y in M.short_vectors(2 * self.p.isqrt(), 100000):
            if s > 1 and s.is_power_of(self.ell) and self.is_splitting(
                    M, y, s):
                return y, ZZ(s).exact_log(self.ell)
        return None

    def complement(self, M: HermitianModule, x: ModuleVector) -> tuple:
        r"""
        Return `(B, m_1, G)`: an LLL-reduced `\ZZ`-basis `B` of `x^\perp`
        (rows, :attr:`HermitianModule.zbasis` coordinates), the Gram matrix
        `G = B G_M B^T` and `m_1 \in M` with `H(m_1, x) = 1`, reduced modulo
        `x^\perp` (Lemma 3.1 of [IKV2026]_).

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(3)
            sage: M = Q.module(iko.random_polarisation())
            sage: x = Q.short_primitive(M)
            sage: B, m1, G = Q.complement(M, x)
            sage: M.H(m1, x), G.det() == M.q(x)^4 * 6143^2
            (1, True)
        """
        K0 = M.orthogonal_complement(x)
        U = (K0 * M.G * K0.transpose()).LLL_gram()
        B = U.transpose() * K0
        G = B * M.G * B.transpose()
        A = matrix(ZZ, [M.coordinates(M.H(e, x)) for e in M.zbasis])
        c1 = self.integral_solution(A, vector(ZZ, [1, 0, 0, 0]))
        # reduce m1 modulo x^perp (Babai rounding in the metric G_M)
        y = (c1 * M.G * B.transpose()) * G.change_ring(QQ).inverse()
        c1 -= vector(ZZ, [a.round() for a in y]) * B
        m1 = M.from_zcoords(c1)
        assert M.H(m1, x) == 1
        return B, m1, G

    @staticmethod
    def admissible_gaussians(s: Int, T: int) -> list[tuple]:
        r"""
        Return the first ``T`` pairs `(a, b)` with `\gcd(a, b, s) = 1`, one
        for each class of `a + bi` up to units, by increasing norm.

        EXAMPLES::

            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: QtKLPT2.admissible_gaussians(5, 6)
            [(1, 0), (1, 1), (2, 0), (2, -1), (2, 1), (2, 2)]
        """
        bound = 4
        while True:
            pts = sorted((a * a + b * b, a, b)
                         for a in range(1, bound + 1)
                         for b in range(-a + 1, a + 1)
                         if a * a + b * b <= bound * bound
                         and gcd(gcd(a, b), s) == 1)
            if len(pts) >= T:
                return [(ZZ(a), ZZ(b)) for _, a, b in pts[:T]]
            bound *= 2

    def split_target(self, M: HermitianModule, x: ModuleVector, N: Int,
                     xperp: tuple, lattices: dict) -> ModuleVector | None:
        r"""
        Return a primitive `v = \xi j m_1 + \gamma x + w \in M` with `q(v) =
        N`, or ``None`` (Algorithm 1 of [IKV2026]_).

        INPUT:

        - ``M``, ``x`` -- a module and a primitive `x \in M`

        - ``N`` -- the target norm

        - ``xperp`` -- the output of :meth:`complement`

        - ``lattices`` -- a dictionary `\xi \mapsto`
          :class:`CongruenceLattice`, filled as needed

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(3)
            sage: M = Q.module(iko.random_polarisation())
            sage: x = Q.short_primitive(M)
            sage: v = Q.split_target(M, x, 2^20, Q.complement(M, x), {})
            sage: M.q(v), M.is_primitive(v)
            (1048576, True)
        """
        p, s, N = self.p, M.q(x), ZZ(N)
        basis = xperp[0]
        for ξ in self.admissible_gaussians(s, self.T):
            if p * (ξ[0] ** 2 + ξ[1] ** 2) > s * N:
                continue
            if ξ not in lattices:
                lattices[ξ] = CongruenceLattice(M, x, xperp, ξ)
            L = lattices[ξ]
            for qv, t in L.closest(N, self.K):
                z = (N - qv) // s
                # primitivity (Lemma 3.8): gcd(N, nrd H(v, x)) = 1
                if gcd(N, p * (ξ[0] ** 2 + ξ[1] ** 2) + s * s * z) != 1:
                    continue
                g = self.two_squares(z)
                if g is None:
                    continue
                w = M.from_zcoords(t * basis)
                v = M.add(L.v0, w, M.smul(self.gaussian(*g), x))
                assert M.q(v) == N
                return v
        return None

    def split(self, M: HermitianModule, x: ModuleVector | None = None,
              shortcut: bool = True) -> tuple[ModuleVector, Integer]:
        r"""
        Return `(v, e)` with `v \in M` primitive and `q(v) = \ell^e`, for
        the smallest `e` found by :meth:`split_target`.

        INPUT:

        - ``M`` -- a :class:`HermitianModule`

        - ``x`` -- (optional) the short vector of :meth:`split_target`;
          by default :meth:`short_primitive`

        - ``shortcut`` -- boolean (default: ``True``); whether to return
          :meth:`short_splitting` first, if it exists (only when ``x`` is
          not given)

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(4)
            sage: M = Q.module(iko.random_polarisation())
            sage: v, e = Q.split(M)
            sage: M.q(v) == 2^e, M.is_primitive(v), e < 2 * 13
            (True, True, True)
        """
        if x is None:
            if shortcut:
                short = self.short_splitting(M)
                if short is not None:
                    return short
            x = self.short_primitive(M)
        xperp = self.complement(M, x)
        lattices = {}
        lo = max(1, (5 * self._bits(self.p) / 4).floor() - 12)
        for e in range(lo, lo + 400):
            v = self.split_target(M, x, self.ell ** e, xperp, lattices)
            if v is not None:
                assert self.is_splitting(M, v, self.ell ** e)
                return v, ZZ(e)
        raise RuntimeError("splitting step failed")

    def is_splitting(self, M: HermitianModule, v: ModuleVector, N: Int
                     ) -> bool:
        r"""
        Return whether ``v`` splits ``M`` with an ``N``-similitude
        `(\mathcal{O}_0 v, H/N) \oplus (v^\perp, H/N) \to (M, H)`.

        This checks that `v` is primitive with `q(v) = N`, that
        `\mathcal{O}_0 v \oplus v^\perp` has index `N^4` in `M`, and that
        `(v^\perp, H/N)` is unimodular of rank one (Lemma 2.4 of [IKV2026]_).

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: M = Q.module(iko.I2)
            sage: Q.is_splitting(M, (iko.Hp(1), iko.Hp(1)), 2)
            True
            sage: Q.is_splitting(M, (iko.Hp(2), iko.Hp(0)), 4)
            False
        """
        N = ZZ(N)
        if M.q(v) != N or not M.is_primitive(v):
            return False
        Kp = M.orthogonal_complement(v)
        if Kp.nrows() != 4:
            return False
        span = matrix(ZZ, [M.zcoords(M.smul(b, v)) for b in self.O0.basis()])
        return (abs(span.stack(Kp).det()) == N ** 4
                and (Kp * M.G * Kp.transpose()).det() == N ** 4 * self.p ** 2)

    def complement_ideals(self, M: HermitianModule, v: ModuleVector,
                          e: Int, count: int = 3000, want: int = 6
                          ) -> list[Complement]:
        r"""
        Return up to ``want`` triples `(w, N, R)` with `w \in v^\perp`, `N =
        q(w)/\ell^e` a prime different from `\ell`, and `R = H(v^\perp,
        w)/\ell^e` a left `\mathcal{O}_0`-ideal of norm `N`, by increasing
        `N`.

        The map `m \mapsto H(m, w)/\ell^e` is an isometry from `(v^\perp,
        H/\ell^e)` to `(R, x\bar y/N)`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(4)
            sage: M = Q.module(iko.random_polarisation())
            sage: v, e = Q.split(M)
            sage: w, N, R = Q.complement_ideals(M, v, e)[0]
            sage: N.is_prime(), R.norm() == N, M.H(w, v)
            (True, True, 0)
        """
        Ne = self.ell ** ZZ(e)
        Kp = M.orthogonal_complement(v)
        GL = Kp * M.G * Kp.transpose()
        U = GL.LLL_gram()
        Gr = U.transpose() * GL * U
        bound = 2 * Ne * self.p.isqrt()
        found = {}
        for _ in range(8):
            res = pari(Gr).qfminim(bound, count, 2)
            for col in res[2].sage().columns():
                w = M.from_zcoords((U * vector(ZZ, col)) * Kp)
                N = M.q(w) // Ne
                if (N % self.ell and N > 2 and N != self.p
                        and N not in found and N.is_pseudoprime()):
                    found[N] = w
            if len(found) >= want:
                break
            bound *= 4
        out = []
        for N, w in sorted(found.items(), key=lambda t: t[0])[:want]:
            gens = [M.H(M.from_zcoords(row), w) / Ne for row in Kp.rows()]
            R = self.O0.left_ideal(gens)
            assert R.norm() == N
            out.append((w, N, R))
        if not out:
            raise RuntimeError("no prime norm vector in the complement")
        return out

    # ------------------------------------------------------------------
    # The middle step
    # ------------------------------------------------------------------

    @staticmethod
    def _intersect(rows1: list, rows2: list) -> list[Vector]:
        r"""
        Return a basis of the intersection of two full lattices in `\QQ^4`.

        This is used by :meth:`middle`.

        EXAMPLES::

            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: I = identity_matrix(QQ, 4)
            sage: B = QtKLPT2._intersect((2 * I).rows(), (3 * I).rows())
            sage: matrix(B).det().abs()
            1296
        """
        def span(rows):
            A = matrix(QQ, rows)
            d = A.denominator()
            return FreeModule(ZZ, 4).span(
                [vector(ZZ, r) for r in (d * A).rows()]), d
        S1, d1 = span(rows1)
        S2, d2 = span(rows2)
        d = d1.lcm(d2)
        T1 = FreeModule(ZZ, 4).span([(d // d1) * b for b in S1.basis()])
        T2 = FreeModule(ZZ, 4).span([(d // d2) * b for b in S2.basis()])
        return [vector(QQ, b) / d for b in T1.intersection(T2).basis()]

    def _links(self, R1, N1: Integer, R2, N2: Integer, count: int
               ) -> Iterator[tuple]:
        r"""
        Iterate over `(n_0, \beta_0, \delta_0)` by increasing `n_0`, where
        `\delta_0 = \kappa/N_2` for a short `\kappa \in \bar R_2 R_1`, so that
        `R_2 \delta_0 \subseteq R_1` is an isogeny `E_1 \to E_2` of degree
        `n_0 = \operatorname{nrd}(\kappa)/(N_1 N_2) = |\beta_0|^2` with
        `\beta_0 \in \ZZ[i]` primitive.

        This is used by :meth:`middle`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(5)
            sage: M = Q.module(iko.random_polarisation())
            sage: v, e = Q.split(M)
            sage: (_, N1, R1), (_, N2, R2) = Q.complement_ideals(M, v, e)[:2]
            sage: n0, β0, δ0 = next(Q._links(R1, N1, R2, N2, 50))
            sage: β0.reduced_norm() == n0, δ0.reduced_norm() * N2 == n0 * N1
            (True, True)
        """
        gens = [x2.conjugate() * x1 for x2 in R2.basis() for x1 in R1.basis()]
        rows = matrix(QQ, [vector(QQ, g.coefficient_tuple()) for g in gens])
        d = rows.denominator()
        S = FreeModule(ZZ, 4).span([vector(ZZ, r) for r in (d * rows).rows()])
        basis = [self.Hp(list(vector(QQ, b) / d)) for b in S.basis()]
        seen = set()
        for κ in self.short_elements(basis, count, scale=N1 * N2):
            n0 = ZZ(κ.reduced_norm() / (N1 * N2))
            if n0 in seen or n0 % self.p == 0:
                continue
            seen.add(n0)
            uv = self.two_squares(n0)
            if uv is None or gcd(uv[0], uv[1]) != 1:
                continue
            yield n0, self.gaussian(*uv), κ / N2

    def _common_norms(self, R1, N1: Integer, R2, N2: Integer, n0: Integer,
                      β0: Quaternion, δ0: Quaternion, count: int
                      ) -> Iterator[tuple]:
        r"""
        Iterate over `(N, \alpha_1', \alpha_2')` with `\alpha_2'` short in
        `L = \{\alpha \in R_2 : \bar\beta_0 \alpha \delta_0 \in n_0 R_1\}`,
        `\alpha_1' = \bar\beta_0 \alpha_2' \delta_0/n_0`, and `N =
        \operatorname{nrd}(\alpha_i')/N_i` a prime (`\equiv 3 \pmod 4` for
        `\ell = 2`) prime to `\ell N_1 N_2 n_0` (Lemma 4.4 of [IKV2026]_).

        This is used by :meth:`middle`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(5)
            sage: M = Q.module(iko.random_polarisation())
            sage: v, e = Q.split(M)
            sage: (_, N1, R1), (_, N2, R2) = Q.complement_ideals(M, v, e)[:2]
            sage: n0, β0, δ0 = next(Q._links(R1, N1, R2, N2, 50))
            sage: for n0, β0, δ0 in Q._links(R1, N1, R2, N2, 50):
            ....:     for N, a1, a2 in Q._common_norms(R1, N1, R2, N2, n0, β0,
            ....:                                      δ0, 50):
            ....:         break
            ....:     else:
            ....:         continue
            ....:     break
            sage: β0 * a1 == a2 * δ0, a2.reduced_norm() == N * N2
            (True, True)
        """
        inv = δ0 ** (-1)
        L = self._intersect(
            [vector(QQ, x.coefficient_tuple()) for x in R2.basis()],
            [vector(QQ, (β0 * x * inv).coefficient_tuple())
             for x in R1.basis()])
        index = ZZ(abs(matrix(QQ, L).det() / R2.basis_matrix().det()))
        assert index == n0, "the index of L is not n0"
        bad = self.ell * N1 * N2 * n0
        for a2 in self.short_elements([self.Hp(list(r)) for r in L], count,
                                      scale=N2):
            N = ZZ(a2.reduced_norm() / N2)
            if gcd(N, bad) != 1 or N == self.p or not N.is_pseudoprime():
                continue
            if self.ell == 2 and N % 4 != 3:
                continue
            a1 = β0.conjugate() * a2 * δ0 / n0
            assert self._in_lattice(R1, a1)
            yield N, a1, a2

    def _norm_equation(self, N: Integer, β0: Quaternion, e_lo: Int,
                       window: int = 24, tries: int = 6000) -> tuple | None:
        r"""
        Return `(e, \beta, \eta)` with `\beta \equiv t\beta_0 \pmod N` and
        `\eta` in `\ZZ[i]`, `|\beta|^2 + N|\eta|^2 = \ell^e` and
        `\gcd(|\beta|^2, N|\eta|^2) = 1`, or ``None`` (equation (15) of
        [IKV2026]_).

        This is used by :meth:`middle`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: Q = QtKLPT2(IKO(6143))
            sage: e, β, η = Q._norm_equation(103, Q.gaussian(1, 1), 12)
            sage: β.reduced_norm() + 103 * η.reduced_norm() == 2^e
            True
        """
        ell, R = self.ell, Integers(N)
        u, v = ZZ(β0[0]), ZZ(β0[1])
        n0 = (u * u + v * v) % N
        for e in range(e_lo, e_lo + window):
            T = ell ** e
            target = R(T) / R(n0)
            if not target.is_square():
                continue
            t = ZZ(target.sqrt())
            x0, y0 = (t * u) % N, (t * v) % N
            rad = T.isqrt() // N + 1
            for _ in range(min(tries, 4 * (2 * rad + 1) ** 2)):
                x = x0 + N * randint(-rad, rad)
                y = y0 + N * randint(-rad, rad)
                rest = T - x * x - y * y
                if rest <= 0:
                    continue
                z = rest // N
                if ell == 2 and z % 2 == 0:
                    continue
                ab = self.two_squares(z)
                if ab is None or gcd(x * x + y * y, N * z) != 1:
                    continue
                return ZZ(e), self.gaussian(x, y), self.gaussian(*ab)
        return None

    def middle(self, cands1: list[Complement], cands2: list[Complement]
               ) -> tuple:
        r"""
        Return `((w_1, N_1, w_2, N_2), (A, B, C, D), e_3)`: an
        `\ell^{e_3}`-similitude `\Phi = \begin{pmatrix} A & B \\ C & D
        \end{pmatrix}: \mathcal{O}_0 \oplus R_2 \to \mathcal{O}_0 \oplus R_1`
        (row vectors) for the hermitian forms `x\bar x' + y \bar y'/N_i`
        (Algorithm 2 of [IKV2026]_).

        INPUT:

        - ``cands1``, ``cands2`` -- outputs of :meth:`complement_ideals`; the
          pairs are tried by increasing `N_1 N_2`

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(6)
            sage: M1 = Q.module(iko.random_polarisation())
            sage: M2 = Q.module(iko.random_polarisation())
            sage: v1, e1 = Q.split(M1); v2, e2 = Q.split(M2)
            sage: c1 = Q.complement_ideals(M1, v1, e1)
            sage: c2 = Q.complement_ideals(M2, v2, e2)
            sage: (w1, N1, w2, N2), (A, B, C, D), e3 = Q.middle(c1, c2)
            sage: A * A.conjugate() + B * B.conjugate() / N1 == 2^e3
            True
        """
        for factor in (8, 40):
            count = factor * self.p.nbits()
            result = self._middle_pass(cands1, cands2, count)
            if result is not None:
                return result
        raise RuntimeError("middle step failed")

    def _middle_pass(self, cands1: list, cands2: list, count: int):
        r"""
        Return :meth:`middle` with ``count`` short vectors per lattice, or
        ``None``.

        This is used by :meth:`middle`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: Q._middle_pass([], [], 10) is None
            True
        """
        ell, O0 = self.ell, self.O0
        pairs = sorted(((c1[1] * c2[1], c1, c2) for c1 in cands1
                        for c2 in cands2 if c1[1] != c2[1]),
                       key=lambda t: t[0])
        for _, (w1, N1, R1), (w2, N2, R2) in pairs:
            for n0, β0, δ0 in self._links(R1, N1, R2, N2, count):
                for N, a1, a2 in self._common_norms(R1, N1, R2, N2, n0, β0,
                                                    δ0, count):
                    # the kernel ideals of the vertical sides, of norm N,
                    # and C2 β0 ⊆ C1 (the square commutes)
                    C1 = O0.left_ideal([a1.conjugate(), N])
                    C2 = O0.left_ideal([a2.conjugate(), N])
                    if C1.norm() != N or C2.norm() != N:
                        continue
                    assert all(self._in_lattice(C1, x * β0)
                               for x in C2.basis())
                    e_lo = (2 * self._bits(N)).floor() - 4
                    sol = self._norm_equation(N, β0, e_lo)
                    if sol is None:
                        continue
                    e3, β, η = sol
                    b = N * ZZ(η.reduced_norm())
                    α1, α2 = η.conjugate() * a1, η.conjugate() * a2
                    A, B = β.conjugate(), α1
                    C = -α2.conjugate() / N2
                    D = α2.conjugate() * β * α1 / (b * N2)
                    T = ell ** e3
                    assert A * A.conjugate() + B * B.conjugate() / N1 == T
                    assert C * C.conjugate() + D * D.conjugate() / N1 == T / N2
                    assert A * C.conjugate() + B * D.conjugate() / N1 == 0
                    assert A in O0 and self._in_lattice(R1, B)
                    assert all(y * C in O0 for y in R2.basis())
                    assert all(self._in_lattice(R1, y * D)
                               for y in R2.basis())
                    return (w1, N1, w2, N2), (A, B, C, D), e3
        return None

    # ------------------------------------------------------------------
    # The product E0 x E0
    # ------------------------------------------------------------------

    def detour(self, k: Int, count: int = 3) -> tuple:
        r"""
        Return `(v_1, \text{cands})` for the detour `\mathcal{E}_0^2 \to
        \mathcal{E}_0 \times E_1`, `(x, y) \mapsto (x\theta, y)` on
        `\mathcal{O}_0 \oplus R_1` with `\theta \in \ZZ[i]` of norm
        `\ell^k`: `v_1 = (\theta, 0)` and ``count`` triples `(w_1, \ell^k,
        R_1)`, `w_1 = (0, \ell^k)`, for random non-principal ideals `R_1` of
        norm `\ell^k` (Section 5.2 of [IKV2026]_).

        For `\ell \equiv 3 \pmod 4`, `k` must be even.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: Q = QtKLPT2(IKO(6143))
            sage: v1, cands = Q.detour(4)
            sage: v1[0].reduced_norm(), cands[0][2].norm()
            (16, 16)
        """
        ell, p, Hp = self.ell, self.p, self.Hp
        n = ell ** ZZ(k)
        if ell == 2:
            θ = self.gaussian(1, 1) ** k
        elif ell % 4 == 1:
            θ = self.gaussian(*self.two_squares(ell)) ** k
        elif k % 2 == 0:
            θ = Hp(ell ** (k // 2))
        else:
            raise ValueError("k must be even for 𝓁 = 3 mod 4")
        if 4 * n >= p:
            raise ValueError("𝓁^k must be below p/4")
        r = n.isqrt()
        gaussians = [self.gaussian(a, b) for a in range(r + 1)
                     for b in range(r + 1) if a * a + b * b == n]
        out = []
        Zn = Integers(n)
        while len(out) < count:
            y = ZZ(randint(0, n - 1))
            t = Zn(-p - y * y)
            if ell == 2:
                if ZZ(t) % 8 != 1:
                    continue
            elif ZZ(t) % ell == 0 or not t.is_square():
                continue
            x = ZZ(t.sqrt())
            g = Hp([x, y, 1, 0])
            if g.reduced_norm() % n:
                continue
            R1 = self.O0.left_ideal([Hp(n), g])
            if R1.norm() != n:
                continue
            # non-principal: a generator of norm 𝓁^k < p/4 is Gaussian
            if any(g * τ.conjugate() / n in self.O0 for τ in gaussians):
                continue
            out.append(((Hp(0), Hp(n)), n, R1))
        return (θ, Hp(0)), out

    # ------------------------------------------------------------------
    # Composition and the full algorithm
    # ------------------------------------------------------------------

    def compose(self, λ2: Mat, v1: ModuleVector, v2: ModuleVector,
                ws: tuple, ABCD: MiddleMatrix, θ: Quaternion | Int = 1,
                m: Int = 1) -> Mat:
        r"""
        Return `\Gamma = \lambda_2 \left(\begin{smallmatrix} v_2 \\ w_2
        \end{smallmatrix}\right)^* \operatorname{diag}(\theta, m)
        \left(\begin{smallmatrix} A & B/N_1 \\ C & D/N_1
        \end{smallmatrix}\right) \left(\begin{smallmatrix} v_1 \\ w_1
        \end{smallmatrix}\right)`.

        For splittings `v_i` of `M_i` and the middle similitude `\Phi`, this
        is a similitude `M_2 \to M_1` (`\Gamma \lambda_1 \Gamma^* = \ell^e
        \lambda_2`). The optional `\operatorname{diag}(\theta, m)`, with
        `\operatorname{nrd}\theta = m^2`, is a self-similitude of
        `\mathcal{O}_0 \oplus R_2` inserted before `\Phi`.

        INPUT:

        - ``λ2`` -- the polarisation of `M_2`

        - ``v1``, ``v2`` -- the splitting vectors

        - ``ws``, ``ABCD`` -- the output of :meth:`middle`

        - ``θ``, ``m`` -- (default: `1`) the correction

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(7)
            sage: λ, μ = iko.random_polarisation(), iko.random_polarisation()
            sage: P = Q.parts(λ, μ)
            sage: Γ = Q.compose(λ, P['v1'], P['v2'], P['ws'], P['ABCD'])
            sage: Γ * μ * IKO.CT(Γ) == 2^P['e'] * λ
            True
        """
        (w1, N1, w2, N2), (A, B, C, D) = ws, ABCD
        W1 = self.iko.matrix(v1[0], v1[1], w1[0], w1[1])
        W2 = self.iko.matrix(v2[0], v2[1], w2[0], w2[1])
        Φ = self.iko.matrix(θ * A, θ * B / N1, m * C, m * D / N1)
        Γ = λ2 * IKO.CT(W2) * Φ * W1
        Γ.set_immutable()
        return Γ

    def strip(self, γ: Mat, e: Int) -> tuple[Mat, Integer]:
        r"""
        Return `(\gamma/\ell^k, e - 2k)` for the largest `k` with
        `\gamma/\ell^k` integral.

        An `\ell^e`-similitude in `\ell\,\mathrm{M}_2(\mathcal{O}_0)` is a
        chain that backtracks; removing the factor shortens it.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: Q.strip(4 * iko.I2, 5)
            (
            [1 0]
            [0 1], 1
            )
        """
        e = ZZ(e)
        entries = γ.list()
        while e >= 2 and all(x / self.ell in self.O0 for x in entries):
            entries, e = [x / self.ell for x in entries], e - 2
        return self.iko.matrix(*entries), e

    def parts(self, λ: Mat, μ: Mat) -> dict:
        r"""
        Return the pieces of :meth:`connect` before composition.

        With `M_1` the module of ``μ`` and `M_2` that of ``λ``, the
        dictionary has the splitting vectors ``v1``, ``v2``, their
        exponents ``e1``, ``e2``, the output ``ws``, ``ABCD``, ``e3`` of
        :meth:`middle` and ``e = e1 + e2 + e3``. If ``μ`` is `I_2`, ``v1``
        is the :meth:`detour` and ``e1`` its exponent.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(7)
            sage: P = Q.parts(iko.random_polarisation(), iko.I2)
            sage: P['e'] == P['e1'] + P['e2'] + P['e3']
            True
        """
        M1, M2 = self.module(μ), self.module(λ)
        if μ == self.iko.I2:
            # the detour of Section 5.2: k about log(p)/4
            k = (self._bits(self.p) / 4).ceil()
            if self.ell % 4 == 3 and k % 2:
                k += 1
            v1, cands1 = self.detour(k)
            e1 = ZZ(k)
            v2, e2 = self.split(M2, shortcut=self.shortcut)
        else:
            # the order of the calls is that of the reference
            # implementation, so that random choices agree with it
            v1, e1 = self.split(M1, shortcut=self.shortcut)
            v2, e2 = self.split(M2, shortcut=self.shortcut)
            cands1 = self.complement_ideals(M1, v1, e1)
        cands2 = self.complement_ideals(M2, v2, e2)
        ws, ABCD, e3 = self.middle(cands1, cands2)
        return dict(v1=v1, v2=v2, e1=e1, e2=e2, ws=ws, ABCD=ABCD, e3=e3,
                    e=e1 + e2 + e3)

    def connect(self, λ: Mat, μ: Mat) -> tuple[Mat, Integer, dict]:
        r"""
        Return `(\gamma, e, \text{stats})` with `\gamma \in
        \mathrm{M}_2(\mathcal{O}_0)` and `\gamma^* \mu \gamma = \ell^e
        \lambda`.

        The output is stripped of factors `\ell` (:meth:`strip`). The
        dictionary ``stats`` has the exponents ``e1``, ``e2``, ``e3`` of the
        two splittings and the middle step, and the number ``stripped`` of
        factors `\ell` removed.

        INPUT:

        - ``λ``, ``μ`` -- principal polarisations of `\mathcal{A}_0`

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: set_random_seed(8)
            sage: λ = iko.random_polarisation()
            sage: γ, e, _ = Q.connect(λ, iko.I2)
            sage: IKO.CT(γ) * γ == 2^e * λ
            True
            sage: γ, e, _ = Q.connect(iko.I2, λ)
            sage: IKO.CT(γ) * λ * γ == 2^e * iko.I2
            True

        `\ell = 3`::

            sage: Q3 = QtKLPT2(iko, ell=3)
            sage: μ = iko.random_polarisation()
            sage: γ, e, _ = Q3.connect(λ, μ)
            sage: IKO.CT(γ) * μ * γ == 3^e * λ
            True

        TESTS::

            sage: Q.connect(iko.I2, iko.I2)[1]
            0
        """
        I2 = self.iko.I2
        if λ == μ:
            return I2, ZZ(0), dict(e1=0, e2=0, e3=0, stripped=0)
        if λ == I2:
            # connect μ to I2, then take the dual
            γ0, e, stats = self.connect(μ, I2)
            a, b, c, d = μ.list()
            μinv = self.iko.matrix(d, -b, -c, a)
            γ = self.iko.matrix(*(μinv * IKO.CT(γ0)).list())
            return γ, e, stats
        P = self.parts(λ, μ)
        Γ = self.compose(λ, P['v1'], P['v2'], P['ws'], P['ABCD'])
        assert Γ * μ * IKO.CT(Γ) == self.ell ** P['e'] * λ
        γ, e = self.strip(IKO.CT(Γ), P['e'])
        stats = dict(e1=P['e1'], e2=P['e2'], e3=P['e3'],
                     stripped=(P['e'] - e) // 2)
        return γ, e, stats

    def connecting_matrix(self, λ: Mat, μ: Mat) -> tuple[Mat, Integer]:
        r"""
        Return `(\gamma, N)` with `\gamma^* \mu \gamma = N \lambda` and `N`
        a power of `\ell`.

        This has the interface of
        :meth:`~klpt2.cdklpt.KLPT2.connecting_matrix`.

        EXAMPLES::

            sage: from klpt2.iko import IKO
            sage: from klpt2.qt_klpt2 import QtKLPT2
            sage: iko = IKO(6143); Q = QtKLPT2(iko)
            sage: λ, μ = iko.random_polarisation(), iko.random_polarisation()
            sage: γ, N = Q.connecting_matrix(λ, μ)
            sage: IKO.CT(γ) * μ * γ == N * λ, N.is_power_of(2)
            (True, True)
        """
        γ, e, _ = self.connect(λ, μ)
        return γ, self.ell ** e
