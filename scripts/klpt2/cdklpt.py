r"""
`\mathrm{KLPT}^2`: algebraic pathfinding in dimension two

This module implements the `\mathrm{KLPT}^2` algorithm of [CDKLPT2025]_.
Under the Ibukiyama--Katsura--Oort correspondence (see :class:`IKO`), a
principal polarisation on `\mathcal{A}_0 = \mathcal{E}_0 \times \mathcal{E}_0`
is a Hermitian matrix

.. MATH::

    λ = \begin{pmatrix} s & r \\ \bar r & t \end{pmatrix}
    \in \mathrm{M}_2(\mathcal{O}_0), \qquad s, t \in \ZZ_{>0},\quad
    st - n(r) = 1,

and a polarised isogeny `(\mathcal{A}_0, λ) \to (\mathcal{A}_0, μ)` of
reduced degree `N` is a matrix `\gamma \in \mathrm{M}_2(\mathcal{O}_0)` with
`\gamma^* μ \gamma = N λ`. Given `λ, μ` and a small prime `\ell`,
:meth:`KLPT2.connecting_matrix` finds such a `\gamma` with `N = \ell^e`
(Algorithm 1 of [CDKLPT2025]_). Its building blocks are also available:

- :meth:`KLPT2.klpt`: the one-dimensional KLPT algorithm [KLPT2014]_, which
  finds an element of norm `n(I) \ell^e` in a left `\mathcal{O}_0`-ideal `I`;
- :meth:`KLPT2.complete_matrix`: completes a first column `(a, c)` to a matrix
  of reduced norm `\ell^e` (Section 3.2);
- :meth:`KLPT2.reduce`: transforms `λ` into an `\ell`-reduced matrix
  (Section 3.3, Definition 3.11);
- :meth:`KLPT2.top_left_power`: solves `s\,n(a) + t\,n(c) +
  \mathrm{tr}(\bar c \bar r a) = \ell^e` for a reduced matrix (Theorem 3.12);
- :meth:`KLPT2.choose_polarisation`: steps 2--7 of Algorithm 1.

The output `\gamma` can be fed into the rest of the library, e.g.
:meth:`IKO.codomain` recovers `μ` from `λ` and `\gamma`.

This is a reimplementation of the proof-of-concept code of [CDKLPT2025]_
(https://github.com/KLPT2/KLPT2, MIT licence, reproduced in the header of
this file), which has a number of bugs; they are fixed here.

.. RUBRIC:: Conventions

As in :class:`IKO`, `\mathbb{H}_p = (-1, -p \mid \QQ)` with `p \equiv 3
\pmod 4` and `\mathcal{O}_0 = \ZZ\langle 1, i, \zeta, \xi \rangle`, `\zeta =
(i + j)/2`, `\xi = (1 + k)/2`. The reduced norm of a matrix `φ =
\begin{pmatrix} a & b \\ c & d \end{pmatrix}` is `\mathcal{N}(φ) = n(a) n(d) +
n(b) n(c) - \mathrm{tr}(\bar a b \bar d c) = \det(φ φ^*)` (Lemma 2.9). Whenever
a pair of square roots `\pm r` modulo a prime is needed, the smaller one in
Sage's ordering is tried first. Matrices of isogenies are named `φ` and
`\gamma`, and matrices of polarisations `λ` and `μ`.

EXAMPLES::

    sage: iko = IKO(6143)
    sage: K = KLPT2(iko)
    sage: set_random_seed(1)
    sage: λ, μ = K.random_polarisation(), K.random_polarisation()
    sage: γ, N = K.connecting_matrix(λ, μ)
    sage: IKO.CT(γ) * μ * γ == N * λ
    True
    sage: N.is_power_of(2)
    True
    sage: IKO.codomain(γ, λ) == μ
    True

REFERENCES:

- [CDKLPT2025]_ W. Castryck, T. Decru, P. Kutas, A. Laval, C. Petit and Y. B.
  Ti, *KLPT*`^2`*: Algebraic pathfinding in dimension two and applications*.
  https://ia.cr/2025/372
- [KLPT2014]_ D. Kohel, K. Lauter, C. Petit and J.-P. Tignol, *On the
  quaternion* `\ell`*-isogeny path problem*. LMS J. Comput. Math. 17 (2014),
  418--432. https://ia.cr/2014/505

AUTHORS:

- Jamie Low Jiaqi (2026): initial version, based on the proof-of-concept
  implementation of [CDKLPT2025]_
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
# This file is a reimplementation of the proof-of-concept code at
# https://github.com/KLPT2/KLPT2, which is distributed under the following
# licence:
#
# MIT License
#
# Copyright (c) 2024 KLPT2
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

from collections.abc import Iterable, Iterator
from itertools import product
from typing import Any

from sage.algebras.quatalg.quaternion_algebra import (
    QuaternionAlgebra_ab, QuaternionFractionalIdeal_rational, QuaternionOrder)
from sage.arith.misc import gcd
from sage.functions.other import ceil
from sage.libs.pari import pari
from sage.matrix.constructor import matrix
from sage.matrix.matrix_integer_dense import Matrix_integer_dense
from sage.matrix.matrix_rational_dense import Matrix_rational_dense
from sage.misc.functional import log
from sage.misc.prandom import randint, shuffle
from sage.misc.verbose import verbose
from sage.modules.free_module_element import vector
from sage.modules.vector_integer_dense import Vector_integer_dense
from sage.modules.vector_rational_dense import Vector_rational_dense
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.rational import Rational
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField
from sage.structure.sage_object import SageObject

from abelian_surface.abelian_surface import FieldElt, Int, Mat

try:
    from .iko import IKO, MatrixEntry, Quaternion, _two_squares
except ImportError:
    from klpt2.iko import IKO, MatrixEntry, Quaternion, _two_squares

# Real field used for the bounds of lattice enumerations. MPFR has an
# essentially unbounded exponent range, so huge integers are fine.
_RR = RealField(64)


# ----------------------------------------------------------------------------
# Number theory helpers
# ----------------------------------------------------------------------------

def _combination(coeffs: Iterable, elements: Iterable, zero: Any) -> Any:
    r"""
    Return the linear combination `\sum_m c_m x_m` of ``elements`` with
    coefficients ``coeffs``, starting from ``zero``.

    (The builtin ``sum`` is avoided: ``abelian_surface`` replaces it by a
    one-argument version.)

    Used by :meth:`KLPT2.from_coordinates`, :meth:`KLPT2.klpt`.

    EXAMPLES::

        sage: from klpt2.cdklpt import _combination
        sage: _combination([2, 3], [10, 100], 0)
        320
    """
    total = zero
    for c, x in zip(coeffs, elements):
        total += c * x
    return total


def _sqrt_pair(x: FieldElt) -> tuple[FieldElt, FieldElt] | None:
    r"""
    Return the two square roots of the element ``x`` of a prime field,
    smaller first, or ``None`` if ``x`` is not a square.

    Used by :meth:`KLPT2.klpt`, :meth:`KLPT2.top_left_power`.

    EXAMPLES::

        sage: from klpt2.cdklpt import _sqrt_pair
        sage: _sqrt_pair(GF(13)(4))
        (2, 11)
        sage: _sqrt_pair(GF(13)(2)) is None
        True
    """
    if not x.is_square():
        return None
    r = x.sqrt()
    return tuple(sorted((r, -r)))


# ----------------------------------------------------------------------------
# KLPT^2
# ----------------------------------------------------------------------------

class KLPT2(SageObject):
    r"""
    The `\mathrm{KLPT}^2` algorithm of [CDKLPT2025]_ for a prime `\ell`.

    INPUT:

    - ``iko`` -- an :class:`IKO`, giving `p`, `\mathbb{H}_p` and
      `\mathcal{O}_0`; `p \equiv 3 \pmod 4` is needed

    - ``ell`` -- (default: `2`) a prime `\ell \ne p`

    - ``e_klpt`` -- (default: chosen from `p`) the exponent `e_0` of the norms
      `\ell^{e_0}` produced by :meth:`klpt` and :meth:`complete_matrix`

    EXAMPLES::

        sage: K = KLPT2(IKO(6143)); K
        KLPT² for 𝓁 = 2 and p = 6143
        sage: K.e_klpt
        78

    TESTS::

        sage: KLPT2(IKO(6143), ell=6143)
        Traceback (most recent call last):
        ...
        ValueError: 𝓁 must be a prime different from p
    """

    # Extra bits of slack in the exponents: the RepresentInteger and strong
    # approximation steps of KLPT get about 2^_MARGIN candidates each, and
    # Theorem 3.12 gets 𝓁^e2 > 2^_TOP_MARGIN * t n(c).
    _MARGIN = 12
    _TOP_MARGIN = 4

    iko: IKO
    p: Integer
    ell: Integer
    Hp: QuaternionAlgebra_ab
    O0: QuaternionOrder
    i: Quaternion
    j: Quaternion
    k: Quaternion
    _O0_basis: tuple[Quaternion, ...]
    _O0_inverse: Matrix_rational_dense
    e_klpt: Integer

    def __init__(self, iko: IKO, ell: Integer = 2,
                 e_klpt: Integer | None = None):
        r"""
        Initialise ``self``.

        See :class:`KLPT2` for the input.

        EXAMPLES::

            sage: K = KLPT2(IKO(6143), ell=3)
            sage: K.ell, K.p
            (3, 6143)
        """
        p = ZZ(iko.p)
        ell = ZZ(ell)
        if p % 4 != 3:
            raise ValueError("p must be 3 modulo 4")
        if not ell.is_prime() or ell == p:
            raise ValueError("𝓁 must be a prime different from p")
        self.iko = iko
        self.p = p
        self.ell = ell
        self.Hp = iko.Hp
        self.O0 = iko.O0
        self.i, self.j, self.k = self.Hp.gens()
        self._O0_basis = tuple(self.O0.basis())
        self._O0_inverse = ~self.O0.basis_matrix()
        if e_klpt is None:
            # KLPT needs 𝓁^e > p^2 N^2 2^(2 _MARGIN), with N ~ sqrt(p) the
            # norm of the prime ideal it works with; leave room for N up to
            # 2^8 sqrt(p).
            e_klpt = self._log_ell(p ** 3) + self._log_ell(
                ZZ(2) ** (2 * self._MARGIN + 16))
        self.e_klpt = ZZ(e_klpt)

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: KLPT2(IKO(6143), ell=3)
            KLPT² for 𝓁 = 3 and p = 6143
        """
        return f"KLPT² for 𝓁 = {self.ell} and p = {self.p}"

    def _log_ell(self, x: Int | Rational | float) -> Integer:
        r"""
        Return `\lceil \log_\ell x \rceil` for a positive real `x`.

        Used by :meth:`klpt`, :meth:`top_exponent` and the constructor.

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: K._log_ell(1024), K._log_ell(1025), K._log_ell(1/2)
            (10, 11, 0)
        """
        if x <= 1:
            return ZZ(0)
        e = ZZ(ceil(log(_RR(x), self.ell)))
        # Guard against rounding: make 𝓁^e >= x > 𝓁^(e-1) exact.
        while self.ell ** e < x:
            e += 1
        while e > 0 and self.ell ** (e - 1) >= x:
            e -= 1
        return e

    # ------------------------------------------------------------------
    # Quaternion and matrix helpers
    # ------------------------------------------------------------------

    def coordinates(self, x: Quaternion) -> Vector_rational_dense:
        r"""
        Return the coordinates of ``x`` in the basis `(1, i, \zeta, \xi)` of
        `\mathcal{O}_0`.

        INPUT:

        - ``x`` -- an element of `\mathbb{H}_p`

        OUTPUT: a vector over `\QQ`; it is integral iff `x \in \mathcal{O}_0`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: K.coordinates(3 + 2 * ζ - ξ)
            (3, 0, 2, -1)
            sage: K.from_coordinates([3, 0, 2, -1]) == 3 + 2 * ζ - ξ
            True
        """
        return vector(QQ, x.coefficient_tuple()) * self._O0_inverse

    def from_coordinates(self, v: Iterable[Int]) -> Quaternion:
        r"""
        Return the element of `\mathcal{O}_0` with coordinates ``v`` in the
        basis `(1, i, \zeta, \xi)`.

        INPUT:

        - ``v`` -- a sequence of four integers

        OUTPUT: an element of `\mathcal{O}_0`

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: K.from_coordinates([0, 0, 0, 2])
            1 + k
        """
        return _combination(v, self._O0_basis, self.Hp(0))

    def matrix(self, a: MatrixEntry, b: MatrixEntry, c: MatrixEntry,
               d: MatrixEntry) -> Mat:
        r"""
        Return the immutable matrix `\begin{pmatrix} a & b \\ c & d
        \end{pmatrix}` over `\mathbb{H}_p`.

        This is :meth:`IKO.matrix`.

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: K.matrix(1, 2, 3, 4)
            [1 2]
            [3 4]
        """
        return self.iko.matrix(a, b, c, d)

    @staticmethod
    def reduced_norm(φ: Mat) -> Integer:
        r"""
        Return the reduced norm `\mathcal{N}(φ) = n(a) n(d) + n(b) n(c) -
        \mathrm{tr}(\bar a b \bar d c)` of `φ = \begin{pmatrix} a & b \\ c &
        d \end{pmatrix}`.

        This is Lemma 2.9 of [CDKLPT2025]_; it equals ``IKO.deg(φ)``. For a
        matrix in `\mathrm{M}_2(\mathcal{O}_0)` it is the degree of the
        corresponding endomorphism of `\mathcal{A}_0` (Corollary 2.10).

        INPUT:

        - ``φ`` -- a matrix in `\mathrm{M}_2(\mathbb{H}_p)`

        OUTPUT: a rational number, an integer if ``φ`` is integral

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: φ = iko.matrix(1 + i, ζ, ξ, 3)
            sage: KLPT2.reduced_norm(φ) == IKO.deg(φ)
            True
        """
        a, b, c, d = φ.list()
        N = (a.reduced_norm() * d.reduced_norm()
             + b.reduced_norm() * c.reduced_norm()
             - (a.conjugate() * b * d.conjugate() * c).reduced_trace())
        return ZZ(N) if N in ZZ else QQ(N)

    @staticmethod
    def adjugate(φ: Mat) -> Mat:
        r"""
        Return the adjugate `\mathcal{N}(φ)\, φ^{-1}` of ``φ``.

        By Lemma 2.12 of [CDKLPT2025]_ it lies in `\mathrm{M}_2(\mathcal{O})`
        whenever `φ` does. It is computed without division as `φ^*
        \begin{pmatrix} z & -y \\ -\bar y & x \end{pmatrix}`, where `φ φ^* =
        \begin{pmatrix} x & y \\ \bar y & z \end{pmatrix}`.

        INPUT:

        - ``φ`` -- a matrix in `\mathrm{M}_2(\mathbb{H}_p)`

        OUTPUT: an immutable matrix

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: φ = iko.matrix(1 + i, ζ, ξ, 3)
            sage: KLPT2.adjugate(φ) * φ == KLPT2.reduced_norm(φ) * iko.I2
            True
        """
        φ_star = IKO.CT(φ)
        x, y, _, z = (φ * φ_star).list()
        adj = φ_star * φ.parent()([z, -y, -y.conjugate(), x])
        adj.set_immutable()
        return adj

    @staticmethod
    def top_left(a: Quaternion, c: Quaternion,
                 λ: Mat) -> Integer:
        r"""
        Return the top left entry `K((a, c)) = s\,n(a) + t\,n(c) +
        \mathrm{tr}(\bar c \bar r a)` of `φ^* λ φ` for any `φ` with first
        column `(a, c)` (Lemma 3.5).

        INPUT:

        - ``a``, ``c`` -- elements of `\mathbb{H}_p`

        - ``λ`` -- a Hermitian matrix `\begin{pmatrix} s & r \\ \bar r & t
          \end{pmatrix}`

        OUTPUT: a rational number

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: λ = iko.matrix(2, 1 + i, 1 - i, 3)
            sage: φ = iko.matrix(ζ, 1, 1 + ξ, i)
            sage: KLPT2.top_left(ζ, 1 + ξ, λ) == (IKO.CT(φ) * λ * φ)[0, 0]
            True
        """
        s, r, _, t = λ.list()
        value = (s * a.reduced_norm() + t * c.reduced_norm()
                 + (c.conjugate() * r.conjugate() * a).reduced_trace())
        return ZZ(value) if value in ZZ else QQ(value)

    def is_hermitian(self, λ: Mat) -> bool:
        r"""
        Return whether ``λ`` is a positive definite Hermitian matrix
        `\begin{pmatrix} s & r \\ \bar r & t \end{pmatrix}` in
        `\mathrm{M}_2(\mathcal{O}_0)`.

        That is, `s, t \in \ZZ_{>0}`, `r \in \mathcal{O}_0` and `st - n(r) >
        0`. Principal polarisations are those with `st - n(r) = 1`, see
        :meth:`IKO.is_polarisation`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: K.is_hermitian(iko.matrix(2, 1, 1, 1))
            True
            sage: K.is_hermitian(iko.matrix(1, 1, 1, 1))
            False
        """
        s, r, rbar, t = λ.list()
        return (s in ZZ and s > 0 and t in ZZ and t > 0 and r in self.O0
                and rbar == r.conjugate() and s * t - r.reduced_norm() > 0)

    @staticmethod
    def determinant(λ: Mat) -> Integer:
        r"""
        Return the determinant `st - n(r)` of the Hermitian matrix ``λ``.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: KLPT2.determinant(iko.matrix(2, 1, 1, 1))
            1
        """
        s, r, _, t = λ.list()
        return ZZ(s * t - r.reduced_norm())

    # ------------------------------------------------------------------
    # One-dimensional KLPT
    # ------------------------------------------------------------------

    def represent_integer(self, M: Integer, tries: int = 10000
                          ) -> Quaternion | None:
        r"""
        Return a random element of `\mathcal{O}_0` of reduced norm ``M``, or
        ``None`` if none was found.

        This is :meth:`IKO.represent_integer`.

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: set_random_seed(0)
            sage: θ = K.represent_integer(2^50 * 7)
            sage: θ.reduced_norm() == 2^50 * 7, θ in K.O0
            (True, True)
        """
        return self.iko.represent_integer(M, tries)

    def _small_generator(self, I: QuaternionFractionalIdeal_rational
                         ) -> Quaternion | None:
        r"""
        Return `\beta` with `I = \mathcal{O}_0 \beta` if one is found among
        small combinations of a reduced basis of `I`, and ``None`` otherwise.

        Such a `\beta` is an element of norm `n(I)`. KLPT must treat these
        ideals separately: when `I = \mathcal{O}_0 \pi` for a Gaussian
        integer `\pi`, the equivalent prime ideals it finds are of the same
        kind, and the ideal-mod constraint only has solutions with `C^2 + D^2
        \equiv 0 \pmod N`, for which strong approximation is impossible.

        Used by :meth:`klpt`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: K._small_generator(iko.O0.left_ideal([4, 2 * i]))
            2*i
            sage: K._small_generator(iko.O0.left_ideal([45, 3 + ζ])) is None
            True
        """
        nI = ZZ(I.norm())
        basis = I.reduced_basis()
        for v in product((-1, 0, 1), repeat=4):
            if next((x for x in v if x), 0) <= 0:
                continue
            β = _combination(v, basis, self.Hp(0))
            if β.reduced_norm() == nI:
                return β
        return None

    def _prime_norm_elements(self, I: QuaternionFractionalIdeal_rational
                             ) -> list[tuple[Quaternion, Integer, Integer]]:
        r"""
        Return triples `(\delta, k, q)` with `\delta \in I` and `n(\delta) /
        n(I) = \ell^k q` for a prime `q` not dividing `2 \ell p`, sorted by
        `q`.

        Then `J = I \bar\delta / n(I)` is a left `\mathcal{O}_0`-ideal of
        norm `\ell^k q` equivalent to `I`. The candidates are small
        combinations of a reduced basis of `I`.

        Usually `k = 0` (the "equivalent prime ideal" of KLPT). Allowing `k >
        0` matters when the norm form of `I` only takes even values below
        about `p / n(I)`, as for many ideals of small norm when `\ell = 2`;
        then :meth:`_klpt` works with the `q`-part of `J`.

        Used by :meth:`klpt`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: I = iko.O0.left_ideal([45, 3 + ζ])
            sage: δ, k, q = K._prime_norm_elements(I)[0]
            sage: q.is_prime(), δ.reduced_norm() == 2^k * q * I.norm()
            (True, True)
        """
        nI = ZZ(I.norm())
        basis = I.reduced_basis()
        bad = 2 * self.ell * self.p
        # 2 n(sum v_m b_m) = sum T_mn v_m v_n with T_mn = tr(b_m conj(b_n)),
        # an integer as I is integral, so the norms need no quaternion
        # arithmetic; δ is built only when it is kept.
        T = [[int((b * c.conjugate()).reduced_trace()) for c in basis]
             for b in basis]
        (t00, t01, t02, t03), (_, t11, t12, t13), (_, _, t22, t23), \
            (_, _, _, t33) = T
        nI2 = 2 * int(nI)
        found = {}
        for v in product(range(-3, 4), repeat=4):
            if next((x for x in v if x), 0) <= 0:
                continue        # skip 0 and one of each pair ±v
            v0, v1, v2, v3 = v
            n2 = (v0 * (t00 * v0 + 2 * (t01 * v1 + t02 * v2 + t03 * v3))
                  + v1 * (t11 * v1 + 2 * (t12 * v2 + t13 * v3))
                  + v2 * (t22 * v2 + 2 * t23 * v3) + t33 * v3 * v3)
            k, q = ZZ(n2 // nI2).val_unit(self.ell)
            if (k, q) not in found and bad % q and q.is_pseudoprime():
                found[k, q] = _combination(v, basis, self.Hp(0))
        return sorted(((δ, k, q) for (k, q), δ in found.items()),
                      key=lambda x: (x[2], x[1]))

    def _ideal_mod_constraint(self, J: QuaternionFractionalIdeal_rational,
                              N: Integer, θ: Quaternion
                              ) -> tuple[Integer, Integer] | None:
        r"""
        Return `(C, D)` such that `\theta (Cj - Dk) \in J`, where `J` is a
        left ideal of prime norm `N` and `N \| n(\theta)`.

        Since `J \supseteq N \mathcal{O}_0`, this is linear algebra over
        `\GF{N}` in `\mathcal{O}_0 / N \mathcal{O}_0`. The pair returned has
        `C^2 + D^2 \not\equiv 0 \pmod N`; ``None`` is returned if there is
        none.

        Used by :meth:`klpt`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: J = iko.O0.left_ideal([101, 22 + ζ])
            sage: set_random_seed(0)
            sage: θ = K.represent_integer(101 * 2^20)
            sage: C, D = K._ideal_mod_constraint(J, 101, θ)
            sage: θ * (C * K.j - D * K.k) in J
            True
        """
        F = GF(N)
        rows = [self.coordinates(θ * self.j), self.coordinates(-θ * self.k)]
        rows += [self.coordinates(b) for b in J.basis()]
        kernel = matrix(F, rows).left_kernel()
        sols = [w[:2] for w in kernel.basis() if w[:2] != 0]
        if not sols:
            return None
        for _ in range(10):
            C, D = _combination([F.random_element() for _ in sols], sols,
                                vector(F, 2))
            if C ** 2 + D ** 2 != 0:
                return ZZ(C), ZZ(D)
        return None

    def _strong_approximation(self, N: Integer, C: Integer, D: Integer,
                              e: Integer) -> Quaternion | None:
        r"""
        Return `\nu = N(x + yi) + Xj - Yk` with `n(\nu) = \ell^e` and
        `(X, Y) \equiv \kappa (C, D) \pmod N` for some `\kappa`, or
        ``None``.

        This is the strong approximation step of KLPT: `\kappa` is fixed by
        the norm equation modulo `N`, then `(X, Y)` modulo `N^2` by a linear
        equation, and short lifts `(X, Y)` are enumerated until `(\ell^e -
        p(X^2 + Y^2)) / N^2` is an easy sum of two squares.

        Used by :meth:`klpt`.

        INPUT:

        - ``N`` -- an odd prime not dividing `\ell p`

        - ``C``, ``D`` -- integers with `C^2 + D^2 \not\equiv 0 \pmod N`

        - ``e`` -- the exponent; `\ell^e` should exceed `p N^3` by a margin

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: set_random_seed(0)
            sage: ν = K._strong_approximation(101, 3, 5, 60)
            sage: ν.reduced_norm() == 2^60
            True
            sage: X, Y = ν[2], -ν[3]
            sage: (X * 5 - Y * 3) % 101
            0
        """
        p, ell = self.p, self.ell
        F = GF(N)
        target = ell ** e
        roots = _sqrt_pair(F(target) / (F(p) * (F(C) ** 2 + F(D) ** 2)))
        if roots is None:
            return None
        lam = ZZ(roots[0])
        X0, Y0 = lam * C, lam * D
        # p((X0 + Nz)^2 + (Y0 + Nt)^2) = target mod N^2 is linear in (z, t).
        kappa = (target - p * (X0 ** 2 + Y0 ** 2))
        assert kappa % N == 0
        kappa = F(kappa // N)
        a1, a2 = F(2 * p * X0), F(2 * p * Y0)
        if a1 != 0:
            z0, t0 = ZZ(kappa / a1), ZZ(0)
            lattice = [(N, 0), (ZZ(-a2 / a1), 1)]
        else:
            z0, t0 = ZZ(0), ZZ(kappa / a2)
            lattice = [(1, 0), (0, N)]
        center = (X0 + N * z0, Y0 + N * t0)
        basis = [(N * x, N * y) for x, y in lattice]
        radius2 = target // p
        N2 = N * N
        for X, Y in self._points_in_disc(center, basis, radius2):
            rest = target - p * (X * X + Y * Y)
            assert rest % N2 == 0
            xy = _two_squares(rest // N2)
            if xy is not None:
                x, y = xy
                return N * x + N * y * self.i + X * self.j - Y * self.k
        return None

    @staticmethod
    def _points_in_disc(center: tuple, basis: list, radius2: Integer,
                        limit: int = 50000) -> Iterator[tuple]:
        r"""
        Iterate over the points `P` of the affine lattice ``center`` +
        `\ZZ`-span(``basis``) in `\ZZ^2` with `|P|^2 \le` ``radius2``.

        At most ``limit`` points are produced, in random order of rows.

        Used by :meth:`klpt`.

        EXAMPLES::

            sage: pts = list(KLPT2._points_in_disc((1, 0), [(2, 0), (0, 2)],
            ....:                                  10))
            sage: sorted(pts)
            [(-3, 0), (-1, -2), (-1, 0), (-1, 2), (1, -2), (1, 0), (1, 2),
             (3, 0)]
        """
        # Lagrange--Gauss reduction of the basis.
        (b1, b2) = basis

        def dot(v, w):
            return v[0] * w[0] + v[1] * w[1]

        def norm(v):
            return dot(v, v)

        if norm(b1) > norm(b2):
            b1, b2 = b2, b1
        while True:
            q = (2 * dot(b1, b2) + norm(b1)) // (2 * norm(b1))
            b2 = (b2[0] - q * b1[0], b2[1] - q * b1[1])
            if norm(b2) >= norm(b1):
                break
            b1, b2 = b2, b1
        # P = center + k1 b1 + k2 b2; Gram--Schmidt b2* = b2 - mu b1.
        n1 = _RR(norm(b1))
        mu = _RR(dot(b1, b2)) / n1
        b2s = (_RR(b2[0]) - mu * b1[0], _RR(b2[1]) - mu * b1[1])
        n2s = b2s[0] ** 2 + b2s[1] ** 2
        cx, cy = _RR(center[0]), _RR(center[1])
        # Coordinates of -center: -center = c1 b1 + c2 b2.
        c2 = -(cx * b2s[0] + cy * b2s[1]) / n2s
        c1 = -(cx * b1[0] + cy * b1[1]) / n1 - mu * c2
        R2 = _RR(radius2)
        h2 = (R2 / n2s).sqrt()
        rows = list(range(ZZ((c2 - h2).floor()), ZZ((c2 + h2).ceil()) + 1))
        shuffle(rows)
        count = 0
        for k2 in rows:
            rest = R2 - (k2 - c2) ** 2 * n2s
            if rest < 0:
                continue
            h1 = (rest / n1).sqrt()
            m = c1 - mu * (k2 - c2)
            for k1 in range(ZZ((m - h1).floor()), ZZ((m + h1).ceil()) + 1):
                P = (center[0] + k1 * b1[0] + k2 * b2[0],
                     center[1] + k1 * b1[1] + k2 * b2[1])
                if norm(P) <= radius2:
                    yield P
                    count += 1
                    if count >= limit:
                        return

    def klpt(self, I: QuaternionFractionalIdeal_rational,
             e: Integer | None = None) -> Quaternion:
        r"""
        Return `\omega \in I` with `n(\omega) = n(I)\, \ell^e`.

        This is the KLPT algorithm [KLPT2014]_ in the form needed by
        [CDKLPT2025]_ (Remark 2.2): equivalently, `I \bar\omega / n(I)` is a
        left ideal of norm exactly `\ell^e` equivalent to `I`. The steps are:
        replace `I` by an equivalent ideal `J = I \bar\delta / n(I)` of prime
        norm `N`; find `\theta` of norm `N \ell^{e_0}`
        (:meth:`represent_integer`) and `\nu = j(C + Di)` with `\theta\nu \in
        J` modulo `N`; lift `\nu` to `\nu'` of norm `\ell^{e_1}` by strong
        approximation, with `e_0 + e_1 = e`; return `\theta \nu' \delta / N`.

        For some ideals, e.g., many of small norm when `\ell = 2`, all
        equivalent ideals of norm below about `p` have even norm, since
        equivalent ideals have the same norm form up to scaling. Then
        `J` of norm `\ell^k N` is used instead, via its `N`-part (see
        :meth:`_prime_norm_elements`).

        INPUT:

        - ``I`` -- an integral left `\mathcal{O}_0`-ideal

        - ``e`` -- (default: :attr:`e_klpt`) the exponent

        OUTPUT: an element of `I`

        This raises a :exc:`RuntimeError` if no solution is found: if ``e``
        is too small, or for the rare ideal classes in which every ideal of
        norm prime to `2p` below about `p` has a square factor (e.g., when
        `\ZZ[i] \cdot 25 \subset I` gives the only short vectors); a larger
        ``e``, by about `\log_\ell p`, then works.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: I = iko.O0.left_ideal([3 * 5 * 7 * 11, 4 + i + ζ])
            sage: set_random_seed(0)
            sage: ω = K.klpt(I)
            sage: ω in I, ω.reduced_norm() == I.norm() * 2^K.e_klpt
            (True, True)

        The exponent can be chosen, and `\ell` need not be `2`::

            sage: ω = KLPT2(iko, ell=3).klpt(I, 60)
            sage: ω in I, ω.reduced_norm() == I.norm() * 3^60
            (True, True)

        Ideals of small norm::

            sage: K = KLPT2(IKO(3 * 2^43 - 1))
            sage: O0 = K.O0
            sage: I = O0.left_ideal([2, 1 + O0.gen(3)])
            sage: [ZZ(b.reduced_norm() / I.norm()) for b in I.reduced_basis()]
            [2, 2, 3298534883328, 3298534883328]
            sage: ω = K.klpt(I)
            sage: ω in I, ω.reduced_norm() == I.norm() * 2^K.e_klpt
            (True, True)

        TESTS::

            sage: K = KLPT2(iko)
            sage: I = iko.O0.left_ideal([3 * 5 * 7 * 11, 4 + i + ζ])
            sage: K.klpt(I, 10)
            Traceback (most recent call last):
            ...
            RuntimeError: KLPT found no element of norm n(I)*2^10
        """
        e = self.e_klpt if e is None else ZZ(e)
        ell = self.ell
        nI = ZZ(I.norm())
        # A principal ideal O0 β: take ω = ν β with n(ν) = 𝓁^e.
        β = self._small_generator(I)
        if β is not None:
            ν = self.represent_integer(ell ** e)
            if ν is not None:
                return ν * β
        for δ, k, q in self._prime_norm_elements(I):
            if k > e:
                continue
            # J = I δbar / n(I) has norm 𝓁^k q. If β lies in the q-part
            # J + q O0 of J, then 𝓁^k β lies in J, and ω = 𝓁^k β δ / n(J)
            # in I.
            J = I * (δ.conjugate() / nI)
            Jq = J if k == 0 else self.O0.left_ideal(list(J.basis()) + [q])
            β = self._klpt_prime(Jq, q, e - k)
            if β is not None:
                ω = ell ** k * β * δ / (ell ** k * q)
                assert ω.reduced_norm() == nI * ell ** e and ω in I
                return ω
        raise RuntimeError(f"KLPT found no element of norm n(I)*{ell}^{e}")

    def _klpt_prime(self, J: QuaternionFractionalIdeal_rational, N: Integer,
                    e: Integer) -> Quaternion | None:
        r"""
        Return `\beta \in J` with `n(\beta) = N \ell^e` for a left ideal `J`
        of prime norm `N`, or ``None``.

        This is the core of KLPT: `\theta` of norm `N \ell^{e_0}`
        (:meth:`represent_integer`), `\nu = j(C + Di)` with `\theta \nu \in
        J` (:meth:`_ideal_mod_constraint`), and a lift `\nu'` of norm
        `\ell^{e_1}` (:meth:`_strong_approximation`), with `e_0 + e_1 = e`;
        then `\beta = \theta \nu'`. If `J` is principal, a generator times an
        element of norm `\ell^e` is returned instead.

        Used by :meth:`klpt`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: J = iko.O0.left_ideal([101, 22 + ζ])
            sage: set_random_seed(0)
            sage: β = K._klpt_prime(J, 101, 70)
            sage: β in J, β.reduced_norm() == 101 * 2^70
            (True, True)
            sage: K._klpt_prime(J, 101, 20) is None
            True
        """
        p, ell = self.p, self.ell
        β = self._small_generator(J)
        if β is not None:
            ν = self.represent_integer(ell ** e)
            return None if ν is None else ν * β
        slack = ZZ(2) ** self._MARGIN
        e1 = self._log_ell(p * N ** 3 * slack)
        e0 = e - e1
        if e0 < 0 or N * ell ** e0 < p * slack:
            return None
        verbose(f"KLPT: prime norm N = {N}, e0 = {e0}, e1 = {e1}", level=2)
        for _ in range(20):
            θ = self.represent_integer(N * ell ** e0)
            if θ is None:
                continue
            CD = self._ideal_mod_constraint(J, N, θ)
            if CD is None:
                continue
            ν = self._strong_approximation(N, *CD, e1)
            if ν is not None:
                return θ * ν
        return None

    # ------------------------------------------------------------------
    # Section 3.2: controlling the reduced norm
    # ------------------------------------------------------------------

    def _decompose(self, ω: Quaternion, x1: Quaternion, x2: Quaternion
                   ) -> tuple[Quaternion, Quaternion]:
        r"""
        Return `o_1, o_2 \in \mathcal{O}_0` with `\omega = g_1 o_1 + g_2
        o_2`, for `\omega` in the right ideal `g_1 \mathcal{O}_0 + g_2
        \mathcal{O}_0`.

        This is integer linear algebra in the coordinates of
        :meth:`coordinates`.

        Used by :meth:`complete_matrix`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: x1, x2 = K.Hp(15), 1 + ζ
            sage: ω = x1 * (2 - ξ) + x2 * (i + 3 * ζ)
            sage: o1, o2 = K._decompose(ω, x1, x2)
            sage: x1 * o1 + x2 * o2 == ω, o1 in K.O0, o2 in K.O0
            (True, True, True)
        """
        gens = [x * b for x in (x1, x2) for b in self._O0_basis]
        M = matrix(ZZ, [self.coordinates(x) for x in gens])
        H, U = M.echelon_form(transformation=True)
        r = H.rank()
        y = H[:r].solve_left(self.coordinates(ω))
        if any(c not in ZZ for c in y):
            raise ValueError("ω is not in the ideal")
        x = vector(ZZ, list(y) + [0] * (8 - r)) * U
        return self.from_coordinates(x[:4]), self.from_coordinates(x[4:])

    def complete_matrix(self, a: Quaternion, c: Quaternion,
                        e: Integer | None = None) -> Mat:
        r"""
        Return `φ = \begin{pmatrix} a & b \\ c & d \end{pmatrix} \in
        \mathrm{M}_2(\mathcal{O}_0)` with `\mathcal{N}(φ) = \ell^e`.

        This is Section 3.2 of [CDKLPT2025]_: KLPT gives `\omega` of norm
        `n(c) \ell^e` in the right ideal `n(c) \mathcal{O}_0 + a\bar c
        \mathcal{O}_0`; writing `\omega = n(c) o_1 + a \bar c o_2`, the matrix
        `\begin{pmatrix} a & o_1 \\ c & -o_2 \end{pmatrix}` works
        (Proposition 3.7 and Remark 3.8).

        INPUT:

        - ``a``, ``c`` -- non-zero elements of `\mathcal{O}_0` with coprime
          norms

        - ``e`` -- (default: :attr:`e_klpt`) the exponent

        OUTPUT: an immutable matrix

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: set_random_seed(0)
            sage: φ = K.complete_matrix(2 + ζ, 1 + i + ξ)
            sage: φ[0, 0] == 2 + ζ, φ[1, 0] == 1 + i + ξ
            (True, True)
            sage: KLPT2.reduced_norm(φ) == 2^K.e_klpt
            True
            sage: all(x in K.O0 for x in φ.list())
            True

        TESTS::

            sage: K.complete_matrix(1 + i, 1 - i)
            Traceback (most recent call last):
            ...
            ValueError: n(a) and n(c) must be coprime
        """
        e = self.e_klpt if e is None else ZZ(e)
        if a == 0 or c == 0 or a not in self.O0 or c not in self.O0:
            raise ValueError("a and c must be non-zero elements of O0")
        nc = ZZ(c.reduced_norm())
        if gcd(ZZ(a.reduced_norm()), nc) != 1:
            raise ValueError("n(a) and n(c) must be coprime")
        # The left ideal conjugate to the right ideal n(c) O0 + a cbar O0.
        I = self.O0.left_ideal([self.Hp(nc), c * a.conjugate()])
        assert I.norm() == nc
        ω = self.klpt(I, e).conjugate()
        o1, o2 = self._decompose(ω, self.Hp(nc), a * c.conjugate())
        φ = self.matrix(a, o1, c, -o2)
        assert self.reduced_norm(φ) == self.ell ** e
        return φ

    # ------------------------------------------------------------------
    # Section 3.3: reduction of the matrix λ
    # ------------------------------------------------------------------

    def _gram_matrix(self, λ: Mat) -> Matrix_integer_dense:
        r"""
        Return the integer matrix `Q` with `x^T Q x = 2 K(x)` for `x \in
        \ZZ^8`, the coordinates of `(a, c) \in \mathcal{O}_0^2` in the basis
        `(b_m, 0), (0, b_m)`, `b = (1, i, \zeta, \xi)`.

        `K` is the quadratic form `(a, c) \mapsto K((a, c))` of
        :meth:`top_left`, positive definite with determinant `(p/4)^4` by
        Proposition 3.10 (for `\det λ = 1`).

        Used by :meth:`short_first_columns`, :meth:`reduce`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: Q = K._gram_matrix(iko.I2)
            sage: (Q / 2).det() == (6143 / 4)^4
            True
        """
        zero = self.Hp(0)
        E = ([(b, zero) for b in self._O0_basis]
             + [(zero, b) for b in self._O0_basis])
        val = [self.top_left(a, c, λ) for a, c in E]
        Q = matrix(ZZ, 8, 8)
        for m in range(8):
            Q[m, m] = 2 * val[m]
            for n in range(m):
                a, c = E[m][0] + E[n][0], E[m][1] + E[n][1]
                Q[m, n] = Q[n, m] = self.top_left(a, c, λ) - val[m] - val[n]
        return Q

    def short_first_columns(self, λ: Mat, bound: Integer,
                            count: int = 50000
                            ) -> list[tuple[Quaternion, Quaternion, Integer]]:
        r"""
        Return all `(a, c, s')` with `(a, c) \in \mathcal{O}_0^2` up to sign
        and `s' = K((a, c)) \le` ``bound``, sorted by `s'`.

        At most ``count`` of them are returned.

        This uses lattice reduction and Fincke--Pohst enumeration (PARI's
        ``qfminim``) on the form of :meth:`_gram_matrix` (Section 3.3).

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: λ = iko.matrix(2, 1, 1, 1)
            sage: cols = K.short_first_columns(λ, 2)
            sage: [(s, KLPT2.top_left(a, c, λ)) for a, c, s in cols][:3]
            [(1, 1), (1, 1), (1, 1)]
        """
        U, Qr = self._reduced_form(λ)
        return list(self._short_vectors(U, Qr, bound, count))

    def _reduced_form(self, λ: Mat
                      ) -> tuple[Matrix_integer_dense, Matrix_integer_dense]:
        r"""
        Return `(U, Q_r)` with `Q_r = U^T Q U` the LLL reduction of the form
        `Q` of :meth:`_gram_matrix`.

        Used by :meth:`short_first_columns`, :meth:`_first_column_candidates`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: U, Qr = K._reduced_form(iko.I2)
            sage: Qr == U.transpose() * K._gram_matrix(iko.I2) * U
            True
        """
        Q = self._gram_matrix(λ)
        U = Q.LLL_gram()
        return U, U.transpose() * Q * U

    def _short_vectors(self, U: Matrix_integer_dense,
                       Qr: Matrix_integer_dense, bound: Integer,
                       count: int) -> Iterator[tuple]:
        r"""
        Iterate over the vectors `(a, c, s')` of :meth:`short_first_columns`
        for the reduced form `(U, Q_r)` of :meth:`_reduced_form`, by
        increasing `s'`.

        The elements `a, c` are only built when they are reached.

        Used by :meth:`short_first_columns`, :meth:`_first_column_candidates`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: U, Qr = K._reduced_form(iko.I2)
            sage: [s for a, c, s in K._short_vectors(U, Qr, 1, 100)]
            [1, 1, 1, 1]
        """
        for value, y in self._short_coordinates(Qr, bound, count):
            yield self._column(U, y) + (value,)

    @staticmethod
    def _short_coordinates(Qr: Matrix_integer_dense, bound: Integer,
                           count: int) -> list[tuple]:
        r"""
        Return the pairs `(s', y)` with `y^T Q_r y = 2s' \le 2` ``bound``, up
        to sign, sorted by `s'` (at most ``count`` of them).

        Used by :meth:`_short_vectors`, :meth:`KLPT2Unified.first_columns`.

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: U, Qr = K._reduced_form(K.iko.I2)
            sage: [s for s, y in KLPT2._short_coordinates(Qr, 1, 100)]
            [1, 1, 1, 1]
        """
        # flag 2: the robust variant, needed for the large entries of Qr
        _, _, vecs = pari(Qr).qfminim(2 * bound, count, 2)
        ys = [(ZZ(y * Qr * y) // 2, y) for y in matrix(ZZ, vecs).columns()]
        ys.sort(key=lambda t: t[0])
        return ys

    def _column(self, U: Matrix_integer_dense, y: Vector_integer_dense
                ) -> tuple[Quaternion, Quaternion]:
        r"""
        Return the first column `(a, c)` with coordinates `Uy`.

        Used by :meth:`_short_vectors`, :meth:`KLPT2Unified.first_columns`.

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: U, Qr = K._reduced_form(K.iko.I2)
            sage: a, c = K._column(U, U.inverse() * vector([1] + [0] * 7))
            sage: a, c
            (1, 0)
        """
        x = U * y
        return self.from_coordinates(x[:4]), self.from_coordinates(x[4:])

    def _first_column_candidates(self, λ: Mat
                                 ) -> Iterator[tuple]:
        r"""
        Iterate over candidates `(a, c, K((a, c)))` for the first column in
        :meth:`reduce`, roughly by increasing `K((a, c))`.

        First come the vectors of :meth:`short_first_columns` for bounds `2,
        4, 8, \ldots, 2R` with `R =` :meth:`s_bound`; increasing the bound
        gradually matters for skewed forms (e.g., for `λ` close to the
        identity), which have too many short vectors to list at once. The
        bounds below the minimum of `K`, which give no vectors, are skipped,
        and the LLL reduction of the form is computed only once. Then
        come the combinations with coefficients in `\{-1, 0, 1\}` of an
        LLL-reduced basis; they help for forms such as `λ = \begin{pmatrix} s
        & s - 1 - \zeta \\ s - 1 - \bar\zeta & s \end{pmatrix}`, whose
        short vectors all have even `K`.

        Used by :meth:`reduce`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: it = K._first_column_candidates(iko.I2)
            sage: [s for a, c, s in [next(it) for _ in range(6)]]
            [1, 1, 1, 1, 2, 2]
        """
        R = self.s_bound(self.determinant(λ))
        U, Qr = self._reduced_form(λ)
        # The bounds below the minimum of K give no vectors: start one step
        # below the power of 2 above it (PARI returns the minimum of Qr = 2K
        # as a real number, hence the extra step).
        minimum = _RR(pari(Qr).qfminim(None, 0, 2)[1]) / 2
        bound = ZZ(2)
        if minimum > 2:
            bound = max(bound, ZZ(2) ** (ZZ(minimum.log2().floor()) - 1))
        while bound <= 2 * R:
            yield from self._short_vectors(U, Qr, bound, 5000)
            bound *= 2
        combos = []
        for y in product((-1, 0, 1), repeat=8):
            if next((x for x in y if x), 0) <= 0:
                continue
            y = vector(ZZ, y)
            combos.append((ZZ(y * Qr * y) // 2, y))
        combos.sort(key=lambda t: t[0])
        for value, y in combos:
            x = U * y
            yield (self.from_coordinates(x[:4]), self.from_coordinates(x[4:]),
                   value)

    def s_bound(self, det: Integer = 1) -> Integer:
        r"""
        Return the default bound `R` on the top left entry `s` of a reduced
        matrix obtained from a matrix of determinant ``det``.

        It is `4 \sqrt{p\,\det} (\ln p)^{1/4}`, a factor of `4` above the
        value of Section 3.3 of [CDKLPT2025]_ (where `\det = 1`). The
        quadratic form `K` of :meth:`top_left` has determinant `(p \det/4)^4`.

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: K.s_bound(), K.s_bound(4)
            (539, 1078)
        """
        x = _RR(self.p) * det
        return ZZ((4 * x.sqrt() * _RR(self.p).log() ** (_RR(1) / 4)).ceil())

    def _size_reduction(self, λ: Mat
                        ) -> Mat | None:
        r"""
        Return `φ = \begin{pmatrix} 1 & \alpha \\ 0 & 1 \end{pmatrix}` such
        that `φ^* λ φ` satisfies the size and divisibility conditions of
        Definition 3.11, or ``None``.

        With `λ = \begin{pmatrix} s & r \\ \bar r & t \end{pmatrix}`, the
        upper right entry of `φ^* λ φ` is `r + \alpha s`: `\alpha` rounds the
        coordinates of `r` modulo `s`, up to a small shift chosen so that the
        new bottom right entry `t'` is prime to `\ell s`.

        For odd `\ell`, the shift also makes `t' n(r') \equiv 2 \pmod 4`.
        Otherwise the equation of Theorem 3.12 can have no solution of the
        shape used there: if `4 \mid t' n(r')` and `\ell^e s \equiv 3
        \pmod 4`, it forces `n(a) \equiv 3 \pmod 4`. For `\ell = 2` there
        is no such obstruction (Remark 3.13).

        Used by :meth:`reduce`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: r = 100 + 51 * i + 77 * ζ - 30 * ξ
            sage: λ = iko.matrix(13, r, r.conjugate(), 10^6)
            sage: φ = K._size_reduction(λ)
            sage: λ_red = IKO.CT(φ) * λ * φ
            sage: λ_red[0, 0], K.coordinates(λ_red[0, 1])
            (13, (-4, -1, 12, -4))
            sage: ZZ(λ_red[1, 1]) % 26 != 0
            True
        """
        s, r, _, t = λ.list()
        s = ZZ(s)
        det = self.determinant(λ)
        x = self.coordinates(r)
        y = [-((2 * ZZ(xi) + s) // (2 * s)) for xi in x]
        shifts = sorted(product((0, 1, -1), repeat=4),
                        key=lambda d: d.count(0), reverse=True)
        for d in shifts:
            α = self.from_coordinates([yi + di for yi, di in zip(y, d)])
            φ = self.matrix(1, α, 0, 1)
            t2 = ZZ((IKO.CT(φ) * λ * φ)[1, 1])
            if (t2 % self.ell and t2 % s
                    and (self.ell == 2 or t2 * (s * t2 - det) % 4 == 2)):
                return φ
        return None

    def is_reduced(self, λ: Mat,
                   s_bound: Integer | None = None) -> bool:
        r"""
        Return whether ``λ`` is `\ell`-reduced (Definition 3.11).

        That is, `λ = \begin{pmatrix} s & r \\ \bar r & t \end{pmatrix}` is
        Hermitian with `\det λ` a power of `\ell`, `s \le` ``s_bound`` a prime
        not dividing `2 \ell t`, and `n(r) \le s^2 p` not divisible by
        `\ell`.

        INPUT:

        - ``λ`` -- a matrix in `\mathrm{M}_2(\mathcal{O}_0)`

        - ``s_bound`` -- (default: :meth:`s_bound`) the bound on `s`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: K.is_reduced(iko.I2)
            False
            sage: set_random_seed(0)
            sage: λ, φ = K.reduce(K.random_polarisation())
            sage: K.is_reduced(λ)
            True
        """
        if not self.is_hermitian(λ):
            return False
        s_bound = self.s_bound() if s_bound is None else s_bound
        s, r, _, t = λ.list()
        s, t, nr = ZZ(s), ZZ(t), ZZ(r.reduced_norm())
        det = s * t - nr
        return (det.is_power_of(self.ell) and s <= s_bound and s.is_prime()
                and (2 * self.ell * t) % s != 0 and nr <= s * s * self.p
                and nr % self.ell != 0)

    def reduce(self, λ: Mat, e: Integer | None = None
               ) -> tuple[Mat, Mat]:
        r"""
        Return `(λ', φ)` with `λ' = φ^* λ φ` an `\ell`-reduced matrix and
        `\mathcal{N}(φ) = \ell^e`.

        These are steps 2--4 of Algorithm 1 of [CDKLPT2025]_: a short first
        column `(a, c)` of `φ` makes the top left entry `s'` a small prime
        (:meth:`short_first_columns`), :meth:`complete_matrix` controls
        `\mathcal{N}(φ)`, and a transformation `\begin{pmatrix} 1 & \alpha \\
        0 & 1 \end{pmatrix}` reduces the other entries.

        INPUT:

        - ``λ`` -- a positive definite Hermitian matrix in
          `\mathrm{M}_2(\mathcal{O}_0)`, e.g., a principal polarisation

        - ``e`` -- (default: :attr:`e_klpt`) the exponent

        OUTPUT: a pair of immutable matrices

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: set_random_seed(0)
            sage: λ = K.random_polarisation()
            sage: λ_red, φ = K.reduce(λ)
            sage: λ_red == IKO.CT(φ) * λ * φ, K.is_reduced(λ_red)
            (True, True)
            sage: KLPT2.determinant(λ_red) == 2^K.e_klpt
            True
        """
        if not self.is_hermitian(λ):
            raise ValueError("λ must be a positive definite Hermitian matrix")
        e = self.e_klpt if e is None else ZZ(e)
        tried = set()
        for a, c, s in self._first_column_candidates(λ):
            if (a, c) in tried:
                continue
            tried.add((a, c))
            if (a == 0 or c == 0 or s in (2, self.ell, self.p)
                    or not s.is_prime()
                    or gcd(ZZ(a.reduced_norm()), ZZ(c.reduced_norm())) != 1):
                continue
            try:
                φ = self.complete_matrix(a, c, e)
            except RuntimeError:
                continue
            λ_c = IKO.CT(φ) * λ * φ
            φ_α = self._size_reduction(λ_c)
            if φ_α is None:
                continue
            φ = φ * φ_α
            φ.set_immutable()
            λ_red = IKO.CT(φ) * λ * φ
            λ_red.set_immutable()
            return λ_red, φ
        raise RuntimeError("no suitable first column found")

    # ------------------------------------------------------------------
    # Section 3.4: controlling the top left entry
    # ------------------------------------------------------------------

    def _lift_range(self, s: Integer) -> Integer:
        r"""
        Return the range `[0, \kappa s)` from which :meth:`top_left_power`
        draws the lifts `c_1, c_2` of points modulo `s`.

        The conic modulo `s` has only about `s` points, too few when `s` is
        small; then `\kappa > 1` gives about `2^{14}` candidates.

        Used by :meth:`top_exponent`, :meth:`top_left_power`.

        EXAMPLES::

            sage: K = KLPT2(IKO(6143))
            sage: K._lift_range(53), K._lift_range(2^20 + 7)
            (954, 1048583)
        """
        κ = max(ZZ(1), ZZ((_RR(2) ** 14 / s).sqrt().ceil()))
        return κ * s

    def top_exponent(self, λ: Mat) -> Integer:
        r"""
        Return an exponent `e` for which :meth:`top_left_power` succeeds on
        the reduced matrix ``λ``.

        The proof of Theorem 3.12 needs `\ell^e > t\, n(c)` for `c = c_1 \bar
        r j + c_2 \bar r k` with `0 \le c_1, c_2 < L`, where `L =`
        :meth:`_lift_range` `(s)` (`L = s` in [CDKLPT2025]_), i.e., `\ell^e >
        2 p L^2 t\, n(r)`; a margin of `2^4` is added.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: set_random_seed(0)
            sage: λ, _ = K.reduce(K.random_polarisation())
            sage: s, r, _, t = λ.list()
            sage: L = K._lift_range(ZZ(s))
            sage: e = K.top_exponent(λ)
            sage: bound = 2^4 * 2 * 6143 * L^2 * t * r.reduced_norm()
            sage: 2^(e - 1) < bound <= 2^e
            True
        """
        s, r, _, t = λ.list()
        L = self._lift_range(ZZ(s))
        bound = (2 * self.p * L ** 2 * ZZ(t) * ZZ(r.reduced_norm())
                 * ZZ(2) ** self._TOP_MARGIN)
        return self._log_ell(bound)

    def top_left_power(self, λ: Mat, e: Integer | None = None,
                       tries: int = 100000) -> tuple[Quaternion, Quaternion]:
        r"""
        Return `(a, c) \in \mathcal{O}_0^2` with coprime norms and `s\,n(a) +
        t\,n(c) + \mathrm{tr}(\bar c \bar r a) = \ell^e`, for an
        `\ell`-reduced matrix `λ = \begin{pmatrix} s & r \\ \bar r & t
        \end{pmatrix}`.

        This is Theorem 3.12 of [CDKLPT2025]_: with `a = a_1 + a_2 i` and `c =
        c_1 \bar r j + c_2 \bar r k` the trace term vanishes; `(c_1, c_2)` is
        a random point on the conic `t\,n(c) \equiv \ell^e \pmod s`, lifted
        at random to `[0, L)` with `L =` :meth:`_lift_range` `(s)`, and `n(a)
        = (\ell^e - t\,n(c))/s` is solved by Cornacchia's algorithm when this
        is easy.

        INPUT:

        - ``λ`` -- an `\ell`-reduced matrix

        - ``e`` -- (default: :meth:`top_exponent`) the exponent

        - ``tries`` -- (default: 100000) the number of points on the conic to
          try

        OUTPUT: a pair of elements of `\mathcal{O}_0`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: set_random_seed(0)
            sage: λ, _ = K.reduce(K.random_polarisation())
            sage: e = K.top_exponent(λ)
            sage: a, c = K.top_left_power(λ)
            sage: KLPT2.top_left(a, c, λ) == 2^e
            True
            sage: gcd(a.reduced_norm(), c.reduced_norm())
            1

        TESTS::

            sage: K.top_left_power(λ, 10)
            Traceback (most recent call last):
            ...
            RuntimeError: no solution of the top left equation found
        """
        s, r, _, t = λ.list()
        s, t = ZZ(s), ZZ(t)
        e = self.top_exponent(λ) if e is None else ZZ(e)
        ell, p = self.ell, self.p
        target = ell ** e
        nr = ZZ(r.reduced_norm())
        F = GF(s)
        rhs = F(target) / F(t * p * nr)      # c1^2 + c2^2 mod s
        rj, rk = r.conjugate() * self.j, r.conjugate() * self.k
        lifts = self._lift_range(s) // s
        for _ in range(tries):
            c2 = F.random_element()
            roots = _sqrt_pair(rhs - c2 ** 2)
            if roots is None:
                continue
            for c1 in roots:
                c1z = ZZ(c1) + s * randint(0, lifts - 1)
                c2z = ZZ(c2) + s * randint(0, lifts - 1)
                if (c1z ** 2 + c2z ** 2) % ell == 0:
                    continue
                c = c1z * rj + c2z * rk
                nc = ZZ(c.reduced_norm())
                rest = target - t * nc
                if rest <= 0:
                    continue
                assert rest % s == 0
                na = rest // s
                if gcd(na, nc) != 1:
                    continue
                xy = _two_squares(na)
                if xy is None:
                    continue
                a = xy[0] + xy[1] * self.i
                assert self.top_left(a, c, λ) == target
                return a, c
        raise RuntimeError("no solution of the top left equation found")

    # ------------------------------------------------------------------
    # Algorithm 1
    # ------------------------------------------------------------------

    def choose_polarisation(self, λ: Mat, e_top: Integer | None = None,
                            reduced: bool = False) -> tuple[Mat, Mat]:
        r"""
        Return `(λ', φ)` with `λ' = φ^* λ φ` having top left entry
        `\ell^{e_\mathrm{top}}` and `\mathcal{N}(φ) = \ell^{2 e_0}`.

        These are steps 2--7 of Algorithm 1 of [CDKLPT2025]_ (:meth:`reduce`,
        then :meth:`top_left_power` and :meth:`complete_matrix`), with `e_0 =`
        :attr:`e_klpt`.

        INPUT:

        - ``λ`` -- a positive definite Hermitian matrix in
          `\mathrm{M}_2(\mathcal{O}_0)`

        - ``e_top`` -- (default: :meth:`top_exponent` of the reduced matrix)
          the exponent of the top left entry

        - ``reduced`` -- boolean (default: ``False``); if ``True``, ``λ`` must
          already be `\ell`-reduced, the reduction step is skipped and
          `\mathcal{N}(φ) = \ell^{e_0}`

        OUTPUT: a pair of immutable matrices

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: set_random_seed(0)
            sage: λ = K.random_polarisation()
            sage: λ_top, φ = K.choose_polarisation(λ, 200)
            sage: λ_top == IKO.CT(φ) * λ * φ, λ_top[0, 0] == 2^200
            (True, True)
            sage: KLPT2.reduced_norm(φ) == 2^(2 * K.e_klpt)
            True
        """
        if reduced:
            λ_red, φ = λ, self.iko.I2
        else:
            λ_red, φ = self.reduce(λ)
        e_top = self.top_exponent(λ_red) if e_top is None else ZZ(e_top)
        a, c = self.top_left_power(λ_red, e_top)
        φ = φ * self.complete_matrix(a, c)
        φ.set_immutable()
        λ_top = IKO.CT(φ) * λ * φ
        λ_top.set_immutable()
        return λ_top, φ

    def connecting_matrix(self, λ: Mat, μ: Mat, reduced: bool = False
                          ) -> tuple[Mat, Integer]:
        r"""
        Return `(\gamma, N)` with `\gamma \in \mathrm{M}_2(\mathcal{O}_0)`,
        `N` a power of `\ell` and `\gamma^* μ \gamma = N λ`.

        This is Algorithm 1 of [CDKLPT2025]_ (Theorem 3.1). For principal
        polarisations `λ, μ`, `\gamma` is a polarised isogeny
        `(\mathcal{A}_0, λ) \to (\mathcal{A}_0, μ)` of reduced degree `N`.
        With `φ_1, φ_2` from :meth:`choose_polarisation`, `φ_1^* λ φ_1 =
        \begin{pmatrix} D & r_1 \\ \bar r_1 & t_1 \end{pmatrix}` and `φ_2^* μ
        φ_2 = \begin{pmatrix} D & r_2 \\ \bar r_2 & t_2 \end{pmatrix}`, the
        matrix `\tau = \begin{pmatrix} D & r_1 - r_2 \\ 0 & D \end{pmatrix}`
        satisfies `\tau^* (φ_2^* μ φ_2) \tau = D^2 φ_1^* λ φ_1` (Lemma 3.2),
        and `\gamma = φ_2 \tau \mathcal{N}(φ_1) φ_1^{-1}` (Lemma 3.3), so `N =
        D^2 \mathcal{N}(φ_1)^2`.

        INPUT:

        - ``λ``, ``μ`` -- positive definite Hermitian matrices in
          `\mathrm{M}_2(\mathcal{O}_0)` with the same determinant, e.g.,
          principal polarisations

        - ``reduced`` -- boolean (default: ``False``); whether ``λ`` and
          ``μ`` are already `\ell`-reduced (see :meth:`choose_polarisation`)

        OUTPUT: a pair ``(γ, N)``

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: set_random_seed(0)
            sage: λ, μ = K.random_polarisation(), K.random_polarisation()
            sage: γ, N = K.connecting_matrix(λ, μ)
            sage: IKO.CT(γ) * μ * γ == N * λ, N.is_power_of(2)
            (True, True)
            sage: all(x in K.O0 for x in γ.list())
            True

        A connecting matrix to the product polarisation::

            sage: γ, N = K.connecting_matrix(λ, iko.I2)
            sage: IKO.CT(γ) * γ == N * λ
            True

        TESTS::

            sage: K.connecting_matrix(λ, iko.matrix(1, 0, 0, 2))
            Traceback (most recent call last):
            ...
            ValueError: λ and μ must have the same determinant
        """
        for ν in (λ, μ):
            if not self.is_hermitian(ν):
                raise ValueError("λ and μ must be positive definite "
                                 "Hermitian matrices")
        if self.determinant(λ) != self.determinant(μ):
            raise ValueError("λ and μ must have the same determinant")
        if reduced:
            pairs = [(λ, self.iko.I2), (μ, self.iko.I2)]
        else:
            pairs = [self.reduce(λ), self.reduce(μ)]
        # Lemma 3.2 needs the same top left entry on both sides.
        e_top = max(self.top_exponent(ν) for ν, _ in pairs)
        tops = []
        φs = []
        for (ν_red, φ_red), ν in zip(pairs, (λ, μ)):
            _, φ = self.choose_polarisation(ν_red, e_top, reduced=True)
            φ = φ_red * φ
            tops.append(IKO.CT(φ) * ν * φ)
            φs.append(φ)
        λ_top, μ_top = tops
        φ1, φ2 = φs
        D = λ_top[0, 0]
        assert D == μ_top[0, 0] == self.ell ** e_top
        τ = self.matrix(D, λ_top[0, 1] - μ_top[0, 1], 0, D)
        γ = φ2 * τ * self.adjugate(φ1)
        γ.set_immutable()
        N = ZZ(D) ** 2 * self.reduced_norm(φ1) ** 2
        assert IKO.CT(γ) * μ * γ == N * λ
        return γ, N

    # ------------------------------------------------------------------
    # Random input
    # ------------------------------------------------------------------

    def random_polarisation(self, bits: Integer | None = None
                            ) -> Mat:
        r"""
        Return a random principal polarisation on `\mathcal{A}_0`.

        This is :meth:`IKO.random_polarisation`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = KLPT2(iko)
            sage: set_random_seed(0)
            sage: λ = K.random_polarisation()
            sage: λ[0, 0], λ[1, 1]
            (47347019, 38269891)
            sage: iko.is_polarisation(λ)
            True
        """
        return self.iko.random_polarisation(bits)
