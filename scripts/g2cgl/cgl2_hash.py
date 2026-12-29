r"""
Genus-2 Charles--Goren--Lauter hash functions

This module implements two hash functions built on walks in the `(2,2)`-isogeny
graph of superspecial principally polarised abelian surfaces over `\GF{p^2}`:

- :class:`G2CGLHash`, the genus-2 analogue of the Charles--Goren--Lauter hash
  proposed by Takashima [Tak2018]_: each step is one of the `14` neighbours
  other than the dual of the previous step, chosen by a base-`14` digit;
- :class:`CDSHash`, the repaired version of Castryck, Decru and Smith
  [CDS2020]_: each step must be a *good extension* of the previous one, i.e.
  the walk composes to a `(2^n, 2^n)`-isogeny. This leaves `8` choices, chosen
  by a base-`8` digit.

Both are instances of :class:`GenusTwoCGLHash`. A walk starts at a surface
`\mathcal{A}_0` together with a `(2,2)`-kernel `D_0` of `\mathcal{A}_0`, which
is treated as the kernel of the dual of a previous step, as in [CDS2020]_,
Section 7; the digits of the message then choose the steps. The output is an
isomorphism invariant of the last surface (see
:meth:`GenusTwoCGLHash.digest`).

.. RUBRIC:: Good, bad and dual steps

Let `\varphi: \mathcal{A} \to \mathcal{A}'` be a `(2,2)`-isogeny. The kernel
of its dual is `D = \varphi(\mathcal{A}[2])`. A `(2,2)`-subgroup `H` of
`\mathcal{A}'[2]` is

- the *dual* step if `H = D` (then `\hat\varphi` backtracks);
- a *bad* step if `H \cap D` has order `2`; then the kernel of the composite
  is isomorphic to `\ZZ/4 \times \ZZ/2 \times \ZZ/2`;
- a *good* step if `H \cap D = 0`; then the composite is a
  `(4, 4)`-isogeny.

Of the `15` subgroups, `1` is dual, `6` are bad and `8` are good. Flynn and Ti
[FT2019]_ observed that a `(4, 2, 2)`-isogeny factors in three ways as two
`(2,2)`-isogenies, which gives collisions of :class:`G2CGLHash`; see the
module ``cgl2_attacks``. :class:`CDSHash` forbids bad steps.

.. RUBRIC:: Conventions

The neighbours of a surface are listed in the order of its
``max_iso_22_subgroup_gens()``, which only depends on the model of the
surface. The `i`-th allowed neighbour is the `i`-th of those that are allowed.
Thus the digests do not agree with the ones of [CDS2020]_, whose ordering
comes from Magma's factorisation.

A message is a non-negative integer `m` or a sequence of digits. An integer
is turned into digits by :meth:`GenusTwoCGLHash.digits`, least significant
first; :class:`CDSHash` first multiplies it by `8^{10}`, i.e. pads it with
ten zero digits, as in [CDS2020]_.

When a walk reaches a product of elliptic curves, the hash raises a
``ValueError``, as in [CDS2020]_: this happens with probability `O(1/p)` per
step.

EXAMPLES::

    sage: H = CDSHash.castryck_decru_smith(419)
    sage: H
    CDS hash over Finite Field in ω of size 419^2
    sage: d = H(2026)
    sage: len(d)
    4

The digest only depends on the isomorphism class of the last surface::

    sage: A = H.walk(H.digits(2026))[-1].codomain()
    sage: d == GenusTwoCGLHash.digest(A)
    True

REFERENCES:

- [Tak2018]_ K. Takashima, *Efficient algorithms for isogeny sequences and
  their cryptographic applications*. In Mathematical Modelling for
  Next-Generation Cryptography, Springer, 2018, 97--114.
- [CDS2020]_ W. Castryck, T. Decru and B. Smith, *Hash functions from
  superspecial genus-2 curves using Richelot isogenies*. J. Math. Cryptol. 14
  (2020), 268--292. https://ia.cr/2019/296
- [FT2019]_ E. V. Flynn and Y. B. Ti, *Genus two isogeny cryptography*. In
  PQCrypto 2019, LNCS 11505, 286--306. https://ia.cr/2019/177

AUTHORS:

- Jamie Low Jiaqi (2026): initial version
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

from collections.abc import Iterable
from typing import TypeAlias

from sage.arith.misc import is_prime
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer import Integer
from sage.rings.polynomial.polynomial_element import Polynomial
from sage.rings.polynomial.polynomial_ring import polygen
from sage.structure.sage_object import SageObject

from abelian_surface.abelian_surface import (
    AbelianSurface, AbelianSurfaceHom, EllipticProduct,
    HyperellipticJacobian_g2_generic, Int, KernelGens, SurfacePoint)

#: the three non-zero points of a `(2,2)`-subgroup
Subgroup22: TypeAlias = tuple[SurfacePoint, SurfacePoint, SurfacePoint]
#: an isomorphism invariant of a surface, see :meth:`GenusTwoCGLHash.digest`
Digest: TypeAlias = tuple


class GenusTwoCGLHash(SageObject):
    r"""
    Base class for hash functions from non-backtracking walks in the
    `(2,2)`-isogeny graph of superspecial abelian surfaces.

    A subclass sets the attributes ``_radix`` (the number of allowed steps)
    and ``_name``, and implements :meth:`allowed`.

    INPUT:

    - ``A`` -- a superspecial :class:`AbelianSurface` over `\GF{p^2}` whose
      `2`-torsion is rational; the start of the walks

    - ``D`` -- a `(2,2)`-kernel of ``A``, given by two points of order `2` or
      two polynomials `g_1, g_2` of a quadratic splitting; it is treated as
      the kernel of the dual of a step leading to ``A``, so the first step of
      a walk must not be ``D`` (and, for :class:`CDSHash`, must meet it
      trivially)

    - ``padding`` -- integer (default: ``0``); the number of zero digits
      prepended to the digits of an integer message

    EXAMPLES::

        sage: F.<ω> = GF(419^2)
        sage: x = polygen(F)
        sage: J = HyperellipticJacobian_g2_generic(x^5 + 1)
        sage: H = G2CGLHash(J, J.max_iso_22_subgroup_gens()[0])
        sage: H.start().is_superspecial()
        True

    TESTS::

        sage: GenusTwoCGLHash(J, J.max_iso_22_subgroup_gens()[0])
        Traceback (most recent call last):
        ...
        NotImplementedError: use G2CGLHash or CDSHash
    """

    _radix: Integer = None
    _name: str = None

    def __init__(self, A: AbelianSurface, D: KernelGens,
                 padding: Int = 0):
        r"""
        Initialise ``self``.

        See :class:`GenusTwoCGLHash` for the input.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: H.base_ring()
            Finite Field in ω of size 419^2
        """
        if self._radix is None:
            raise NotImplementedError("use G2CGLHash or CDSHash")
        self._A: AbelianSurface = A
        D = tuple(A(P, 0) if isinstance(P, Polynomial) else P for P in D)
        self._D: Subgroup22 = self.subgroup(D)
        self._padding: Integer = Integer(padding)

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: G2CGLHash.takashima(419)
            G2CGL hash over Finite Field in ω of size 419^2
        """
        return f"{self._name} hash over {self.base_ring()}"

    def base_ring(self) -> FiniteField:
        r"""
        Return the field `\GF{p^2}` of the surfaces of ``self``.

        EXAMPLES::

            sage: G2CGLHash.takashima(419).base_ring().cardinality()
            175561
        """
        return self._A.base_ring()

    def radix(self) -> Integer:
        r"""
        Return the number of allowed steps from each vertex, i.e. the base of
        the digits of a message.

        EXAMPLES::

            sage: G2CGLHash.takashima(419).radix()
            14
            sage: CDSHash.castryck_decru_smith(419).radix()
            8
        """
        return self._radix

    def start(self) -> AbelianSurface:
        r"""
        Return the surface `\mathcal{A}_0` at which the walks start.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: H.start().curve()
            Hyperelliptic Curve over Finite Field in ω of size 419^2 defined
            by y^2 = x^5 + 207*x^4 + 212*x^2 + 418*x
        """
        return self._A

    def start_dual_kernel(self) -> Subgroup22:
        r"""
        Return the kernel `D_0` that is treated as the kernel of the dual of a
        step leading to :meth:`start`, as its three non-zero points.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: D = H.start_dual_kernel()
            sage: all(2 * P == H.start()() for P in D)
            True
        """
        return self._D

    def digits(self, m: Int) -> list[Integer]:
        r"""
        Return the digits of the message ``m`` in base :meth:`radix`, least
        significant first, after the padding.

        INPUT:

        - ``m`` -- non-negative integer

        OUTPUT: a list of integers in `[0, r)`, where `r` is :meth:`radix`

        EXAMPLES::

            sage: G2CGLHash.takashima(419).digits(2026)
            [10, 4, 10]
            sage: CDSHash.castryck_decru_smith(419).digits(9)
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]

        TESTS::

            sage: G2CGLHash.takashima(419).digits(0)
            []
        """
        m = Integer(m)
        if m < 0:
            raise ValueError("the message must be non-negative")
        return [Integer(0)] * self._padding + m.digits(self._radix)

    @staticmethod
    def subgroup(K: KernelGens) -> Subgroup22:
        r"""
        Return the three non-zero points of the `(2,2)`-subgroup generated by
        ``K``.

        INPUT:

        - ``K`` -- a pair of points of order `2`

        OUTPUT: a triple of points

        EXAMPLES::

            sage: F.<ω> = GF(419^2)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 + 1)
            sage: P, Q, R = GenusTwoCGLHash.subgroup(
            ....:     J.max_iso_22_subgroup_gens()[0])
            sage: P + Q == R
            True
        """
        P, Q = K[:2]
        return (P, Q, P + Q)

    @staticmethod
    def intersection_order(S: Subgroup22, D: Subgroup22) -> Integer:
        r"""
        Return the number of non-zero points that two `(2,2)`-subgroups have
        in common.

        This is `3` for the dual step, `1` for a bad step and `0` for a good
        step (see the module documentation).

        INPUT:

        - ``S``, ``D`` -- triples of points, as returned by :meth:`subgroup`

        OUTPUT: ``0``, ``1`` or ``3``

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: A, D = H.start(), H.start_dual_kernel()
            sage: sorted(GenusTwoCGLHash.intersection_order(
            ....:     GenusTwoCGLHash.subgroup(K), D)
            ....:     for K in A.max_iso_22_subgroup_gens())
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 3]
        """
        return Integer(len([P for P in S if P in D]))

    @staticmethod
    def dual_kernel(φ: AbelianSurfaceHom) -> Subgroup22:
        r"""
        Return the kernel `\varphi(\mathcal{A}[2])` of the dual of the
        `(2,2)`-isogeny `\varphi`, as its three non-zero points.

        Only two points of order `2` are mapped: a point `T_1` outside the
        kernel of `\varphi` and a point `T_2` outside the subgroup generated
        by the kernel and `T_1`.

        INPUT:

        - ``φ`` -- a `(2,2)`-isogeny whose domain has rational `2`-torsion

        OUTPUT: a triple of points of the codomain

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: A = H.start()
            sage: φ = A.isogeny22(H.allowed(A, H.start_dual_kernel())[0])
            sage: D = GenusTwoCGLHash.dual_kernel(φ)
            sage: φdual = φ.dual()
            sage: all(φdual(P) == A() for P in D)
            True
        """
        A = φ.domain()
        K = [P for P in A.points_of_order_2() if φ(P) == φ.codomain()()]
        K = set(K) | {A()}
        T = [P for P in A.points_of_order_2() if P not in K]
        T1 = T[0]
        T2 = next(P for P in T if P not in {T1 + Q for Q in K})
        P1, P2 = φ(T1), φ(T2)
        return (P1, P2, P1 + P2)

    @staticmethod
    def digest(A: AbelianSurface) -> Digest:
        r"""
        Return an invariant of the isomorphism class of ``A`` over the
        algebraic closure.

        For a Jacobian with Igusa--Clebsch invariants `(I_2, I_4, I_6,
        I_{10})`, which are weighted of weights `(1, 2, 3, 5)`, this is a
        tuple of weight-`0` quotients determining the weighted projective
        point:

        - `(I_4/I_2^2, I_6/I_2^3, I_{10}/I_2^5)` if `I_2 \neq 0`;
        - `(0, I_6^2/I_4^3, I_{10}^2/I_4^5, I_6 I_{10}/I_4^4)` if `I_2 = 0
          \neq I_4`;
        - `(0, 0, I_{10}^3/I_6^5)` if `I_2 = I_4 = 0 \neq I_6`;
        - `(0, 0, 0)` otherwise.

        Unlike Kohel's absolute invariants (``A.invariants()``), these do not
        all vanish when `I_4 = 0`. A tag in front tells the four cases apart.
        For a product of elliptic curves, it is ``('product', j1, j2)`` with
        the `j`-invariants sorted.

        INPUT:

        - ``A`` -- a :class:`AbelianSurface`

        OUTPUT: a tuple

        EXAMPLES::

            sage: F.<ω> = GF(419^2)
            sage: x = polygen(F)
            sage: f = x^6 + 3*x^5 + 7*x + ω
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: J2 = HyperellipticJacobian_g2_generic(f(2*x + 1) * 5)
            sage: GenusTwoCGLHash.digest(J) == GenusTwoCGLHash.digest(J2)
            True
            sage: GenusTwoCGLHash.digest(J)[0]
            1

        The curve `y^2 = x^5 + 1` has `I_2 = I_4 = I_6 = 0`::

            sage: J = HyperellipticJacobian_g2_generic(x^5 + 1)
            sage: GenusTwoCGLHash.digest(J)
            (4,)

        A product::

            sage: E = EllipticCurve(F, [1, 0])
            sage: GenusTwoCGLHash.digest(EllipticProduct(E, E))
            ('product', 52, 52)
        """
        if isinstance(A, EllipticProduct):
            return ('product',) + tuple(sorted(
                E.j_invariant() for E in A.cartesian_factors()))
        I2, I4, I6, I10 = A.curve().igusa_clebsch_invariants()
        if I2:
            return (Integer(1), I4 / I2 ** 2, I6 / I2 ** 3, I10 / I2 ** 5)
        if I4:
            return (Integer(2), I6 ** 2 / I4 ** 3, I10 ** 2 / I4 ** 5,
                    I6 * I10 / I4 ** 4)
        if I6:
            return (Integer(3), I10 ** 3 / I6 ** 5)
        return (Integer(4),)

    def allowed(self, A: AbelianSurface, D: Subgroup22) -> list[KernelGens]:
        r"""
        Return the allowed next steps from ``A``, after a step whose dual has
        kernel ``D``.

        The steps are the entries of ``A.max_iso_22_subgroup_gens()`` that are
        allowed, in that order. Subclasses implement this.

        INPUT:

        - ``A`` -- a :class:`AbelianSurface`

        - ``D`` -- the kernel of the dual of the previous step, see
          :meth:`dual_kernel`

        OUTPUT: a list of :meth:`radix` kernels

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: len(H.allowed(H.start(), H.start_dual_kernel()))
            14
        """
        raise NotImplementedError

    def step(self, A: AbelianSurface, D: Subgroup22, digit: Int
             ) -> tuple[AbelianSurfaceHom, Subgroup22]:
        r"""
        Return the step from ``A`` chosen by ``digit`` and the kernel of its
        dual.

        INPUT:

        - ``A`` -- a :class:`AbelianSurface`

        - ``D`` -- the kernel of the dual of the previous step

        - ``digit`` -- integer in `[0, r)`, where `r` is :meth:`radix`

        OUTPUT: a pair ``(φ, Dʼ)`` of a `(2,2)`-isogeny from ``A`` and the
        kernel of its dual

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: φ, D = H.step(H.start(), H.start_dual_kernel(), 3)
            sage: φ.domain() is H.start(), φ.reduced_degree()
            (True, 2)

        TESTS::

            sage: H.step(H.start(), H.start_dual_kernel(), 8)
            Traceback (most recent call last):
            ...
            ValueError: the digit must be in [0, 8)
        """
        if not 0 <= digit < self._radix:
            raise ValueError(f"the digit must be in [0, {self._radix})")
        K = self.allowed(A, D)[digit]
        φ = A.isogeny22(K)
        if isinstance(φ.codomain(), EllipticProduct):
            raise ValueError("the walk reached a product of elliptic curves")
        return φ, self.dual_kernel(φ)

    def walk(self, digits: Iterable[Int],
             A: AbelianSurface | None = None,
             D: Subgroup22 | None = None) -> list[AbelianSurfaceHom]:
        r"""
        Return the steps of the walk given by ``digits``.

        INPUT:

        - ``digits`` -- a sequence of integers in `[0, r)`, where `r` is
          :meth:`radix`

        - ``A``, ``D`` -- (default: :meth:`start` and
          :meth:`start_dual_kernel`) the surface to start from and the kernel
          of the dual of the step that led there

        OUTPUT: a list of `(2,2)`-isogenies

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: φs = H.walk([1, 2, 3])
            sage: len(φs), φs[0].domain() is H.start()
            (3, True)
            sage: all(φs[i].codomain() is φs[i + 1].domain() for i in range(2))
            True
        """
        if A is None:
            A, D = self.start(), self.start_dual_kernel()
        φs = []
        for digit in digits:
            φ, D = self.step(A, D, digit)
            φs.append(φ)
            A = φ.codomain()
        return φs

    def __call__(self, message: Int | Iterable[Int]) -> Digest:
        r"""
        Return the hash of ``message``.

        INPUT:

        - ``message`` -- a non-negative integer, or a sequence of digits in
          `[0, r)`, where `r` is :meth:`radix` (no padding is added to a
          sequence)

        OUTPUT: the :meth:`digest` of the last surface of the walk

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: H(2026) == H([10, 4, 10])
            True
            sage: H(2026) == H(2027)
            False
        """
        if isinstance(message, (int, Integer)):
            message = self.digits(message)
        return self.digest(self.walk(message)[-1].codomain())


class G2CGLHash(GenusTwoCGLHash):
    r"""
    Takashima's genus-2 CGL hash function [Tak2018]_.

    Each step is one of the `14` neighbours other than the dual of the previous
    step. This hash has collisions coming from `(4,2,2)`-isogenies
    [FT2019]_; see ``cgl2_attacks.FlynnTiAttack``.

    INPUT: see :class:`GenusTwoCGLHash`

    EXAMPLES::

        sage: H = G2CGLHash.takashima(419); H
        G2CGL hash over Finite Field in ω of size 419^2
        sage: H(1) == H([1])
        True
    """

    _radix = Integer(14)
    _name = "G2CGL"

    @classmethod
    def takashima(cls, p: Int) -> G2CGLHash:
        r"""
        Return the hash with Takashima's starting curve `y^2 = x^5 + 1` over
        `\GF{p^2}`.

        The curve is superspecial for `p \equiv 4 \pmod 5`, and then its
        Weierstraß points are defined over `\GF{p^2}`. Takashima's walks start
        at this curve with no previous step; here, as in [CDS2020]_, the
        first kernel of ``max_iso_22_subgroup_gens()`` is treated as the dual
        of a previous step, so that every step has `14` choices.

        INPUT:

        - ``p`` -- a prime with `p \equiv 4 \pmod 5`

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: H.start().curve()
            Hyperelliptic Curve over Finite Field in ω of size 419^2 defined
            by y^2 = x^5 + 1

        TESTS::

            sage: G2CGLHash.takashima(421)
            Traceback (most recent call last):
            ...
            ValueError: p must be a prime with p = 4 mod 5
        """
        p = Integer(p)
        if not is_prime(p) or p % 5 != 4:
            raise ValueError("p must be a prime with p = 4 mod 5")
        F = GF(p ** 2, 'ω')
        x = polygen(F)
        J = HyperellipticJacobian_g2_generic(x ** 5 + 1)
        return cls(J, J.max_iso_22_subgroup_gens()[0])

    def allowed(self, A: AbelianSurface, D: Subgroup22) -> list[KernelGens]:
        r"""
        Return the `14` kernels of ``A`` other than ``D``.

        See :meth:`GenusTwoCGLHash.allowed`.

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: A, D = H.start(), H.start_dual_kernel()
            sage: Ks = H.allowed(A, D); len(Ks)
            14
            sage: [H.intersection_order(H.subgroup(K), D)
            ....:  for K in Ks].count(1)
            6
        """
        return [K for K in A.max_iso_22_subgroup_gens()
                if self.intersection_order(self.subgroup(K), D) != 3]


class CDSHash(GenusTwoCGLHash):
    r"""
    The genus-2 CGL hash function of Castryck, Decru and Smith [CDS2020]_.

    Each step is one of the `8` good extensions of the previous step, so that
    the walk composes to a `(2^n, 2^n)`-isogeny.

    INPUT: see :class:`GenusTwoCGLHash`

    EXAMPLES::

        sage: H = CDSHash.castryck_decru_smith(419); H
        CDS hash over Finite Field in ω of size 419^2
        sage: H(0) == H([0] * 10)
        True
    """

    _radix = Integer(8)
    _name = "CDS"

    @classmethod
    def castryck_decru_smith(cls, p: Int, padding: Int = 10) -> CDSHash:
        r"""
        Return the hash with the starting curve of [CDS2020]_, Section 7.

        This is `\mathcal{C}_0: y^2 = x(x - 1)(x + 1)(x - 2)(x - 1/2)` over
        `\GF{p^2}`, which is superspecial for `p \equiv 5 \pmod 6`, with
        `D_0` given by the quadratic splitting `\{x^2 - 1, x^2 - 2x, x -
        1/2\}`. This is a splitting kernel: `\mathcal{C}_0` is glued from a
        product of elliptic curves, and `D_0` is the kernel of the dual of the
        gluing.

        INPUT:

        - ``p`` -- a prime with `p \equiv 5 \pmod 6`

        - ``padding`` -- integer (default: ``10``); the number of zero digits
          prepended to an integer message

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: H.start().is_superspecial()
            True
            sage: D = H.start_dual_kernel()
            sage: H.start().isogeny22(D[:2]).codomain()
            The Cartesian product of (...)

        TESTS::

            sage: CDSHash.castryck_decru_smith(421)
            Traceback (most recent call last):
            ...
            ValueError: p must be a prime with p = 5 mod 6
        """
        p = Integer(p)
        if not is_prime(p) or p % 6 != 5:
            raise ValueError("p must be a prime with p = 5 mod 6")
        F = GF(p ** 2, 'ω')
        x = polygen(F)
        J = HyperellipticJacobian_g2_generic(
            x * (x - 1) * (x + 1) * (x - 2) * (x - F(1) / 2))
        return cls(J, (x ** 2 - 1, x ** 2 - 2 * x), padding=padding)

    def allowed(self, A: AbelianSurface, D: Subgroup22) -> list[KernelGens]:
        r"""
        Return the `8` kernels of ``A`` meeting ``D`` trivially.

        See :meth:`GenusTwoCGLHash.allowed`.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(419)
            sage: A, D = H.start(), H.start_dual_kernel()
            sage: len(H.allowed(A, D))
            8
        """
        return [K for K in A.max_iso_22_subgroup_gens()
                if not self.intersection_order(self.subgroup(K), D)]
