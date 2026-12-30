r"""
Ibukiyama--Katsura--Oort correspondence for `\mathcal{A}_0 = \mathcal{E}_0^2`

This module implements :class:`IKO`: under the Ibukiyama--Katsura--Oort
correspondence, principal polarisations on `\mathcal{A}_0 = \mathcal{E}_0
\times \mathcal{E}_0` are positive definite Hermitian matrices in
`\mathrm{M}_2(\mathcal{O}_0)` of determinant `1`, and isogenies are matrices
`\gamma \in \mathrm{M}_2(\mathcal{O}_0)`. :class:`IKO` provides the quaternion
arithmetic, reduction of polarisations, and the conversions between matrices
and `(2,2)`-isogeny chains of [CDKLPT2025]_, Section 4. The
`\mathrm{KLPT}^2` algorithm built on it is in :mod:`klpt2.cdklpt`.

.. RUBRIC:: Conventions

`\mathbb{H}_p = (-1, -p \mid \QQ)` with `p \equiv 3 \pmod 4` and
`\mathcal{O}_0 = \ZZ\langle 1, i, \zeta, \xi \rangle`, `\zeta = (i + j)/2`,
`\xi = (1 + k)/2`. Matrices of isogenies are named `φ` and `\gamma`, and
matrices of polarisations `λ` and `μ`.

EXAMPLES::

    sage: iko = IKO(6143)
    sage: λ = iko.matrix(2, 1, 1, 1)
    sage: iko.is_polarisation(λ)
    True

REFERENCES:

- [CDKLPT2025]_ W. Castryck, T. Decru, P. Kutas, A. Laval, C. Petit and Y. B.
  Ti, *KLPT*`^2`*: Algebraic pathfinding in dimension two and applications*.
  https://ia.cr/2025/372

AUTHORS:

- Jamie Low Jiaqi (2026): initial version, based on the proof-of-concept
  implementation of [CDKLPT2025]_ (https://github.com/KLPT2/KLPT2, MIT
  licence, reproduced in the header of this file)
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
# Parts of this file are adapted from the proof-of-concept code at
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

from collections.abc import Iterable
from functools import cached_property
from typing import TypeAlias

from sage.algebras.quatalg.quaternion_algebra import (
    QuaternionAlgebra, QuaternionAlgebra_ab, QuaternionOrder)
from sage.algebras.quatalg.quaternion_algebra_element import (
    QuaternionAlgebraElement_rational_field)
from sage.arith.misc import gcd, power_mod
from sage.matrix.constructor import matrix
from sage.matrix.matrix_integer_dense import Matrix_integer_dense
from sage.matrix.matrix_rational_dense import Matrix_rational_dense
from sage.matrix.matrix_space import MatrixSpace
from sage.matrix.special import block_matrix
from sage.misc.cachefunc import cached_method
from sage.misc.functional import sqrt
from sage.misc.prandom import randint
from sage.modules.free_module import FreeModule_generic, VectorSpace
from sage.modules.free_module_element import vector
from sage.modules.vector_integer_dense import Vector_integer_dense
from sage.modules.vector_rational_dense import Vector_rational_dense
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_element import Polynomial
from sage.rings.polynomial.polynomial_ring import (
    PolynomialRing_generic, polygen)
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational import Rational
from sage.rings.rational_field import QQ
from sage.schemes.elliptic_curves.constructor import EllipticCurve
from sage.schemes.elliptic_curves.ell_finite_field import (
    EllipticCurve_finite_field)
from sage.structure.element import Vector
from sage.structure.sage_object import SageObject

from abelian_surface.abelian_surface import (
    AbelianSurfaceHom, EllipticCurvePoint, FieldElt, Int, KernelGens, Mat)
from abelian_surface.elliptic_product_point_set import ProductPoint
from abelian_surface.elliptic_product import EllipticProduct

Quaternion = QuaternionAlgebraElement_rational_field


# ----------------------------------------------------------------------------
# number theory helpers
# ----------------------------------------------------------------------------

def _cornacchia_prime(q: Integer) -> tuple[Integer, Integer] | None:
    r"""
    Return `(x, y)` with `x^2 + y^2 = q` for a (pseudo)prime `q`, or ``None``.

    This runs the Hermite--Serret variant of Cornacchia's algorithm, so it does
    not factor anything. ``None`` is returned if `q \equiv 3 \pmod 4`, or if
    `q` turns out to be composite.

    Used by :meth:`IKO.represent_integer`, :meth:`KLPT2.klpt`,
    :meth:`KLPT2.top_left_power`.

    EXAMPLES::

        sage: from klpt2.iko import _cornacchia_prime
        sage: _cornacchia_prime(2^127 + 45)
        (12769674765731352482, 2660186053251381107)
        sage: _cornacchia_prime(2^127 - 1) is None
        True
    """
    q = ZZ(q)
    if q == 2:
        return (ZZ(1), ZZ(1))
    if q % 4 != 1:
        return None
    # A square root of -1 modulo q: z^((q-1)/4) for a non-residue z.
    for z in range(2, 200):
        y = power_mod(z, (q - 1) // 4, q)
        if y * y % q == q - 1:
            break
    else:
        return None
    a, b = q, y
    while b * b > q:
        a, b = b, a % b
    x = b
    rest = q - x * x
    if not rest.is_square():
        return None
    return (x, rest.sqrt())


def _two_squares(n: Integer, bound: int = 2 ** 12
                 ) -> tuple[Integer, Integer] | None:
    r"""
    Return `(x, y)` with `x^2 + y^2 = n`, or ``None``.

    Only "easy" integers are handled: `n` is trial divided up to ``bound``,
    and the remaining cofactor must be `1` or a pseudoprime. ``None`` is
    returned if `n` is not a sum of two squares or is not easy, so this never
    runs a hard factorisation. This is the Cornacchia step of KLPT.

    Used by :meth:`IKO.represent_integer`, :meth:`KLPT2.klpt`,
    :meth:`KLPT2.top_left_power`.

    EXAMPLES::

        sage: from klpt2.iko import _two_squares
        sage: x, y = _two_squares(2^3 * 5^2 * 13 * (2^127 + 45))
        sage: x^2 + y^2 == 2^3 * 5^2 * 13 * (2^127 + 45)
        True
        sage: _two_squares(3 * 5) is None, _two_squares(9 * 5)
        (True, (6, 3))
        sage: _two_squares(0), _two_squares(-1)
        ((0, 0), None)

    A product of two large primes is not easy::

        sage: _two_squares(next_prime(2^80) * next_prime(2^90)) is None
        True
    """
    n = ZZ(n)
    if n < 0:
        return None
    if n == 0:
        return (ZZ(0), ZZ(0))
    # An odd part which is 3 modulo 4 has a prime factor 3 modulo 4 to an
    # odd power.
    # This rejects half of all n before any trial division.
    if (n >> n.valuation(2)) % 4 == 3:
        return None
    F = n.factor(limit=bound)
    # Check every factor before running Cornacchia on any of them.
    # Most n are rejected, and then the square roots of -1 would be wasted.
    # A prime 3 modulo 4 to an odd power, or such a cofactor above the bound
    # (prime or not), rules n out.
    # The costly primality test comes last.
    if any(q % 4 == 3 and e % 2 for q, e in F):
        return None
    if any(q > bound and not q.is_pseudoprime() for q, _ in F):
        return None
    x, y = ZZ(1), ZZ(0)
    for q, e in F:
        if q % 4 == 3:
            x, y = x * q ** (e // 2), y * q ** (e // 2)
            continue
        qx, qy = _cornacchia_prime(q)
        for _ in range(e):
            x, y = x * qx - y * qy, x * qy + y * qx
    return (abs(x), abs(y))


# ----------------------------------------------------------------------------
# the IKO correspondence
# ----------------------------------------------------------------------------

#: an entry of a quaternion matrix: a quaternion or a rational number
MatrixEntry: TypeAlias = (QuaternionAlgebraElement_rational_field | Integer
                          | Rational | int)
#: a `2 \times 2` quaternion matrix, or a quaternion
QuaternionMatrix: TypeAlias = Mat | QuaternionAlgebraElement_rational_field
#: coordinates over `\ZZ` or `\QQ`, see :meth:`IKO.change_basis`
RationalCoordinates: TypeAlias = (Vector_integer_dense | Vector_rational_dense
                                  | Matrix_integer_dense
                                  | Matrix_rational_dense)


class IKO(SageObject):
    r"""
    Data for the Ibukiyama--Katsura--Oort (IKO) correspondence at a prime `p`.

    The IKO correspondence relates principally polarised superspecial abelian
    surfaces isogenous to `\mathcal{A}_0 = \mathcal{E}_0 \times \mathcal{E}_0`
    to matrices in `\mathrm{M}_2(\mathcal{O}_0)`, where `\mathcal{E}_0: y^2 =
    x^3 + x` over `\GF{p^2}` and `\mathcal{O}_0 \cong
    \operatorname{End}\mathcal{E}_0` is a maximal order of the quaternion
    algebra `\mathbb{H}_p = (-1, -p \mid \QQ)`. See [CDKLPT2025]_. Isogenies
    `\mathcal{A}_0 \to \mathcal{A}` are encoded by matrices, and principal
    polarisations by Hermitian matrices (see :meth:`is_polarisation`).

    The attributes are:

    - ``p`` -- the prime `p`

    - ``F``, ``ω`` -- the field `\GF{p^2} = \GF{p}[\omega]/(\omega^2 + 1)` and
      `\omega`

    - ``Fx``, ``x`` -- the polynomial ring `\GF{p^2}[x]` and `x`

    - ``Hp`` -- the quaternion algebra `\mathbb{H}_p` with basis `1, i, j, k`,
      where `i^2 = -1`, `j^2 = -p`

    - ``O0`` -- the maximal order `\mathcal{O}_0 = \ZZ\langle 1, i, \zeta, \xi
      \rangle`, where `\zeta = (i + j)/2` and `\xi = (1 + k)/2`

    - ``E0`` -- the curve `\mathcal{E}_0`, on which `i` acts as :meth:`ι` and
      `j` as :meth:`π`

    - ``A0`` -- the surface `\mathcal{A}_0`

    - ``matrix_space`` -- the matrix space `\mathrm{M}_2(\mathbb{H}_p)`

    - ``I2``, ``matrices22`` -- see :attr:`I2` and :attr:`matrices22`

    Use :meth:`dump` to get all of them at once.

    INPUT:

    - ``p`` -- a prime with `p \equiv 7 \pmod 8`

    EXAMPLES::

        sage: iko = IKO(6143)
        sage: iko.F is iko.E0.base_ring()
        True
        sage: iko.O0
        Order of Quaternion Algebra (-1, -6143) with base ring Rational Field
        with basis (1, i, 1/2*i + 1/2*j, 1/2 + 1/2*k)
        sage: iko.A0
        A₀

    TESTS::

        sage: iko.E0.j_invariant(), iko.p
        (1728, 6143)
    """

    p: Integer
    F: FiniteField
    ω: FieldElt
    Fx: PolynomialRing_generic
    x: Polynomial
    Hp: QuaternionAlgebra_ab
    quaternion_algebra: QuaternionAlgebra_ab
    O0: QuaternionOrder
    quaternion_order: QuaternionOrder
    E0: EllipticCurve_finite_field
    A0: EllipticProduct
    matrix_space: MatrixSpace

    def __init__(self, p: Integer):
        r"""
        Initialise ``self``.

        See :class:`IKO` for the input.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: iko.E0
            E₀

        TESTS::

            sage: iko.F.gen()^2 == -1
            True
        """
        x = polygen(ZZ)
        self.p = p
        F = GF((p, 2), 'ω', x ** 2 + 1)
        F.rename("𝔽")
        Fx = PolynomialRing(F, 'x')
        Hp = QuaternionAlgebra(p)
        ω, x, (i, j, k) = F.gen(), Fx.gen(), Hp.gens()
        ζ, ξ = (i + j) / 2, (1 + k) / 2
        self.F = F
        self.Fx, self.x, self.ω = Fx, x, ω
        self.Hp = self.quaternion_algebra = Hp
        self.O0 = self.quaternion_order = Hp.maximal_order(
            order_basis=(Hp(1), i, ζ, ξ))
        self.E0 = E0 = EllipticCurve(F, [0, 0, 0, 1, 0])
        self.E0.rename("E₀")
        self.A0 = EllipticProduct(E0, E0,
                                  roots=((0, -ω, ω), (0, -ω, ω)),
                                  custom_name="A₀")
        self.matrix_space = MatrixSpace(Hp, 2)

    def dump(self) -> tuple:
        r"""
        Return the data of ``self`` as a tuple.

        This is meant for unpacking into variables, as in the example below.

        OUTPUT: the tuple ``(iko, p, F, ω, Fx, x, Hp, O0, E0, A0, ι, π,
        matrices22, I2, matrix_space, matrix, i, ζ, ξ)``, where ``iko``
        is ``self``, ``matrix`` is the method :meth:`matrix`, ``i, ζ,
        ξ`` are the generators of `\mathcal{O}_0` other than `1`, and the other
        entries are the attributes and methods of :class:`IKO` of the same name

        EXAMPLES::

            sage: (iko, p, F, ω, Fx, x, Hp, O0, E0, A0, ι, π, matrices22, I2,
            ....:  matrix_space, matrix, i, ζ, ξ) = IKO(6143).dump()
            sage: ζ == (i + Hp.gen(1)) / 2
            True

        TESTS::

            sage: len(IKO(6143).dump())
            19
        """
        t = 'p,F,ω,Fx,x,Hp,O0,E0,A0,ι,π,matrices22,I2,matrix_space,matrix'
        names = t.split(',')
        output = (self,
                  *[getattr(self, name) for name in names],
                  *self.O0.gens()[1:])
        return output

    @staticmethod
    def ι(P: EllipticCurvePoint
          ) -> EllipticCurvePoint:
        r"""
        Return the image of ``P`` under the automorphism `(x, y) \mapsto (-x,
        \omega y)` of `\mathcal{E}_0`.

        This automorphism corresponds to `i \in \mathcal{O}_0`.

        INPUT:

        - ``P`` -- point of `\mathcal{E}_0`

        OUTPUT: a point of `\mathcal{E}_0`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: P = iko.E0.lift_x(iko.F(3)); P
            (3 : 1770*ω : 1)
            sage: IKO.ι(P)
            (6140 : 4373 : 1)

        TESTS::

            sage: IKO.ι(IKO.ι(P)) == -P, IKO.ι(iko.E0(0)) == 0
            (True, True)
        """
        E0 = P.curve()
        ω = E0.base_ring().gen()
        if P.is_zero():
            return P
        (x, y) = P.xy()
        return E0([-x, ω * y])

    @staticmethod
    def π(P: EllipticCurvePoint
          ) -> EllipticCurvePoint:
        r"""
        Return the image of ``P`` under the Frobenius endomorphism `(x, y)
        \mapsto (x^p, y^p)` of `\mathcal{E}_0`.

        This endomorphism corresponds to `j \in \mathcal{O}_0`.

        INPUT:

        - ``P`` -- point of `\mathcal{E}_0`

        OUTPUT: a point of `\mathcal{E}_0`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: P = iko.E0.lift_x(iko.F(3))
            sage: IKO.π(P)
            (3 : 4373*ω : 1)

        TESTS:

        Since `j^2 = -p`::

            sage: IKO.π(IKO.π(P)) == -6143 * P
            True
        """
        return P.curve().frobenius_isogeny()(P)

    @cached_property
    def I2(self) -> Mat:
        r"""
        The `2 \times 2` identity matrix in `\mathrm{M}_2(\mathcal{O}_0)`.

        It encodes the product polarisation of `\mathcal{A}_0`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: iko.I2
            [1 0]
            [0 1]

        TESTS::

            sage: iko.is_polarisation(iko.I2), iko.I2.is_immutable()
            (True, True)
        """
        return self.matrix(1, 0, 0, 1)

    @cached_property
    def matrices22(self) -> tuple[Mat, ...]:
        r"""
        The 35 matrices in `\mathrm{M}_2(\mathcal{O}_0)` encoding the isogenies
        from `\mathcal{A}_0` whose kernels are the 35 subgroups of
        `\mathcal{A}_0[2]` isomorphic to `(\ZZ/2\ZZ)^2`.

        Exactly 15 of these kernels are maximal isotropic for the product
        polarisation, i.e., give `(2,2)`-isogenies with a principally polarised
        codomain. See the tests below and :meth:`codomain`.

        The action of `\zeta = (i + j)/2` and `\xi = (1 + k)/2` on
        `E_0[2]` depends on `p \bmod 8`, so there are two lists, one for
        `p \equiv 3 \pmod 8` and one for `p \equiv 7 \pmod 8`
        ([CDKLPT2025]_, Appendix A).

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: M = iko.matrices22
            sage: len(M)
            35
            sage: M[0]
            [2 0]
            [0 1]

        TESTS::

            sage: all(IKO.degrd(φ) == 2 for φ in M)
            True
            sage: sum(iko.is_polarisation(IKO.codomain(φ, iko.I2)) for φ in M)
            15

        The 35 kernels are distinct for both residues of `p` modulo 8::

            sage: for p in (11, 19, 6143, 2147483867):
            ....:     iko = IKO(p); M = iko.matrices22
            ....:     K = {iko._action_matrix(φ).change_ring(GF(2))
            ....:          .right_kernel()
            ....:          for φ in M}
            ....:     print(p % 8, len(K), all(IKO.degrd(φ) == 2 for φ in M),
            ....:           sum(iko.is_polarisation(IKO.codomain(φ, iko.I2))
            ....:               for φ in M))
            3 35 True 15
            3 35 True 15
            7 35 True 15
            3 35 True 15
        """
        _, i, ζ, ξ = self.O0.gens()
        m = self.matrix
        if self.p % 8 == 3:
            return (
                m(2, 0, 0, 1), m(1, 0, 0, 2), m(1, 1, -1, 1), m(1, i, -1, i),
                m(1 + i, 0, 0, 1 + i), m(0, 1 + i, 1 + i, i),
                m(ξ, i, i + ζ, 1), m(ξ, -1, i + ζ, i), m(i, 1 + i, 1 + i, 0),
                m(ζ, 1, 1 + ξ, i), m(1, ξ, -i, i + ζ), m(1, i - ξ, -1, i + ξ),
                m(i, i - ξ, -i, i + ξ), m(i, 1 - ζ, -i, 1 + ζ),
                m(1, 1 - ζ, -1, 1 + ζ), m(1 + ζ, i, -1 + ζ, i),
                m(i + ξ, i, -i + ξ, i), m(i + ξ, 1, -i + ξ, 1),
                m(1 + ζ, 1, -1 + ζ, 1),
                m(1, ζ + ξ, -i, 1 + i + ζ - ξ), m(1, 1 + i + ζ - ξ, i, ζ + ξ),
                m(1, i - ζ + ξ, -i, i + ζ + ξ),
                m(i, 1 + ζ - ξ, -1, 1 + ζ + ξ),
                m(1 + i + ζ - ξ, 1, ζ + ξ, i), m(1 + i + ζ - ξ, -i, ζ + ξ, 1),
                m(1 + ζ - ξ, 1, 1 + ζ + ξ, i),
                m(i + ζ - ξ, -i, -i + ζ + ξ, 1),
                m(1 + i + ζ, i - ξ, i + ξ, -1 + i + ζ),
                m(i + ξ, 1 + i + ξ, 1 + i + ζ, 1 + ζ),
                m(1 + ζ, 1 + i - ξ, -1 - i + ξ, 1 + ζ),
                m(1 + i + ξ, -i - ξ, 1 - i + ξ, i - ξ),
                m(1 + ζ + ξ, 1 + i + ζ - ξ, 1 + ζ - ξ, -ζ - ξ),
                m(i + ζ + ξ, ζ + ξ, i - ζ + ξ, 1 + i - ζ + ξ),
                m(1 + i + ζ - ξ, i + ζ - ξ, ζ + ξ, -i + ζ + ξ),
                m(ζ + ξ, 1 + ζ + ξ, 1 + i + ζ - ξ, 1 + ζ - ξ),
            )
        return (
            self.matrix(2, 0, 0, 1),
            self.matrix(1, 0, 0, 2),
            self.matrix(1, 1, -1, 1),
            self.matrix(1, i, -1, i),
            self.matrix(1 + i, 0, 0, 1 + i),
            self.matrix(0, 1 + i, 1 + i, i),
            self.matrix(i, i - ξ, -i, i + ξ),
            self.matrix(i, 1 - ζ, -i, 1 + ζ),
            self.matrix(i, 1 + i, 1 + i, 0),
            self.matrix(1, 1 - ζ, -1, 1 + ζ),
            self.matrix(1, i - ξ, -1, i + ξ),
            self.matrix(1, ξ, -i, i + ζ),
            self.matrix(i, ξ, 1, i + ζ),
            self.matrix(1, 1 + ξ, -i, ζ),
            self.matrix(1, ζ, i, 1 + ξ),
            self.matrix(1 + ξ, -1, ζ, i),
            self.matrix(ξ, i, i + ζ, 1),
            self.matrix(ξ, -1, i + ζ, i),
            self.matrix(ζ, 1, 1 + ξ, i),
            self.matrix(1, 1 + i + ζ - ξ, i, ζ + ξ),
            self.matrix(1, ζ + ξ, -i, 1 + i + ζ - ξ),
            self.matrix(i, 1 + ζ - ξ, -1, 1 + ζ + ξ),
            self.matrix(1, i - ζ + ξ, -i, i + ζ + ξ),
            self.matrix(1 + i + ζ - ξ, -i, ζ + ξ, 1),
            self.matrix(1 + i + ζ - ξ, 1, ζ + ξ, i),
            self.matrix(i + ζ - ξ, -i, -i + ζ + ξ, 1),
            self.matrix(1 + ζ - ξ, 1, 1 + ζ + ξ, i),
            self.matrix(i + ζ, -ξ, ξ, i + ζ),
            self.matrix(i + ζ, ζ, ξ, 1 + ξ),
            self.matrix(ζ, -1 - ξ, 1 + ξ, ζ),
            self.matrix(1 + ξ, ξ, ζ, i + ζ),
            self.matrix(i + ζ + ξ, ζ + ξ, i - ζ + ξ, 1 + i - ζ + ξ),
            self.matrix(1 + ζ + ξ, 1 + i + ζ - ξ, 1 + ζ - ξ, -ζ - ξ),
            self.matrix(ζ + ξ, 1 + ζ + ξ, 1 + i + ζ - ξ, 1 + ζ - ξ),
            self.matrix(1 + i + ζ - ξ, i + ζ - ξ, ζ + ξ, -i + ζ + ξ),
        )

    def IKO_Matrix(
        self,
        *entries: Iterable[QuaternionAlgebraElement_rational_field]
    ) -> Mat:
        r"""
        Return the immutable matrix in `\mathrm{M}_2(\mathbb{H}_p)` with
        entries ``entries``.

        .. NOTE::

            Use the shorter alias :meth:`matrix`, i.e., ``iko.matrix(a, b, c,
            d)``. ``IKO_Matrix`` is kept for compatibility.

        INPUT:

        - ``*entries`` -- four quaternions `a, b, c, d`, read row by row

        OUTPUT: the matrix `\begin{pmatrix} a & b \\ c & d \end{pmatrix}`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: iko.matrix(1, i, ζ, ξ)
            [            1             i]
            [1/2*i + 1/2*j   1/2 + 1/2*k]

        TESTS::

            sage: iko.matrix(1, 0, 0, 1).is_immutable()
            True
            sage: iko.IKO_Matrix(1, i, ζ, ξ) == iko.matrix(1, i, ζ, ξ)
            True
        """
        M = self.matrix_space(entries)
        M.set_immutable()
        return M

    matrix = IKO_Matrix

    @staticmethod
    def CT(α: Mat) -> Mat:
        r"""
        Return the conjugate transpose of the matrix ``α``.

        INPUT:

        - ``α`` -- matrix in `\mathrm{M}_2(\mathbb{H}_p)`

        OUTPUT: an immutable matrix

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: IKO.CT(iko.matrix(1, i, 0, 1))
            [ 1  0]
            [-i  1]

        TESTS::

            sage: M = iko.matrices22[7]
            sage: IKO.CT(IKO.CT(M)) == M
            True
        """
        M = α.C.T
        M.set_immutable()
        return M

    @staticmethod
    def inverse(α: Mat) -> Mat:
        r"""
        Return the inverse of the matrix ``α`` in `\mathrm{M}_2(\mathbb{H}_p)`.

        INPUT:

        - ``α`` -- invertible matrix in `\mathrm{M}_2(\mathbb{H}_p)`

        OUTPUT: an immutable matrix

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: IKO.inverse(iko.matrix(1, i, 0, 1))
            [ 1 -i]
            [ 0  1]

        TESTS::

            sage: all(IKO.inverse(M) * M == iko.I2 for M in iko.matrices22)
            True
        """
        a, b, c, d = α.list()
        unorm = (a.reduced_norm() * d.reduced_norm()
                 + b.reduced_norm() * c.reduced_norm()
                 - (a.conjugate() * b * d.conjugate() * c).reduced_trace())
        β = α.C.T
        x, y, _, z = (α * β).list()
        uinv = β * α.parent()([z, -y, -y.conjugate(), x]) / unorm
        uinv.set_immutable()
        return uinv

    @staticmethod
    def deg(φ: Mat) -> Integer | Rational:
        r"""
        Return the degree of the isogeny encoded by the matrix ``φ``.

        This is the reduced norm `\det(\varphi \varphi^*)` of ``φ``, where
        `\varphi^*` is the conjugate transpose.

        INPUT:

        - ``φ`` -- matrix in `\mathrm{M}_2(\mathbb{H}_p)`

        OUTPUT: an integer, or a rational number if ``φ`` is not integral

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: IKO.deg(iko.matrices22[0])
            4

        TESTS::

            sage: IKO.deg(iko.matrix(1/2, 0, 0, 1))
            1/4
        """
        a, b, c, d = (φ * φ.C.T).list()
        degree = a * d - b * c
        if degree in ZZ:
            return ZZ(degree)
        return QQ(degree)

    @staticmethod
    def degrd(φ: Mat) -> Integer | Rational:
        r"""
        Return the reduced degree `\sqrt{\deg \varphi}` of the matrix ``φ``.

        INPUT:

        - ``φ`` -- matrix in `\mathrm{M}_2(\mathbb{H}_p)`

        OUTPUT: an integer, or a rational number if ``φ`` is not integral

        This raises a :exc:`ValueError` if the degree is not a square.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: IKO.degrd(iko.matrices22[0])
            2

        TESTS::

            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: IKO.degrd(iko.matrix(2, 0, 0, 1 + i))
            Traceback (most recent call last):
            ...
            ValueError: Degree is not a square.
        """
        d = sqrt(IKO.deg(φ))
        if d in ZZ:
            return ZZ(d)
        if d in QQ:
            return QQ(d)
        raise ValueError("Degree is not a square.")

    def is_polarisation(self: OrderLike,
                        λ: Mat) -> bool:
        r"""
        Return whether the matrix ``λ`` encodes a principal polarisation.

        Write `\lambda = \begin{pmatrix} a & b \\ c & d \end{pmatrix}`. This
        checks that `a, d` are positive integers, `b \in \mathcal{O}_0`, `c =
        \bar b`, and `ad - bc = 1`.

        This can be called on an instance or on the class. In the latter case,
        ``self`` is either an :class:`IKO` or the order `\mathcal{O}_0`.

        INPUT:

        - ``self`` -- an :class:`IKO` or the order `\mathcal{O}_0`

        - ``λ`` -- matrix in `\mathrm{M}_2(\mathbb{H}_p)`

        OUTPUT: boolean

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: iko.is_polarisation(iko.I2)
            True
            sage: IKO.is_polarisation(iko.O0, iko.matrix(2, 1, 1, 1))
            True
            sage: iko.is_polarisation(iko.matrix(1, 1, 0, 1))
            False

        TESTS::

            sage: iko.is_polarisation(iko.matrix(-1, 0, 0, -1))
            False
        """
        a, b, c, d = λ.list()
        O0 = self.O0 if isinstance(self, IKO) else self
        return (a in ZZ and a > 0
                and d in ZZ and d > 0
                and b in O0 and b.conjugate() == c
                and a * d - b * c == 1)

    def reduce_polarisation(self, λ: Mat) -> tuple[Mat, Mat]:
        r"""
        Return `(\lambda', u)` with `u \in \mathrm{GL}_2(\mathcal{O}_0)` and
        `\lambda' = u^* \lambda u` reduced.

        Write `\lambda = \begin{pmatrix} s & r \\ \bar r & t
        \end{pmatrix}`. This is a Gauss reduction: swap the basis vectors
        while `t < s`, and replace the second one by `e_2 + \alpha e_1`,
        where `\alpha \in \mathcal{O}_0` rounds the coordinates of `-r/s`
        in the basis `(1, i, \zeta, \xi)`, so that the new upper right
        entry `r + s\alpha` has coordinates at most `s/2`. Since `\lambda
        u` and `\lambda` encode isomorphic polarised surfaces, this keeps the
        entries of a sequence of polarisations small.

        INPUT:

        - ``λ`` -- a positive definite Hermitian matrix in
          `\mathrm{M}_2(\mathcal{O}_0)`, e.g., a principal polarisation

        OUTPUT: a pair of immutable matrices

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: u = iko.matrix(1, 5 * i + 7 * ζ, 0, 1)
            sage: u = u * iko.matrix(1, 0, ξ, 1)
            sage: λ = IKO.CT(u) * iko.I2 * u
            sage: λ_red, v = iko.reduce_polarisation(λ)
            sage: λ_red
            [1 0]
            [0 1]
            sage: λ_red == IKO.CT(v) * λ * v, IKO.degrd(v)
            (True, 1)
        """
        basis = self.O0.basis()
        swap = self.matrix(0, 1, 1, 0)
        u = self.I2
        while True:
            s, r, _, t = λ.list()
            s, t = ZZ(s), ZZ(t)
            if t < s:
                u, λ = u * swap, swap * λ * swap
                continue
            α = sum(-((2 * ZZ(c) + s) // (2 * s)) * b
                    for c, b in zip(self.change_basis(r), basis))
            if not α:
                break
            φ = self.matrix(1, α, 0, 1)
            u, λ = u * φ, IKO.CT(φ) * λ * φ
        for M in (λ, u):
            M.set_immutable()
        return λ, u

    # ------------------------------------------------------------------
    # random input
    # ------------------------------------------------------------------

    def represent_integer(self, M: Integer, tries: int = 10000
                          ) -> Quaternion | None:
        r"""
        Return a random `\theta = x + yi + zj + tk \in \mathcal{O}_0` of
        reduced norm ``M``, or ``None`` if none was found.

        The norm is `x^2 + y^2 + p(z^2 + t^2)`: random `z, t` are drawn and
        `M - p(z^2 + t^2)` is written as a sum of two squares when this is
        easy. Solutions with `z = t = 0` are only used if `M < p`.

        INPUT:

        - ``M`` -- a positive integer

        - ``tries`` -- (default: 10000) the number of `(z, t)` to try

        OUTPUT: an element of `\mathcal{O}_0`, or ``None``

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: set_random_seed(0)
            sage: θ = iko.represent_integer(2^50 * 7)
            sage: θ.reduced_norm() == 2^50 * 7, θ in iko.O0
            (True, True)
            sage: iko.represent_integer(3) is None
            True
        """
        M = ZZ(M)
        p = self.p
        i, j, k = self.Hp.gens()
        if M < p:
            xy = _two_squares(M)
            return None if xy is None else self.Hp(xy[0]) + xy[1] * i
        m = (M // p).isqrt()
        for _ in range(tries):
            z, t = randint(-m, m), randint(-m, m)
            rest = M - p * (z * z + t * t)
            if (z, t) == (0, 0) or rest < 0:
                continue
            xy = _two_squares(rest)
            if xy is not None:
                x, y = xy
                return x + y * i + z * j + t * k
        return None

    def random_polarisation(self, bits: Integer | None = None
                            ) -> Mat:
        r"""
        Return a random principal polarisation `\begin{pmatrix} s & r \\ \bar
        r & t \end{pmatrix}` on `\mathcal{A}_0`.

        Random `s, t` of about ``bits`` bits are drawn until `st - 1 = n(r)`
        is solved by :meth:`represent_integer`.

        INPUT:

        - ``bits`` -- (default: twice the bit length of `p`) the size of `s`
          and `t`

        OUTPUT: an immutable matrix `λ` with ``IKO.is_polarisation(λ)``

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: set_random_seed(0)
            sage: λ = iko.random_polarisation()
            sage: λ[0, 0], λ[1, 1]
            (47347019, 38269891)
            sage: iko.is_polarisation(λ)
            True
        """
        bits = 2 * self.p.nbits() if bits is None else ZZ(bits)
        while True:
            s = ZZ.random_element(2 ** (bits - 1), 2 ** bits)
            t = ZZ.random_element(2 ** (bits - 1), 2 ** bits)
            r = self.represent_integer(s * t - 1, tries=100)
            if r is not None:
                return self.matrix(s, r, r.conjugate(), t)

    @staticmethod
    def codomain(φ: Mat,
                 λ: Mat) -> Mat:
        r"""
        Return the polarisation matrix of the codomain of the isogeny ``φ``.

        If ``λ`` encodes the polarisation of the domain, this is
        `\operatorname{degrd}(\varphi)\, (\varphi^{-1})^* \lambda
        \varphi^{-1}`.

        INPUT:

        - ``φ`` -- matrix in `\mathrm{M}_2(\mathbb{H}_p)` encoding an isogeny

        - ``λ`` -- polarisation matrix of the domain of ``φ``

        OUTPUT: an immutable matrix

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: IKO.codomain(iko.matrices22[2], iko.I2)
            [1 0]
            [0 1]

        TESTS:

        The kernel of `\mathrm{diag}(2, 1)` is `\mathcal{E}_0[2] \times 0`,
        which is not isotropic, so the codomain polarisation is not principal::

            sage: IKO.codomain(iko.matrices22[0], iko.I2)
            [1/2   0]
            [  0   2]
        """
        invφ = IKO.inverse(φ)
        output = IKO.degrd(φ) * invφ.C.T * λ * invφ
        output.set_immutable()
        return output

    @staticmethod
    def map_point(
        α: QuaternionMatrix,
        P: EllipticCurvePoint | ProductPoint
    ) -> EllipticCurvePoint | ProductPoint:
        r"""
        Return the image of the point ``P`` under the endomorphism ``α``.

        A quaternion `\alpha = a + bi + cj + dk \in \mathcal{O}_0` acts on
        `\mathcal{E}_0` by `a + b\iota + c\pi + d\iota\pi` (see :meth:`ι` and
        :meth:`π`). If `\alpha` has denominator `n`, the action is computed on
        an `n`-division point of ``P``. A matrix `\begin{pmatrix} a & b \\ c &
        d \end{pmatrix}` acts on `\mathcal{A}_0` by `(P_1, P_2) \mapsto (aP_1 +
        bP_2, cP_1 + dP_2)`.

        INPUT:

        - ``α`` -- element of `\mathcal{O}_0`, or matrix in
          `\mathrm{M}_2(\mathcal{O}_0)`

        - ``P`` -- point of `\mathcal{E}_0`, or of `\mathcal{A}_0` if ``α`` is
          a matrix

        OUTPUT: the point `\alpha(P)`

        The `n`-division points of ``P`` must be rational. A warning is printed
        if the image depends on the choice of division point.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: P = iko.E0.lift_x(iko.F(3))
            sage: IKO.map_point(i, P) == IKO.ι(P)
            True
            sage: IKO.map_point(2 * ζ, P) == IKO.ι(P) + IKO.π(P)
            True
            sage: Q = iko.A0(P, iko.E0.lift_x(iko.F(5)))
            sage: M = iko.matrices22[0]
            sage: IKO.map_point(M, Q) == iko.A0(2 * Q[0], Q[1])
            True

        TESTS::

            sage: Hp = iko.Hp
            sage: IKO.map_point(Hp(0), P), IKO.map_point(Hp(-1), P) == -P
            ((0 : 1 : 0), True)
        """
        if isinstance(α.parent(), QuaternionAlgebra_ab):
            if α == 1 or P.is_zero():
                return P
            elif α == -1:
                return -P
            elif α == 0:
                return P.curve()(0)
            coeff = α.coefficient_tuple()
            d = α.denominator()
            Qlist = P.division_points(d)
            assert Qlist, (
                f"The {d}-division points of P={P} lie in an field extension."
            )
            # if not Qlist:
            #     FF = E.base_ring().extension(2,'ζ')
            #     P = P.change_ring(FF)
            #     Qlist = P.division_points(d)
            images = set()
            for Q in Qlist:
                Q1 = (d * coeff[0]) * Q
                Q2 = (d * coeff[1]) * IKO.ι(Q)
                Q3 = (d * coeff[2]) * IKO.π(Q)
                Q4 = (d * coeff[3]) * IKO.ι(IKO.π(Q))
                images.add(Q1 + Q2 + Q3 + Q4)
            if len(images) != 1:
                print(
                    f"[WARN] {len(images)} possible images.")
            return images.pop()
        else:
            a, b, c, d = α.list()
            return P.parent()(
                IKO.map_point(a, P[0]) + IKO.map_point(b, P[1]),
                IKO.map_point(c, P[0]) + IKO.map_point(d, P[1]))

    @cached_method
    def _torsion_basis(self, ℓ: Int = 2) -> tuple:
        r"""
        Return `(a, P, Q, e)`, where `\ell^a \| p + 1`, `(P, Q)` is a basis
        of `\mathcal{E}_0[\ell^a]` and `e = e_{\ell^a}(P, Q)`.

        Since `\mathcal{E}_0(\GF{p^2}) \cong (\ZZ/(p + 1)\ZZ)^2`, every
        rational point of `\ell`-power order lies in `\mathcal{E}_0[\ell^a]`.

        This is used by :meth:`matrix_kernel`, :meth:`matrix_to_isogeny` and
        :meth:`isogeny_to_matrix`.

        INPUT:

        - ``ℓ`` -- prime (default: `2`) dividing `p + 1`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: a, P, Q, e = iko._torsion_basis()
            sage: a, e.multiplicative_order()
            (11, 2048)
            sage: iko._torsion_basis(3)[0]
            1
        """
        ℓ = Integer(ℓ)
        a = (self.p + 1).valuation(ℓ)
        if not a:
            raise ValueError(f"{ℓ} does not divide p + 1")
        P, Q = EllipticProduct._curve_torsion_basis(self.E0, ℓ ** a)
        return a, P, Q, P.weil_pairing(Q, ℓ ** a)

    @cached_method
    def _torsion_action(self, ℓ: Int = 2) -> tuple[Mat, Mat]:
        r"""
        Return the matrices of `i` and `\zeta` acting on the basis of
        :meth:`_torsion_basis`.

        The columns of the matrix `M_\alpha` of `\alpha` are the coordinates
        (see :meth:`_coordinates`) of `\alpha(P)` and `\alpha(Q)`. For odd
        `\ell`, `M_\zeta = (M_i + M_j)/2`. For `\ell = 2` this does not
        determine `M_\zeta`, so `\zeta(P) = (\iota + \pi)(H)` is computed
        from a point `H` with `2H = P`, which lies over `\GF{p^4}` (whose
        `2`-primary part is `(\ZZ/2^{a+1}\ZZ)^2`). :meth:`map_point` cannot do
        this, since it needs `H` to be rational.

        This is used by :meth:`matrix_kernel`, :meth:`matrix_to_isogeny` and
        :meth:`isogeny_to_matrix`.

        INPUT:

        - ``ℓ`` -- prime (default: `2`) dividing `p + 1`

        OUTPUT: a pair `(M_i, M_\zeta)` of `2 \times 2` matrices over
        `\ZZ/\ell^a\ZZ`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: Mi, Mζ = iko._torsion_action()
            sage: Mi^2 == -1 and Mζ^2 == -(1 + iko.p) // 4
            True
            sage: Mi * Mζ + Mζ * Mi == -1
            True

        TESTS:

        Compare with :meth:`map_point` on a halvable point, using `\xi = 1 +
        i\zeta`::

            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: R = 2 * iko._torsion_basis()[1]
            sage: c = iko._coordinates(IKO.map_point(ξ, R))
            sage: c == (1 + Mi * Mζ) * iko._coordinates(R)
            True
            sage: Mi, Mζ = iko._torsion_action(3)
            sage: R = iko._torsion_basis(3)[2]
            sage: iko._coordinates(IKO.map_point(ζ, R), 3) == Mζ * vector(
            ....:     Zmod(3), [0, 1])
            True
        """
        F, E0, ω = self.F, self.E0, self.ω
        a, P, Q, _ = self._torsion_basis(ℓ)
        R = Zmod(Integer(ℓ) ** a)

        def columns(f):
            return matrix.column(R, [self._coordinates(f(T), ℓ)
                                     for T in (P, Q)])

        Mi = columns(IKO.ι)
        if ℓ != 2:
            return Mi, (Mi + columns(IKO.π)) / 2
        K = F.extension(2, 'τ')
        EK = E0.change_ring(K)
        ωK = K(ω)

        def ζ_image(T):
            H = EK(T).division_points(2)[0]
            x, y = H.xy()
            image = EK(-x, ωK * y) + IKO.π(H)
            if image.is_zero():
                return E0(0)
            return E0(F(image[0]), F(image[1]))

        return Mi, columns(ζ_image)

    def _coordinates(self, R: EllipticCurvePoint | ProductPoint,
                     ℓ: Int = 2) -> vector:
        r"""
        Return the coordinates of ``R`` in the basis of
        :meth:`_torsion_basis`.

        A point `xP + yQ` of `\mathcal{E}_0` has coordinates `(x, y)`, and a
        point `(x_1 P + y_1 Q, x_2 P + y_2 Q)` of `\mathcal{A}_0` has
        coordinates `(x_1, y_1, x_2, y_2)`. They are discrete logarithms of
        Weil pairings: `e(R, Q) = e(P, Q)^x` and `e(P, R) = e(P, Q)^y`.

        This is used by :meth:`matrix_kernel`, :meth:`matrix_to_isogeny` and
        :meth:`isogeny_to_matrix`.

        INPUT:

        - ``R`` -- point of `\mathcal{E}_0` or `\mathcal{A}_0` of order
          dividing `\ell^a`

        - ``ℓ`` -- prime (default: `2`) dividing `p + 1`

        OUTPUT: a vector over `\ZZ/\ell^a\ZZ`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: a, P, Q, _ = iko._torsion_basis()
            sage: iko._coordinates(3 * P + 5 * Q)
            (3, 5)
            sage: iko._coordinates(iko.A0(P, 7 * Q))
            (1, 0, 0, 7)

        TESTS::

            sage: iko._coordinates(iko.E0(0))
            (0, 0)
        """
        a, P, Q, e = self._torsion_basis(ℓ)
        N = Integer(ℓ) ** a
        if isinstance(R, ProductPoint):
            return vector(Zmod(N), list(self._coordinates(R[0], ℓ))
                          + list(self._coordinates(R[1], ℓ)))

        def log(z):
            return z.log(e, N) if z != 1 else 0
        return vector(Zmod(N), [log(R.weil_pairing(Q, N)),
                                log(P.weil_pairing(R, N))])

    def _point(self, v: vector, ℓ: Int = 2) -> ProductPoint:
        r"""
        Return the point of `\mathcal{A}_0` with coordinates ``v``.

        This is the inverse of :meth:`_coordinates`.

        This is used by :meth:`matrix_kernel` and :meth:`matrix_to_isogeny`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: R = iko._point(vector(Zmod(2048), [1, 2, 3, 4]))
            sage: iko._coordinates(R)
            (1, 2, 3, 4)
        """
        _, P, Q, _ = self._torsion_basis(ℓ)
        x1, y1, x2, y2 = [ZZ(t) for t in v]
        return self.A0(x1 * P + y1 * Q, x2 * P + y2 * Q)

    def _action_matrix(self, φ: QuaternionMatrix, ℓ: Int = 2) -> Mat:
        r"""
        Return the matrix of the action of ``φ`` on `\mathcal{E}_0[\ell^a]`
        or `\mathcal{A}_0[\ell^a]`.

        This is in the coordinates of :meth:`_coordinates`: the action of `a +
        bi + c\zeta + d\xi` is `a + bM_i + cM_\zeta + d(1 + M_i M_\zeta)`, and
        the action of `\begin{pmatrix} \alpha & \beta \\ \gamma & \delta
        \end{pmatrix}` is the block matrix `\begin{pmatrix} M_\alpha &
        M_\beta \\ M_\gamma & M_\delta \end{pmatrix}`. No point is computed.
        In particular, a composite `\varphi\gamma` acts by
        `M_{\varphi\gamma} = M_\varphi M_\gamma`.

        This is used by :meth:`matrix_kernel`, :meth:`matrix_to_isogeny` and
        :meth:`isogeny_to_matrix`.

        INPUT:

        - ``φ`` -- element of `\mathcal{O}_0`, or matrix in
          `\mathrm{M}_2(\mathcal{O}_0)`

        - ``ℓ`` -- prime (default: `2`) dividing `p + 1`

        OUTPUT: a `2 \times 2` or `4 \times 4` matrix over `\ZZ/\ell^a\ZZ`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: φ = iko.matrices22[2]
            sage: R = iko.A0(*[iko.E0.lift_x(iko.F(t)) for t in (3, 5)])
            sage: R = 2 * 81 * R  # halvable, of order dividing 2^11
            sage: iko._coordinates(IKO.map_point(φ, R)) == (
            ....:     iko._action_matrix(φ) * iko._coordinates(R))
            True

        TESTS::

            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: iko._action_matrix(ζ) == iko._torsion_action()[1]
            True
            sage: γ = iko.matrices22[5]
            sage: (iko._action_matrix(φ * γ)
            ....:  == iko._action_matrix(φ) * iko._action_matrix(γ))
            True
            sage: iko._action_matrix(i / 2)
            Traceback (most recent call last):
            ...
            ValueError: φ must have entries in O0
        """
        Mi, Mζ = self._torsion_action(ℓ)
        if isinstance(φ.parent(), QuaternionAlgebra_ab):
            c = self.change_basis(φ)
            if not all(t in ZZ for t in c):
                raise ValueError("φ must have entries in O0")
            one = Mi.parent().one()
            return (c[0] * one + c[1] * Mi + c[2] * Mζ
                    + c[3] * (one + Mi * Mζ))
        blocks = [self._action_matrix(t, ℓ) for t in φ.list()]
        return block_matrix(2, 2, blocks, subdivide=False)

    @cached_property
    def _kernels22(self) -> dict:
        r"""
        Return a dictionary from the subgroups of `\mathcal{A}_0[2]`
        isomorphic to `(\ZZ/2\ZZ)^2` to the matrices of :attr:`matrices22`
        with that kernel.

        The subgroups are given by the echelon bases of their coordinates
        modulo `2`, as tuples of tuples.

        This is used by :meth:`isogeny_to_matrix` and
        :meth:`factor_matrix22`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: len(iko._kernels22)
            35
            sage: iko._kernels22[((1, 0, 0, 0), (0, 1, 0, 0))]
            [2 0]
            [0 1]
        """
        result = {}
        for φ in self.matrices22:
            M = self._action_matrix(φ).change_ring(GF(2))
            result[IKO._subspace_key(M.right_kernel())] = φ
        return result

    @cached_property
    def _kernel_bases22(self) -> list[tuple[Mat, Mat]]:
        r"""
        Return the pairs `(B, \varphi)`, where `\varphi` runs over
        :attr:`matrices22` and the columns of `B` are a basis of the
        coordinates of its kernel modulo `2`.

        A matrix `\gamma` factors through `\varphi` if and only if `M B = 0`,
        where `M` is the action of `\gamma` modulo `2`. This is a cheap test
        on a `4 \times 2` matrix over `\GF{2}`.

        This is used by :meth:`factor_matrix22`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: B, φ = iko._kernel_bases22[0]
            sage: (iko._action_matrix(φ).change_ring(GF(2)) * B).is_zero()
            True
        """
        return [(matrix.column(GF(2), key), φ)
                for key, φ in self._kernels22.items()]

    @staticmethod
    def _subspace_key(V: FreeModule_generic) -> tuple:
        r"""
        Return the echelon basis of the subspace ``V`` of `\GF{2}^4`, as a
        tuple of tuples.

        This is used by :meth:`isogeny_to_matrix`.

        EXAMPLES::

            sage: V = VectorSpace(GF(2), 4).subspace([[1, 1, 0, 0]])
            sage: IKO._subspace_key(V)
            ((1, 1, 0, 0),)
        """
        return tuple(tuple(ZZ(t) for t in v) for v in V.echelonized_basis())

    @staticmethod
    def _order_exponent(v: Vector) -> int:
        r"""
        Return `n` such that the vector ``v`` over `\ZZ/\ell^a\ZZ` has order
        `\ell^n`.

        This is used by :meth:`matrix_kernel`, :meth:`matrix_to_isogeny` and
        :meth:`isogeny_to_matrix`.

        EXAMPLES::

            sage: IKO._order_exponent(vector(Zmod(16), [4, 8]))
            2
            sage: IKO._order_exponent(vector(Zmod(27), [0, 9]))
            1
            sage: IKO._order_exponent(vector(Zmod(16), [0, 0]))
            0
        """
        ℓ, a = list(v.base_ring().order().factor())[0]
        return a - min([ZZ(t).valuation(ℓ) for t in v if t] + [a])

    @staticmethod
    def _subgroup_basis(G: Mat) -> list[vector]:
        r"""
        Return a basis of the subgroup of `(\ZZ/\ell^a\ZZ)^4` spanned by the
        columns of ``G``, by decreasing order.

        If `D = UGV` is the Smith form of a lift of `G` to `\ZZ`, then `GV =
        U^{-1}D`, so the nonzero columns of `GV` are a basis, of orders
        `\ell^a/\gcd(d_k, \ell^a)`. Zero columns are dropped.

        This is used by :meth:`matrix_kernel` and :meth:`matrix_to_isogeny`.

        EXAMPLES::

            sage: G = matrix(Zmod(8), [[2, 4], [0, 0], [4, 0], [0, 4]])
            sage: [IKO._order_exponent(v) for v in IKO._subgroup_basis(G)]
            [2, 1]
        """
        R = G.base_ring()
        if not G.ncols():
            return []
        _, _, V = G.change_ring(ZZ).smith_form()
        basis = [c for c in (G * V.change_ring(R)).columns() if c]
        basis.sort(key=lambda v: -IKO._order_exponent(v))
        return basis

    def _kernel_coordinates(self, φ: Mat, ℓ: Int) -> Mat:
        r"""
        Return a matrix whose columns span the kernel of ``φ`` on
        `\mathcal{A}_0[\ell^a]`, in coordinates.

        This is the kernel of :meth:`_action_matrix`: if `D = UMV` is the
        Smith form of a lift of `M` to `\ZZ`, the kernel is spanned by the
        columns `(\ell^a/\gcd(d_k, \ell^a)) V e_k`.

        This is used by :meth:`matrix_kernel` and :meth:`matrix_to_isogeny`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: G = iko._kernel_coordinates(iko.matrices22[0], 2)
            sage: G.transpose()
            [   0 1024    0    0]
            [1024    0    0    0]
        """
        M = self._action_matrix(φ, ℓ)
        R = M.base_ring()
        N = R.order()
        D, _, V = M.change_ring(ZZ).smith_form()
        columns = [(N // gcd(D[k, k], N)) * V.column(k).change_ring(R)
                   for k in range(4) if gcd(D[k, k], N) > 1]
        if not columns:
            return matrix(R, 4, 0)
        return matrix.column(R, columns)

    def matrix_kernel(self, φ: Mat) -> list[ProductPoint]:
        r"""
        Return a basis of the kernel of the isogeny `\mathcal{A}_0 \to
        \mathcal{A}_0` encoded by ``φ``, by decreasing order.

        The reduced degree of ``φ`` must be a power `\ell^n` of a prime
        with `\ell^n \mid p + 1`, and the kernel must lie in
        `\mathcal{A}_0[\ell^n]`, which holds if ``φ`` is a polarised isogeny
        from `(\mathcal{A}_0, \lambda_0)` for any principal polarisation
        `\lambda_0`. The kernel of ``φ`` on `\mathcal{A}_0[\ell^a]`, where
        `\ell^a \| p + 1`, is found by linear algebra (see
        :meth:`_action_matrix`), and its order is checked against `\deg
        \varphi`. This is the first half of Algorithm 2 of [CDKLPT2025]_:
        instead of evaluating the adjoint `\ell^n\varphi^{-1}` on a basis of
        `\mathcal{A}_0[\ell^n]`, whose images span the same group, it uses a
        Smith normal form, which needs no discrete logarithm.

        INPUT:

        - ``φ`` -- matrix in `\mathrm{M}_2(\mathcal{O}_0)` of reduced degree
          `\ell^n`

        OUTPUT: a list of at most four points of `\mathcal{A}_0`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: K = iko.matrix_kernel(iko.matrices22[2]); len(K)
            2
            sage: [IKO.map_point(iko.matrices22[2], R) == iko.A0() for R in K]
            [True, True]

        A polarised `(3,3)`-endomorphism (its kernel is `\mathcal{A}_0[3]
        \cap \ker`)::

            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: φ = iko.matrix(1 + i, 1, -1, 1 - i)
            sage: IKO.degrd(φ), iko.is_polarisation(IKO.codomain(φ, iko.I2))
            (3, True)
            sage: K = iko.matrix_kernel(φ)
            sage: [iko.A0._order_of(R) for R in K]
            [3, 3]
            sage: all(IKO.map_point(φ, R) == iko.A0() for R in K)
            True

        TESTS::

            sage: iko.matrix_kernel(iko.matrix(5, 0, 0, 1))
            Traceback (most recent call last):
            ...
            ValueError: 5 does not divide p + 1
        """
        N = IKO.degrd(φ)
        if N not in ZZ or not ZZ(N).is_prime_power() and N != 1:
            raise ValueError("the reduced degree of φ must be a prime power")
        ℓ = ZZ(N).prime_factors()[0] if N != 1 else Integer(2)
        n = ZZ(N).valuation(ℓ)
        a = self._torsion_basis(ℓ)[0]
        if n > a:
            raise NotImplementedError(f"the kernel of φ is not rational: "
                                      f"{ℓ}^{n} does not divide p + 1")
        basis = IKO._subgroup_basis(self._kernel_coordinates(φ, ℓ))
        if sum(self._order_exponent(v) for v in basis) != 2 * n:
            raise ValueError(f"the kernel of φ is not contained in "
                             f"A0[{ℓ}^{a}]")
        return [self._point(v, ℓ) for v in basis]

    def isogeny_to_matrix(self, kernel_gens: KernelGens,
                          check: bool = True) -> Mat:
        r"""
        Return a matrix `\gamma \in \mathrm{M}_2(\mathcal{O}_0)` whose kernel
        is generated by ``kernel_gens``.

        This is Algorithm 4 (IsogenyToMatrix22) of [CDKLPT2025]_, Section 4.3.
        For a kernel `K \cong (\ZZ/2^e\ZZ)^2`, step `i` looks up the matrix
        `\gamma_i` of :attr:`matrices22` whose kernel is `G_i = 2^{e-i}K_i`,
        and sets `K_{i+1} = \gamma_i(K_i)` and `\gamma \gets \gamma_i
        \gamma`. A kernel `(P, Q, R)` of type `(2^e, 2^{e-f}, 2^f)` is treated
        in two rounds, as in :meth:`AbelianSurface.isogeny`: first `\langle
        2^f P, Q \rangle`, then the image of `\langle P, R \rangle`.

        All of this is linear algebra modulo `2^a`, where `2^a \| p + 1`: the
        generators are converted to coordinates once, and each step multiplies
        them by the matrix of :meth:`_action_matrix`. The result is unique up
        to left multiplication by `\mathrm{GL}_2(\mathcal{O}_0)`.

        INPUT:

        - ``kernel_gens`` -- two points of `\mathcal{A}_0` of order `2^e`, or
          three points of orders `(2^e, 2^{e-f}, 2^f)`, generating a maximal
          isotropic subgroup of `\mathcal{A}_0[2^e]` for the product
          polarisation

        - ``check`` -- boolean (default: ``True``); whether to check that the
          codomain polarisation `\mu = 2^e (\gamma^{-1})^* \gamma^{-1}` is
          principal, i.e., that the kernel is maximal isotropic

        OUTPUT: a matrix `\gamma` with :meth:`degrd` `2^e`. The polarisation
        of the codomain is ``IKO.codomain(γ, iko.I2)``

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: A0 = iko.A0
            sage: P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(2^8)
            sage: K = (P1 + 3 * Q1 + 5 * Q2, P2 + 5 * Q1 + 2 * Q2)
            sage: γ = iko.isogeny_to_matrix(K)
            sage: IKO.degrd(γ)
            256
            sage: μ = IKO.codomain(γ, iko.I2)
            sage: iko.is_polarisation(μ)
            True
            sage: ψ = iko.matrix_to_isogeny(γ)
            sage: ψ.codomain().is_isomorphic(A0.isogeny(K).codomain())
            True

        A kernel of type `(2^5, 2^3, 2^2)`::

            sage: X, Y, Z = 8 * (P1 + P2), 8 * (Q1 - Q2), 8 * P1
            sage: K = (X, 4 * Y, 8 * Z)
            sage: γ = iko.isogeny_to_matrix(K); IKO.degrd(γ)
            32
            sage: ψ = iko.matrix_to_isogeny(γ)
            sage: ψ.codomain().is_isomorphic(A0.isogeny(K).codomain())
            True

        TESTS::

            sage: γ = iko.isogeny_to_matrix((A0(), A0())); γ == iko.I2
            True
            sage: iko.isogeny_to_matrix((P1, Q1))
            Traceback (most recent call last):
            ...
            ValueError: the kernel is not maximal isotropic
            sage: iko.isogeny_to_matrix((P1, 2 * P2))
            Traceback (most recent call last):
            ...
            ValueError: the orders of the kernel generators must be (2^e, 2^e)
            or (2^e, 2^(e-f), 2^f)
        """
        a = self._torsion_basis()[0]
        vs = [self._coordinates(self.A0(G)) for G in kernel_gens]
        es = [self._order_exponent(v) for v in vs]
        γ = self.I2
        if len(vs) == 2 and es[0] == es[1]:
            rounds = [(vs, es[0], [])]
        elif len(vs) == 3 and es[1] == es[0] - es[2] and es[2] <= es[0]:
            e, f = es[0], es[2]
            rounds = [([2 ** f * vs[0], vs[1]], e - f, [vs[0], vs[2]]),
                      (None, f, None)]
        else:
            raise ValueError("the orders of the kernel generators must be "
                             "(2^e, 2^e) or (2^e, 2^(e-f), 2^f)")
        pending = None
        for gens, e, extra in rounds:
            if gens is None:
                gens, extra = pending, []
            for i in range(e):
                G = [2 ** (e - i - 1) * v for v in gens]
                key = IKO._subspace_key(VectorSpace(GF(2), 4).subspace(
                    [[ZZ(t) // 2 ** (a - 1) for t in v] for v in G]))
                γi = self._kernels22.get(key)
                if γi is None:
                    raise ValueError("the kernel is not maximal isotropic")
                M = self._action_matrix(γi)
                gens = [M * v for v in gens]
                extra = [M * v for v in extra]
                γ = γi * γ
            if any(gens):
                raise ValueError("the kernel is not maximal isotropic")
            pending = extra
        γ.set_immutable()
        if check and not self.is_polarisation(IKO.codomain(γ, self.I2)):
            raise ValueError("the kernel is not maximal isotropic")
        return γ

    def factor_matrix22(self, γ: Mat, λ: Mat | None = None) -> list[Mat]:
        r"""
        Return matrices `\gamma_1, \ldots, \gamma_e` of reduced degree `2`
        with `\gamma = \gamma_e \cdots \gamma_1`, each a polarised
        `(2,2)`-isogeny.

        This is the first part (Steps 1--6) of Algorithm 5
        (MatrixToIsogeny22) of [CDKLPT2025]_, Section 5.2. At each step, the
        kernel of `\gamma` on `\mathcal{A}_0[2]` is computed by linear algebra
        modulo `2` (see :meth:`_action_matrix`). A subgroup `G` of it
        isomorphic to `(\ZZ/2\ZZ)^2` gives the matrix `\gamma_1` of
        :attr:`matrices22` with kernel `G`, and `\gamma \gets \gamma
        \gamma_1^{-1}`, which lies in `\mathrm{M}_2(\mathcal{O}_0)` since
        `G \subseteq \ker \gamma`. The subgroup is chosen so that `\gamma_1`
        is polarised from the current polarisation (starting from
        `\lambda`). For a `(2^e, 2^e)`-kernel it is unique, and the only
        candidates tested are the `35` kernels of :attr:`matrices22` (see
        :attr:`_kernel_bases22`). The unit left at the end is absorbed into
        `\gamma_e`. Each `\gamma_i` is then composed with a unit of
        `\mathrm{GL}_2(\mathcal{O}_0)`, so that its codomain polarisation is
        reduced (:meth:`reduce_polarisation`). Otherwise the entries of the
        polarisations grow linearly with `e`. No point of order more than `2`
        is needed, so this works
        for any `e`, e.g., for the output of KLPT`^2`, whose reduced degree is
        far larger than the rational `2`-power torsion.

        The polarisations along the way are `\lambda_i =`
        ``IKO.codomain(γ_i, λ_{i-1})``. Converting each `\gamma_i` into an
        isogeny `\mathcal{A}_{i-1} \to \mathcal{A}_i` needs the kernel of
        `\gamma_i \cdots \gamma_1` in `\mathcal{A}_0[2^i]`, which is rational
        only for `2^i \mid p + 1`. See :meth:`matrix_to_isogeny`.

        INPUT:

        - ``γ`` -- matrix in `\mathrm{M}_2(\mathcal{O}_0)` of reduced degree
          `2^e`, a polarised isogeny from ``λ``

        - ``λ`` -- principal polarisation (default: `I_2`)

        OUTPUT: a list of `e` matrices, in the order in which they are applied

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: P1, P2, Q1, Q2 = iko.A0.symplectic_torsion_basis(2^6)
            sage: γ = iko.isogeny_to_matrix((P1 + Q2, P2 + Q1 + 3 * Q2))
            sage: γs = iko.factor_matrix22(γ); len(γs)
            6
            sage: prod(reversed(γs)) == γ
            True
            sage: λ = iko.I2
            sage: for γi in γs:
            ....:     λ = IKO.codomain(γi, λ)
            ....:     assert iko.is_polarisation(λ)

        A product of `(2,2)`-matrices from different polarisations::

            sage: γ = iko.matrices22[2] * iko.matrices22[2] * γ
            sage: len(iko.factor_matrix22(γ))
            8

        TESTS::

            sage: iko.factor_matrix22(iko.I2)
            []
            sage: iko.factor_matrix22(iko.matrices22[0])
            Traceback (most recent call last):
            ...
            ValueError: γ is not a polarised isogeny from λ
        """
        λ = self.I2 if λ is None else λ
        if not self.is_polarisation(IKO.codomain(γ, λ)):
            raise ValueError("γ is not a polarised isogeny from λ")
        e = ZZ(IKO.degrd(γ)).valuation(2)
        if IKO.degrd(γ) != 2 ** e:
            raise ValueError("the reduced degree of γ must be a power of 2")
        factors = []
        for _ in range(e):
            M = self._action_matrix(γ).change_ring(GF(2))
            candidates = [γ1 for B, γ1 in self._kernel_bases22 if not M * B]
            for γ1 in candidates:
                λ1 = IKO.codomain(γ1, λ)
                if self.is_polarisation(λ1):
                    break
            else:
                raise ValueError("γ has no (2,2)-factor; is it polarised?")
            λ, u = self.reduce_polarisation(λ1)
            γ1 = IKO.inverse(u) * γ1
            factors.append(γ1)
            γ = γ * IKO.inverse(γ1)
        if factors:
            factors[-1] = γ * factors[-1]
        for φ in factors:
            φ.set_immutable()
        return factors

    def matrix_to_isogeny(self, φ: Mat, γ: Mat | None = None,
                          γ_isogeny: AbelianSurfaceHom | None = None,
                          check: bool = True) -> AbelianSurfaceHom:
        r"""
        Return the chain of `(2,2)`-isogenies encoded by the matrix ``φ``.

        Without ``γ``, this is Algorithm 2 (MatrixToIsogeny) of
        [CDKLPT2025]_, Section 4.1, for reduced degree `2^n`: ``φ`` is a
        polarised isogeny from `(\mathcal{A}_0, \lambda_0)`, where `\lambda_0
        = I_2` is the product polarisation, and the result is the isogeny
        from ``A0`` with kernel :meth:`matrix_kernel` of ``φ``.

        With ``γ``, ``φ`` is a polarised isogeny from `(\mathcal{A}_0,
        \lambda)` to `(\mathcal{A}_0, \mu)`, where `\lambda = 2^m
        (\gamma^{-1})^*\gamma^{-1}` is the codomain polarisation of ``γ``,
        e.g., an output of KLPT`^2`. If `\gamma': \mathcal{A}_0 \to
        \mathcal{A}` is the isogeny encoded by ``γ``, the result is the
        isogeny `\mathcal{A} \to \mathcal{B}` encoded by ``φ``. It is found as
        follows: `\varphi\gamma` is a polarised isogeny from `\lambda_0` to
        `\mu`, since `2^{n+m} ((\varphi\gamma)^{-1})^* (\varphi\gamma)^{-1}
        = 2^n (\varphi^{-1})^* \lambda \varphi^{-1} = \mu`. Its kernel
        contains `\ker \gamma = \ker \gamma'`, so `\ker(\varphi\gamma)/\ker
        \gamma \cong \gamma'(\ker(\varphi\gamma))` is the kernel of the
        isogeny `\mathcal{A} \to \mathcal{B}`. The matrices are multiplied
        first, and a basis of `\gamma(\ker(\varphi\gamma))` is chosen in
        coordinates, so that pushing it through `\gamma'` gives generators
        of the right orders for :meth:`AbelianSurface.isogeny`.

        The kernel of `\varphi\gamma` lies in `\mathcal{A}_0[2^{n+m}]`, so
        this needs `2^{n+m} \mid p + 1`.

        INPUT:

        - ``φ`` -- matrix in `\mathrm{M}_2(\mathcal{O}_0)` of reduced degree
          `2^n`

        - ``γ`` -- matrix in `\mathrm{M}_2(\mathcal{O}_0)` of reduced degree
          `2^m`, a polarised isogeny from `\lambda_0`, or ``None`` (default)
          for `I_2`

        - ``γ_isogeny`` -- the isogeny `\gamma'` encoded by ``γ``, or
          ``None`` (default) to compute it with this method

        - ``check`` -- boolean (default: ``True``); passed to
          :meth:`AbelianSurface.isogeny`

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `2^n`, a
        composite of `(2,2)`-isogenies, from ``A0`` or from the codomain of
        ``γ_isogeny``

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: P1, P2, Q1, Q2 = iko.A0.symplectic_torsion_basis(2^11)
            sage: K = (P1 + 3 * Q1 + 5 * Q2, P2 + 5 * Q1 + 2 * Q2)
            sage: γ = iko.isogeny_to_matrix(K)
            sage: ψ = iko.matrix_to_isogeny(γ); ψ
            (2048,2048)-isogeny from A₀ to ...
            sage: [ψ(G) == ψ.codomain()() for G in K]
            [True, True]

        The matrix of the kernel of ``ψ`` is ``γ`` up to left multiplication
        by `\mathrm{GL}_2(\mathcal{O}_0)`::

            sage: γ2 = iko.isogeny_to_matrix(ψ.kernel_gens())
            sage: υ = γ2 * IKO.inverse(γ)
            sage: IKO.degrd(υ), all(t in iko.O0 for t in υ.list())
            (1, True)

        An isogeny between two surfaces other than `\mathcal{A}_0`. Here
        ``φγ`` is the matrix of the kernel ``K2`` of the composite::

            sage: K1 = (64 * (P1 + 3 * Q1), 64 * (P2 + 2 * Q2))
            sage: γ = iko.isogeny_to_matrix(K1); IKO.degrd(γ)
            32
            sage: γ1 = iko.matrix_to_isogeny(γ)
            sage: K2 = (2 * (P1 + 3 * Q1), 2 * (P2 + 2 * Q2))
            sage: φγ = iko.isogeny_to_matrix(K2)
            sage: φ = φγ * IKO.inverse(γ)
            sage: IKO.degrd(φ), all(t in iko.O0 for t in φ.list())
            (32, True)
            sage: λ = IKO.codomain(γ, iko.I2)
            sage: iko.is_polarisation(IKO.codomain(φ, λ))
            True
            sage: φ1 = iko.matrix_to_isogeny(φ, γ, γ1)
            sage: φ1.domain() is γ1.codomain(), φ1.degrd()
            (True, 32)
            sage: B = iko.matrix_to_isogeny(φγ).codomain()
            sage: φ1.codomain().is_isomorphic(B)
            True

        A polarised `(2,2)`-isogeny of :attr:`matrices22`::

            sage: iko.matrix_to_isogeny(iko.matrices22[2]).degrd()
            2

        TESTS::

            sage: iko.matrix_to_isogeny(iko.matrices22[0])
            Traceback (most recent call last):
            ...
            ValueError: φ is not a polarised isogeny
            sage: iko.matrix_to_isogeny(2 * iko.I2)
            Traceback (most recent call last):
            ...
            NotImplementedError: φ factors through multiplication by 2; use φ/2
        """
        if γ is None:
            γ = self.I2
        λ = IKO.codomain(γ, self.I2)
        if check and not self.is_polarisation(λ):
            raise ValueError("γ is not a polarised isogeny")
        if check and not self.is_polarisation(IKO.codomain(φ, λ)):
            raise ValueError("φ is not a polarised isogeny")
        N = IKO.degrd(φ)
        n = ZZ(N).valuation(2)
        if N != 2 ** n:
            raise ValueError("the reduced degree of φ must be a power of 2")
        φγ = φ * γ
        a = self._torsion_basis()[0]
        if ZZ(IKO.degrd(φγ)).valuation(2) > a:
            raise NotImplementedError("the kernel of φγ is not rational: "
                                      "its reduced degree does not divide "
                                      "p + 1")
        G = self._kernel_coordinates(φγ, 2)
        if γ is self.I2:
            domain, gens = self.A0, IKO._subgroup_basis(G)
            images = [self._point(v) for v in gens]
        else:
            if γ_isogeny is None:
                γ_isogeny = self.matrix_to_isogeny(γ, check=check)
            domain = γ_isogeny.codomain()
            # a basis of γ(ker φγ), and preimages of it in ker φγ
            Mγ = self._action_matrix(γ)
            R = Mγ.base_ring()
            if G.ncols():
                _, _, V = (Mγ * G).change_ring(ZZ).smith_form()
                GV = G * V.change_ring(R)
                pairs = [(self._order_exponent(Mγ * c), c)
                         for c in GV.columns()]
            else:
                pairs = []
            pairs = sorted([t for t in pairs if t[0]], key=lambda t: -t[0])
            images = [γ_isogeny(self._point(c)) for _, c in pairs]
            gens = [Mγ * c for _, c in pairs]
        if sum(self._order_exponent(v) for v in gens) != 2 * n:
            raise ValueError("the kernel of φ has the wrong order")
        if len(images) == 4:
            raise NotImplementedError("φ factors through multiplication by "
                                      "2; use φ/2")
        images += [domain.zero()] * (2 - len(images))
        return domain.isogeny(tuple(images), check=check)

    def change_basis(
        self: OrderLike,
        α: (QuaternionMatrix)
    ) -> (RationalCoordinates):
        r"""
        Return the coordinates of ``α`` in the `\ZZ`-basis of `\mathcal{O}_0`
        or of `\mathrm{M}_2(\mathcal{O}_0)`.

        The basis of `\mathcal{O}_0` is `(1, i, \zeta, \xi)`. For a matrix, the
        result is the `4 \times 4` matrix whose rows are the coordinates of its
        entries, read row by row.

        This can be called on an instance or on the class. In the latter case,
        ``self`` is either an :class:`IKO` or the order `\mathcal{O}_0`.

        INPUT:

        - ``self`` -- an :class:`IKO` or the order `\mathcal{O}_0`

        - ``α`` -- element of `\mathbb{H}_p`, or matrix in
          `\mathrm{M}_2(\mathbb{H}_p)`

        OUTPUT: a vector (for a quaternion) or matrix (for a matrix), over
        `\ZZ` if ``α`` is integral and over `\QQ` otherwise

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: iko.change_basis(ζ)
            (0, 0, 1, 0)
            sage: iko.change_basis(iko.matrices22[6])
            [ 0  1  0  0]
            [ 0  1  0 -1]
            [ 0 -1  0  0]
            [ 0  1  0  1]

        TESTS::

            sage: IKO.change_basis(iko.O0, iko.Hp(1) / 2)
            (1/2, 0, 0, 0)
        """
        if isinstance(α.parent(), QuaternionAlgebra_ab):
            iko = isinstance(self, IKO)
            if iko:
                G = self.O0.basis_matrix()
            else:
                G = self.basis_matrix()

            α = vector(α.coefficient_tuple())
            v = α * ~G
            if all(vi in ZZ for vi in v):
                return vector(ZZ, v)
            else:
                return v
        else:
            rows = [IKO.change_basis(self, γ) for γ in α.list()]
            G = matrix(ZZ, rows)
            if all(m in ZZ for m in G.list()):
                return matrix(ZZ, G)
            else:
                return G


#: an :class:`IKO` or a quaternion order
OrderLike: TypeAlias = IKO | QuaternionOrder
