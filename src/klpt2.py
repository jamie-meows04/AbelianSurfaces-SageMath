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
(https://github.com/KLPT2/KLPT2), which has a number of bugs. The fixes are
listed in ``notes/klpt2_bugs.md``.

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

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import cached_property
from itertools import product
from typing import TypeAlias

from sage.algebras.quatalg.quaternion_algebra import (
    QuaternionAlgebra, QuaternionAlgebra_ab,
    QuaternionFractionalIdeal_rational, QuaternionOrder)
from sage.algebras.quatalg.quaternion_algebra_element import (
    QuaternionAlgebraElement_rational_field)
from sage.arith.misc import gcd, power_mod
from sage.functions.other import ceil
from sage.libs.pari import pari
from sage.matrix.constructor import matrix
from sage.matrix.matrix_integer_dense import Matrix_integer_dense
from sage.matrix.matrix_rational_dense import Matrix_rational_dense
from sage.matrix.matrix_space import MatrixSpace
from sage.matrix.special import block_matrix
from sage.misc.cachefunc import cached_method
from sage.misc.functional import log, sqrt
from sage.misc.prandom import randint, shuffle
from sage.misc.verbose import verbose
from sage.modules.free_module import VectorSpace
from sage.modules.free_module_element import vector
from sage.modules.vector_integer_dense import Vector_integer_dense
from sage.modules.vector_rational_dense import Vector_rational_dense
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring import polygen
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational import Rational
from sage.rings.rational_field import QQ
from sage.rings.real_mpfr import RealField
from sage.schemes.elliptic_curves.constructor import EllipticCurve
from sage.structure.sage_object import SageObject

try:
    from .abelian_surfaces import (
        AbelianSurfaceHom, EllipticCurvePoint, EllipticProduct, Int,
        KernelGens, Mat, ProductPoint)
except ImportError:
    from abelian_surfaces import (
        AbelianSurfaceHom, EllipticCurvePoint, EllipticProduct, Int,
        KernelGens, Mat, ProductPoint)

Quaternion = QuaternionAlgebraElement_rational_field

# Real field used for the bounds of lattice enumerations. MPFR has an
# essentially unbounded exponent range, so huge integers are fine.
_RR = RealField(64)


# ----------------------------------------------------------------------------
# Number theory helpers
# ----------------------------------------------------------------------------

def _combination(coeffs, elements, zero):
    r"""
    Return the linear combination `\sum_m c_m x_m` of ``elements`` with
    coefficients ``coeffs``, starting from ``zero``.

    (The builtin ``sum`` is avoided: ``abelian_surfaces`` replaces it by a
    one-argument version.)

    Used by :meth:`KLPT2.from_coordinates`, :meth:`KLPT2.klpt`.

    EXAMPLES::

        sage: from klpt2 import _combination
        sage: _combination([2, 3], [10, 100], 0)
        320
    """
    total = zero
    for c, x in zip(coeffs, elements):
        total += c * x
    return total


def _sqrt_pair(x) -> tuple:
    r"""
    Return the two square roots of the element ``x`` of a prime field,
    smaller first, or ``None`` if ``x`` is not a square.

    Used by :meth:`KLPT2.klpt`, :meth:`KLPT2.top_left_power`.

    EXAMPLES::

        sage: from klpt2 import _sqrt_pair
        sage: _sqrt_pair(GF(13)(4))
        (2, 11)
        sage: _sqrt_pair(GF(13)(2)) is None
        True
    """
    if not x.is_square():
        return None
    r = x.sqrt()
    return tuple(sorted((r, -r)))


def _cornacchia_prime(q: Integer) -> tuple[Integer, Integer] | None:
    r"""
    Return `(x, y)` with `x^2 + y^2 = q` for a (pseudo)prime `q`, or ``None``.

    This runs the Hermite--Serret variant of Cornacchia's algorithm, so it does
    not factor anything. ``None`` is returned if `q \equiv 3 \pmod 4`, or if
    `q` turns out to be composite.

    Used by :meth:`KLPT2.represent_integer`, :meth:`KLPT2.klpt`,
    :meth:`KLPT2.top_left_power`.

    EXAMPLES::

        sage: from klpt2 import _cornacchia_prime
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

    Used by :meth:`KLPT2.represent_integer`, :meth:`KLPT2.klpt`,
    :meth:`KLPT2.top_left_power`.

    EXAMPLES::

        sage: from klpt2 import _two_squares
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
    x, y = ZZ(1), ZZ(0)
    for q, e in n.factor(limit=bound):
        if q > bound and not q.is_pseudoprime():
            return None
        if q % 4 == 3:
            if e % 2:
                return None
            x, y = x * q ** (e // 2), y * q ** (e // 2)
            continue
        qx, qy = _cornacchia_prime(q)
        for _ in range(e):
            x, y = x * qx - y * qy, x * qy + y * qx
    return (abs(x), abs(y))


# ----------------------------------------------------------------------------
# The KLPT^2 algorithm
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# The IKO correspondence
# ----------------------------------------------------------------------------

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
    algebra `\mathbb{H}_p = (-1, -p \mid \QQ)`; see [CDKLPT2025]_. Isogenies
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
        codomain; see the tests below and :meth:`codomain`.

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
        """
        _, i, ζ, ξ = self.O0.gens()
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
            d)``; ``IKO_Matrix`` is kept for compatibility.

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

        This can be called on an instance or on the class; in the latter case,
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
        :meth:`π`); if `\alpha` has denominator `n`, the action is computed on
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
        if isinstance(R, EllipticProduct.Element):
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
        where `M` is the action of `\gamma` modulo `2`; this is a cheap test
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
    def _subspace_key(V) -> tuple:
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
    def _order_exponent(v) -> int:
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

        OUTPUT: a matrix `\gamma` with :meth:`degrd` `2^e`; the polarisation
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
        modulo `2` (see :meth:`_action_matrix`); a subgroup `G` of it
        isomorphic to `(\ZZ/2\ZZ)^2` gives the matrix `\gamma_1` of
        :attr:`matrices22` with kernel `G`, and `\gamma \gets \gamma
        \gamma_1^{-1}`, which lies in `\mathrm{M}_2(\mathcal{O}_0)` since
        `G \subseteq \ker \gamma`. The subgroup is chosen so that `\gamma_1`
        is polarised from the current polarisation (starting from
        `\lambda`); for a `(2^e, 2^e)`-kernel it is unique, and the only
        candidates tested are the `35` kernels of :attr:`matrices22` (see
        :attr:`_kernel_bases22`). The unit left at the end is absorbed into
        `\gamma_e`. Each `\gamma_i` is then composed with a unit of
        `\mathrm{GL}_2(\mathcal{O}_0)`, so that its codomain polarisation is
        reduced (:meth:`reduce_polarisation`); otherwise the entries of the
        polarisations grow linearly with `e`. No point of order more than `2`
        is needed, so this works
        for any `e`, e.g., for the output of KLPT`^2`, whose reduced degree is
        far larger than the rational `2`-power torsion.

        The polarisations along the way are `\lambda_i =`
        ``IKO.codomain(γ_i, λ_{i-1})``. Converting each `\gamma_i` into an
        isogeny `\mathcal{A}_{i-1} \to \mathcal{A}_i` needs the kernel of
        `\gamma_i \cdots \gamma_1` in `\mathcal{A}_0[2^i]`, which is rational
        only for `2^i \mid p + 1`; see :meth:`matrix_to_isogeny`.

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

        This can be called on an instance or on the class; in the latter case,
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

    def _log_ell(self, x) -> Integer:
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

    def coordinates(self, x: Quaternion):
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

    def from_coordinates(self, v) -> Quaternion:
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

    def matrix(self, a, b, c, d) -> Mat:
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

            sage: K = KLPT2(IKO(6143))
            sage: set_random_seed(0)
            sage: θ = K.represent_integer(2^50 * 7)
            sage: θ.reduced_norm() == 2^50 * 7, θ in K.O0
            (True, True)
            sage: K.represent_integer(3) is None
            True
        """
        M = ZZ(M)
        p = self.p
        if M < p:
            xy = _two_squares(M)
            return None if xy is None else self.Hp(xy[0]) + xy[1] * self.i
        m = (M // p).isqrt()
        for _ in range(tries):
            z, t = randint(-m, m), randint(-m, m)
            rest = M - p * (z * z + t * t)
            if (z, t) == (0, 0) or rest < 0:
                continue
            xy = _two_squares(rest)
            if xy is not None:
                x, y = xy
                return x + y * self.i + z * self.j + t * self.k
        return None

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
        found = {}
        for v in product(range(-3, 4), repeat=4):
            if next((x for x in v if x), 0) <= 0:
                continue        # skip 0 and one of each pair ±v
            δ = _combination(v, basis, self.Hp(0))
            k, q = ZZ(δ.reduced_norm() / nI).val_unit(self.ell)
            if (k, q) not in found and bad % q and q.is_pseudoprime():
                found[k, q] = δ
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

    def _gram_matrix(self, λ: Mat):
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
        Q = self._gram_matrix(λ)
        U = Q.LLL_gram()
        Qr = U.transpose() * Q * U
        # flag 2: the robust variant, needed for the large entries of Qr
        _, _, vecs = pari(Qr).qfminim(2 * bound, count, 2)
        out = []
        for y in matrix(ZZ, vecs).columns():
            x = U * y
            a = self.from_coordinates(x[:4])
            c = self.from_coordinates(x[4:])
            out.append((a, c, ZZ(y * Qr * y) // 2))
        out.sort(key=lambda t: t[2])
        return out

    def _first_column_candidates(self, λ: Mat
                                 ) -> Iterator[tuple]:
        r"""
        Iterate over candidates `(a, c, K((a, c)))` for the first column in
        :meth:`reduce`, roughly by increasing `K((a, c))`.

        First come the vectors of :meth:`short_first_columns` for bounds `2,
        4, 8, \ldots, 2R` with `R =` :meth:`s_bound`; increasing the bound
        gradually matters for skewed forms (e.g., for `λ` close to the
        identity), which have too many short vectors to list at once. Then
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
        bound = ZZ(2)
        while bound <= 2 * R:
            yield from self.short_first_columns(λ, bound, 5000)
            bound *= 2
        Q = self._gram_matrix(λ)
        U = Q.LLL_gram()
        Qr = U.transpose() * Q * U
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
            sage: K = KLPT2(iko)
            sage: set_random_seed(0)
            sage: λ = K.random_polarisation()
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
