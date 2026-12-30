r"""
Products of elliptic curves

This module implements :class:`EllipticProduct`, the product `E_1 \times E_2`
of two elliptic curves over a finite field with its standard polarisation
(the product polarisation). Its sets of points are in the module
``elliptic_product_point_set``.

The `(2,2)`-isogenies from a product are products of `2`-isogenies of the
factors (:meth:`EllipticProduct.product22`), gluing isogenies to a Jacobian
(:meth:`EllipticProduct.gluing22`), following [OP2022]_, and anti-isometry
isogenies (:meth:`EllipticProduct.anti_isometry22`). They are dispatched by
:meth:`EllipticProduct.isogeny22`.

EXAMPLES::

    sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
    sage: E1 = EllipticCurve(F, [-1, 0])
    sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
    sage: A = EllipticProduct(E1, E2); A
    Product of y^2 = x^3 + 6142*x and y^2 = ... over GF(6143^2)
    sage: φ = A.isogeny22(A.isogeny22_kernels()[-1])
    sage: φ.codomain()
    Jacobian of y^2 = ... over GF(6143^2)

REFERENCES:

- [OP2022]_ R. Oudompheng and G. Pope, *A note on reimplementing the
  Castryck--Decru attack and lessons learned for SageMath*. Cryptology ePrint
  Archive, Paper 2022/1283, https://ia.cr/2022/1283. Code:
  https://github.com/GiacomoPope/Castryck-Decru-SageMath (MIT licence).
- [HLP2000]_ E. W. Howe, F. Leprévost and B. Poonen, *Large torsion subgroups
  of split Jacobians of curves of genus two or three*. Forum Mathematicum 12
  (2000), 315--364. :doi:`10.1515/form.2000.008`.
- [Kan1997]_ E. Kani, *The number of curves of genus two with elliptic
  differentials*. Journal für die reine und angewandte Mathematik 485 (1997),
  93--122.
- [Vel1971]_ J. Vélu, *Isogénies entre courbes elliptiques*. Comptes Rendus
  de l'Académie des Sciences de Paris, Série A 273 (1971), 238--241.

AUTHORS:

- Jamie Low Jiaqi (2026): initial version. The gluing isogenies adapt code of
  G. Pope, R. Oudompheng and L. Panny [OP2022]_ (MIT licence, reproduced in the
  header of this file).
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
# The gluing (2,2)-isogeny (gluing22 and its helpers) is adapted from
# FromProdToJac in richelot_aux.py of
# https://github.com/GiacomoPope/Castryck-Decru-SageMath, which is
# distributed under the following licence:
#
# MIT License
#
# Copyright (c) 2023 Giacomo Pope, Rémy Oudompheng, Lorenz Panny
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

from sage.arith.functions import lcm
from sage.categories.commutative_rings import CommutativeRings
from sage.categories.morphism import Morphism
from sage.categories.schemes import AbelianVarieties
from sage.groups.perm_gps.permgroup_named import SymmetricGroup
from sage.matrix.constructor import Matrix
from sage.misc.cachefunc import cached_method
from sage.misc.latex import latex
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_element import Polynomial
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.schemes.elliptic_curves.ell_finite_field import (
    EllipticCurve_finite_field)
from sage.schemes.generic.scheme import Scheme
from sage.structure.unique_representation import UniqueRepresentation
from sage.structure.element import get_coercion_model

try:
    from .abelian_surface import (
        Int, FieldElt, EllipticCurvePoint, JacobianPoint, KernelGens,
        TorsionBasis, _over_point_field, _named, AbelianSurface)
except ImportError:
    from abelian_surface.abelian_surface import (
        Int, FieldElt, EllipticCurvePoint, JacobianPoint, KernelGens,
        TorsionBasis, _over_point_field, _named, AbelianSurface)

try:
    from .elliptic_product_point_set import (
        EllipticProductPointSet, ProductPoint)
except ImportError:
    from abelian_surface.elliptic_product_point_set import (
        EllipticProductPointSet, ProductPoint)

try:
    from .jacobian_g2 import JacobianG2
except ImportError:
    from abelian_surface.jacobian_g2 import JacobianG2

try:
    from .abelian_surface_hom import (
        AbelianSurfaceHom, AbelianSurfaceIsogeny22, AbelianSurfaceIsomorphism,
        AntiIsometryIsogeny22, GluingIsogeny22, ProductIsogeny22)
except ImportError:
    from abelian_surface.abelian_surface_hom import (
        AbelianSurfaceHom, AbelianSurfaceIsogeny22, AbelianSurfaceIsomorphism,
        AntiIsometryIsogeny22, GluingIsogeny22, ProductIsogeny22)


class EllipticProduct(AbelianSurface, UniqueRepresentation, Scheme):
    r"""
    The product `\mathcal{E}_1 \times \mathcal{E}_2` of two elliptic curves
    over a finite field, with its standard polarisation (the product
    polarisation).

    Points are pairs of points of `\mathcal{E}_1` and `\mathcal{E}_2`, and are
    added componentwise. The `(2,2)`-isogenies from ``self`` are computed by
    :meth:`isogeny22`.

    It is a scheme over its base field `\GF{q}`, of dimension `2`. As for
    elliptic curves and Jacobians, its points are scheme points: for a field
    `K` containing `\GF{q}`, the `K`-rational points form the group
    ``self(K)`` (an :class:`EllipticProductPointSet`), and ``self(P, Q)``
    is a point of ``self(F)``.

    INPUT:

    - ``E1``, ``E2`` -- elliptic curves `\mathcal{E}_1`, `\mathcal{E}_2` over
      the same finite field of odd characteristic, in a model `y^2 = x^3 +
      a_2x^2 + a_4x + a_6`

    - ``custom_name`` -- string (default: ``None``); a custom string
      representation

    - ``roots`` -- pair of tuples (default: ``None``); the roots of the
      `2`-division polynomials of `\mathcal{E}_1` and `\mathcal{E}_2`, i.e.,
      the `x`-coordinates of their points of order `2`. If given, computations
      involving the roots use them, which avoids factoring

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E1 = EllipticCurve(F, [-1, 0])
        sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
        sage: A = EllipticProduct(E1, E2)
        sage: A
        Product of y^2 = x^3 + 6142*x and y^2 = x^3 + 6142*x^2 + 6139*x + 4
        over GF(6143^2)
        sage: P = A.lift_xx(F(3), F(5))
        sage: P + P == A(2 * P[0], 2 * P[1])
        True
        sage: isinstance(A, Scheme), A.dimension()
        (True, 2)
        sage: A.base_scheme()
        Spectrum of Finite Field in ω of size 6143^2
        sage: P.parent() is A(F)
        True

    TESTS::

        sage: A.category().is_subcategory(Schemes(F))
        True
        sage: TestSuite(A).run(skip='_test_zero')  # zero is in A(F), not A
        sage: EllipticProduct(E1, EllipticCurve(GF(7), [1, 0]))
        Traceback (most recent call last):
        ...
        ValueError: Elliptic curves must be defined over the same field.
    """

    def __init__(self,
                 E1: EllipticCurve_finite_field | None = None,
                 E2: EllipticCurve_finite_field | None = None,
                 **kwargs: object):
        r"""
        Initialise ``self``.

        See :class:`EllipticProduct` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E0 = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E0, E0, roots=((0, -ω, ω), (0, -ω, ω)),
            ....:                     custom_name="A₀")
            sage: A
            A₀
            sage: A.roots()
            ((0, 6142*ω, ω), (0, 6142*ω, ω))

        TESTS::

            sage: A.E1 is E0 and A.E2 is E0
            True
            sage: A.cartesian_factors() == (E0, E0), A.base() is F
            (True, True)
        """
        if (F := E1.base_ring()) != E2.base_ring():
            raise ValueError(
                "Elliptic curves must be defined over the same field."
            )
        # base_ring(), called by Scheme.__init__, reads self._F
        self._F: FiniteField = F
        self.E1: EllipticCurve_finite_field = E1
        self.E2: EllipticCurve_finite_field = E2
        Scheme.__init__(self, F, category=AbelianVarieties(F))
        self._roots: tuple | None = kwargs.get('roots')
        if custom_name := kwargs.get('custom_name'):
            self.rename(custom_name)

        Fx = PolynomialRing(F, 'x')
        self._Fx: tuple[FiniteField, PolynomialRing_generic, Polynomial] = (
            F, Fx, Fx.gen())
        # base changes of self, by field (see change_ring())
        self._extensions: dict[FiniteField, AbelianSurface] = {}

    def cartesian_factors(self) -> tuple[EllipticCurve_finite_field,
                                         EllipticCurve_finite_field]:
        r"""
        Return the factors `(\mathcal{E}_1, \mathcal{E}_2)` of ``self``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: EllipticProduct(E1, E2).cartesian_factors() == (E1, E2)
            True
        """
        return (self.E1, self.E2)

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        The square `\mathcal{E} \times \mathcal{E}` of a curve is written
        with its equation once.

        This is used by ``repr(self)``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: EllipticProduct(E1, E2)
            Product of y^2 = x^3 + 6142*x and y^2 = x^3 + 6142*x^2 + 6139*x + 4
            over GF(6143^2)
            sage: EllipticProduct(E1, E1)
            Square of y^2 = x^3 + 6142*x over GF(6143^2)

        TESTS:

        Isomorphic curves with different models are not a square::

            sage: E3 = EllipticCurve(F, [-4, 0])
            sage: E1.is_isomorphic(E3), EllipticProduct(E1, E3)
            (True, Product of y^2 = x^3 + 6142*x and y^2 = x^3 + 6139*x over
            GF(6143^2))
        """
        equations = [repr(E).split(" defined by ", 1)[1].rsplit(" over ", 1)[0]
                     for E in self.cartesian_factors()]
        field = self._repr_field(self.base_ring())
        if self.E1 == self.E2:
            return f"Square of {equations[0]} over {field}"
        return f"Product of {equations[0]} and {equations[1]} over {field}"

    def _latex_(self) -> str:
        r"""
        Return a LaTeX representation of ``self``.

        A surface with a custom name is shown by its name, and a square
        `\mathcal{E} \times \mathcal{E}` by its curve once.

        This is used by ``latex(self)``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: latex(EllipticProduct(E1, E2))
            (y^2 = x^{3} - x) \times (y^2 = x^{3} + x + 1)
            sage: latex(EllipticProduct(E1, E1))
            (y^2 = x^{3} - x)^{2}
            sage: latex(EllipticProduct(E1, E1, custom_name="A"))
            \text{A}
        """
        if (name := self.get_custom_name()) is not None:
            return rf"\text{{{name}}}"
        E1, E2 = (latex(E).strip() for E in self.cartesian_factors())
        if self.E1 == self.E2:
            return f"({E1})^{{2}}"
        return rf"({E1}) \times ({E2})"

    def _point_homset(self, *args: object, **kwds: object
                      ) -> EllipticProductPointSet:
        r"""
        Return the group of points of ``self`` over a field.

        This is used by :meth:`point_homset`, through Sage's
        ``SchemeHomset``.

        INPUT: as for :class:`EllipticProductPointSet`

        OUTPUT: an :class:`EllipticProductPointSet`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: type(A.point_homset())
            <class '...EllipticProductPointSet_with_category'>
        """
        return EllipticProductPointSet(*args, **kwds)

    @cached_method
    def zero(self) -> JacobianPoint:
        r"""
        Return the zero point `(O_1, O_2)` of ``self``.

        This is the same as ``self()``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: A.zero()
            ((0 : 1 : 0), (0 : 1 : 0))

        TESTS::

            sage: A.zero() == A()
            True
        """
        return self()

    @cached_method
    def base_ring(self) -> FiniteField:
        r"""
        Return the finite field `\GF{q}` over which ``self`` is defined.

        The alias ``base_field`` is also available.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: A.base_ring()
            Finite Field in ω of size 6143^2

        TESTS::

            sage: A.base_field() is E1.base_ring()
            True
        """
        return self._F

    base_field = base_ring

    def change_ring(self, K: FiniteField, *,
                    custom_name: str | None = None,
                    roots: tuple | None = None) -> EllipticProduct:
        r"""
        Return the base change of ``self`` to the field `K`.

        The alias ``base_extend`` is also available.

        Without keyword arguments, the result is cached: the same surface is
        returned for each `K`, and it is the codomain of the base changes of
        maps to ``self`` (see :meth:`AbelianSurfaceHom.change_ring`).

        INPUT:

        - ``K`` -- finite field containing the base field of ``self``

        - ``custom_name`` -- string (default: ``None``); a name for the result

        - ``roots`` -- pair of tuples (default: ``None``); as in
          :class:`EllipticProduct`, over `K`

        OUTPUT: an :class:`EllipticProduct` over `K`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: K = F.extension(2, 'ζ')
            sage: A.change_ring(K).base_ring()
            Finite Field in ζ of size 6143^4

        TESTS::

            sage: A.base_extend(K, custom_name="AK")
            AK
            sage: A.change_ring(K) is A.change_ring(K)
            True
            sage: A.change_ring(K, typo=1)
            Traceback (most recent call last):
            ...
            TypeError: ...unexpected keyword argument 'typo'
        """
        kwargs = {key: value for key, value in (
            ('custom_name', custom_name), ('roots', roots))
            if value is not None}
        cached = not kwargs
        if cached and K in self._extensions:
            return self._extensions[K]
        AK = EllipticProduct(self.E1.change_ring(K), self.E2.change_ring(K),
                             **kwargs)
        if cached:
            self._extensions[K] = AK
        return AK

    base_extend = change_ring

    def dimension(self) -> Integer:
        r"""
        Return the dimension `2` of ``self``.

        The aliases ``dimension_absolute`` and ``dimension_relative`` are
        also available.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: EllipticProduct(E, E).dimension()
            2

        TESTS::

            sage: A = EllipticProduct(E, E)
            sage: A.dimension_absolute() == A.dimension_relative() == 2
            True
        """
        return Integer(2)

    dimension_absolute = dimension_relative = dimension

    def point(self, v: Iterable, check: bool = True) -> ProductPoint:
        r"""
        Return the point of ``self`` with components ``v``.

        This is the same as ``self(*v)``. See :meth:`__call__`.

        INPUT:

        - ``v`` -- pair of points of `\mathcal{E}_1` and `\mathcal{E}_2`,
          each given in a form accepted by :meth:`__call__`

        - ``check`` -- boolean (default: ``True``); ignored, since the
          components are always checked to lie on the factors

        OUTPUT: a point of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A.point([0, (1, 0)])
            ((0 : 1 : 0), (1 : 0 : 1))

        TESTS::

            sage: A.point((0, 0)) == A()
            True
        """
        return self(*v)

    def count_points(self, n: Int = 1) -> list[Integer]:
        r"""
        Return the numbers of points of ``self`` over the extensions of
        degree `1, \ldots, n` of the base field.

        The number over the extension of degree `k` is
        `\#\mathcal{E}_1(\GF{q^k}) \cdot \#\mathcal{E}_2(\GF{q^k})`.

        INPUT:

        - ``n`` -- positive integer (default: `1`)

        OUTPUT: a list of `n` integers

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: A.count_points(2)
            [1424348594307072, 2027888710405169376988741238784]

        TESTS::

            sage: A.count_points()[0] == A.cardinality()
            True
            sage: K = F.extension(2, 'ζ')
            sage: A.count_points(2)[1] == A.change_ring(K).cardinality()
            True
        """
        return [self.E1.cardinality(extension_degree=k)
                * self.E2.cardinality(extension_degree=k)
                for k in range(1, n + 1)]

    @cached_method
    def splitting_field(self) -> FiniteField:
        r"""
        Return the splitting field of the `2`-torsion of ``self``.

        This is the smallest extension of the base field over which all points
        of order `2` of ``self`` are rational.

        OUTPUT: a finite field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [1, 0])
            sage: E2 = EllipticCurve(F, [0, 1])
            sage: EllipticProduct(E1, E2).splitting_field() is F
            True
            sage: E3 = EllipticCurve(F, [ω, 1])
            sage: EllipticProduct(E1, E3).splitting_field()
            Finite Field in ζ of size 6143^6

        TESTS::

            sage: A = EllipticProduct(E1, E1, roots=((0, -ω, ω), (0, -ω, ω)))
            sage: A.splitting_field() is F
            True
        """
        F = self.base_ring()
        if self._roots is not None:
            K = get_coercion_model().common_parent(
                *[r for rs in self._roots for r in rs])
            return F if K is ZZ or K == F else K
        k = lcm([g.degree() for E in self.cartesian_factors()
                 for g, _ in E.two_division_polynomial().factor()])
        return F if k == 1 else F.extension(k, 'ζ')

    @cached_method
    def extended_surface(self) -> EllipticProduct:
        r"""
        Return the base change of ``self`` to :meth:`splitting_field`.

        If all points of order `2` are rational, this is ``self``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [1, 0])
            sage: E3 = EllipticCurve(F, [ω, 1])
            sage: A = EllipticProduct(E1, E3).extended_surface()
            sage: A.base_ring().degree()
            6

        TESTS::

            sage: A = EllipticProduct(E1, E1)
            sage: A.extended_surface() is A
            True
        """
        K = self.splitting_field()
        if K == self.base_ring():
            return self
        return self.change_ring(K)

    def base_change_point(self, P: ProductPoint
                          ) -> ProductPoint:
        r"""
        Return the point ``P``, defined over a subfield, as a point of
        ``self``.

        This also descends a point over an extension whose coordinates lie in
        the base field of ``self``. It is used this way by the duals of
        isogenies computed over an extension.

        INPUT:

        - ``P`` -- point of an elliptic product over a subfield of the base
          field of ``self``, or over an extension with coordinates in it

        OUTPUT: a point of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E1, E1)
            sage: AK = A.change_ring(F.extension(2, 'ζ'))
            sage: AK.base_change_point(A()) == AK()
            True

        TESTS::

            sage: P = A.lift_xx(F(3), F(5))
            sage: Q = AK.base_change_point(P)
            sage: Q[0].curve() is AK.E1 and Q[0].xy() == P[0].xy()
            True
            sage: A.base_change_point(Q) == P
            True
        """
        F = self.base_ring()

        def convert(E, R):
            # R may lie on a curve over a subfield or, if its coordinates
            # are rational, over an extension
            return E(0) if R.is_zero() else E(*[F(c) for c in R.xy()])
        return self(convert(self.E1, P[0]), convert(self.E2, P[1]))

    @staticmethod
    def _weil_pairing_2(
        G: ProductPoint,
        H: ProductPoint
    ) -> int:
        r"""
        Return the `2`-Weil pairing `e_2(G, H) = \pm 1` of two points of order
        dividing `2`, for the standard polarisation.

        It is the product of the pairings of the factors, and on an elliptic
        curve `e_2(X, Y) = -1` if and only if `X` and `Y` are distinct and
        nonzero.

        This is used by :meth:`AbelianSurface.is_isotropic` and
        :meth:`AbelianSurface.isogeny`.

        INPUT:

        - ``G``, ``H`` -- points of order dividing `2`

        OUTPUT: ``1`` or ``-1``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P1, P2, _ = A.E1_points_of_order_2()
            sage: A._weil_pairing_2(A(P1, P1), A(P2, P2))
            1
            sage: A._weil_pairing_2(A(P1, P1), A(P2, P1))
            -1

        TESTS::

            sage: all(A._weil_pairing_2(A(X, Y), A(Z, W)) == (
            ....:     X.weil_pairing(Z, 2) * Y.weil_pairing(W, 2))
            ....:     for X in [E(0), P1, P2] for Y in [E(0), P1]
            ....:     for Z in [P1, P2] for W in [E(0), P2])
            True
        """
        def e2(X, Y):
            return -1 if X and Y and X != Y else 1
        return e2(G[0], H[0]) * e2(G[1], H[1])

    def _via_extension(
        self,
        K: FiniteField,
        kernel_gens: KernelGens,
        method: str = 'isogeny22'
    ) -> AbelianSurfaceHom:
        r"""
        Return the isogeny with kernel ``kernel_gens``, computed by
        ``method`` on the base change of ``self`` to `K`.

        The result is precomposed with the base change map from ``self``, so
        that it accepts points of ``self``.

        This is used by :meth:`isogeny22` and :meth:`anti_isometry22`, when
        the kernel is not rational.

        INPUT:

        - ``K`` -- finite field extending the base field

        - ``kernel_gens`` -- pair of points over `K` generating a
          `(2,2)`-subgroup

        - ``method`` -- string (default: ``'isogeny22'``); the name of a
          method of :class:`EllipticProduct` taking ``kernel_gens``

        OUTPUT: a :class:`AbelianSurfaceHom` with domain ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [1, 0])
            sage: E3 = EllipticCurve(F, [ω, 1])
            sage: A = EllipticProduct(E1, E3)
            sage: K = A.splitting_field()
            sage: φ = A._via_extension(K, A.isogeny22_kernels()[0])
            sage: φ.domain() is A, φ.codomain().base_ring() is K
            (True, True)

        TESTS::

            sage: P = A(E1.random_point(), E3.random_point())
            sage: φ(2 * P) == 2 * φ(P)
            True
        """
        AK = self.change_ring(K)
        φ = getattr(AK, method)(tuple(AK.base_change_point(P)
                                      for P in kernel_gens))
        ι = AbelianSurfaceIsomorphism(self, AK, AK.base_change_point)
        ι._dual_ingredients['base_change'] = True
        return ι.post_compose(φ, kernel_gens)

    def __call__(self, *args: object, verbose: bool = True
                 ) -> ProductPoint:
        r"""
        Return the point of ``self`` specified by ``args``.

        INPUT: one of the following.

        - ``()`` or ``(0,)`` -- return zero

        - ``(P, Q)`` -- points of `\mathcal{E}_1` and `\mathcal{E}_2`. Return
          `(P, Q)`. Each point can be given as a point, as ``0`` for the point
          at infinity, or by its affine coordinates ``(X, Y)`` or projective
          coordinates ``(X, Y, Z)``. The pair can also be given as a single
          list or tuple ``([P, Q],)``

        - ``(K,)`` -- a finite field `K` containing the base field. Return
          the group of `K`-rational points (see :meth:`point_homset`)

        - ``(X,)`` -- a scheme `X`. Return the set of scheme morphisms from
          `X` to ``self``

        and the keyword argument

        - ``verbose`` -- boolean (default: ``True``); whether to print a
          warning when the result is over an extension of the base field

        The points `P` and `Q` may be defined over an extension `K` of the
        base field `F`.
        If their coordinates lie in `F`, the result is a point of ``self``.
        Otherwise it is a point of ``self.change_ring(K)``.

        OUTPUT: a point of ``self``, in ``self(F)`` for the base field `F`,
        or of its base change to `K`, or a set of points or morphisms as above

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [1, 0])
            sage: E2 = EllipticCurve(F, [0, -1])
            sage: A = EllipticProduct(E1, E2)
            sage: A((1, 2644), (ω, 5386*ω + 353))
            ((1 : 2644 : 1), (ω : 5386*ω + 353 : 1))
            sage: A()
            ((0 : 1 : 0), (0 : 1 : 0))

        TESTS::

            sage: A(0, (1, 0, 1))
            ((0 : 1 : 0), (1 : 0 : 1))
            sage: P = A.random_element(); A(P) is P
            True
            sage: A(0) == A()
            True
            sage: A((1, 1), 0)
            Traceback (most recent call last):
            ...
            TypeError: Coordinates [1, 1, 1] do not define a point on ...
            sage: A([0, (1, 0, 1)]) == A(0, (1, 0, 1))
            True
            sage: A(F) is A.point_homset() is A().parent()
            True
            sage: A(F.extension(3, 'ζ')).value_ring().degree()
            6
            sage: A(A)
            Set of morphisms
              From: Product of ...
              To:   Product of ...

        Two points over an extension, which are not rational::

            sage: K.<ζ> = F.extension(2)
            sage: AK = A.change_ring(K)
            sage: P = E1.change_ring(K).lift_x(ζ + 1)
            sage: Q = E2.change_ring(K).lift_x(ζ + 1)
            sage: R = A(P, Q); R.parent() is AK.point_homset()
            Warning: extended the base field to GF(6143^4).
            True
            sage: R == AK(P, Q)
            True
            sage: A(tuple(P), 0, verbose=False) == AK(P, 0)
            True

        Points over an extension with coordinates in the base field::

            sage: P = E1.change_ring(K)(1, 2644)
            sage: A(P, 0).parent() is A.point_homset()
            True
        """
        if len(args) == 1:
            S = args[0]
            if isinstance(S, (int, Integer)) and S == 0:
                args = ()
            elif (hasattr(S, 'parent')
                  and S.parent() is self.point_homset()):
                # a point of self, e.g. from AdditiveAbelianGroupWrapper
                return S
            elif isinstance(S, EllipticProductPointSet.Element):
                # a point over another field
                args = tuple(S)
            elif isinstance(S, (list, tuple)):
                args = tuple(S)
            elif S in CommutativeRings() or isinstance(S, Scheme):
                return Scheme.__call__(self, S)
        if len(args) == 2:
            # points, coordinates or 0, which may lie in an extension
            F = self.base_ring()
            pts = [tuple(P) for P in args
                   if not (isinstance(P, int | Integer) and P == 0)]
            coords = [c for P in pts for c in P]
            K = get_coercion_model().common_parent(*coords) if coords else F
            if isinstance(K, FiniteField) and K.degree() > F.degree():
                pts = [0 if isinstance(P, int | Integer) and P == 0
                       else tuple(P) for P in args]
                q = F.order()
                if all(c**q == c for c in coords):
                    # descend to F
                    args = tuple(P if P == 0 else tuple(F(c) for c in P)
                                 for P in pts)
                else:
                    if verbose:
                        print("Warning: extended the base field to "
                              f"{self._repr_field(K)}.")
                    return self.change_ring(K)(*pts)
        if not args:
            args = (0, 0)
        return self.point_homset()(args)

    @_over_point_field
    def weil_pairing(
        self,
        P: ProductPoint,
        Q: ProductPoint,
        n: Int
    ) -> FieldElt:
        r"""
        Return the `n`-Weil pairing `e_n(P, Q)` of the standard polarisation.

        Points over an extension of the base field are handled over that
        extension.

        It is the product of the Weil pairings of the two factors, with the
        convention of :meth:`EllipticCurvePoint_field.weil_pairing`.

        INPUT:

        - ``P``, ``Q`` -- points of ``self`` with `nP = nQ = 0`

        - ``n`` -- positive integer

        OUTPUT: an `n`-th root of unity of the base field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: P, Q = E.torsion_basis(16)
            sage: A = EllipticProduct(E, E)
            sage: e = A.weil_pairing(A(P, P), A(Q, 2*Q), 16)
            sage: e == P.weil_pairing(Q, 16)^3
            True

        TESTS::

            sage: A.weil_pairing(A(P, 0), A(0, Q), 16)
            1
            sage: A.weil_pairing(A(P, 0), A(0, Q), 8)
            Traceback (most recent call last):
            ...
            ValueError: points must both be n-torsion
        """
        return (P[0].weil_pairing(Q[0], n) * P[1].weil_pairing(Q[1], n))

    @cached_method
    def frobenius_polynomial(self) -> Polynomial:
        r"""
        Return the characteristic polynomial of the Frobenius endomorphism of
        ``self``, relative to the base field.

        It is the product of those of the two factors.

        OUTPUT: a polynomial of degree `4` over `\ZZ`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A.frobenius_polynomial()
            x^4 + 24572*x^3 + 226418694*x^2 + 927260024828*x + 1424039583129601
            sage: A.cardinality() == E.order()^2
            True

        TESTS:

        The value is passed on through isogenies over the same field::

            sage: γ = A.isogeny22(A.isogeny22_kernels()[-1])
            sage: γ.codomain().frobenius_polynomial.cache
            x^4 + 24572*x^3 + 226418694*x^2 + 927260024828*x + 1424039583129601
        """
        return (self.E1.frobenius_polynomial()
                * self.E2.frobenius_polynomial())

    def random_element(self) -> ProductPoint:
        r"""
        Return a uniformly random point of ``self``.

        OUTPUT: a point of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A.random_element() in A
            True

        TESTS::

            sage: A.cardinality() * A.random_element() == A()
            True
        """
        return self(self.E1.random_point(), self.E2.random_point())

    random_point = random_element

    @staticmethod
    def _curve_torsion_basis(
        E: EllipticCurve_finite_field,
        n: Int,
        algorithm: str | None = None
    ) -> tuple[EllipticCurvePoint, EllipticCurvePoint]:
        r"""
        Return a basis `(P, Q)` of the `n`-torsion of the elliptic curve `E`.

        This is used by :meth:`torsion_basis`.

        INPUT:

        - ``E`` -- elliptic curve over a finite field, with rational
          `n`-torsion

        - ``n`` -- positive integer

        - ``algorithm`` -- string or ``None`` (default); see
          :meth:`torsion_basis`

        OUTPUT: a pair of points of order `n`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: P, Q = EllipticProduct._curve_torsion_basis(E, 3 * 2^11)
            sage: P.weil_pairing(Q, 3 * 2^11).multiplicative_order()
            6144

        TESTS::

            sage: P, Q = EllipticProduct._curve_torsion_basis(E, 16)
            sage: P.weil_pairing(Q, 16).multiplicative_order()
            16
            sage: EllipticProduct._curve_torsion_basis(E, 16, 'cofactor')
            Traceback (most recent call last):
            ...
            ValueError: the 16-torsion is not the full 2-primary subgroup
            sage: EllipticProduct._curve_torsion_basis(E, 5, 'cofactor')
            Traceback (most recent call last):
            ...
            ValueError: curve does not have full rational 5-torsion
            sage: EllipticProduct._curve_torsion_basis(E, 4, 'other')
            Traceback (most recent call last):
            ...
            ValueError: unknown algorithm 'other'
        """
        n = Integer(n)
        if algorithm not in (None, 'cofactor', 'sage'):
            raise ValueError(f"unknown algorithm {algorithm!r}")
        if algorithm == 'sage':
            return E.torsion_basis(n)
        # cofactor method: for each prime power ℓ^v || n,
        # the ℓ-primary subgroup must be E[ℓ^v]
        N = E.order()
        for ℓ, v in n.factor():
            if N.valuation(ℓ) < 2 * v:
                raise ValueError("curve does not have full rational "
                                 f"{n}-torsion")
            if N.valuation(ℓ) > 2 * v:
                if algorithm is None:
                    return E.torsion_basis(n)
                raise ValueError(f"the {n}-torsion is not the full "
                                 f"{ℓ}-primary subgroup")
        c = N // n ** 2

        def independent(ℓ, R, S):
            # whether R and S are a basis of E[ℓ]
            if ℓ == 2:
                return bool(R) and bool(S) and R != S
            return R.weil_pairing(S, ℓ) != 1

        for _ in range(20):
            P, Q = c * E.random_point(), c * E.random_point()
            if all(independent(ℓ, (n // ℓ) * P, (n // ℓ) * Q)
                   for ℓ in n.prime_factors()):
                return P, Q
        # E[n] is likely not rational
        # sage raises the right error
        return E.torsion_basis(n)

    def torsion_basis(self, n: Int,
                      algorithm: str | None = None) -> TorsionBasis:
        r"""
        Return a basis of the `n`-torsion subgroup of ``self``.

        It is `((P_1, O), (O, P_2), (Q_1, O), (O, Q_2))`, where `(P_i, Q_i)`
        is a basis of `\mathcal{E}_i[n]`. For `n = 2`, `P_i` and `Q_i` are the
        first two points of order `2` of `\mathcal{E}_i` (see
        :meth:`E1_points_of_order_2`), and if these are not all rational, the
        basis consists of points of :meth:`extended_surface`. For `n > 2`, the
        `n`-torsion must be rational.

        INPUT:

        - ``n`` -- positive integer

        - ``algorithm`` -- string or ``None`` (default); one of:

          - ``'cofactor'`` -- for each prime power `\ell^v \| n`, the
            `\ell`-primary subgroup of `\mathcal{E}_i` must be
            `\mathcal{E}_i[\ell^v]`, as for the `2^e`-torsion of the
            supersingular curves of SQIsign. Then `P_i` and `Q_i` are random
            points times `\#\mathcal{E}_i / n^2`, and they are kept if they
            are independent modulo each `\ell`: for `\ell = 2`, the points
            `(n/2) P_i` and `(n/2) Q_i` are distinct and nonzero, and for odd
            `\ell`, their `\ell`-Weil pairing is not `1`. This needs no
            discrete logarithm.

          - ``'sage'`` -- Sage's ``torsion_basis(n)`` of each factor.

          - ``None`` -- ``'cofactor'`` if it applies, else ``'sage'``.

          It is ignored for `n \leq 2`.

        OUTPUT: a tuple of four points of order `n`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: B = A.torsion_basis(2^11)
            sage: [A._order_of(P) for P in B]
            [2048, 2048, 2048, 2048]
            sage: B = A.torsion_basis(16)
            sage: [A._order_of(P) for P in B]
            [16, 16, 16, 16]

        TESTS::

            sage: B = A.torsion_basis(3 * 2^11, algorithm='cofactor')
            sage: [A.weil_pairing(B[i], B[i + 2], 6144).multiplicative_order()
            ....:  for i in (0, 1)]
            [6144, 6144]
            sage: A.torsion_basis(16, algorithm='sage') is not None
            True
            sage: A.torsion_basis(5)
            Traceback (most recent call last):
            ...
            ValueError: curve does not have full rational 5-torsion

        The `2`-torsion, also when it is not rational::

            sage: E2 = EllipticCurve(F, [3, 1])
            sage: B = EllipticProduct(E, E2).torsion_basis(2)
            sage: B[0], B[0].parent().base_ring().degree()
            (((0 : 0 : 1), (0 : 1 : 0)), 6)
            sage: all(T and 2 * T == 0 for T in B)
            True
            sage: A.torsion_basis(1) == (A(),) * 4
            True
            sage: A.torsion_basis(0)
            Traceback (most recent call last):
            ...
            ValueError: n must be a positive integer
        """
        n = Integer(n)
        if n <= 0:
            raise ValueError("n must be a positive integer")
        if n == 2:
            A = self.extended_surface()
            P1, Q1, _ = self.E1_points_of_order_2()
            P2, Q2, _ = self.E2_points_of_order_2()
        else:
            A = self
            P1, Q1 = self._curve_torsion_basis(self.E1, n, algorithm)
            P2, Q2 = self._curve_torsion_basis(self.E2, n, algorithm)
        O1, O2 = A()
        return (A(P1, O2), A(O1, P2), A(Q1, O2), A(O1, Q2))

    def symplectic_torsion_basis(self, n: Int) -> TorsionBasis:
        r"""
        Return a symplectic basis of the `n`-torsion subgroup of ``self``.

        This is the basis of :meth:`torsion_basis` with `Q_1` and `Q_2` scaled
        so that `e_n(P_i, Q_i) = \zeta`, where `\zeta` is ``zeta(n)`` of the
        base field. See :meth:`AbelianSurface.symplectic_torsion_basis`.

        INPUT:

        - ``n`` -- positive integer such that the `n`-torsion is rational

        OUTPUT: a tuple of four points of order `n`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P1, P2, Q1, Q2 = A.symplectic_torsion_basis(16)
            sage: ζ = F.zeta(16)
            sage: A.weil_pairing(P1, Q1, 16) == A.weil_pairing(P2, Q2, 16) == ζ
            True

        TESTS::

            sage: [A.weil_pairing(X, Y, 16) for X, Y in [(P1, P2), (Q1, Q2),
            ....:      (P1, Q2), (P2, Q1)]]
            [1, 1, 1, 1]
        """
        n = Integer(n)
        P1, P2, Q1, Q2 = self.torsion_basis(n)
        ζ = self.base_ring().zeta(n)
        return (P1, P2) + tuple(ζ.log(self.weil_pairing(P, Q, n), n) * Q
                                for P, Q in ((P1, Q1), (P2, Q2)))

    @_over_point_field
    def division_points(self, P: ProductPoint,
                        n: Int) -> list[ProductPoint]:
        r"""
        Return the rational points `Q` of ``self`` with `nQ = P`.

        Points over an extension of the base field are handled over that
        extension.

        These are computed on each factor with Sage's ``division_points``.

        INPUT:

        - ``P`` -- a point of ``self``

        - ``n`` -- positive integer

        OUTPUT: a list of points, empty if there is none

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P = A.random_element()
            sage: Qs = A.division_points(3 * P, 3)
            sage: len(Qs), P in Qs
            (81, True)

        TESTS::

            sage: A.division_points(P, 1) == [P]
            True
        """
        return [self(X, Y) for X in P[0].division_points(n)
                for Y in P[1].division_points(n)]

    def is_superspecial(self) -> bool:
        r"""
        Return whether ``self`` is superspecial, i.e., whether both factors
        are supersingular.

        OUTPUT: boolean

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: EllipticProduct(E, E).is_superspecial()
            True
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: EllipticProduct(E, E2).is_superspecial()
            False
        """
        return self.E1.is_supersingular() and self.E2.is_supersingular()

    def is_isomorphic(self, other: AbelianSurface) -> bool:
        r"""
        Return whether ``self`` and ``other`` are isomorphic as principally
        polarised abelian surfaces over the algebraic closure.

        The standard polarisation determines the factors up to order, so this
        holds if and only if ``other`` is a product of elliptic curves with
        the same `j`-invariants, up to order. See also
        :meth:`JacobianG2.is_isomorphic`.

        INPUT:

        - ``other`` -- an :class:`AbelianSurface` over the same field

        OUTPUT: boolean

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: A = EllipticProduct(E1, E2)
            sage: A.is_isomorphic(EllipticProduct(E2.quadratic_twist(), E1))
            True
            sage: A.is_isomorphic(EllipticProduct(E1, E1))
            False

        TESTS::

            sage: x = polygen(F)
            sage: A.is_isomorphic(JacobianG2(x^5 - x))
            False
        """
        if not isinstance(other, EllipticProduct):
            return False
        return (sorted([self.E1.j_invariant(), self.E2.j_invariant()])
                == sorted([other.E1.j_invariant(), other.E2.j_invariant()]))

    def swap(self) -> AbelianSurfaceIsomorphism:
        r"""
        Return the isomorphism `(P, Q) \mapsto (Q, P)` from `\mathcal{E}_1
        \times \mathcal{E}_2` to `\mathcal{E}_2 \times \mathcal{E}_1`.

        It preserves the standard polarisation.

        OUTPUT: a :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: A = EllipticProduct(E1, E2)
            sage: σ = A.swap()
            sage: σ.codomain().E1 is E2
            True
            sage: P = A.random_element()
            sage: σ(P) == σ.codomain()(P[1], P[0])
            True

        TESTS::

            sage: τ = σ.codomain().swap()
            sage: (τ * σ)(P) == P
            True
        """
        roots = self._roots[::-1] if self._roots else None
        codomain = EllipticProduct(self.E2, self.E1, roots=roots)
        return self.product_isomorphism(codomain, None, None, True)

    @cached_method
    @cached_method
    def points_of_order_2(self) -> tuple[ProductPoint, ...]:
        r"""
        Return the 15 points of order `2` of ``self``.

        If not all of them are rational, they are points of
        :meth:`extended_surface`.

        OUTPUT: a tuple of 15 points

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [1, 0])
            sage: E3 = EllipticCurve(F, [ω, 1])
            sage: T = EllipticProduct(E1, E3).points_of_order_2()
            sage: len(T)
            15

        TESTS::

            sage: all(2 * P == P.parent()() and P != P.parent()() for P in T)
            True
        """
        A = self.extended_surface()
        W = self.weierstrass_points()
        return tuple(A(W[0][i], W[1][j])
                     for i in range(4) for j in range(4) if i + j != 0)

    @cached_method
    def E1_points_of_order_2(self) -> tuple[EllipticCurvePoint, ...]:
        r"""
        Return the three points of order `2` of `\mathcal{E}_1`.

        They are listed in the order of ``self.roots()[0]``, over
        :meth:`splitting_field`.

        OUTPUT: a tuple of three points

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: A.E1_points_of_order_2()
            ((0 : 0 : 1), (1 : 0 : 1), (6142 : 0 : 1))

        TESTS::

            sage: all(2 * P == 0 for P in A.E1_points_of_order_2())
            True
        """
        E1 = self.extended_surface().E1
        return tuple(E1(r, 0, 1) for r in self.roots()[0])

    @cached_method
    def E2_points_of_order_2(self) -> tuple[EllipticCurvePoint, ...]:
        r"""
        Return the three points of order `2` of `\mathcal{E}_2`.

        They are listed in the order of ``self.roots()[1]``, over
        :meth:`splitting_field`.

        OUTPUT: a tuple of three points

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: A.E2_points_of_order_2()
            ((1 : 0 : 1), (2 : 0 : 1), (6141 : 0 : 1))

        TESTS::

            sage: all(2 * P == 0 for P in A.E2_points_of_order_2())
            True
        """
        E2 = self.extended_surface().E2
        return tuple(E2(r, 0, 1) for r in self.roots()[1])

    @cached_method
    def roots(self) -> tuple[FieldElt, ...]:
        r"""
        Return the `x`-coordinates of the points of order `2` of
        `\mathcal{E}_1` and `\mathcal{E}_2`.

        These are the roots of the `2`-division polynomials, in increasing
        order and in :meth:`splitting_field`.

        OUTPUT: a pair ``(roots1, roots2)`` of triples

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: A.roots()
            ((0, 1, 6142), (1, 2, 6141))

        TESTS::

            sage: E3 = EllipticCurve(F, [ω, 1])
            sage: r = EllipticProduct(E1, E3).roots()
            sage: r[1][0].parent().degree()
            6
        """
        if self._roots is None:
            K = self.splitting_field()
            F = [E.two_division_polynomial() / 4
                 for E in self.cartesian_factors()]
            self._roots = tuple(tuple(sorted(f.roots(ring=K,
                                                     multiplicities=False)))
                                for f in F)
        return self._roots

    @cached_method
    def weierstrass_points(self) -> (
        tuple[tuple[EllipticCurvePoint, ...], ...]
    ):
        r"""
        Return the four Weierstraß points (the points of order dividing `2`) of
        `\mathcal{E}_1` and of `\mathcal{E}_2`.

        Each tuple starts with the point at infinity, followed by
        :meth:`E1_points_of_order_2` or :meth:`E2_points_of_order_2`.

        OUTPUT: a pair of tuples of four points

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: W = A.weierstrass_points()
            sage: W[0]
            ((0 : 1 : 0), (0 : 0 : 1), (1 : 0 : 1), (6142 : 0 : 1))

        TESTS::

            sage: len(W[1]), W[1][0] == E2(0)
            (4, True)
        """
        A = self.extended_surface()
        return ((A.E1(0),) + self.E1_points_of_order_2(),
                (A.E2(0),) + self.E2_points_of_order_2())

    @cached_method
    def isogeny22_kernels(self) -> tuple[KernelGens, ...]:
        r"""
        Return generators of each of the 15 `(2,2)`-subgroups of ``self``.

        A `(2,2)`-subgroup is a maximal isotropic subgroup of the `2`-torsion
        of ``self`` with respect to the Weil pairing of the standard
        polarisation. It is the kernel of a `(2,2)`-isogeny. The first 9 are
        products `\langle (P, O) \rangle \times \langle (O, Q) \rangle`, and
        the last 6 are graphs of isomorphisms `\mathcal{E}_1[2] \to
        \mathcal{E}_2[2]`. If not all points of order `2` are rational, the
        generators are points of :meth:`extended_surface`.

        OUTPUT: a tuple of 15 pairs of points

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: G = A.isogeny22_kernels()
            sage: len(G)
            15
            sage: [A._product_kernel(K) is not None for K in G].count(True)
            9

        TESTS::

            sage: all(2 * P == A() and 2 * Q == A() and P != Q for P, Q in G)
            True
        """
        A = self.extended_surface()
        O1, O2 = A()
        K1, K2 = self.E1_points_of_order_2(), self.E2_points_of_order_2()
        L1, L2 = [A(R, O2) for R in K1], [A(O1, R) for R in K2]
        diagonal = tuple((R1, R2) for R1 in L1 for R2 in L2)
        permutation = tuple((A(K1[1], K2[π(1)]), A(K1[2], K2[π(2)]))
                            for π in SymmetricGroup([0, 1, 2]))
        return diagonal + permutation

    def product_isomorphism(
        self,
        codomain: EllipticProduct,
        γ1: Morphism | None,
        γ2: Morphism | None,
        swap: bool = False
    ) -> AbelianSurfaceIsomorphism:
        r"""
        Return the isomorphism `(P, Q) \mapsto (\gamma_1(P), \gamma_2(Q))`,
        or `(P, Q) \mapsto (\gamma_2(Q), \gamma_1(P))` if ``swap``, from
        ``self`` to ``codomain``.

        The isomorphisms `\gamma_i` are saved in the dual ingredients, so that
        the inverse is found without a search. Their domains and codomains are
        not checked.

        INPUT:

        - ``codomain`` -- an :class:`EllipticProduct`

        - ``γ1``, ``γ2`` -- isomorphisms of elliptic curves from the first and
          second factor of ``self``, or ``None`` for the identity

        - ``swap`` -- boolean (default: ``False``); whether `\gamma_1` maps to
          the second factor of ``codomain``

        OUTPUT: a :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: A = EllipticProduct(E1, E2)
            sage: γ = E1.automorphisms()[2]
            sage: ι = A.product_isomorphism(A, γ, None)
            sage: P = A.lift_xx(F(3), F(5))
            sage: ι(P) == A(γ(P[0]), P[1])
            True

        TESTS::

            sage: (ι.dual() * ι)(P) == P
            True
        """
        def ident(R):
            return R

        g1, g2 = γ1 or ident, γ2 or ident
        if swap:
            def ι(P: ProductPoint) -> ProductPoint:
                return codomain(g2(P[1]), g1(P[0]))
        else:
            def ι(P: ProductPoint) -> ProductPoint:
                return codomain(g1(P[0]), g2(P[1]))
        φ = AbelianSurfaceIsomorphism(self, codomain, ι)
        φ._dual_ingredients['product'] = (γ1, γ2, swap)
        return φ

    def isomorphisms(
        self,
        other: EllipticProduct
    ) -> list[AbelianSurfaceIsomorphism]:
        r"""
        Return the isomorphisms from ``self`` to ``other`` which are products
        of isomorphisms of elliptic curves over the base field, possibly
        composed with the swap of the factors.

        These are all the isomorphisms preserving the standard polarisations.

        INPUT:

        - ``other`` -- an :class:`EllipticProduct` over the base field of
          ``self``

        OUTPUT: a list of :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: A = EllipticProduct(E1, E2)
            sage: B = A.swap().codomain()
            sage: len(A.isomorphisms(A)), len(A.isomorphisms(B))
            (8, 8)
            sage: P = A.lift_xx(F(3), F(5))
            sage: all(ι(2 * P) == 2 * ι(P) for ι in A.isomorphisms(A))
            True

        TESTS::

            sage: len(EllipticProduct(E1, E1).isomorphisms(
            ....:     EllipticProduct(E1, E1)))
            32
        """
        isos = []
        for swap, (C1, C2) in ((False, (other.E1, other.E2)),
                               (True, (other.E2, other.E1))):
            isos += [self.product_isomorphism(other, γ1, γ2, swap)
                     for γ1 in self.E1.isomorphisms(C1)
                     for γ2 in self.E2.isomorphisms(C2)]
        return isos

    @cached_method
    def invariants(self) -> tuple[FieldElt, ...] | set[FieldElt]:
        r"""
        Return the set of `j`-invariants of `\mathcal{E}_1` and
        `\mathcal{E}_2`.

        OUTPUT: a set of one or two elements of the base field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: sorted(A.invariants())
            [493, 1728]

        TESTS::

            sage: EllipticProduct(E1, E1).invariants()
            {1728}
        """
        return {E.j_invariant() for E in self.cartesian_factors()}

    def lift_xx(self,
                x1: FieldElt,
                x2: FieldElt) -> ProductPoint:
        r"""
        Return a point `(P_1, P_2)` of ``self`` with `x(P_i) = x_i`.

        The points are found with Sage's ``lift_x``, which chooses one of the
        two square roots `\pm y_i`.

        INPUT:

        - ``x1``, ``x2`` -- `x`-coordinates of points of `\mathcal{E}_1` and
          `\mathcal{E}_2` over the base field

        OUTPUT: a point of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: P = A.lift_xx(F(3), F(5))
            sage: P[0][0], P[1][0]
            (3, 5)

        TESTS::

            sage: A.lift_xx(F(0), F(1)) in A.points_of_order_2()
            True
        """
        return self(self.E1.lift_x(x1), self.E2.lift_x(x2))

    def _product_kernel(
        self,
        kernel_gens: KernelGens
    ) -> tuple[EllipticCurvePoint, ...] | None:
        r"""
        Return `(P, Q)` if ``kernel_gens`` generates `\langle (P, O) \rangle
        \times \langle (O, Q) \rangle`.

        This is used by :meth:`isogeny22`, :meth:`product22` and
        :meth:`anti_isometry22`.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a `(2,2)`-subgroup

        OUTPUT: a pair `(P, Q)` of points of order `2` of `\mathcal{E}_1` and
        `\mathcal{E}_2`, or ``None`` if the subgroup is not a product

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: G = A.isogeny22_kernels()
            sage: A._product_kernel(G[0])
            ((0 : 0 : 1), (1 : 0 : 1))
            sage: A._product_kernel(G[-1]) is None
            True

        TESTS:

        The generators may be given in any form::

            sage: P, Q = G[0]
            sage: A._product_kernel((P + Q, Q)) == A._product_kernel(G[0])
            True
        """
        K1, K2 = kernel_gens
        P = Q = None
        for R1, R2 in (K1, K2, K1 + K2):
            if R1 and not R2:
                P = R1
            elif R2 and not R1:
                Q = R2
        if P is None or Q is None:
            return None
        return P, Q

    @_named
    def isogeny22(
        self,
        kernel_gens: KernelGens
    ) -> AbelianSurfaceHom:
        r"""
        Return the `(2,2)`-isogeny from ``self`` with kernel generated by
        ``kernel_gens``.

        This is :meth:`product22` if the kernel is a product of subgroups of
        `\mathcal{E}_1` and `\mathcal{E}_2`, and :meth:`gluing22` otherwise. If
        the kernel is only defined over an extension of the base field, the
        isogeny is computed there. Points of ``self`` are base changed
        automatically.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a `(2,2)`-subgroup, e.g.
          an entry of :meth:`isogeny22_kernels`

        - ``custom_name``, ``codomain_name`` -- string (default: ``None``);
          names for the result and its codomain

        OUTPUT: a :class:`AbelianSurfaceHom` of reduced degree `2`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: ker = A.isogeny22_kernels()
            sage: φ = A.isogeny22(ker[0]); φ.codomain()
            Product of ...
            sage: φ = A.isogeny22(ker[-1]); φ.codomain()
            Jacobian of y^2 = ... over GF(6143^2)
            sage: P = A.lift_xx(F(3), F(5))
            sage: φ(2 * P) == 2 * φ(P)
            True

        TESTS::

            sage: all(A.isogeny22(K)(K[0]) == A.isogeny22(K).codomain()()
            ....:     for K in ker)
            True
        """
        K = kernel_gens[0][0].curve().base_ring()
        if K != self.base_ring():
            return self._via_extension(K, kernel_gens)
        if self._product_kernel(kernel_gens) is not None:
            return self.product22(kernel_gens)
        if self._is_anti_isometry_kernel(kernel_gens):
            return self.anti_isometry22(kernel_gens)
        return self.gluing22(kernel_gens)

    def _is_anti_isometry_kernel(
        self,
        kernel_gens: KernelGens
    ) -> bool:
        r"""
        Return whether the kernel ``kernel_gens``, which is not a product, is
        the graph of the restriction to `\mathcal{E}_1[2]` of an isomorphism
        `\mathcal{E}_1 \to \mathcal{E}_2`.

        The kernel is the graph of `\psi: P_i \mapsto Q_i`, `i = 1, 2, 3`.
        An isomorphism of Weierstrass models acts on `x`-coordinates by an
        affine map `x \mapsto u^2 x + r`, and a `2`-torsion point is determined
        by its `x`-coordinate. So `\psi` comes from an isomorphism (over
        `\overline{\GF{q}}`) if and only if the affine map through `(x(P_1),
        x(Q_1))` and `(x(P_2), x(Q_2))` also sends `x(P_3)` to `x(Q_3)`:

        .. MATH::

            (\beta_1 - \beta_2)(\alpha_1 - \alpha_3)
            = (\beta_1 - \beta_3)(\alpha_1 - \alpha_2),

        with `\alpha_i = x(P_i)` and `\beta_i = x(Q_i)`. This costs two
        multiplications, instead of a search through the isomorphisms. By
        [Kan1997]_, the quotient by the kernel is a Jacobian if and only if
        `\psi` does not come from an isomorphism. It is also exactly the case
        where the gluing of [OP2022]_ degenerates: the system
        ``M * (R, S, T) = (1, 1, 1)`` in :meth:`gluing22` is then singular or
        has `R = 0`.

        This is used by :meth:`isogeny22`, :meth:`gluing22` and
        :meth:`anti_isometry22`.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a `(2,2)`-subgroup which
          is not a product

        OUTPUT: boolean

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E1, E1)
            sage: P1, P2, _ = A.E1_points_of_order_2()
            sage: A._is_anti_isometry_kernel((A(P1, P1), A(P2, P2)))
            True
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: B = EllipticProduct(E1, E2)
            sage: B._is_anti_isometry_kernel(B.isogeny22_kernels()[-1])
            False

        TESTS:

        Every non-product kernel of `\mathcal{E}_1 \times \mathcal{E}_1` with
        `j(\mathcal{E}_1) = 1728` is the graph of a group isomorphism. Exactly
        those induced by an automorphism are anti-isometries::

            sage: ks = A.isogeny22_kernels()[9:]
            sage: ψs = [K for K in ks if A._is_anti_isometry_kernel(K)]
            sage: len(ks), len(ψs)
            (6, 2)
        """
        (P1, Q1), (P2, Q2) = kernel_gens
        P3, Q3 = kernel_gens[0] + kernel_gens[1]
        α1, α2, α3 = P1[0], P2[0], P3[0]
        β1, β2, β3 = Q1[0], Q2[0], Q3[0]
        return (β1 - β2) * (α1 - α3) == (β1 - β3) * (α1 - α2)

    @_named
    def anti_isometry22(
        self,
        kernel_gens: KernelGens,
        _extended: bool = False
    ) -> AntiIsometryIsogeny22:
        r"""
        Return the `(2,2)`-isogeny of ``self`` whose kernel is the graph of an
        isomorphism `\gamma: \mathcal{E}_1 \to \mathcal{E}_2` on
        `\mathcal{E}_1[2]`.

        This is the endomorphism `(Q, R) \mapsto (Q + \gamma^{-1}(R),
        \gamma(Q) - R)` of `\mathcal{E}_1 \times \mathcal{E}_2`; it respects
        the standard polarisation since `\hat\gamma \gamma = 1`. Among the
        isomorphisms `\mathcal{E}_1 \to \mathcal{E}_2` (at most `6`), the one
        mapping the kernel correctly is chosen. If it is only defined over a
        quadratic extension, the isogeny is computed there.

        INPUT:

        - ``kernel_gens`` -- pair of points `(P_1, Q_1), (P_2, Q_2)` of order
          `2` with `Q_i = \gamma(P_i)`. See :meth:`_is_anti_isometry_kernel`

        - ``_extended`` -- boolean (default: ``False``); for internal use, set
          on the quadratic extension where `\gamma` must exist

        - ``custom_name``, ``codomain_name`` -- string (default: ``None``);
          names for the result and its codomain

        OUTPUT: an :class:`AntiIsometryIsogeny22`, or a composite with a base
        change

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P1, P2, _ = A.E1_points_of_order_2()
            sage: φ = A.anti_isometry22((A(P1, P1), A(P2, P2)))
            sage: φ.codomain() is A
            True
            sage: P = A.lift_xx(F(3), F(5))
            sage: φ(P) == A(P[0] + P[1], P[0] - P[1])
            True

        The kernel is chosen by :meth:`isogeny22`::

            sage: type(A.isogeny22((A(P1, P1), A(P2, P2)))).__name__
            'AntiIsometryIsogeny22'

        TESTS:

        An isomorphism which is only defined over `\GF{p^4}`::

            sage: E2 = E.quadratic_twist()
            sage: B = EllipticProduct(E, E2)
            sage: γ = E.change_ring(F.extension(2, 'ζ')).isomorphism_to(
            ....:     E2.change_ring(F.extension(2, 'ζ')))
            sage: T1, T2, _ = B.E1_points_of_order_2()
            sage: K = (B(T1, E2(γ(T1).xy())), B(T2, E2(γ(T2).xy())))
            sage: B._is_anti_isometry_kernel(K)
            True
            sage: ψ = B.anti_isometry22(K)
            sage: ψ.codomain().base_ring().degree()
            4
            sage: [ψ(G) == ψ.codomain()() for G in K]
            [True, True]
            sage: B.anti_isometry22(B.isogeny22_kernels()[0])
            Traceback (most recent call last):
            ...
            ValueError: the kernel is not the graph of an isomorphism E1 -> E2
        """
        K = kernel_gens[0][0].curve().base_ring()
        if K != self.base_ring():
            return self._via_extension(K, kernel_gens)
        if (self._product_kernel(kernel_gens) is not None
                or not self._is_anti_isometry_kernel(kernel_gens)):
            raise ValueError("the kernel is not the graph of an isomorphism "
                             "E1 -> E2")
        (P1, Q1), (P2, Q2) = kernel_gens
        for γ in self.E1.isomorphisms(self.E2):
            if γ(P1) == Q1 and γ(P2) == Q2:
                γ_inv = ~γ

                def φ(P: ProductPoint) \
                        -> ProductPoint:
                    Q, R = P
                    return self(Q + γ_inv(R), γ(Q) - R)
                return AntiIsometryIsogeny22(self, self, kernel_gens, φ)
        # γ = (u, r, s, t) with u^2 in F is defined over F(u)
        if _extended:
            raise ValueError("no isomorphism E1 -> E2 maps the kernel")
        AK = self.change_ring(self.base_ring().extension(2, 'ζ'))
        φ = AK.anti_isometry22(tuple(AK.base_change_point(P)
                                     for P in kernel_gens), True)
        ι = AbelianSurfaceIsomorphism(self, AK, AK.base_change_point)
        ι._dual_ingredients['base_change'] = True
        return ι.post_compose(φ, kernel_gens)

    @_named
    def product22(
        self,
        kernel_gens: KernelGens
    ) -> AbelianSurfaceIsogeny22:
        r"""
        Return the product of `2`-isogenies with kernel ``kernel_gens``.

        If ``kernel_gens`` generates `\langle (P, O) \rangle \times \langle (O,
        Q) \rangle`, this is

        .. MATH::

            \mathcal{E}_1 \times \mathcal{E}_2 \to
            \mathcal{E}_1/\langle P \rangle
            \times \mathcal{E}_2/\langle Q \rangle,

        computed with Vélu's formulae [Vel1971]_.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a product
          `(2,2)`-subgroup

        - ``custom_name``, ``codomain_name`` -- string (default: ``None``);
          names for the result and its codomain

        OUTPUT: a :class:`AbelianSurfaceIsogeny22`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E1, E1)
            sage: (P, _), (_, Q) = A.torsion_basis(2)[:2]
            sage: φ = A.product22(A.torsion_basis(2)[:2])
            sage: φ(A(P, Q)) == φ.codomain()()
            True

        TESTS::

            sage: A.product22(A.isogeny22_kernels()[-1])
            Traceback (most recent call last):
            ...
            ValueError: the kernel is not a product
        """
        PQ = self._product_kernel(kernel_gens)
        if PQ is None:
            raise ValueError("the kernel is not a product")
        P, Q = PQ
        E1 = self.E1.isogeny_codomain([P])
        E2 = self.E2.isogeny_codomain([Q])
        codomain = EllipticProduct(E1, E2)
        φ1 = self.E1.isogeny(P, E1, 2)
        φ2 = self.E2.isogeny(Q, E2, 2)

        def φ(P: ProductPoint) \
                -> ProductPoint:
            return codomain(φ1(P[0]), φ2(P[1]))
        ψ = ProductIsogeny22(self, codomain, kernel_gens, φ)
        ψ._dual_ingredients['isogenies'] = (φ1, φ2)
        return ψ

    @_named
    def gluing22(
        self,
        kernel_gens: KernelGens
    ) -> AbelianSurfaceIsogeny22:
        r"""
        Return the `(2,2)`-isogeny with kernel ``kernel_gens``, which is not a
        product.

        The kernel is the graph of an isomorphism `\psi: \mathcal{E}_1[2] \to
        \mathcal{E}_2[2]` which is not the restriction of an isomorphism
        `\mathcal{E}_1 \to \mathcal{E}_2` (that case is
        :meth:`anti_isometry22`). The codomain is the Jacobian of a genus-2
        curve, and points are mapped with the formulae of ``FromProdToJac`` in
        [OP2022]_. The code is adapted from theirs (MIT licence). The
        construction of the genus-2 curve goes back to [HLP2000]_.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a `(2,2)`-subgroup which
          is not a product

        - ``custom_name``, ``codomain_name`` -- string (default: ``None``);
          names for the result and its codomain

        OUTPUT: a :class:`GluingIsogeny22`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: φ = A.gluing22(A.isogeny22_kernels()[-1])
            sage: all(φ(P) == φ.codomain()() for P in φ._kernel_gens)
            True
            sage: P = A.lift_xx(F(3), F(5))
            sage: φ(P + P) == φ(P) + φ(P)
            True

        A kernel which is the graph of an isomorphism is refused::

            sage: B = EllipticProduct(E1, E1)
            sage: P1, P2, _ = B.E1_points_of_order_2()
            sage: B.gluing22((B(P1, P1), B(P2, P2)))
            Traceback (most recent call last):
            ...
            ValueError: the kernel is the graph of an isomorphism E1 -> E2; use
            anti_isometry22()

        TESTS:

        A kernel pairing the `2`-torsion points with `x = 0` on both curves,
        where the linear system of [OP2022]_ is singular without a shift::

            sage: E3 = E1.change_weierstrass_model(2, 1, 0, 0)
            sage: B = EllipticProduct(E1, E3)
            sage: (T1, T2, T3), (U1, U2, U3) = (B.E1_points_of_order_2(),
            ....:                               B.E2_points_of_order_2())
            sage: T1[0], U1[0]
            (0, 0)
            sage: ks = [(B(T1, U1), B(T2, U)) for U in (U2, U3)]
            sage: ks = [K for K in ks if not B._is_anti_isometry_kernel(K)]
            sage: φ = B.gluing22(ks[0])
            sage: [φ(G) == φ.codomain()() for G in ks[0]]
            [True, True]
            sage: P = B.lift_xx(F(3), F(5)); φ(P + P) == 2 * φ(P)
            True

        Points with one coordinate zero::

            sage: A = EllipticProduct(E1, E2)
            sage: φ = A.gluing22(A.isogeny22_kernels()[-1])
            sage: Ps = [A(E1(0), E2.lift_x(F(t))) for t in range(3, 30)
            ....:       if E2.is_x_coord(F(t))]
            sage: Ps += [A(E1.lift_x(F(t)), E2(0)) for t in range(3, 30)
            ....:        if E1.is_x_coord(F(t))]
            sage: all(φ(P + Q) == φ(P) + φ(Q) for P in Ps for Q in Ps[::7])
            True
        """
        _, Fx, x = self._Fx
        O1, O2 = self()
        (P1, Q1), (P2, Q2) = kernel_gens
        P3, Q3 = kernel_gens[0] + kernel_gens[1]

        if self._is_anti_isometry_kernel(kernel_gens):
            raise ValueError("the kernel is the graph of an isomorphism "
                             "E1 -> E2; use anti_isometry22()")

        # Gluing isogeny.
        # The formulae solve R αβ + S α + T β = 1 for the Möbius map
        # ψ: α_i ↦ β_i, which fails when ψ(0) = 0.
        # Shifting the x-coordinates of E1 by c, this happens only for
        # c = -ψ^(-1)(0), so c = 0 or c = 1 works.
        F = self.base_ring()
        β1, β2, β3 = Q1[0], Q2[0], Q3[0]
        for c in (F.zero(), F.one()):
            α1, α2, α3 = P1[0] + c, P2[0] + c, P3[0] + c
            M = Matrix(F, [
                [α1 * β1, α1, β1], [α2 * β2, α2, β2], [α3 * β3, α3, β3]
            ])
            if M.det():
                break
        M_inv = M.inverse()
        R, S, T = M_inv * vector(self.base_ring(), [1, 1, 1])
        R_inv = ~R
        RD_inv = R_inv * M_inv.det()
        dα = (α1 - α2) * (α2 - α3) * (α3 - α1)
        dβ = (β1 - β2) * (β2 - β3) * (β3 - β1)
        s1, t1 = -dα * RD_inv, dβ * RD_inv
        s2, t2 = -T * R_inv, -S * R_inv
        s1_inv, t1_inv = ~s1, ~t1
        α1ʼ = (α1 - s2) * s1_inv
        α2ʼ = (α2 - s2) * s1_inv
        α3ʼ = (α3 - s2) * s1_inv
        f = s1 * (x ** 2 - α1ʼ) * (x ** 2 - α2ʼ) * (x ** 2 - α3ʼ)
        codomain = JacobianG2(f)

        def φ(P: ProductPoint) -> JacobianPoint:
            Q, R = P
            if (Q, R) in [(O1, O2), (P1, Q1), (P2, Q2), (P3, Q3)]:
                # kernel
                return codomain()

            if Q == O1:
                JQ = codomain()
            else:
                # u must be monic: Sage does not normalise it
                JQ = codomain(x ** 2 + (s2 - Q[0] - c) * s1_inv,
                              Fx(Q[1] * s1_inv))

            if R == O2:
                JR = codomain()
            elif R[0] == t2:
                # R = (t2, t1 * α±) is the image of the ramification point
                # ∞± = (1 : α± : 0), so its pullback is 2∞±.
                # ±α are precomputed with the codomain, so compare with α+.
                α_plus = codomain.curve().roots_at_infinity()[0]
                JR = codomain(Fx.one(), Fx.zero(),
                              2 if R[1] == t1 * α_plus else 0)
            else:
                u = x ** 2 - t1 / (R[0] - t2)
                v = (R[1] * t1_inv * x ** 3) % u
                JR = codomain(u, v)

            return JQ + JR
        ψ = GluingIsogeny22(self, codomain, kernel_gens, φ)
        ψ._dual_ingredients['kernel'] = (codomain(x ** 2 - α1ʼ, 0),
                                         codomain(x ** 2 - α2ʼ, 0))
        return ψ
