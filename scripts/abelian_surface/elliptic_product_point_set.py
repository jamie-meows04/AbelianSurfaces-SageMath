r"""
Points of products of elliptic curves

This module implements :class:`EllipticProductPointSet`, the set `A(K)` of
points of an :class:`EllipticProduct` `A = E_1 \times E_2` over a field `K`.
Its elements are pairs `(P_1, P_2)` of points `P_i \in E_i(K)`, with the
group law of each factor. The type alias ``ProductPoint`` is the class of
these elements.

EXAMPLES::

    sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
    sage: E1 = EllipticCurve(F, [-1, 0])
    sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
    sage: A = EllipticProduct(E1, E2)
    sage: AF = A(F); AF is A.point_homset()
    True
    sage: AF.cardinality() == E1.cardinality() * E2.cardinality()
    True
    sage: P = AF.random_element(); P + P == 2 * P
    True

AUTHORS:

- Jamie Low Jiaqi (2026): initial version.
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

from typing import TYPE_CHECKING, TypeAlias

from sage.categories.commutative_additive_groups import (
    CommutativeAdditiveGroups)
from sage.categories.homset import Hom
from sage.categories.morphism import SetMorphism
from sage.categories.sets_cat import Sets
from sage.groups.additive_abelian.additive_abelian_wrapper import (
    AdditiveAbelianGroupWrapper)
from sage.categories.category import Category
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.ring import Ring
from sage.schemes.generic.homset import SchemeHomset_points
from sage.schemes.generic.morphism import SchemeMorphism_point
from sage.schemes.generic.scheme import Scheme
from sage.sets.cartesian_product import CartesianProduct
from sage.structure.element import Element

try:
    from .abelian_surface import Int
except ImportError:
    from abelian_surface.abelian_surface import Int

if TYPE_CHECKING:
    from .elliptic_product import EllipticProduct


class EllipticProductPointSet(CartesianProduct, SchemeHomset_points):
    r"""
    The group of `K`-rational points of an :class:`EllipticProduct`
    `\mathcal{E}_1 \times \mathcal{E}_2`.

    It is the set of scheme morphisms from `\operatorname{Spec} K` to the
    product, and also the Cartesian product of the groups `\mathcal{E}_1(K)`
    and `\mathcal{E}_2(K)`. It is not built directly: use ``A(K)`` or
    ``A.point_homset(K)`` for an elliptic product ``A``.

    INPUT:

    - ``X`` -- the spectrum of a finite field `K` containing the base field

    - ``Y`` -- an :class:`EllipticProduct`

    - ``category``, ``check``, ``base`` -- as for Sage's point sets of
      schemes

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E = EllipticCurve(F, [-1, 0])
        sage: A = EllipticProduct(E, E)
        sage: V = A(F); V
        Abelian group of points on Square of y^2 = x^3 + 6142*x over GF(6143^2)
        sage: V is A.point_homset() and A.zero().parent() is V
        True
        sage: V.cartesian_factors() == (E(F), E(F))
        True

    TESTS::

        sage: isinstance(V, SchemeHomset_points)
        True
        sage: TestSuite(V).run()
        sage: loads(dumps(V)) is V
        True
    """

    class Element(CartesianProduct.Element, SchemeMorphism_point):
        r"""
        A point of an :class:`EllipticProduct`.

        It is a pair of points of the factors, and a scheme point: a morphism
        from `\operatorname{Spec} K` to the product, whose parent is the
        group of `K`-rational points.

        Unlike other elements of Cartesian products, it can be added to the
        Python integer `0`, as for points of elliptic curves, so that Python's
        :func:`sum` and Sage's group algorithms (such as
        ``AdditiveAbelianGroupWrapper``) work.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P = A.random_element()
            sage: int(0) + P == P + int(0) == P
            True
            sage: isinstance(P, SchemeMorphism_point), P.scheme() is A
            (True, True)
            sage: P.domain()
            Spectrum of Finite Field in ω of size 6143^2

        TESTS::

            sage: import builtins
            sage: builtins.sum([P, P]) == 2 * P
            True
            sage: P + 1
            Traceback (most recent call last):
            ...
            TypeError: ...
        """

        def __add__(self, other: ProductPoint | Int) -> ProductPoint:
            r"""
            Return ``self + other``, where ``other`` may be the integer `0`.

            EXAMPLES::

                sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
                sage: E = EllipticCurve(F, [-1, 0])
                sage: A = EllipticProduct(E, E)
                sage: P = A.random_element()
                sage: P + int(0) is P
                True

            TESTS::

                sage: P + P == 2 * P
                True
            """
            if isinstance(other, (int, Integer)) and not other:
                return self
            return super().__add__(other)

        def __radd__(self, other: ProductPoint | Int) -> ProductPoint:
            r"""
            Return ``other + self``, where ``other`` is the integer `0`.

            EXAMPLES::

                sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
                sage: E = EllipticCurve(F, [-1, 0])
                sage: A = EllipticProduct(E, E)
                sage: P = A.random_element()
                sage: int(0) + P is P
                True

            TESTS::

                sage: int(2) + P
                Traceback (most recent call last):
                ...
                TypeError: ...
            """
            if isinstance(other, (int, Integer)) and not other:
                return self
            return NotImplemented

        # SchemeMorphism.__mul__ would come before the arithmetic of
        # elements, e.g. in ``P * 2``
        __mul__ = Element.__mul__

        @property
        def _codomain(self) -> EllipticProduct:
            r"""
            The scheme of which ``self`` is a point.

            This is used by :meth:`scheme` and :meth:`codomain`.

            EXAMPLES::

                sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
                sage: E = EllipticCurve(F, [-1, 0])
                sage: A = EllipticProduct(E, E)
                sage: A()._codomain is A
                True
            """
            return self.parent().codomain()

        def change_ring(self, R: FiniteField) -> ProductPoint:
            r"""
            Return ``self`` as a point of the base change of its scheme to
            `R`.

            INPUT:

            - ``R`` -- finite field containing the field of definition of
              ``self``

            OUTPUT: a point of ``self.scheme().change_ring(R)``

            EXAMPLES::

                sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
                sage: E = EllipticCurve(F, [-1, 0])
                sage: A = EllipticProduct(E, E)
                sage: K = F.extension(2, 'ζ')
                sage: P = A.random_element()
                sage: Q = P.change_ring(K); Q.scheme() is A.change_ring(K)
                True

            TESTS::

                sage: Q[0].xy() == P[0].xy()
                True
            """
            return self.scheme().change_ring(R).base_change_point(self)

    def __init__(self, X: Scheme, Y: EllipticProduct,
                 category: Category | None = None, check: bool = True,
                 base: Ring = ZZ):
        r"""
        Initialise ``self``.

        See :class:`EllipticProductPointSet` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = F.extension(2, 'ζ')
            sage: A(K).value_ring() is K
            True

        TESTS::

            sage: A(K).cartesian_factors() == (E(K), E(K))
            True
            sage: A(K).category().is_subcategory(
            ....:     CommutativeAdditiveGroups().CartesianProducts())
            True
        """
        # CartesianProduct.__init__ only stores the factors and initialises
        # the parent, which is done here as for a point set of a scheme
        K = X.coordinate_ring()
        self._sets = (Y.E1(K), Y.E2(K))
        SchemeHomset_points.__init__(self, X, Y, category=category,
                                     check=check, base=base)
        self._refine_category_(
            CommutativeAdditiveGroups().CartesianProducts())

    # pickle as a point set of the scheme, so that the copy is the same
    # parent
    __reduce__ = SchemeHomset_points.__reduce__

    def _element_constructor_(self, *v: object) -> ProductPoint:
        r"""
        Return the point of ``self`` given by ``v``.

        This is used by ``self(*v)``.

        INPUT: one of the following.

        - ``(P, Q)`` or ``((P, Q),)`` -- points of the factors, each given in
          a form accepted by the groups of points of the factors

        - ``(0,)`` -- return zero

        OUTPUT: a point of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: V = EllipticProduct(E, E)(F)
            sage: V((1, 0), 0)
            ((1 : 0 : 1), (0 : 1 : 0))

        TESTS::

            sage: V([(1, 0), 0]) == V((1, 0), 0) and V(0) == V(0, 0)
            True
        """
        if len(v) == 1:
            v = v[0]
            if isinstance(v, (int, Integer)) and v == 0:
                v = (0, 0)
        return CartesianProduct._element_constructor_(self, v)

    def _coerce_map_from_(self, S: object) -> SetMorphism | bool | None:
        r"""
        Return a coercion map from ``S`` to ``self``, if there is one.

        The group of points of a product over a field `F` coerces into the
        group of points of its base change to an extension `K`, so that
        points over `F` and over `K` can be added.

        This is used by Sage's coercion model.

        INPUT:

        - ``S`` -- a parent

        OUTPUT: a map, or what :class:`CartesianProduct` returns

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = F.extension(2, 'ζ')
            sage: AK = A.change_ring(K)
            sage: AK.point_homset().has_coerce_map_from(A.point_homset())
            True
            sage: P, Q = A.random_element(), AK.random_element()
            sage: P + Q == AK.base_change_point(P) + Q == Q + P
            True

        TESTS::

            sage: A.point_homset().has_coerce_map_from(AK.point_homset())
            False
        """
        if isinstance(S, EllipticProductPointSet) and S is not self:
            A, AK = S.codomain(), self.codomain()
            F, K = S.value_ring(), self.value_ring()
            if (F is A.base_ring() and K is AK.base_ring()
                    and K.degree() > F.degree() and K.has_coerce_map_from(F)
                    and A.change_ring(K) == AK):
                return SetMorphism(Hom(S, self, Sets()),
                                   AK.base_change_point)
        return super()._coerce_map_from_(S)

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        This is used by ``repr(self)``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E, custom_name="A")
            sage: A(F)
            Abelian group of points on A
        """
        return f"Abelian group of points on {self.extended_codomain()}"

    def random_element(self) -> ProductPoint:
        r"""
        Return a uniformly random point of ``self``.

        It is :meth:`EllipticProduct.random_element` of the product over the
        field of ``self``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A(F).random_element().parent() is A(F)
            True
            sage: V = A(F.extension(2, 'ζ')); V.random_element().parent() is V
            True
        """
        P = self.extended_codomain().random_element()
        return P if P.parent() is self else self(P[0], P[1])

    def cardinality(self) -> Integer:
        r"""
        Return the number of points of ``self``.

        The alias ``order`` is also available.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A(F).cardinality() == A.order() == E.order()^2
            True
            sage: K = F.extension(2, 'ζ')
            sage: A(K).order() == E.change_ring(K).order()^2
            True
        """
        return self.extended_codomain().order()

    order = cardinality

    def is_finite(self) -> bool:
        r"""
        Return ``True``: a group of points over a finite field is finite.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: EllipticProduct(E, E)(F).is_finite()
            True
        """
        return True

    def abelian_group(self) -> AdditiveAbelianGroupWrapper:
        r"""
        Return the group structure of ``self``.

        It is :meth:`AbelianSurface.abelian_group` of the product over the
        field of ``self``, so for an extension `K` its points are those of
        the base change to `K`.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A(F).abelian_group().invariants() == (
            ....:     A.abelian_group().invariants())
            True
        """
        return self.extended_codomain().abelian_group()

    def construction(self) -> None:
        r"""
        Return ``None``: ``self`` is not built by a construction functor.

        The construction of a Cartesian product would give a plain Cartesian
        product of the factors, without the structure of ``self``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: EllipticProduct(E, E)(F).construction() is None
            True
        """
        return None


#: a point of an :class:`EllipticProduct`
ProductPoint: TypeAlias = EllipticProductPointSet.Element
