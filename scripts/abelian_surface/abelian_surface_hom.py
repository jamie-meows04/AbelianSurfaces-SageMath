r"""
Morphisms of abelian surfaces

This module implements the morphisms of the abelian surfaces of
:mod:`abelian_surface`: Jacobians of genus-2 curves
(:class:`HyperellipticJacobian_g2_generic`) and products of elliptic curves
(:class:`EllipticProduct`).

- :class:`AbelianSurfaceHomset`: the set of morphisms between two surfaces;
- :class:`AbelianSurfaceHom`: the base class, with evaluation at points,
  composition with ``*``, the kernel generators,
  :meth:`AbelianSurfaceHom.matrix_on_subgroup` and the dual isogeny
  :meth:`AbelianSurfaceHom.dual`;
- :class:`AbelianSurfaceIsogeny22` and its subclasses
  :class:`RichelotIsogeny`, :class:`SplittingIsogeny`,
  :class:`GluingIsogeny`, :class:`ProductIsogeny22` and
  :class:`AntiIsometryIsogeny`, for the four kinds of `(2,2)`-isogenies and
  the anti-isometry of a product;
- :class:`AbelianSurfaceIsomorphism`: isomorphisms, e.g., changes of model;
- :class:`AbelianSurfaceHom_composite`: chains of isogenies, as returned by
  :meth:`AbelianSurface.isogeny`.

The morphisms are created by the methods of the surfaces, e.g.,
:meth:`HyperellipticJacobian_g2_generic.isogeny22` or
:meth:`AbelianSurface.isogeny`, and not directly.

EXAMPLES::

    sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
    sage: x = polygen(F)
    sage: J = HyperellipticJacobian_g2_generic(x^6 + 2*x^5 + 3*x + 7)
    sage: φ = J.isogeny22(J.max_iso_22_subgroup_gens()[0])
    sage: isinstance(φ, AbelianSurfaceHom), φ.reduced_degree()
    (True, 2)
    sage: D = J.lift_xx(F(2), F(3))
    sage: φ(D + D) == φ(D) + φ(D)
    True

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

from typing import TYPE_CHECKING, Any

from sage.arith.functions import lcm
from sage.categories.homset import Homset
from sage.categories.morphism import Morphism
from sage.misc.cachefunc import cached_method
from sage.misc.misc_c import prod
from sage.rings.integer import Integer

if TYPE_CHECKING:
    # Only for annotations: abelian_surface imports this module.
    from .abelian_surface import (
        AbelianSurface, Int, KernelGens, Mat, PointMap, Points, SurfacePoint)
    from sage.rings.finite_rings.finite_field_base import FiniteField


class AbelianSurfaceHomset(Homset):
    r"""
    The set of morphisms between two principally polarised abelian surfaces.

    This is the parent of every :class:`AbelianSurfaceHom`. Its category is
    the meet of the categories of the domain and the codomain, so that it
    also exists between a Jacobian and a product of elliptic curves. It is
    not cached: Jacobians of the same curve compare equal even when they
    carry different data (e.g. invariants), and each map must keep its own
    domain and codomain.

    INPUT:

    - ``domain``, ``codomain`` -- :class:`AbelianSurface`

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E = EllipticCurve(F, [-1, 0])
        sage: A = EllipticProduct(E, E)
        sage: φ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
        sage: isinstance(φ.parent(), AbelianSurfaceHomset)
        True
        sage: φ.parent().domain() is A
        True

    TESTS::

        sage: H = AbelianSurfaceHomset(A, A); H.codomain() is A
        True
    """

    def __init__(self, domain: AbelianSurface, codomain: AbelianSurface):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceHomset` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: AbelianSurfaceHomset(J, J).category()
            Category of endsets of Jacobians over Finite Field in ω of size
            6143^2

        TESTS::

            sage: AbelianSurfaceHomset(J, J).domain() is J
            True
        """
        category = domain.category()._meet_(codomain.category())
        super().__init__(domain, codomain, category=category, check=False)

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        This is used by ``repr(self)``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E, custom_name="A")
            sage: AbelianSurfaceHomset(A, A)
            Set of morphisms of principally polarised abelian surfaces from A
            to A

        TESTS::

            sage: str(AbelianSurfaceHomset(A, A)).startswith("Set of")
            True
        """
        return ("Set of morphisms of principally polarised abelian surfaces "
                f"from {self.domain()} to {self.codomain()}")


class AbelianSurfaceHom(Morphism):
    r"""
    Base class for morphisms of principally polarised abelian surfaces.

    A morphism `\varphi: \mathcal{A} \to \mathcal{A}'` between
    :class:`AbelianSurface` objects (Jacobians of genus-2 curves and products
    of elliptic curves), compatible with their principal polarisations: the
    canonical polarisation of a Jacobian and the product polarisation of a
    product. Then `\varphi` pulls the polarisation of `\mathcal{A}'` back to
    `d` times that of `\mathcal{A}`, its *reduced degree*, and
    `\deg \varphi = d^2`.

    This mirrors :class:`~sage.schemes.elliptic_curves.hom.EllipticCurveHom`:
    the maps actually computed are

    - :class:`AbelianSurfaceIsogeny22` (one `(2,2)`-step) and its subclasses
      :class:`RichelotIsogeny`, :class:`SplittingIsogeny`,
      :class:`GluingIsogeny`, :class:`ProductIsogeny22` and
      :class:`AntiIsometryIsogeny`;
    - :class:`AbelianSurfaceIsomorphism` (a change of model, reduced degree
      `1`);
    - :class:`AbelianSurfaceHom_composite`, a chain of the above.

    Maps compose with ``*`` as in Sage: ``ψ * φ`` is `\psi \circ \varphi`.
    They are usually created by the ``isogeny``, ``isogeny22`` and
    ``isomorphism`` methods of :class:`AbelianSurface`.

    INPUT:

    - ``domain``, ``codomain`` -- :class:`AbelianSurface`

    - ``reduced_degree`` -- integer (default: ``1``)

    - ``kernel_gens`` -- tuple (default: ``()``); generators of the kernel

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
        sage: φ = J.isogeny22((x, x^2 - 1)); φ
        (2,2)-isogeny from Jacobian of Hyperelliptic Curve over Finite Field in
        ω of size 6143^2 defined by y^2 = x^5 + 6142*x to Jacobian of
        Hyperelliptic Curve over Finite Field in ω of size 6143^2 defined by
        y^2 = ...
        sage: ψ = φ.codomain().isogeny22()
        sage: χ = ψ * φ; χ.degree(), χ.reduced_degree()
        (16, 4)
        sage: D = J.lift_xx(F(2), F(3))
        sage: χ(D) == ψ(φ(D))
        True

    TESTS::

        sage: isinstance(χ, AbelianSurfaceHom), χ.parent().domain() is J
        (True, True)
    """

    def __init__(
        self,
        domain: AbelianSurface,
        codomain: AbelianSurface,
        reduced_degree: Integer = 1,
        kernel_gens: KernelGens = ()
    ):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceHom` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = AbelianSurfaceHom(J, J, 3)
            sage: φ.degree(), φ.reduced_degree()
            (9, 3)

        TESTS::

            sage: φ.kernel_gens()
            ()
        """
        super().__init__(AbelianSurfaceHomset(domain, codomain))
        self._reduced_degree: Integer = Integer(reduced_degree)
        self._kernel_gens: KernelGens = tuple(kernel_gens)
        # Data saved by the constructor of ``self`` to speed up dual()
        self._dual_ingredients: dict[str, Any] = {}
        # Base changes of ``self``, by field (see change_ring())
        self._extensions: dict[FiniteField, AbelianSurfaceHom] = {}
        # Isogenous surfaces over the same field share their Frobenius
        # polynomial, so pass on a cached one
        if domain.base_ring() is codomain.base_ring():
            χ1 = domain.frobenius_polynomial.cache
            χ2 = codomain.frobenius_polynomial.cache
            if χ1 is not None and χ2 is None:
                codomain.frobenius_polynomial.set_cache(χ1)
            elif χ2 is not None and χ1 is None:
                domain.frobenius_polynomial.set_cache(χ2)

    def degree(self) -> Integer:
        r"""
        Return the degree of ``self``, the square of its reduced degree.

        The alias ``deg`` is also available.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φ.degree()
            4

        TESTS::

            sage: J.isomorphism(J, lambda D: D).deg()
            1
        """
        return self._reduced_degree ** 2

    deg = degree

    def reduced_degree(self) -> Integer:
        r"""
        Return the reduced degree `d = \sqrt{\deg \varphi}` of ``self``.

        The isogeny pulls the principal polarisation of the codomain back to
        `d` times that of the domain; a `(2^n, 2^n)`-isogeny has reduced degree
        `2^n`. The alias ``degrd`` is also available.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φ.reduced_degree()
            2

        TESTS::

            sage: φ.degrd() ** 2 == φ.degree()
            True
        """
        return self._reduced_degree

    degrd = reduced_degree

    def kernel_gens(self) -> KernelGens:
        r"""
        Return the stored generators of the kernel of ``self``.

        OUTPUT: a tuple of points of the domain (empty for an isomorphism)

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: [φ(G) == φ.codomain()() for G in φ.kernel_gens()]
            [True, True]

        TESTS::

            sage: J.isomorphism(J, lambda D: D).kernel_gens()
            ()
        """
        return self._kernel_gens

    def factors(self) -> list[AbelianSurfaceHom]:
        r"""
        Return the factors of ``self``, in the order in which they are applied.

        The aliases ``list`` and ``chain`` are also available.

        OUTPUT: a list of :class:`AbelianSurfaceIsogeny22` and
        :class:`AbelianSurfaceIsomorphism`

        EXAMPLES:

        A Richelot isogeny on a curve which is not of type 1 is a change of
        model followed by a Richelot isogeny of type-1 curves::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: [type(ψ).__name__ for ψ in φ.factors()]
            ['AbelianSurfaceIsomorphism', 'RichelotIsogeny']

        TESTS::

            sage: φ.list() == φ.chain() == φ.factors()
            True
            sage: φ[-1] is φ.factors()[-1]
            True
        """
        return [self]

    list = factors
    chain = factors

    def __getitem__(self, index: Int) -> AbelianSurfaceHom:
        r"""
        Return the factor of ``self`` with index ``index``.

        INPUT:

        - ``index`` -- integer

        OUTPUT: an element of :meth:`factors`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: type(φ[0]).__name__
            'AbelianSurfaceIsomorphism'

        TESTS::

            sage: φ[1] is φ.factors()[1]
            True
        """
        return self.factors()[index]

    def __call__(
        self,
        P: SurfacePoint
    ) -> SurfacePoint:
        r"""
        Return the image of the point ``P`` under ``self``.

        The point ``P`` may be defined over a subfield or an extension `K` of
        the base field of the domain. A point over a subfield is first moved
        to the domain with ``base_change_point``. A point over an extension
        is mapped by the base change :meth:`change_ring` of ``self`` to `K`,
        and its image is a point of the base change of the codomain to `K`.

        INPUT:

        - ``P`` -- a point of the domain (a divisor class or a point of an
          elliptic product), possibly over a subfield or an extension of its
          base field

        OUTPUT: a point of the codomain, or of its base change to the field
        of ``P``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ(D).parent() is φ.codomain().point_homset()
            True

        A point over an extension is mapped through the base change of
        ``self``::

            sage: K = F.extension(2, 'β')
            sage: P = J.change_ring(K).random_element()
            sage: Q = φ(P); Q.parent() is φ.codomain().change_ring(K).point_homset()
            True
            sage: φ(2 * P) == 2 * Q
            True
            sage: φ.dual()(Q) == 2 * P
            True

        TESTS::

            sage: φ(J(x, 0)) == φ(J(x^2 - 1, 0)) == φ.codomain()()
            True

        A point of the base change to `K` of a point over the base field::

            sage: φ(J.change_ring(K).base_change_point(D)) == (
            ....:     φ.codomain().change_ring(K).base_change_point(φ(D)))
            True
        """
        D = self.domain()
        F, K = D.base_ring(), D._point_field(P)
        if K is F or K == F:
            return self._call_(P)
        if F.has_coerce_map_from(K):
            return self._call_(D.base_change_point(P))
        φ = self.change_ring(K)
        return φ._call_(φ.domain().base_change_point(P))

    def _call_(self, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return the image of ``P`` under ``self``.

        The base class has no factors and acts as the identity.

        This is used by ``self(P)``, through Sage's ``Map.__call__``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: D = J.lift_xx(F(2), F(3))
            sage: AbelianSurfaceHom(J, J)(D) == D
            True

        TESTS::

            sage: AbelianSurfaceHom(J, J)._call_(J()) == J()
            True
        """
        return P

    def change_ring(self, K: FiniteField) -> AbelianSurfaceHom:
        r"""
        Return the base change of ``self`` to the field `K`.

        Its domain and codomain are the base changes to `K` given by
        ``change_ring`` (without keyword arguments) of the domain and the
        codomain of ``self``, or the domain and codomain themselves when `K`
        is a subfield of their base fields. Base changes are cached, so the
        base changes of composable maps compose. The alias ``base_extend``
        is also available.

        Isomorphisms are base changed with the data from which their dual is
        computed, and otherwise found among the isomorphisms of the base
        changes. An isogeny is recomputed over `K` from its kernel and
        composed with the isomorphism to the base change of its codomain
        which agrees with ``self`` on random points over the base field.

        Points over `K` are mapped with the base change automatically (see
        :meth:`__call__`).

        INPUT:

        - ``K`` -- finite field, an extension of the base fields of the
          domain and codomain constructed with a coercion from them (e.g.,
          with ``F.extension(n)``)

        OUTPUT: an :class:`AbelianSurfaceHom` from the base change of the
        domain to that of the codomain

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: K = F.extension(2, 'β')
            sage: φK = φ.change_ring(K)
            sage: φK.domain() is J.change_ring(K)
            True
            sage: φK.codomain() is φ.codomain().change_ring(K)
            True
            sage: D = J.lift_xx(F(2), F(3))
            sage: φK(φK.domain().base_change_point(D)) == (
            ....:     φK.codomain().base_change_point(φ(D)))
            True
            sage: P = φK.domain().random_element()
            sage: φK.dual()(φK(P)) == 2 * P
            True

        A chain through a product of elliptic curves::

            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: G = A.max_iso_22_subgroup_gens()[0]
            sage: χ = A.isogeny22(G); B = χ.codomain()
            sage: χ = B.isogeny22(B.max_iso_22_subgroup_gens()[1]) * χ
            sage: P = A.change_ring(K).random_element()
            sage: χ.dual()(χ(P)) == 4 * P
            True

        TESTS::

            sage: φ.change_ring(K) is φK, φ.base_extend(F) is φ
            (True, True)
            sage: φK.change_ring(F) is φK
            True
        """
        if K in self._extensions:
            return self._extensions[K]
        D, C = self.domain(), self.codomain()
        if D._extension(K) is D and C._extension(K) is C:
            return self
        φ = self._change_ring(K)
        self._extensions[K] = φ
        return φ

    base_extend = change_ring

    def _change_ring(self, K: FiniteField) -> AbelianSurfaceHom:
        r"""
        Return the base change of ``self`` to the field `K`, which is not a
        subfield of the base fields of both the domain and the codomain.

        See :meth:`change_ring` for the method. Subclasses whose maps have no
        dual ingredients or kernel generators may override this.

        This is used by :meth:`change_ring`.

        INPUT:

        - ``K`` -- finite field

        OUTPUT: an :class:`AbelianSurfaceHom`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: K = F.extension(2, 'β')
            sage: γ = J.transform_to_type_1((x, x^2 - 1))
            sage: γK = γ._change_ring(K)
            sage: P = γK.domain().random_element()
            sage: γK.dual()(γK(P)) == P
            True

        TESTS:

        An isomorphism with no known inverse is found among the
        isomorphisms of the base changes::

            sage: ι = J.isomorphism(J, lambda D: -D)
            sage: ι._change_ring(K)(P) == -P
            True
            sage: AbelianSurfaceHom(J, J, 3)._change_ring(K)(P) == P
            True
        """
        D, C = self.domain(), self.codomain()
        DK, CK = D._extension(K), C._extension(K)
        ingredients = self._dual_ingredients
        if type(self) is AbelianSurfaceHom:
            # the base class acts as the identity
            return AbelianSurfaceHom(DK, CK, self._reduced_degree,
                                     self._change_points(DK))
        if self._reduced_degree == 1:
            if 'identity' in ingredients:
                ι = AbelianSurfaceIsomorphism(DK, CK, lambda P: P)
                ι._dual_ingredients['identity'] = True
                return ι
            if 'base_change' in ingredients:
                return AbelianSurfaceIsomorphism._base_change(DK, CK)
            if 'mobius' in ingredients:
                M, e = ingredients['mobius']
                F = DK.base_ring()
                return DK.mobius_isomorphism(CK, tuple(F(c) for c in M),
                                             F(e))
            if 'product' in ingredients:
                ι = self._change_ring_product(DK, CK)
                if ι is not None:
                    return ι
            if 'factors' in ingredients:
                first, second = ingredients['factors']
                return second.change_ring(K)._composition_(
                    first.change_ring(K), None)
            return self._matching_isomorphism(DK.isomorphisms(CK), DK, CK)
        if not self._kernel_gens:
            raise NotImplementedError("the base change of a map with no "
                                      "kernel generators is not known")
        ψ = DK.isogeny22(self._change_points(DK))
        B = ψ.codomain()
        candidates = [AbelianSurfaceIsomorphism._base_change(B, CK)]
        ι = self._matching_isomorphism(candidates, DK, CK, ψ,
                                       raise_error=False)
        if ι is None:
            ι = self._matching_isomorphism(B.isomorphisms(CK), DK, CK, ψ)
        return AbelianSurfaceHom_composite.from_factors(
            [ψ, ι], ψ.kernel_gens())

    def _change_points(self, DK: AbelianSurface) -> KernelGens:
        r"""
        Return the kernel generators of ``self`` as points of ``DK``, or
        ``()`` if they are not defined over its base field.

        This is used by :meth:`change_ring`.

        INPUT:

        - ``DK`` -- the base change of the domain of ``self``

        OUTPUT: a tuple of points of ``DK``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: JK = J.change_ring(F.extension(2, 'β'))
            sage: all(G.parent() is JK.point_homset()
            ....:     for G in φ._change_points(JK))
            True

        TESTS::

            sage: AbelianSurfaceHom(J, J)._change_points(JK)
            ()
        """
        try:
            return tuple(DK.base_change_point(G) for G in self._kernel_gens)
        except (TypeError, ValueError):
            return ()

    def _change_ring_product(self, DK: AbelianSurface,
                             CK: AbelianSurface
                             ) -> AbelianSurfaceIsomorphism | None:
        r"""
        Return the base change from ``DK`` to ``CK`` of ``self``, a product of
        isomorphisms of elliptic curves, or ``None`` if a factor is not a
        Weierstraß isomorphism.

        This is used by :meth:`change_ring`.

        INPUT:

        - ``DK``, ``CK`` -- the base changes of the domain and codomain

        OUTPUT: an :class:`AbelianSurfaceIsomorphism` or ``None``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: A = EllipticProduct(E1, E2)
            sage: AK = A.change_ring(F.extension(2, 'β'))
            sage: σ = A.swap()
            sage: σK = σ._change_ring_product(AK, σ.codomain().change_ring(
            ....:     AK.base_ring()))
            sage: P = AK.random_element()
            sage: σK(P) == σK.codomain()(P[1], P[0])
            True

        TESTS::

            sage: σK.dual()(σK(P)) == P
            True
        """
        from sage.schemes.elliptic_curves.weierstrass_morphism import (
            WeierstrassIsomorphism)
        γ1, γ2, swap = self._dual_ingredients['product']
        targets = (CK.E2, CK.E1) if swap else (CK.E1, CK.E2)
        γs = []
        for γ, E, Eʼ in zip((γ1, γ2), (DK.E1, DK.E2), targets):
            if γ is None:
                γs.append(None)
            elif isinstance(γ, WeierstrassIsomorphism):
                γs.append(WeierstrassIsomorphism(E, γ.tuple(), Eʼ))
            else:
                return None
        return DK._product_isomorphism(CK, *γs, swap)

    def _matching_isomorphism(
        self,
        candidates: list[AbelianSurfaceIsomorphism],
        DK: AbelianSurface,
        CK: AbelianSurface,
        ψ: AbelianSurfaceHom | None = None,
        raise_error: bool = True
    ) -> AbelianSurfaceHom | None:
        r"""
        Return the first map ``ι`` of ``candidates`` such that ``ι * ψ`` is
        the base change of ``self``, tested on three random points over the
        base field of the domain.

        If ``ψ`` is ``None``, the candidates themselves are tested.

        This is used by :meth:`change_ring`.

        INPUT:

        - ``candidates`` -- list of isomorphisms from the codomain of ``ψ``
          (or from ``DK``) to ``CK``

        - ``DK``, ``CK`` -- the base changes of the domain and codomain

        - ``ψ`` -- (default: ``None``) a map with domain ``DK``

        - ``raise_error`` -- boolean (default: ``True``); whether to raise an
          error, or return ``None``, if no candidate matches

        OUTPUT: an :class:`AbelianSurfaceIsomorphism` or ``None``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: JK = J.change_ring(F.extension(2, 'β'))
            sage: ι = J.isomorphism(J, lambda D: -D)
            sage: ιK = ι._matching_isomorphism(JK.isomorphisms(JK), JK, JK)
            sage: P = JK.random_element(); ιK(P) == -P
            True

        TESTS::

            sage: ι._matching_isomorphism([], JK, JK, raise_error=False)
            sage: ι._matching_isomorphism([], JK, JK)
            Traceback (most recent call last):
            ...
            ValueError: no isomorphism of the base changes matches this map
        """
        D = self.domain()
        tests = []
        for _ in range(3):
            T = D.random_element()
            TK = DK.base_change_point(T)
            tests.append((TK if ψ is None else ψ._call_(TK),
                          CK.base_change_point(self(T))))
        for ι in candidates:
            try:
                if all(ι._call_(S) == SK for S, SK in tests):
                    return ι
            except (ArithmeticError, TypeError, ValueError):
                continue
        if raise_error:
            raise ValueError("no isomorphism of the base changes matches "
                             "this map")
        return None

    def _composition_(self, right: AbelianSurfaceHom,
                      homset: Any) -> AbelianSurfaceHom:
        r"""
        Return the composite of ``right`` followed by ``self``.

        This is called by ``self * right``. Two isomorphisms compose to an
        isomorphism; otherwise the result is an
        :class:`AbelianSurfaceHom_composite`.

        This is used by ``left * right`` and
        :meth:`pre_compose`/:meth:`post_compose`, through Sage's
        ``Map.__mul__``.

        INPUT:

        - ``right`` -- an :class:`AbelianSurfaceHom` whose codomain is the
          domain of ``self``

        - ``homset`` -- ignored; the result lies in an
          :class:`AbelianSurfaceHomset`

        OUTPUT: an :class:`AbelianSurfaceHom`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: ψ = φ.codomain().isogeny22()
            sage: χ = ψ * φ; type(χ).__name__, len(χ.factors())
            ('AbelianSurfaceHom_composite', 4)
            sage: ι = J.isomorphism(J, lambda D: -D)
            sage: type(ι * ι).__name__
            'AbelianSurfaceIsomorphism'

        TESTS::

            sage: φ * ψ
            Traceback (most recent call last):
            ...
            TypeError: self (=...) domain must equal right (=...) codomain
        """
        if not isinstance(right, AbelianSurfaceHom):
            return NotImplemented
        if (isinstance(self, AbelianSurfaceIsomorphism)
                and isinstance(right, AbelianSurfaceIsomorphism)):
            ι = AbelianSurfaceIsomorphism(
                right.domain(), self.codomain(),
                lambda P: self._map(right._map(P)))
            ι._dual_ingredients['factors'] = (right, self)
            return ι
        return AbelianSurfaceHom_composite.from_factors([right, self])

    def matrix_on_subgroup(self, domain_basis: Points,
                           codomain_basis: Points | None = None,
                           n: Int | None = None
                           ) -> Mat:
        r"""
        Return the matrix of ``self`` restricted to `n`-torsion subgroups.

        The `i`-th column holds the coordinates of the image of the `i`-th
        point of ``domain_basis`` in ``codomain_basis``. They are computed
        with the Weil pairing of the codomain (see
        :meth:`AbelianSurface._basis_coordinates`).

        INPUT:

        - ``domain_basis`` -- basis of the `n`-torsion of the domain, e.g.,
          from :meth:`AbelianSurface.symplectic_torsion_basis`

        - ``codomain_basis`` -- basis of the `n`-torsion of the codomain, or
          ``None`` (default) for ``domain_basis`` when ``self`` is an
          endomorphism

        - ``n`` -- positive integer or ``None`` (default); the order of the
          points of ``domain_basis``, computed if ``None``

        OUTPUT: a `4 \times 4` matrix over ``Zmod(n)``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: B = A.symplectic_torsion_basis(8)
            sage: γ = A.isogeny22((4 * B[0], 4 * B[1]))
            sage: J = γ.codomain()
            sage: M = γ.matrix_on_subgroup(B, J.symplectic_torsion_basis(8))
            sage: M.parent()
            Full MatrixSpace of 4 by 4 dense matrices over Ring of integers
            modulo 8
            sage: Ω = matrix(Zmod(8), [[0, 0, 1, 0], [0, 0, 0, 1],
            ....:                      [-1, 0, 0, 0], [0, -1, 0, 0]])
            sage: M.transpose() * Ω * M == 2 * Ω
            True

        TESTS::

            sage: ι = A.isomorphism(A, lambda P: -P)
            sage: ι.matrix_on_subgroup(B) == -identity_matrix(Zmod(8), 4)
            True
            sage: γ.matrix_on_subgroup(B)
            Traceback (most recent call last):
            ...
            ValueError: codomain_basis is needed unless self is an
            endomorphism
        """
        codomain = self.codomain()
        if codomain_basis is None:
            if codomain is not self.domain():
                raise ValueError("codomain_basis is needed unless self is "
                                 "an endomorphism")
            codomain_basis = domain_basis
        if n is None:
            n = lcm([self.domain()._order_of(P) for P in domain_basis])
        images = tuple(self(P) for P in domain_basis)
        return codomain._basis_coordinates(images, codomain_basis, n)

    def post_compose(
        self,
        other: AbelianSurfaceHom,
        kernel_gens: KernelGens | None = None
    ) -> AbelianSurfaceHom:
        r"""
        Return the composite of ``self`` followed by ``other``.

        This is ``other * self``, with the kernel generators of the composite
        set to ``kernel_gens``.

        INPUT:

        - ``other`` -- an :class:`AbelianSurfaceHom` whose domain is the
          codomain of ``self``

        - ``kernel_gens`` -- tuple or ``None`` (default); generators of the
          kernel of the composite, which are stored, not computed. If
          ``None``, those of ``self`` are kept

        OUTPUT: an :class:`AbelianSurfaceHom`

        .. WARNING::

            The kernel of the composite is not computed. If ``self`` and
            ``other`` both have nontrivial kernel, ``kernel_gens`` must be
            given; otherwise :meth:`kernel_gens` of the result wrongly
            returns the kernel generators of ``self`` alone, not those of the
            composite isogeny. Leaving it as ``None`` is only correct when
            ``other`` is an isomorphism.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: ψ = φ.codomain().isogeny22()
            sage: χ = φ.post_compose(ψ)
            sage: D = J.lift_xx(F(2), F(3))
            sage: χ(D) == ψ(φ(D)), χ.reduced_degree()
            (True, 4)

        TESTS::

            sage: φ.post_compose(ψ, (J(),)).kernel_gens()
            ((1, 0),)
        """
        χ = other * self
        χ._kernel_gens = tuple(self._kernel_gens if kernel_gens is None
                               else kernel_gens)
        return χ

    def pre_compose(
        self,
        other: AbelianSurfaceHom,
        kernel_gens: KernelGens | None = None
    ) -> AbelianSurfaceHom:
        r"""
        Return the composite of ``other`` followed by ``self``.

        This is ``self * other``, with the kernel generators of the composite
        set to ``kernel_gens``.

        INPUT:

        - ``other`` -- an :class:`AbelianSurfaceHom` whose codomain is the
          domain of ``self``

        - ``kernel_gens`` -- tuple or ``None`` (default); generators of the
          kernel of the composite, which are stored, not computed. If
          ``None``, those of ``other`` are kept

        OUTPUT: an :class:`AbelianSurfaceHom`

        .. WARNING::

            The kernel of the composite is not computed. If ``self`` and
            ``other`` both have nontrivial kernel, ``kernel_gens`` must be
            given; otherwise :meth:`kernel_gens` of the result wrongly
            returns the kernel generators of ``other`` alone, not those of the
            composite isogeny. Leaving it as ``None`` is only correct when
            ``self`` is an isomorphism.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: ψ = φ.codomain().isogeny22()
            sage: χ = ψ.pre_compose(φ)
            sage: D = J.lift_xx(F(2), F(3))
            sage: χ(D) == ψ(φ(D))
            True

        TESTS::

            sage: len(χ.kernel_gens())
            2
        """
        χ = self * other
        χ._kernel_gens = tuple(other._kernel_gens if kernel_gens is None
                               else kernel_gens)
        return χ

    def dual(self) -> AbelianSurfaceHom:
        r"""
        Return the dual isogeny of ``self``.

        The dual `\hat\varphi` of an isogeny `\varphi` of reduced degree `d`
        (with respect to the principal polarisations) satisfies `\hat\varphi
        \circ \varphi = [d]` and `\varphi \circ \hat\varphi = [d]`; for an
        isomorphism it is the inverse. It is computed by the subclasses, from
        the data which their constructors save in the dictionary
        ``_dual_ingredients``. The dual of the dual is ``self``.

        OUTPUT: an :class:`AbelianSurfaceHom` from the codomain of ``self``
        to its domain

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φ̂ = φ.dual(); φ̂.domain() is φ.codomain()
            True
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ̂(φ(D)) == 2 * D
            True

        TESTS::

            sage: AbelianSurfaceHom(J, J, 3).dual()
            Traceback (most recent call last):
            ...
            NotImplementedError: the dual of this map is not known
        """
        raise NotImplementedError("the dual of this map is not known")

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        This is used by ``repr(self)``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     x^5 - x, custom_name="J")
            sage: J.isomorphism(J, lambda D: D)
            Polarised isomorphism from J to J
            sage: φ = J.isogeny22((x, x^2 - 1)); φ.codomain().rename("J'"); φ
            (2,2)-isogeny from J to J'

        TESTS::

            sage: AbelianSurfaceHom(J, J, 4, (J(), J()))
            (4,4)-isogeny from J to J
            sage: AbelianSurfaceHom(J, J, 4)
            Isogeny of reduced degree 4 from J to J
        """
        d = self._reduced_degree
        X, Y = self.domain(), self.codomain()
        if d == 1:
            return f"Polarised isomorphism from {X} to {Y}"
        if d == 2 or len(self._kernel_gens) == 2:
            return f"({d},{d})-isogeny from {X} to {Y}"
        return f"Isogeny of reduced degree {d} from {X} to {Y}"

    def __eq__(self, other: Any) -> bool:
        r"""
        Return whether ``self`` and ``other`` are the same map.

        Two maps are equal if they have the same domain, codomain and factors
        (compared by identity); this does not decide equality of maps given by
        different formulae. Maps in different homsets can be compared, so
        this is not done through coercion.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φ == φ, φ == J.isogeny22((x, x^2 - 1))
            (True, False)

        TESTS::

            sage: φ != φ
            False
        """
        if not isinstance(other, AbelianSurfaceHom):
            return False
        return (self.domain() is other.domain()
                and self.codomain() is other.codomain()
                and len(self.factors()) == len(other.factors())
                and all(a is b for a, b in zip(self.factors(),
                                               other.factors())))

    def __ne__(self, other: Any) -> bool:
        r"""
        Return whether ``self`` and ``other`` are different maps.

        See :meth:`__eq__`.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φ != J.isogeny22((x, x^2 - 1))
            True

        TESTS::

            sage: φ != φ
            False
        """
        return not self == other

    def __hash__(self) -> int:
        r"""
        Return a hash of ``self``, consistent with :meth:`__eq__`.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: hash(φ) == hash(φ)
            True

        TESTS::

            sage: len({φ, φ})
            1
        """
        return hash(tuple(id(ψ) for ψ in self.factors()))


class AbelianSurfaceIsogeny22(AbelianSurfaceHom):
    r"""
    A `(2,2)`-isogeny of principally polarised abelian surfaces, given by an
    explicit map on points.

    This is the base class of the step types :class:`RichelotIsogeny`,
    :class:`SplittingIsogeny`, :class:`GluingIsogeny`,
    :class:`ProductIsogeny22` and :class:`AntiIsometryIsogeny`. Instances are
    created by the ``isogeny22`` methods of :class:`AbelianSurface` and the
    methods for each step type.

    INPUT:

    - ``domain``, ``codomain`` -- :class:`AbelianSurface`

    - ``kernel_gens`` -- pair of points of ``domain`` generating the kernel

    - ``map`` -- function from points of ``domain`` to points of ``codomain``

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: A, B, C, E = F(3), F(5), F(7), F(1)
        sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
        sage: J = HyperellipticJacobian_g2_generic(f, type_1_inv=(A, B, C, E))
        sage: φ = J.richelot22()
        sage: isinstance(φ, AbelianSurfaceIsogeny22), φ.factors() == [φ]
        (True, True)

    TESTS::

        sage: φ.degree(), len(φ.kernel_gens())
        (4, 2)
    """

    def __init__(
        self,
        domain: AbelianSurface,
        codomain: AbelianSurface,
        kernel_gens: KernelGens,
        map: PointMap
    ):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceIsogeny22` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: K = (J(x, 0), J(x^2 - 1, 0))
            sage: φ = AbelianSurfaceIsogeny22(J, J, K, lambda D: 2 * D)
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ(D) == 2 * D
            True

        TESTS::

            sage: φ.reduced_degree()
            2
        """
        super().__init__(domain, codomain, 2, kernel_gens)
        self._map: PointMap = map

    def _call_(self, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return the image of ``P`` under ``self``.

        This is used by ``self(P)``, through Sage's ``Map.__call__``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = AbelianSurfaceIsogeny22(J, J, (), lambda D: -D)
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ._call_(D) == -D
            True

        TESTS::

            sage: φ._call_(J()) == J()
            True
        """
        return self._map(P)

    @cached_method
    def dual(self) -> AbelianSurfaceHom:
        r"""
        Return the dual isogeny `\hat\varphi` of ``self``, with
        `\hat\varphi \circ \varphi = [2]`.

        Its kernel is `\varphi(\mathcal{A}[2])`. The constructors of
        :class:`RichelotIsogeny`, :class:`SplittingIsogeny` and
        :class:`GluingIsogeny` save generators of it in
        ``_dual_ingredients['kernel']``, read off their formulae; otherwise
        the images of the rational `2`-torsion points are used. Then
        `\hat\varphi = \iota \circ \psi`, where `\psi` is the `(2,2)`-isogeny
        from the codomain with that kernel and `\iota` is the isomorphism
        from the codomain of `\psi` to the domain of ``self`` (see
        ``isomorphisms``) with `\iota(\psi(\varphi(P))) = 2P` on random
        points `P`.

        If `\psi` is computed over an extension of the base field, so is
        `\hat\varphi`; its last factor descends the images to the domain of
        ``self`` when they are rational, and otherwise returns them as points
        of the base change of the domain.

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `2`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = F(3), F(5), F(7), F(1)
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(A, B, C, E))
            sage: φ = J.richelot22(); φ̂ = φ.dual()
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ̂(φ(D)) == 2 * D
            True
            sage: D2 = φ.codomain().random_element()
            sage: φ(φ̂(D2)) == 2 * D2
            True
            sage: φ̂.dual() is φ
            True

        TESTS::

            sage: [φ̂(G) == J() for G in φ̂.kernel_gens()]
            [True, True]
            sage: φ = AbelianSurfaceIsogeny22(J, J, (), lambda D: 2 * D)
            sage: φ.dual()
            Traceback (most recent call last):
            ...
            NotImplementedError: the rational 2-torsion images do not
            generate the kernel of the dual
        """
        Kʼ = self._dual_ingredients.get('kernel')
        if Kʼ is None:
            Kʼ = self._rational_dual_kernel()
        return self._dual_from_kernel(Kʼ)

    def _rational_dual_kernel(self) -> KernelGens:
        r"""
        Return generators of `\varphi(\mathcal{A}[2])` among the images of
        the rational `2`-torsion points of the domain.

        This is used by :meth:`dual` when the constructor saved no kernel.

        OUTPUT: a pair of points of the codomain

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = F(3), F(5), F(7), F(1)
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(A, B, C, E))
            sage: φ = J.richelot22()
            sage: Kʼ = φ._rational_dual_kernel()
            sage: φ̂ = φ.dual()
            sage: [φ̂(G) == J() for G in Kʼ]
            [True, True]

        TESTS::

            sage: Kʼ[0] != Kʼ[1] and Kʼ[0] != φ.codomain()() != Kʼ[1]
            True
        """
        A, B = self.domain(), self.codomain()
        zero = B()
        images = []
        for T in A.points_of_order_2():
            try:
                # descend T if it is rational
                T = A.base_change_point(T)
            except (TypeError, ValueError, ArithmeticError):
                continue
            Q = self(T)
            if Q != zero and Q not in images:
                images.append(Q)
            if len(images) == 2:
                return tuple(images)
        raise NotImplementedError("the rational 2-torsion images do not "
                                  "generate the kernel of the dual")

    def _dual_from_kernel(self, kernel_gens: KernelGens) -> AbelianSurfaceHom:
        r"""
        Return the dual isogeny of ``self``, given generators of its kernel.

        This is used by :meth:`dual`; see there for the algorithm.

        INPUT:

        - ``kernel_gens`` -- pair of points of the codomain generating
          `\varphi(\mathcal{A}[2])`

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `2`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = F(3), F(5), F(7), F(1)
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(A, B, C, E))
            sage: φ = J.richelot22()
            sage: φ̂ = φ._dual_from_kernel(φ._dual_ingredients['kernel'])
            sage: D = J.lift_xx(F(2), F(3)); φ̂(φ(D)) == 2 * D
            True

        TESTS::

            sage: φ̂.kernel_gens() == φ._dual_ingredients['kernel']
            True
        """
        A, B = self.domain(), self.codomain()
        ψ = B.isogeny22(kernel_gens)
        C = ψ.codomain()
        F, L = A.base_ring(), C.base_ring()
        AL = A if L is F else A.change_ring(L)
        Ps = [A.random_element() for _ in range(2)]
        images = [ψ(self(P)) for P in Ps]
        targets = [2 * P if AL is A else AL.base_change_point(2 * P)
                   for P in Ps]
        for ι in C.isomorphisms(AL):
            if all(ι(Q) == T for Q, T in zip(images, targets)):
                break
        else:
            raise RuntimeError("no isomorphism to the domain composes to [2]")
        if AL is not A:
            # descend the images to the base field of the domain
            ι = AbelianSurfaceIsomorphism._base_change(AL, A) * ι
        φ̂ = ψ.post_compose(ι, kernel_gens)
        φ̂.dual.set_cache(self)
        return φ̂


class RichelotIsogeny(AbelianSurfaceIsogeny22):
    r"""
    A Richelot isogeny between Jacobians of genus-2 curves.

    Created by :meth:`HyperellipticJacobian_g2_generic.richelot22`; see
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: A, B, C, E = F(3), F(5), F(7), F(1)
        sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
        sage: J = HyperellipticJacobian_g2_generic(f, type_1_inv=(A, B, C, E))
        sage: type(J.richelot22()).__name__
        'RichelotIsogeny'

    TESTS::

        sage: isinstance(J.richelot22(), AbelianSurfaceIsogeny22)
        True
    """


class SplittingIsogeny(AbelianSurfaceIsogeny22):
    r"""
    A `(2,2)`-isogeny from a Jacobian to a product of elliptic curves.

    Created by :meth:`HyperellipticJacobian_g2_generic.split22`; see
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = HyperellipticJacobian_g2_generic((x^2 - 2) * (x^2 - 3)
        ....:                                      * (x^2 - 5))
        sage: φ = J.split22((x^2 - 2, x^2 - 3, x^2 - 5))
        sage: SplittingIsogeny in [type(ψ) for ψ in φ.factors()]
        True

    TESTS::

        sage: isinstance(φ.codomain(), EllipticProduct)
        True
    """


class GluingIsogeny(AbelianSurfaceIsogeny22):
    r"""
    A `(2,2)`-isogeny from a product of elliptic curves to a Jacobian.

    Created by :meth:`EllipticProduct.gluing22`; see
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E1 = EllipticCurve(F, [-1, 0])
        sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
        sage: A = EllipticProduct(E1, E2)
        sage: type(A.gluing22(A.max_iso_22_subgroup_gens()[-1])).__name__
        'GluingIsogeny'

    TESTS::

        sage: isinstance(A.isogeny22(A.max_iso_22_subgroup_gens()[-1]),
        ....:            GluingIsogeny)
        True
    """


class ProductIsogeny22(AbelianSurfaceIsogeny22):
    r"""
    A product `\phi_1 \times \phi_2` of `2`-isogenies of elliptic curves.

    Created by :meth:`EllipticProduct.product22`; see
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E1 = EllipticCurve(F, [-1, 0])
        sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
        sage: A = EllipticProduct(E1, E2)
        sage: type(A.product22(A.max_iso_22_subgroup_gens()[0])).__name__
        'ProductIsogeny22'

    TESTS::

        sage: isinstance(A.isogeny22(A.max_iso_22_subgroup_gens()[0]),
        ....:            ProductIsogeny22)
        True
    """

    @cached_method
    def dual(self) -> ProductIsogeny22:
        r"""
        Return the dual isogeny `\hat\phi_1 \times \hat\phi_2` of ``self``.

        The `2`-isogenies `\phi_i` are saved by
        :meth:`EllipticProduct.product22`, and their duals are computed by
        Sage. The kernel is generated by `(T_1, O)` and `(O, T_2)`, with
        `T_i` the generator of `\ker \hat\phi_i`, read off its kernel
        polynomial.

        OUTPUT: a :class:`ProductIsogeny22`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: φ = A.product22(A.max_iso_22_subgroup_gens()[0])
            sage: φ̂ = φ.dual(); type(φ̂).__name__
            'ProductIsogeny22'
            sage: P = A.lift_xx(F(3), F(5))
            sage: φ̂(φ(P)) == 2 * P
            True
            sage: Q = φ.codomain().random_element()
            sage: φ(φ̂(Q)) == 2 * Q
            True

        TESTS::

            sage: φ̂.dual() is φ
            True
            sage: [φ̂(G) == A() for G in φ̂.kernel_gens()]
            [True, True]
        """
        A, B = self.domain(), self.codomain()
        φ1, φ2 = self._dual_ingredients['isogenies']
        φ̂1, φ̂2 = φ1.dual(), φ2.dual()

        def φ̂(P: SurfacePoint) -> SurfacePoint:
            return A(φ̂1(P[0]), φ̂2(P[1]))

        T1, T2 = (E.lift_x(-ψ.kernel_polynomial()[0])
                  for E, ψ in ((B.E1, φ̂1), (B.E2, φ̂2)))
        Kʼ = (B(T1, B.E2(0)), B(B.E1(0), T2))
        χ = ProductIsogeny22(B, A, Kʼ, φ̂)
        χ._dual_ingredients['isogenies'] = (φ̂1, φ̂2)
        χ.dual.set_cache(self)
        return χ


class AntiIsometryIsogeny(AbelianSurfaceIsogeny22):
    r"""
    The `(2,2)`-endomorphism `(Q, R) \mapsto (Q + \gamma^{-1}(R), \gamma(Q) -
    R)` of `\mathcal{E}_1 \times \mathcal{E}_2`, for an isomorphism `\gamma:
    \mathcal{E}_1 \to \mathcal{E}_2`.

    Its kernel is the graph of `\gamma` on `\mathcal{E}_1[2]`. Created by
    :meth:`EllipticProduct.anti_isometry22`; see
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E = EllipticCurve(F, [-1, 0])
        sage: A = EllipticProduct(E, E)
        sage: P1, P2, _ = A.E1_points_of_order_2()
        sage: φ = A.anti_isometry22((A(P1, P1), A(P2, P2)))
        sage: type(φ).__name__, φ.codomain() is A
        ('AntiIsometryIsogeny', True)

    TESTS::

        sage: φ(A(P1, P1)) == A()
        True
    """

    @cached_method
    def dual(self) -> AntiIsometryIsogeny:
        r"""
        Return the dual isogeny of ``self``, which is ``self``.

        In matrix form ``self`` is `M = \begin{pmatrix} 1 & \gamma^{-1} \\
        \gamma & -1 \end{pmatrix}`, whose Rosati dual is `M` itself, and `M^2
        = 2`.

        OUTPUT: ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P1, P2, _ = A.E1_points_of_order_2()
            sage: φ = A.anti_isometry22((A(P1, P1), A(P2, P2)))
            sage: φ.dual() is φ
            True

        TESTS::

            sage: P = A.random_element()
            sage: φ.dual()(φ(P)) == 2 * P
            True
        """
        return self


class AbelianSurfaceIsomorphism(AbelianSurfaceHom):
    r"""
    An isomorphism of principally polarised abelian surfaces, given by an
    explicit map on points.

    Instances are usually created by the ``isomorphism`` methods of
    :class:`AbelianSurface`, e.g. for a change of model or a base change.

    INPUT:

    - ``domain``, ``codomain`` -- :class:`AbelianSurface`

    - ``map`` -- function from points of ``domain`` to points of ``codomain``

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
        sage: γ = J.transform_to_type_1((x, x^2 - 1))
        sage: isinstance(γ, AbelianSurfaceIsomorphism), γ.degree()
        (True, 1)

    TESTS::

        sage: γ.factors() == [γ]
        True
    """

    def __init__(
        self,
        domain: AbelianSurface,
        codomain: AbelianSurface,
        map: PointMap
    ):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceIsomorphism` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: ι = AbelianSurfaceIsomorphism(J, J, lambda D: -D)
            sage: D = J.lift_x(F(2))
            sage: ι(D) == -D
            True

        TESTS::

            sage: ι.kernel_gens()
            ()
        """
        super().__init__(domain, codomain, 1, ())
        self._map: PointMap = map

    def _call_(self, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return the image of ``P`` under ``self``.

        This is used by ``self(P)``, through Sage's ``Map.__call__``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: ι = AbelianSurfaceIsomorphism(J, J, lambda D: -D)
            sage: D = J.lift_x(F(2))
            sage: ι._call_(D) == -D
            True

        TESTS::

            sage: ι._call_(J()) == J()
            True
        """
        return self._map(P)

    @staticmethod
    def _base_change(domain: AbelianSurface,
                     codomain: AbelianSurface) -> AbelianSurfaceIsomorphism:
        r"""
        Return the base change from ``domain`` to ``codomain``, which is the
        same surface over another field.

        Points are converted with ``codomain.base_change_point``. If
        ``codomain`` is over a subfield, points which do not descend are
        returned unchanged, as points of the base change of ``codomain``; as
        for the other maps of this module, points over extensions are
        accepted.

        This is used by :meth:`dual`, :meth:`AbelianSurfaceIsogeny22.dual`
        and :meth:`AbelianSurfaceHom.change_ring`.

        INPUT:

        - ``domain``, ``codomain`` -- :class:`AbelianSurface`, base changes
          of each other

        OUTPUT: an :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: JK = J.change_ring(F.extension(2, 'ζ'))
            sage: δ = AbelianSurfaceIsomorphism._base_change(JK, J)
            sage: D = J.lift_xx(F(2), F(3))
            sage: δ(JK.base_change_point(D)) == D
            True
            sage: δ.dual()(D) == JK.base_change_point(D)
            True

        TESTS:

        A point which does not descend::

            sage: D = JK.random_element()
            sage: D.uv()[0].base_ring() is JK.base_ring()
            True
            sage: δ(D) is D or δ(D).parent() is J.point_homset()
            True
        """
        def ι(P: SurfacePoint) -> SurfacePoint:
            try:
                return codomain.base_change_point(P)
            except (TypeError, ValueError):
                return P

        φ = AbelianSurfaceIsomorphism(domain, codomain, ι)
        φ._dual_ingredients['base_change'] = True
        return φ

    @cached_method
    def dual(self) -> AbelianSurfaceIsomorphism:
        r"""
        Return the dual of ``self``, which is its inverse.

        The inverse is built from ``_dual_ingredients``, which the methods
        creating isomorphisms fill in:

        - ``'mobius'``: `((a, b, c, d), e)` for the curve isomorphism `(x, y)
          \mapsto ((ax + b)/(cx + d), ey/(cx + d)^3)`, whose inverse has
          matrix `\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}` and `e' =
          (ad - bc)^3/e` (see
          :meth:`HyperellipticJacobian_g2_generic.mobius_isomorphism`);
        - ``'product'``: `(\gamma_1, \gamma_2, \text{swap})` for a product of
          isomorphisms of elliptic curves (see
          :meth:`EllipticProduct._product_isomorphism`);
        - ``'base_change'``: a base change to an extension, whose inverse
          descends points (see :meth:`_base_change`);
        - ``'factors'``: the two isomorphisms of which ``self`` is the
          composite;
        - ``'identity'``: the identity, which is its own inverse.

        OUTPUT: an :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: γ = J.transform_to_type_1((x, x^2 - 1))
            sage: D = J.lift_xx(F(2), F(3))
            sage: γ.dual()(γ(D)) == D
            True
            sage: γ.dual().dual() is γ
            True

        TESTS::

            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: A = EllipticProduct(E1, E2)
            sage: σ = A.swap(); P = A.lift_xx(F(3), F(5))
            sage: σ.dual()(σ(P)) == P, (σ.dual() * σ)(P) == P
            (True, True)
            sage: J.isomorphism(J, lambda D: -D).dual()
            Traceback (most recent call last):
            ...
            NotImplementedError: the inverse of this isomorphism is not known
        """
        A, B = self.domain(), self.codomain()
        ingredients = self._dual_ingredients
        if 'identity' in ingredients:
            return self
        if 'mobius' in ingredients:
            (a, b, c, d), e = ingredients['mobius']
            ι = B.mobius_isomorphism(A, (d, -b, -c, a),
                                     (a * d - b * c) ** 3 / e)
        elif 'product' in ingredients:
            γ1, γ2, swap = ingredients['product']
            γ1, γ2 = (None if γ is None else ~γ for γ in (γ1, γ2))
            ι = B._product_isomorphism(A, *((γ2, γ1) if swap else (γ1, γ2)),
                                       swap)
        elif 'base_change' in ingredients:
            ι = AbelianSurfaceIsomorphism._base_change(B, A)
        elif 'factors' in ingredients:
            first, second = ingredients['factors']
            ι = first.dual() * second.dual()
        else:
            raise NotImplementedError("the inverse of this isomorphism is "
                                      "not known")
        ι.dual.set_cache(self)
        return ι


class AbelianSurfaceHom_composite(AbelianSurfaceHom):
    r"""
    A composite of morphisms of principally polarised abelian surfaces.

    The factors are stored in the order in which they are applied; a point is
    mapped through each in turn. This mirrors
    :class:`~sage.schemes.elliptic_curves.hom_composite.EllipticCurveHom_composite`.
    Instances are created by ``*`` and by :meth:`from_factors`.

    INPUT:

    - ``factors`` -- nonempty list of :class:`AbelianSurfaceHom`, each with
      domain the codomain of the previous one

    - ``kernel_gens`` -- tuple (default: ``()``); generators of the kernel,
      stored and not computed

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
        sage: φ = J.isogeny22((x, x^2 - 1))
        sage: type(φ).__name__, len(φ.factors())
        ('AbelianSurfaceHom_composite', 2)

    TESTS::

        sage: φ.reduced_degree() == prod(ψ.reduced_degree()
        ....:                            for ψ in φ.factors())
        True
    """

    def __init__(
        self,
        factors: list[AbelianSurfaceHom],
        kernel_gens: KernelGens = ()
    ):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceHom_composite` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: ι = J.isomorphism(J, lambda D: -D)
            sage: χ = AbelianSurfaceHom_composite([ι, ι])
            sage: D = J.lift_x(F(2)); χ(D) == D
            True

        TESTS::

            sage: AbelianSurfaceHom_composite([])
            Traceback (most recent call last):
            ...
            ValueError: a composite needs at least one factor
        """
        if not factors:
            raise ValueError("a composite needs at least one factor")
        for ψ, χ in zip(factors, factors[1:]):
            if ψ.codomain() != χ.domain():
                raise ValueError("consecutive factors do not compose")
        super().__init__(factors[0].domain(), factors[-1].codomain(),
                         prod(ψ.reduced_degree() for ψ in factors),
                         kernel_gens)
        self._factors: list[AbelianSurfaceHom] = list(factors)

    @classmethod
    def from_factors(
        cls,
        maps: list[AbelianSurfaceHom],
        kernel_gens: KernelGens = ()
    ) -> AbelianSurfaceHom_composite:
        r"""
        Return the composite of ``maps``, applied in the given order.

        Composite factors are flattened, so the result's :meth:`factors` are
        all `(2,2)`-isogenies and isomorphisms.

        INPUT:

        - ``maps`` -- nonempty list of :class:`AbelianSurfaceHom`, each with
          domain the codomain of the previous one

        - ``kernel_gens`` -- tuple (default: ``()``); generators of the kernel
          of the composite

        OUTPUT: an :class:`AbelianSurfaceHom_composite`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: ψ = φ.codomain().isogeny22()
            sage: χ = AbelianSurfaceHom_composite.from_factors([φ, ψ])
            sage: len(χ.factors()) == len(φ.factors()) + len(ψ.factors())
            True

        TESTS::

            sage: D = J.lift_xx(F(2), F(3)); χ(D) == ψ(φ(D))
            True
        """
        factors = []
        for ψ in maps:
            factors += ψ.factors()
        return cls(factors, kernel_gens)

    def factors(self) -> list[AbelianSurfaceHom]:
        r"""
        Return the factors of ``self``, in the order in which they are applied.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: [ψ.reduced_degree() for ψ in φ.factors()]
            [1, 2]

        TESTS::

            sage: φ.list() is φ.factors()
            True
        """
        return self._factors

    list = factors
    chain = factors

    def _call_(self, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return the image of ``P``, mapped through each factor in turn.

        This is used by ``self(P)``, through Sage's ``Map.__call__``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ._call_(D) == φ[1](φ[0](D))
            True

        TESTS::

            sage: φ._call_(J(x, 0)) == φ.codomain()()
            True
        """
        for ψ in self._factors:
            P = ψ._call_(P)
        return P

    def _change_ring(self, K: FiniteField) -> AbelianSurfaceHom_composite:
        r"""
        Return the base change of ``self`` to the field `K`, the composite
        of the base changes of the factors.

        This is used by :meth:`AbelianSurfaceHom.change_ring`.

        INPUT:

        - ``K`` -- finite field

        OUTPUT: an :class:`AbelianSurfaceHom_composite`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φK = φ._change_ring(F.extension(2, 'β'))
            sage: len(φK.factors()) >= len(φ.factors())
            True

        TESTS::

            sage: all(G.parent() is φK.domain().point_homset()
            ....:     for G in φK.kernel_gens())
            True
        """
        DK = self.domain()._extension(K)
        return AbelianSurfaceHom_composite.from_factors(
            [ψ.change_ring(K) for ψ in self._factors],
            self._change_points(DK))

    @cached_method
    def dual(self) -> AbelianSurfaceHom_composite:
        r"""
        Return the dual isogeny of ``self``, the composite of the duals of the
        factors in reverse order.

        If exactly one factor `\varphi_i` is not an isomorphism, the kernel
        of the dual is the image of the kernel of `\hat\varphi_i` under the
        later factors, and is stored. Otherwise no kernel generators are
        stored, since computing `\varphi(\mathcal{A}[2^n])` needs the
        `2^n`-torsion.

        OUTPUT: an :class:`AbelianSurfaceHom_composite`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: ψ = φ.codomain().isogeny22()
            sage: χ = ψ * φ; χ̂ = χ.dual()
            sage: D = J.lift_xx(F(2), F(3))
            sage: χ̂(χ(D)) == 4 * D
            True
            sage: D2 = χ.codomain().random_element()
            sage: χ(χ̂(D2)) == 4 * D2
            True

        TESTS::

            sage: χ̂.dual() is χ, χ̂.kernel_gens()
            (True, ())
            sage: [φ.dual()(G) == J() for G in φ.dual().kernel_gens()]
            [True, True]
        """
        factors = self._factors
        steps = [i for i, ψ in enumerate(factors) if ψ.reduced_degree() != 1]
        kernel_gens = ()
        if len(steps) == 1:
            i = steps[0]
            kernel_gens = factors[i].dual().kernel_gens()
            for ι in factors[i + 1:]:
                kernel_gens = tuple(ι(P) for P in kernel_gens)
        χ = AbelianSurfaceHom_composite.from_factors(
            [ψ.dual() for ψ in reversed(factors)], kernel_gens)
        χ.dual.set_cache(self)
        return χ


# Names used before the classes above followed Sage's conventions
PPAS_Isogeny = AbelianSurfaceHom
PPAS_22Isogeny = AbelianSurfaceIsogeny22
PPAS_Isomorphism = AbelianSurfaceIsomorphism
