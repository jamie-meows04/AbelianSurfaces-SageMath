r"""
Morphisms of abelian surfaces

This module implements the morphisms of the abelian surfaces of the
package ``abelian_surface``: Jacobians of genus-2 curves
(:class:`JacobianG2`, in the module ``jacobian_g2``) and products of
elliptic curves (:class:`EllipticProduct`, in the module
``elliptic_product``).

- :class:`AbelianSurfaceHomset`: the set of morphisms between two surfaces;
- :class:`AbelianSurfaceHom`: the base class, with evaluation at points,
  composition with ``*``, the kernel generators,
  :meth:`AbelianSurfaceHom.matrix_on_subgroup` and the dual isogeny
  :meth:`AbelianSurfaceHom.dual`;
- :class:`AbelianSurfaceIsogeny22` and its subclasses
  :class:`RichelotIsogeny22`, :class:`SplittingIsogeny22`,
  :class:`GluingIsogeny22`, :class:`ProductIsogeny22` and
  :class:`AntiIsometryIsogeny22`, for the four kinds of `(2,2)`-isogenies and
  the anti-isometry of a product;
- :class:`AbelianSurfaceIsomorphism`: isomorphisms, e.g., changes of model;
- :class:`AbelianSurfaceHom_scalar`: multiplication by an integer, as in
  ``n * φ``;
- :class:`AbelianSurfaceHom_composite`: chains of isogenies, as returned by
  :meth:`AbelianSurface.isogeny`.

The morphisms are created by the methods of the surfaces, e.g.,
:meth:`JacobianG2.isogeny22` or
:meth:`AbelianSurface.isogeny`, and not directly.

EXAMPLES::

    sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
    sage: x = polygen(F)
    sage: J = JacobianG2(x^6 + 2*x^5 + 3*x + 7)
    sage: φ = J.isogeny22(J.isogeny22_kernels()[0])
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
from sage.matrix.constructor import Matrix
from sage.misc.cachefunc import cached_method
from sage.misc.latex import latex
from sage.misc.misc_c import prod
from sage.modules.free_module_element import vector
from sage.rings.integer import Integer
from sage.schemes.elliptic_curves.weierstrass_morphism import (
    WeierstrassIsomorphism)

if TYPE_CHECKING:
    # only for annotations: the modules of the surfaces import this one
    from .abelian_surface import (
        AbelianSurface, EllipticCurvePoint, FieldElt, Int, KernelGens, Mat,
        PointMap, Points, SurfacePoint)
    from sage.schemes.elliptic_curves.ell_finite_field import (
        EllipticCurve_finite_field)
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
        sage: φ = A.isogeny22(A.isogeny22_kernels()[-1])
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
            sage: J = JacobianG2(x^5 - x)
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
    of elliptic curves), compatible with their standard polarisations: the
    canonical polarisation of a Jacobian and the product polarisation of a
    product. Then `\varphi` pulls the polarisation of `\mathcal{A}'` back to
    `d` times that of `\mathcal{A}`, its *reduced degree*, and
    `\deg \varphi = d^2`.

    This mirrors :class:`~sage.schemes.elliptic_curves.hom.EllipticCurveHom`:
    the maps actually computed are

    - :class:`AbelianSurfaceIsogeny22` (one `(2,2)`-step) and its subclasses
      :class:`RichelotIsogeny22`, :class:`SplittingIsogeny22`,
      :class:`GluingIsogeny22`, :class:`ProductIsogeny22` and
      :class:`AntiIsometryIsogeny22`;
    - :class:`AbelianSurfaceIsomorphism` (a change of model, reduced degree
      `1`);
    - :class:`AbelianSurfaceHom_composite`, a chain of the above.

    Maps compose with ``*`` as in Sage: ``ψ * φ`` is `\psi \circ \varphi`.
    They are usually created by the ``isogeny``, ``isogeny22`` and
    ``isomorphisms`` methods of :class:`AbelianSurface`.

    INPUT:

    - ``domain``, ``codomain`` -- :class:`AbelianSurface`

    - ``reduced_degree`` -- integer (default: ``1``)

    - ``kernel_gens`` -- tuple (default: ``()``). Generators of the kernel

    - ``custom_name`` -- string (default: ``None``); a name for ``self``

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2(x^5 - x)
        sage: φ = J.isogeny22((x, x^2 - 1)); φ
        (2,2)-isogeny from Jacobian of y^2 = x^5 + 6142*x over GF(6143^2) to
        Jacobian of y^2 = ... over GF(6143^2)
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
        kernel_gens: KernelGens = (),
        *,
        custom_name: str | None = None
    ):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceHom` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = AbelianSurfaceHom(J, J, 3)
            sage: φ.degree(), φ.reduced_degree()
            (9, 3)

        TESTS::

            sage: φ.kernel_gens()
            ()
        """
        super().__init__(AbelianSurfaceHomset(domain, codomain))
        if custom_name is not None:
            self.rename(custom_name)
        self._reduced_degree: Integer = Integer(reduced_degree)
        self._kernel_gens: KernelGens = tuple(kernel_gens)
        # data saved by the constructor of ``self`` to speed up dual()
        self._dual_ingredients: dict[str, Any] = {}
        # base changes of ``self``, by field (see change_ring())
        self._extensions: dict[FiniteField, AbelianSurfaceHom] = {}
        # isogenous surfaces over the same field share their Frobenius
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
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φ.degree()
            4

        TESTS::

            sage: AbelianSurfaceIsomorphism(J, J, lambda D: D).deg()
            1
        """
        return self._reduced_degree ** 2

    deg = degree

    def reduced_degree(self) -> Integer:
        r"""
        Return the reduced degree `d = \sqrt{\deg \varphi}` of ``self``.

        The isogeny pulls the standard polarisation of the codomain back to
        `d` times that of the domain. A `(2^n, 2^n)`-isogeny has reduced degree
        `2^n`. The alias ``degrd`` is also available.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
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
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: [φ(G) == φ.codomain()() for G in φ.kernel_gens()]
            [True, True]

        TESTS::

            sage: AbelianSurfaceIsomorphism(J, J, lambda D: D).kernel_gens()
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
        model followed by a Richelot isogeny of type-1 curves, but it is still
        a single step::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: [type(ψ).__name__ for ψ in φ.factors()]
            ['RichelotIsogeny22']

        TESTS::

            sage: φ.list() == φ.chain() == φ.factors()
            True
            sage: φ[-1] is φ.factors()[-1]
            True
        """
        return [self]

    list = chain = factors

    def __getitem__(self, index: Int) -> AbelianSurfaceHom:
        r"""
        Return the factor of ``self`` with index ``index``.

        INPUT:

        - ``index`` -- integer

        OUTPUT: an element of :meth:`factors`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: ψ = J.isogeny22((x, x^2 - 1))
            sage: φ = ψ.codomain().isogeny22() * ψ
            sage: φ[0] is ψ
            True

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
            sage: J = JacobianG2(x^5 - x)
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
            sage: J = JacobianG2(x^5 - x)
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
            sage: J = JacobianG2(x^5 - x)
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
            sage: G = A.isogeny22_kernels()[0]
            sage: χ = A.isogeny22(G); B = χ.codomain()
            sage: χ = B.isogeny22(B.isogeny22_kernels()[1]) * χ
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
            sage: J = JacobianG2(x^5 - x)
            sage: K = F.extension(2, 'β')
            sage: γ = J.transform_to_type_1((x, x^2 - 1))
            sage: γK = γ._change_ring(K)
            sage: P = γK.domain().random_element()
            sage: γK.dual()(γK(P)) == P
            True

        TESTS:

        An isomorphism with no known inverse is found among the
        isomorphisms of the base changes::

            sage: ι = AbelianSurfaceIsomorphism(J, J, lambda D: -D)
            sage: ι._change_ring(K)(P) == -P
            True
            sage: AbelianSurfaceHom(J, J, 3)._change_ring(K)(P) == P
            True

        A product of isomorphisms of elliptic curves::

            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: A = EllipticProduct(E1, E2)
            sage: σK = A.swap()._change_ring(K)
            sage: Q = σK.domain().random_element()
            sage: σK(Q) == σK.codomain()(Q[1], Q[0])
            True
            sage: σK.dual()(σK(Q)) == Q
            True
        """
        D, C = self.domain(), self.codomain()
        DK, CK = D._extension(K), C._extension(K)
        ingredients = self._dual_ingredients
        if type(self) is AbelianSurfaceHom:
            # the base class acts as the identity
            return AbelianSurfaceHom(DK, CK, self._reduced_degree,
                                     self._change_points(DK))
        if 'factors' in ingredients:
            first, second = ingredients['factors']
            return second.change_ring(K)._composition_(
                first.change_ring(K), None)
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
                # a product of isomorphisms of elliptic curves: base change
                # the factors if they are Weierstraß isomorphisms
                γ1, γ2, swap = ingredients['product']
                targets = (CK.E2, CK.E1) if swap else (CK.E1, CK.E2)
                γs = []
                for γ, E, Eʼ in zip((γ1, γ2), (DK.E1, DK.E2), targets):
                    if γ is None:
                        γs.append(None)
                    elif isinstance(γ, WeierstrassIsomorphism):
                        γs.append(WeierstrassIsomorphism(E, γ.tuple(), Eʼ))
                    else:
                        break
                else:
                    return DK.product_isomorphism(CK, *γs, swap)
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
        return ψ.post_compose(ι)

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
            sage: J = JacobianG2(x^5 - x)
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
            sage: J = JacobianG2(x^5 - x)
            sage: JK = J.change_ring(F.extension(2, 'β'))
            sage: ι = AbelianSurfaceIsomorphism(J, J, lambda D: -D)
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
        isomorphism. An isomorphism and a :class:`AbelianSurfaceIsogeny22`, in
        either order, compose to an instance of the class of the latter, so
        that a `(2,2)`-step stays one step. Otherwise the result is an
        :class:`AbelianSurfaceHom_composite`.

        This is used by ``left * right`` and
        :meth:`pre_compose`/:meth:`post_compose`, through Sage's
        ``Map.__mul__``.

        INPUT:

        - ``right`` -- an :class:`AbelianSurfaceHom` whose codomain is the
          domain of ``self``

        - ``homset`` -- ignored. The result lies in an
          :class:`AbelianSurfaceHomset`

        OUTPUT: an :class:`AbelianSurfaceHom`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: ψ = φ.codomain().isogeny22()
            sage: χ = ψ * φ; type(χ).__name__, len(χ.factors())
            ('AbelianSurfaceHom_composite', 2)
            sage: ι = AbelianSurfaceIsomorphism(J, J, lambda D: -D)
            sage: type(ι * ι).__name__
            'AbelianSurfaceIsomorphism'
            sage: C = φ.codomain()
            sage: ιʼ = AbelianSurfaceIsomorphism(C, C, lambda D: -D)
            sage: type(ιʼ * φ).__name__, type(φ * ι).__name__
            ('RichelotIsogeny22', 'RichelotIsogeny22')
            sage: D = J.lift_xx(F(2), F(3)); (φ * ι)(D) == φ(-D)
            True
            sage: (ιʼ * φ).kernel_gens() == φ.kernel_gens()
            True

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
        for ι, φ in ((self, right), (right, self)):
            if (isinstance(ι, AbelianSurfaceIsomorphism)
                    and isinstance(φ, AbelianSurfaceIsogeny22)):
                # the kernel of ι∘φ is that of φ
                # the kernel of φ∘ι is ι⁻¹(ker φ), set by pre_compose()
                kernel_gens = φ._kernel_gens if φ is right else ()
                χ = type(φ)(right.domain(), self.codomain(), kernel_gens,
                            lambda P: self._call_(right._call_(P)))
                χ._dual_ingredients['factors'] = (right, self)
                return χ
        return AbelianSurfaceHom_composite.from_factors([right, self])

    def matrix_on_subgroup(self, domain_basis: Points,
                           codomain_basis: Points | None = None,
                           n: Int | None = None
                           ) -> Mat:
        r"""
        Return the matrix of ``self`` restricted to `n`-torsion subgroups.

        The `i`-th column holds the coordinates of the image of the `i`-th
        point of ``domain_basis`` in ``codomain_basis``. They are computed
        with the Weil pairing of the codomain: if `G` is the matrix of the
        discrete logarithms of `e_n(B_i, B_j)` for the basis `(B_i)` and `g`
        that of `e_n(B_i, P)`, then the coordinates of `P` are `G^{-1} g`
        modulo `n`.

        .. NOTE::

            This needs discrete logarithms of Weil pairing values, which are
            slow unless `n` is smooth.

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

            sage: ι = AbelianSurfaceIsomorphism(A, A, lambda P: -P)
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
        n = Integer(n)
        images = tuple(self(P) for P in domain_basis)
        ζ = codomain.base_ring().zeta(n)
        G = codomain._pairing_logs(codomain_basis, codomain_basis, n, ζ)
        return ~G * codomain._pairing_logs(codomain_basis, images, n, ζ)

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
            given. Otherwise :meth:`kernel_gens` of the result wrongly
            returns the kernel generators of ``self`` alone, not those of the
            composite isogeny. Leaving it as ``None`` is only correct when
            ``other`` is an isomorphism.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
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
            given. Otherwise :meth:`kernel_gens` of the result wrongly
            returns the kernel generators of ``other`` alone, not those of the
            composite isogeny. Leaving it as ``None`` is only correct when
            ``self`` is an isomorphism.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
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
        (with respect to the standard polarisations) satisfies `\hat\varphi
        \circ \varphi = [d]` and `\varphi \circ \hat\varphi = [d]`; for an
        isomorphism it is the inverse. It is computed by the subclasses, from
        the data which their constructors save in the dictionary
        ``_dual_ingredients``. The dual of the dual is ``self``.

        OUTPUT: an :class:`AbelianSurfaceHom` from the codomain of ``self``
        to its domain

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φdual = φ.dual(); φdual.domain() is φ.codomain()
            True
            sage: D = J.lift_xx(F(2), F(3))
            sage: φdual(φ(D)) == 2 * D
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
            sage: J = JacobianG2(x^5 - x, custom_name="J")
            sage: AbelianSurfaceIsomorphism(J, J, lambda D: D)
            Polarised isomorphism from J to J
            sage: AbelianSurfaceIsomorphism(J, J, lambda D: D, custom_name="ι")
            ι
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

    def _latex_(self) -> str:
        r"""
        Return a LaTeX representation of ``self``.

        A map with a custom name is shown by its name.

        This is used by ``latex(self)``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x, custom_name="J")
            sage: φ = J.isogeny22((x, x^2 - 1), codomain_name="J'")
            sage: latex(φ)
            \text{J} \to \text{J'}
            sage: φ.rename("φ"); latex(φ)
            \text{φ}
        """
        if (name := self.get_custom_name()) is not None:
            return rf"\text{{{name}}}"
        return rf"{latex(self.domain())} \to {latex(self.codomain())}"

    def __eq__(self, other: Any) -> bool:
        r"""
        Return whether ``self`` and ``other`` are the same map.

        Two maps are equal if they have the same domain, codomain and factors
        (compared by identity). This does not decide equality of maps given by
        different formulae. Maps in different homsets can be compared, so
        this is not done through coercion.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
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
            sage: J = JacobianG2(x^5 - x)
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
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: hash(φ) == hash(φ)
            True

        TESTS::

            sage: len({φ, φ})
            1
        """
        return hash(tuple(id(ψ) for ψ in self.factors()))

    def is_injective(self) -> bool:
        r"""
        Return whether ``self`` is injective on points over the algebraic
        closure, i.e., whether it is an isomorphism.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φ.is_injective(), (φ.dual() * φ).is_injective()
            (False, False)

        TESTS::

            sage: AbelianSurfaceIsomorphism(J, J, lambda D: D).is_injective()
            True
        """
        return self._reduced_degree == 1

    def is_surjective(self) -> bool:
        r"""
        Return whether ``self`` is surjective on points over the algebraic
        closure. This is always true for an isogeny.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: J.isogeny22((x, x^2 - 1)).is_surjective()
            True
        """
        return True

    def __neg__(self) -> AbelianSurfaceHom:
        r"""
        Return `-\varphi = [-1] \circ \varphi` for ``self`` `= \varphi`.

        The map `[-1]` is the isomorphism `y \mapsto -y` of the codomain. It
        is composed with the last step, so the number of steps is unchanged.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^6 + 2*x^5 + 3*x + 7)
            sage: φ = J.isogeny22(J.isogeny22_kernels()[0])
            sage: D = J.random_element()
            sage: (-φ)(D) == -φ(D), type(-φ) is type(φ)
            (True, True)
            sage: (-φ).dual()((-φ)(D)) == 2 * D
            True

        TESTS::

            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [1, 1])
            sage: A = EllipticProduct(E1, E2)
            sage: ψ = A.isogeny22(A.isogeny22_kernels()[0])
            sage: P = A.random_element()
            sage: (-ψ)(P) == -ψ(P), (-ψ).dual()((-ψ)(P)) == 2 * P
            (True, True)
            sage: B = ψ.codomain()
            sage: χ = B.isogeny22(B.isogeny22_kernels()[0]) * ψ
            sage: (-χ)(P) == -χ(P), len((-χ).factors())
            (True, 2)
        """
        if isinstance(self, AbelianSurfaceHom_composite):
            *rest, last = self.factors()
            return AbelianSurfaceHom_composite.from_factors(
                [*rest, -last], self._kernel_gens)
        C = self.codomain()
        if hasattr(C, 'mobius_isomorphism'):
            one = C.base_ring().one()
            ι = C.mobius_isomorphism(C, (one, 0 * one, 0 * one, one), -one)
        else:
            γ1, γ2 = (WeierstrassIsomorphism(E, (-1, 0, 0, 0), E)
                      for E in C.cartesian_factors())
            ι = C.product_isomorphism(C, γ1, γ2, False)
        return ι * self

    def __mul__(self, right: Any) -> AbelianSurfaceHom:
        r"""
        Return ``self * right``: the composite ``self`` `\circ` ``right``
        for a map ``right``, or `[n] \circ` ``self`` for an integer `n`.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: D = J.lift_xx(F(2), F(3))
            sage: (φ * 3)(D) == (3 * φ)(D) == 3 * φ(D)
            True
            sage: (φ.dual() * φ)(D) == 2 * D
            True
        """
        if isinstance(right, int | Integer):
            return self.__rmul__(right)
        return super().__mul__(right)

    def __rmul__(self, n: Int) -> AbelianSurfaceHom:
        r"""
        Return `[n] \circ \varphi` for ``self`` `= \varphi` and an integer
        `n`.

        For `n = \pm 1` this is ``self`` or ``-self``. Otherwise it is the
        composite of ``self`` and an :class:`AbelianSurfaceHom_scalar`.

        INPUT:

        - ``n`` -- nonzero integer

        OUTPUT: an :class:`AbelianSurfaceHom`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: D = J.lift_xx(F(2), F(3))
            sage: ψ = 3 * φ; ψ(D) == 3 * φ(D), ψ.reduced_degree()
            (True, 6)
            sage: ψ.dual()(ψ(D)) == 18 * D
            True
            sage: Integer(-2) * φ == (-2) * φ, 1 * φ is φ
            (False, True)

        TESTS::

            sage: 0 * φ
            Traceback (most recent call last):
            ...
            ValueError: n must be nonzero
        """
        n = Integer(n)
        if n == 0:
            raise ValueError("n must be nonzero")
        if n == 1:
            return self
        if n == -1:
            return -self
        return AbelianSurfaceHom_scalar(self.codomain(), n) * self

    def _acted_upon_(self, n: Any, self_on_left: bool
                     ) -> AbelianSurfaceHom | None:
        r"""
        Return `[n] \circ` ``self`` for a Sage integer `n`, else ``None``.

        This lets Sage's coercion model compute ``n * self`` for `n` in
        ``ZZ`` (see :meth:`__rmul__`).

        INPUT:

        - ``n`` -- the other operand

        - ``self_on_left`` -- boolean; whether ``self`` is the left operand

        OUTPUT: an :class:`AbelianSurfaceHom`, or ``None``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: φ._acted_upon_(2, False).reduced_degree()
            4
            sage: φ._acted_upon_(F(2), False) is None
            True
        """
        if isinstance(n, int | Integer):
            return self.__rmul__(n)
        return None


class AbelianSurfaceIsogeny22(AbelianSurfaceHom):
    r"""
    A `(2,2)`-isogeny of principally polarised abelian surfaces, given by an
    explicit map on points.

    This is the base class of the step types :class:`RichelotIsogeny22`,
    :class:`SplittingIsogeny22`, :class:`GluingIsogeny22`,
    :class:`ProductIsogeny22` and :class:`AntiIsometryIsogeny22`. Instances are
    created by the ``isogeny22`` methods of :class:`AbelianSurface` and the
    methods for each step type. A step composed with an isomorphism, on
    either side, is again an instance of the class of the step.

    INPUT:

    - ``domain``, ``codomain`` -- :class:`AbelianSurface`

    - ``kernel_gens`` -- pair of points of ``domain`` generating the kernel

    - ``map`` -- function from points of ``domain`` to points of ``codomain``

    - ``custom_name`` -- string (default: ``None``); a name for ``self``

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: A, B, C, E = F(3), F(5), F(7), F(1)
        sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
        sage: J = JacobianG2(f, type_1_inv=(A, B, C, E))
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
        map: PointMap,
        *,
        custom_name: str | None = None
    ):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceIsogeny22` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: K = (J(x, 0), J(x^2 - 1, 0))
            sage: φ = AbelianSurfaceIsogeny22(J, J, K, lambda D: 2 * D)
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ(D) == 2 * D
            True

        TESTS::

            sage: φ.reduced_degree()
            2
        """
        super().__init__(domain, codomain, 2, kernel_gens,
                         custom_name=custom_name)
        self._map: PointMap = map

    def _call_(self, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return the image of ``P`` under ``self``.

        This is used by ``self(P)``, through Sage's ``Map.__call__``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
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
        :class:`RichelotIsogeny22`, :class:`SplittingIsogeny22` and
        :class:`GluingIsogeny22` save generators of it in
        ``_dual_ingredients['kernel']``, read off their formulae. Otherwise
        two distinct nonzero images of rational `2`-torsion points of the
        domain are used. Then
        `\hat\varphi = \iota \circ \psi`, where `\psi` is the `(2,2)`-isogeny
        from the codomain with that kernel and `\iota` is the isomorphism
        from the codomain of `\psi` to the domain of ``self`` with
        `\iota(\psi(\varphi(P))) = 2P`. It is read off three such images
        with no root finding (by :meth:`_jacobian_isomorphism_from_images`
        or :meth:`_product_isomorphism_from_images`). If that fails, it is
        searched among ``isomorphisms``.

        If `\psi` is computed over an extension of the base field, so is
        `\hat\varphi`. Its last factor descends the images to the domain of
        ``self`` when they are rational, and otherwise returns them as points
        of the base change of the domain.

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `2`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = F(3), F(5), F(7), F(1)
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: J = JacobianG2(f, type_1_inv=(A, B, C, E))
            sage: φ = J.richelot22(); φdual = φ.dual()
            sage: D = J.lift_xx(F(2), F(3))
            sage: φdual(φ(D)) == 2 * D
            True
            sage: D2 = φ.codomain().random_element()
            sage: φ(φdual(D2)) == 2 * D2
            True
            sage: φdual.dual() is φ
            True

        TESTS::

            sage: [φdual(G) == J() for G in φdual.kernel_gens()]
            [True, True]
            sage: φdual.kernel_gens() == φ._dual_ingredients['kernel']
            True

        A step whose constructor saved no dual kernel::

            sage: C = φ.codomain()
            sage: ψ = AbelianSurfaceIsogeny22(J, C, φ.kernel_gens(), φ._call_)
            sage: ψdual = ψ.dual(); ψdual(ψ(D)) == 2 * D
            True
            sage: Kʼ = ψdual.kernel_gens(); Kʼ[0] != Kʼ[1]
            True
            sage: φ = AbelianSurfaceIsogeny22(J, J, (), lambda D: 2 * D)
            sage: φ.dual()
            Traceback (most recent call last):
            ...
            NotImplementedError: the rational 2-torsion images do not
            generate the kernel of the dual
        """
        if 'factors' in self._dual_ingredients:
            return self._dual_of_factors()
        cls = AbelianSurfaceIsogeny22
        A, B = self.domain(), self.codomain()
        Kʼ = self._dual_ingredients.get('kernel')
        if Kʼ is None:
            # two distinct nonzero images of rational 2-torsion points
            images = []
            for T in A.points_of_order_2():
                try:
                    # descend T if it is rational
                    T = A.base_change_point(T)
                except (TypeError, ValueError, ArithmeticError):
                    continue
                Q = self(T)
                if Q != B() and Q not in images:
                    images.append(Q)
                if len(images) == 2:
                    break
            else:
                raise NotImplementedError("the rational 2-torsion images do "
                                          "not generate the kernel of the "
                                          "dual")
            Kʼ = tuple(images)
        ψ = B.isogeny22(Kʼ)
        C = ψ.codomain()
        F, L = A.base_ring(), C.base_ring()
        ι = None
        # read ι off the images of three points, if C and A are of the same
        # kind (two products or two Jacobians)
        products = hasattr(C, 'E1') and hasattr(A, 'E1')
        jacobians = (hasattr(C, 'mobius_isomorphism')
                     and hasattr(A, 'mobius_isomorphism'))
        if L is F and (products or jacobians):
            for _ in range(2):
                # a second set of points if the first one is degenerate
                if products and not any(E.a1() or E.a3()
                                        for E in (A.E1, A.E2)):
                    Ps = [A(cls._ec_random_point(A.E1),
                            cls._ec_random_point(A.E2)) for _ in range(3)]
                else:
                    Ps = [A.random_element() for _ in range(3)]
                images = [ψ._call_(self._call_(P)) for P in Ps]
                targets = [2 * P for P in Ps]
                if products:
                    ι = cls._product_isomorphism_from_images(C, A, images,
                                                             targets)
                else:
                    ι = cls._jacobian_isomorphism_from_images(C, A, images,
                                                              targets)
                if ι is not None:
                    break
        if ι is None:
            AL = A if L is F else A.change_ring(L)
            Ps = [A.random_element() for _ in range(2)]
            images = [ψ(self(P)) for P in Ps]
            targets = [2 * P if AL is A else AL.base_change_point(2 * P)
                       for P in Ps]
            for ι in C.isomorphisms(AL):
                if all(ι(Q) == T for Q, T in zip(images, targets)):
                    break
            else:
                raise RuntimeError("no isomorphism to the domain composes "
                                   "to [2]")
            if AL is not A:
                # descend the images to the base field of the domain
                ι = AbelianSurfaceIsomorphism._base_change(AL, A) * ι
        φdual = ψ.post_compose(ι, Kʼ)
        φdual.dual.set_cache(self)
        return φdual

    def _dual_of_factors(self) -> AbelianSurfaceIsogeny22:
        r"""
        Return the dual of ``self``, a step composed with an isomorphism, as
        the composite of the duals of the two factors in reverse order.

        If the isomorphism `\iota` comes after the step `\varphi`, the kernel
        of `\hat\varphi \circ \iota^{-1}` is `\iota(\ker \hat\varphi)`.

        This is used by the ``dual`` methods of
        :class:`AbelianSurfaceIsogeny22` and its subclasses.

        OUTPUT: an instance of the class of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P1, P2, _ = A.E1_points_of_order_2()
            sage: φ = A.anti_isometry22((A(P1, P1), A(P2, P2)))
            sage: χ = A.swap() * φ
            sage: χdual = χ._dual_of_factors(); type(χdual).__name__
            'AntiIsometryIsogeny22'
            sage: P = A.random_element()
            sage: χdual(χ(P)) == 2 * P
            True

        TESTS::

            sage: [χdual(G) == A() for G in χdual.kernel_gens()]
            [True, True]
            sage: χ.dual().dual() is χ
            True
        """
        first, second = self._dual_ingredients['factors']
        χ = first.dual() * second.dual()
        if isinstance(second, AbelianSurfaceIsomorphism):
            χ._kernel_gens = tuple(second(P)
                                   for P in first.dual().kernel_gens())
        χ.dual.set_cache(self)
        return χ

    @staticmethod
    def _ec_random_point(E: EllipticCurve_finite_field) -> EllipticCurvePoint:
        r"""
        Return a random affine point of the elliptic curve ``E``, which has
        `a_1 = a_3 = 0`.

        The `y`-coordinate is a square root by ``_sqrts``. Sage's ``lift_x``
        costs about 5 ms at 256 bits.

        This is used by :meth:`dual` and :meth:`ProductIsogeny22.dual`.

        INPUT:

        - ``E`` -- an elliptic curve `y^2 = x^3 + a_2x^2 + a_4x + a_6`

        OUTPUT: a point of ``E``

        EXAMPLES::

            sage: E = EllipticCurve(GF(103), [0, 1, 0, 2, 3])
            sage: AbelianSurfaceIsogeny22._ec_random_point(E) in E
            True
        """
        from .abelian_surface import _sqrts
        F = E.base_ring()
        _, a2, _, a4, a6 = E.a_invariants()
        while True:
            X = F.random_element()
            ys = _sqrts(((X + a2) * X + a4) * X + a6)
            if ys:
                return E.point([X, ys[0], F.one()], check=False)

    @staticmethod
    def _jacobian_isomorphism_from_images(
        C: AbelianSurface,
        A: AbelianSurface,
        images: Points,
        targets: Points
    ) -> AbelianSurfaceIsomorphism | None:
        r"""
        Return the isomorphism `\iota: C \to A` of Jacobians with
        `\iota(Q_k) = T_k`, or ``None``.

        The `x`-map `M` of `\iota` sends the roots of `u(Q_k)` to those of
        `u(T_k)`, so `G_k = u(T_k)` and `H_k = u(Q_k)` satisfy `G_k(aX + bZ,
        cX + dZ) = \lambda_k H_k(X, Z)` for `k = 1, 2, 3`, as binary quadratic
        forms with coordinates `(g_2, g_1, g_0)`. The substitution `L: G
        \mapsto G \circ M` is linear and scales the polar form

        .. MATH::

            B(p, q) = p_1q_1 - 2(p_2q_0 + p_0q_2)

        of the discriminant by `\det(M)^2`. Hence `\lambda_i \lambda_j
        B(H_i, H_j) = \kappa B(G_i, G_j)`. With `\lambda_1 = 1` this gives
        `\kappa`, `\lambda_2` and `\lambda_3` without a square root. Then
        `L` is known on the basis `G_k`. Its columns are the images of `X^2,
        XZ, Z^2`, i.e., multiples of `(a^2, 2ab, b^2)`, `(ac, ad + bc, bd)`
        and `(c^2, 2cd, d^2)`, from which `M` is read off. Then `f_A(aX + b,
        cX + d) = e^2 f_C(X)` gives `e^2`, and the images fix the sign of
        `e`.

        This is used by :meth:`dual`.

        INPUT:

        - ``C``, ``A`` -- Jacobians over the same field

        - ``images`` -- at least three divisor classes `Q_k` of ``C``

        - ``targets`` -- divisor classes `T_k` of ``A``

        OUTPUT: an :class:`AbelianSurfaceIsomorphism`, or ``None`` if the
        `u(Q_k)` are not three quadratics, the forms are dependent, a polar
        form vanishes or the data are inconsistent

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^6 + 2*x^5 + 3*x + 7)
            sage: Jʼ = JacobianG2(J._poly(3*x + 1) / 49)
            sage: ι0 = Jʼ.mobius_isomorphism(J, (3, 1, 0, 1), F(7))
            sage: Ps = [Jʼ.random_element() for _ in range(4)]
            sage: cls = AbelianSurfaceIsogeny22
            sage: ι = cls._jacobian_isomorphism_from_images(
            ....:     Jʼ, J, Ps, [ι0(P) for P in Ps])
            sage: all(ι(P) == ι0(P) for P in Ps)
            True
        """
        from .abelian_surface import _sqrts
        pairs = [(T.uv()[0], Q.uv()[0]) for Q, T in zip(images, targets)]
        pairs = [(g, h) for g, h in pairs if g.degree() == 2 == h.degree()]
        if len(pairs) < 3:
            return None
        Gs = [g for g, _ in pairs[:3]]
        Hs = [h for _, h in pairs[:3]]
        # M = (a, b, c, d) with G_k(aX + bZ, cX + dZ) = λ_k H_k(X, Z)
        F = Gs[0].base_ring()

        def polar(p, q):
            return p[1] * q[1] - 2 * (p[0] * q[2] + p[2] * q[0])

        G = [vector(F, (g[2], g[1], g[0])) for g in Gs]
        H = [vector(F, (h[2], h[1], h[0])) for h in Hs]
        BH = [[polar(H[i], H[j]) for j in range(3)] for i in range(3)]
        if not all(c for row in BH for c in row):
            return None
        β = [[polar(G[i], G[j]) / BH[i][j] for j in range(3)]
             for i in range(3)]
        if not β[0][0]:
            return None
        λ = [F.one(), β[0][1] / β[0][0], β[0][2] / β[0][0]]
        # λ_i λ_j = κ β_ij with κ = 1/β_11
        if (λ[1] * λ[2] * β[0][0] != β[1][2]
                or λ[1] ** 2 * β[0][0] != β[1][1]
                or λ[2] ** 2 * β[0][0] != β[2][2]):
            return None
        MG = Matrix(F, G).transpose()
        if not MG.det():
            return None
        L = Matrix(F, [λ[k] * H[k] for k in range(3)]).transpose() * ~MG
        c0, c1, c2 = L.column(0), L.column(1), L.column(2)
        # (a, b) and (c, d) up to factors, from (a^2, 2ab, b^2), (c^2, ...)
        a0, b0 = (2 * c0[0], c0[1]) if c0[0] else (c0[1], 2 * c0[2])
        g0, d0 = (2 * c2[0], c2[1]) if c2[0] else (c2[1], 2 * c2[2])
        # (a, b) = k (a0, b0), (c, d) = (g0, d0): column 0 is t k^2 m0 and
        # column 1 is t k m1
        m0 = (a0 * a0, 2 * a0 * b0, b0 * b0)
        m1 = (a0 * g0, a0 * d0 + b0 * g0, b0 * d0)
        i = next((i for i in range(3) if m1[i] and c1[i]), None)
        j = next((j for j in range(3) if m0[j]), None)
        if i is None or j is None:
            return None
        k = (c0[j] / m0[j]) / (c1[i] / m1[i])
        M = (k * a0, k * b0, g0, d0)
        if not M[0] * M[3] - M[1] * M[2]:
            return None
        a, b, c, d = M
        fA, fC = A._poly, C._poly
        x = fC.parent().gen()
        num, den = a * x + b, c * x + d
        h = sum(fA[n] * num ** n * den ** (6 - n) for n in range(7))
        k = next(n for n in range(7) if fC[n])
        e2 = h[k] / fC[k]
        if h != e2 * fC:
            return None
        for e in _sqrts(e2):
            ι = C.mobius_isomorphism(A, M, e)
            if all(ι._call_(Q) == T for Q, T in zip(images, targets)):
                return ι
        return None

    @staticmethod
    def _ec_isomorphism_from_images(
        E: EllipticCurve_finite_field,
        Eʼ: EllipticCurve_finite_field,
        Rs: list[EllipticCurvePoint],
        Ts: list[EllipticCurvePoint]
    ) -> tuple[FieldElt, FieldElt] | None:
        r"""
        Return `(u, r)` such that `(x, y) \mapsto (u^2x + r, u^3y)` sends the
        points ``Rs`` of ``E`` to the points ``Ts`` of ``Eʼ``, or ``None``.

        Both curves have `a_1 = a_3 = 0`. Two points with distinct
        `x`-coordinates give `u^2` and `r` linearly, and `u = u^3/u^2` comes
        from one `y`-coordinate. This avoids Sage's isomorphism search.

        This is used by :meth:`_product_isomorphism_from_images` and
        :meth:`ProductIsogeny22.dual`.

        INPUT:

        - ``E``, ``Eʼ`` -- elliptic curves over the same field

        - ``Rs``, ``Ts`` -- lists of points of ``E`` and ``Eʼ``

        OUTPUT: a pair of field elements, or ``None`` if a curve has `a_1`
        or `a_3 \neq 0`, the points are degenerate or no such map exists

        EXAMPLES::

            sage: F = GF(103); E = EllipticCurve(F, [0, 1, 0, 2, 3])
            sage: Eʼ = E.change_weierstrass_model(2, 3, 0, 0)
            sage: γ = E.isomorphism_to(Eʼ)
            sage: Rs = [E.random_point() for _ in range(4)]
            sage: u, r = AbelianSurfaceIsogeny22._ec_isomorphism_from_images(
            ....:     E, Eʼ, Rs, [γ(R) for R in Rs])
            sage: all(γ(R) == Eʼ(u^2 * R[0] + r, u^3 * R[1]) for R in Rs if R)
            True
        """
        if E.a1() or E.a3() or Eʼ.a1() or Eʼ.a3():
            return None
        pts = [(R, T) for R, T in zip(Rs, Ts)
               if not R.is_zero() and not T.is_zero() and R[1] and T[1]]
        for R1, T1 in pts:
            for R2, T2 in pts:
                if R1[0] != R2[0]:
                    u2 = (T1[0] - T2[0]) / (R1[0] - R2[0])
                    if not u2:
                        return None
                    u = (T1[1] / R1[1]) / u2
                    if u * u != u2:
                        return None
                    return u, T1[0] - u2 * R1[0]
        return None

    @staticmethod
    def _product_isomorphism_from_images(
        C: AbelianSurface,
        A: AbelianSurface,
        images: Points,
        targets: Points
    ) -> AbelianSurfaceIsomorphism | None:
        r"""
        Return the isomorphism `\iota: C \to A` of elliptic products with
        `\iota(Q_k) = T_k`, or ``None``.

        Both orders of the factors are tried. Each factor isomorphism is
        solved by :meth:`_ec_isomorphism_from_images`.

        This is used by :meth:`dual`.

        INPUT:

        - ``C``, ``A`` -- elliptic products over the same field

        - ``images``, ``targets`` -- lists of points of ``C`` and ``A``

        OUTPUT: an :class:`AbelianSurfaceIsomorphism` or ``None``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0]); E2 = EllipticCurve(F, [3, 5])
            sage: E1ʼ = E1.change_weierstrass_model(ω, 2, 0, 0)
            sage: C, A = EllipticProduct(E2, E1ʼ), EllipticProduct(E1, E2)
            sage: ι0 = C.isomorphisms(A)[0]
            sage: Ps = [C.random_element() for _ in range(3)]
            sage: ι = AbelianSurfaceIsogeny22._product_isomorphism_from_images(
            ....:     C, A, Ps, [ι0(P) for P in Ps])
            sage: all(ι(P) == ι0(P) for P in Ps)
            True
        """
        for swap in (False, True):
            tA = (A.E2, A.E1) if swap else (A.E1, A.E2)
            γs = []
            for i, (E, Eʼ) in enumerate(zip((C.E1, C.E2), tA)):
                j = 1 - i if swap else i
                if E.j_invariant() != Eʼ.j_invariant():
                    break
                ur = AbelianSurfaceIsogeny22._ec_isomorphism_from_images(
                    E, Eʼ, [Q[i] for Q in images], [T[j] for T in targets])
                if ur is None:
                    break
                u, r = ur
                # sage's (u, r, s, t) is x = u^2 x' + r from the codomain
                γs.append(WeierstrassIsomorphism(
                    E, (1 / u, -r / u ** 2, 0, 0), Eʼ))
            else:
                ι = C.product_isomorphism(A, γs[0], γs[1], swap)
                if all(ι._call_(Q) == T for Q, T in zip(images, targets)):
                    return ι
        return None


class RichelotIsogeny22(AbelianSurfaceIsogeny22):
    r"""
    A Richelot isogeny between Jacobians of genus-2 curves.

    Created by :meth:`JacobianG2.richelot22`. See
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: A, B, C, E = F(3), F(5), F(7), F(1)
        sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
        sage: J = JacobianG2(f, type_1_inv=(A, B, C, E))
        sage: type(J.richelot22()).__name__
        'RichelotIsogeny22'

    TESTS::

        sage: isinstance(J.richelot22(), AbelianSurfaceIsogeny22)
        True
    """


class SplittingIsogeny22(AbelianSurfaceIsogeny22):
    r"""
    A `(2,2)`-isogeny from a Jacobian to a product of elliptic curves.

    Created by :meth:`JacobianG2.split22`. See
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2((x^2 - 2) * (x^2 - 3)
        ....:                                      * (x^2 - 5))
        sage: φ = J.split22((x^2 - 2, x^2 - 3, x^2 - 5))
        sage: SplittingIsogeny22 in [type(ψ) for ψ in φ.factors()]
        True

    TESTS::

        sage: isinstance(φ.codomain(), EllipticProduct)
        True
    """


class GluingIsogeny22(AbelianSurfaceIsogeny22):
    r"""
    A `(2,2)`-isogeny from a product of elliptic curves to a Jacobian.

    Created by :meth:`EllipticProduct.gluing22`. See
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E1 = EllipticCurve(F, [-1, 0])
        sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
        sage: A = EllipticProduct(E1, E2)
        sage: type(A.gluing22(A.isogeny22_kernels()[-1])).__name__
        'GluingIsogeny22'

    TESTS::

        sage: isinstance(A.isogeny22(A.isogeny22_kernels()[-1]),
        ....:            GluingIsogeny22)
        True
    """


class ProductIsogeny22(AbelianSurfaceIsogeny22):
    r"""
    A product `\phi_1 \times \phi_2` of `2`-isogenies of elliptic curves.

    Created by :meth:`EllipticProduct.product22`. See
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E1 = EllipticCurve(F, [-1, 0])
        sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
        sage: A = EllipticProduct(E1, E2)
        sage: type(A.product22(A.isogeny22_kernels()[0])).__name__
        'ProductIsogeny22'

    TESTS::

        sage: isinstance(A.isogeny22(A.isogeny22_kernels()[0]),
        ....:            ProductIsogeny22)
        True
    """

    @cached_method
    def dual(self) -> ProductIsogeny22:
        r"""
        Return the dual isogeny `\hat\phi_1 \times \hat\phi_2` of ``self``.

        The `2`-isogenies `\phi_i` are saved by
        :meth:`EllipticProduct.product22`. The kernel of `\hat\phi_i` is
        generated by `T_i' = \phi_i(T_i)` for a point `T_i` of order `2`
        outside `\ker \phi_i`. Its `x`-coordinate is a root of the quotient
        of the cubic by `x - x(P_i)`, `\ker\phi_i = \langle P_i \rangle`,
        found with one square root. Then `\hat\phi_i = \gamma_i \circ
        \psi_i` with `\psi_i` Vélu's isogeny with kernel `\langle T_i'
        \rangle` and `\gamma_i` solved by
        :meth:`AbelianSurfaceIsogeny22._ec_isomorphism_from_images` from
        `\gamma_i(\psi_i(\phi_i(R))) = 2R`. This replaces Sage's ``dual()``,
        which is used only if a curve has `a_1` or `a_3 \neq 0` or `T_i` is
        not rational. The kernel of the dual is generated by `(T_1', O)` and
        `(O, T_2')`.

        OUTPUT: a :class:`ProductIsogeny22`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: φ = A.product22(A.isogeny22_kernels()[0])
            sage: φdual = φ.dual(); type(φdual).__name__
            'ProductIsogeny22'
            sage: P = A.lift_xx(F(3), F(5))
            sage: φdual(φ(P)) == 2 * P
            True
            sage: Q = φ.codomain().random_element()
            sage: φ(φdual(Q)) == 2 * Q
            True

        TESTS::

            sage: φdual.dual() is φ
            True
            sage: [φdual(G) == A() for G in φdual.kernel_gens()]
            [True, True]
            sage: B = EllipticProduct(E1, E1)
            sage: ψ = B.product22((B(E1(0, 0), E1(0)), B(E1(0), E1(0, 0))))
            sage: R = B.random_element(); ψ.dual()(ψ(R)) == 2 * R
            True
        """
        if 'factors' in self._dual_ingredients:
            return self._dual_of_factors()
        from .abelian_surface import _sqrts
        cls = AbelianSurfaceIsogeny22
        A, B = self.domain(), self.codomain()
        duals, Ts = [], []
        for E, φ in zip((A.E1, A.E2), self._dual_ingredients['isogenies']):
            Eʼ = φ.codomain()
            φdual = None
            if not (E.a1() or E.a3() or Eʼ.a1() or Eʼ.a3()):
                F = E.base_ring()
                _, a2, _, a4, _ = E.a_invariants()
                x0 = -φ.kernel_polynomial()[0]
                # x^3 + a2 x^2 + a4 x + a6 = (x - x0)(x^2 + s x + t)
                s = a2 + x0
                t = a4 + x0 * s
                sq = _sqrts(s * s - 4 * t)
                if sq:
                    T = E.point([(-s + sq[0]) / 2, F.zero(), F.one()],
                                check=False)
                    Tʼ = φ(T)
                    ψ = Eʼ.isogeny(Tʼ)
                    Rs = [cls._ec_random_point(E) for _ in range(3)]
                    ur = cls._ec_isomorphism_from_images(
                        ψ.codomain(), E, [ψ(φ(R)) for R in Rs],
                        [2 * R for R in Rs])
                    if ur is not None:
                        u, r = ur
                        γ = WeierstrassIsomorphism(
                            ψ.codomain(), (1 / u, -r / u ** 2, 0, 0), E)
                        φdual = γ * ψ
            if φdual is None:
                # sage's dual
                φdual = φ.dual()
                Tʼ = Eʼ.lift_x(-φdual.kernel_polynomial()[0])
            duals.append(φdual)
            Ts.append(Tʼ)
        φdual1, φdual2 = duals

        def φdual(P: SurfacePoint) -> SurfacePoint:
            return A(φdual1(P[0]), φdual2(P[1]))

        Kʼ = (B(Ts[0], B.E2(0)), B(B.E1(0), Ts[1]))
        χ = ProductIsogeny22(B, A, Kʼ, φdual)
        χ._dual_ingredients['isogenies'] = (φdual1, φdual2)
        χ.dual.set_cache(self)
        return χ


class AntiIsometryIsogeny22(AbelianSurfaceIsogeny22):
    r"""
    The `(2,2)`-endomorphism `(Q, R) \mapsto (Q + \gamma^{-1}(R), \gamma(Q) -
    R)` of `\mathcal{E}_1 \times \mathcal{E}_2`, for an isomorphism `\gamma:
    \mathcal{E}_1 \to \mathcal{E}_2`.

    Its kernel is the graph of `\gamma` on `\mathcal{E}_1[2]`. Created by
    :meth:`EllipticProduct.anti_isometry22`. See
    :class:`AbelianSurfaceIsogeny22` for the input.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: E = EllipticCurve(F, [-1, 0])
        sage: A = EllipticProduct(E, E)
        sage: P1, P2, _ = A.E1_points_of_order_2()
        sage: φ = A.anti_isometry22((A(P1, P1), A(P2, P2)))
        sage: type(φ).__name__, φ.codomain() is A
        ('AntiIsometryIsogeny22', True)

    TESTS::

        sage: φ(A(P1, P1)) == A()
        True
    """

    @cached_method
    def dual(self) -> AntiIsometryIsogeny22:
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
        if 'factors' in self._dual_ingredients:
            return self._dual_of_factors()
        return self


class AbelianSurfaceIsomorphism(AbelianSurfaceHom):
    r"""
    An isomorphism of principally polarised abelian surfaces, given by an
    explicit map on points.

    Instances are usually created by the ``isomorphisms`` methods of
    :class:`AbelianSurface`, or internally for a change of model or a base
    change.

    INPUT:

    - ``domain``, ``codomain`` -- :class:`AbelianSurface`

    - ``map`` -- function from points of ``domain`` to points of ``codomain``

    - ``custom_name`` -- string (default: ``None``); a name for ``self``

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2(x^5 - x)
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
        map: PointMap,
        *,
        custom_name: str | None = None
    ):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceIsomorphism` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: ι = AbelianSurfaceIsomorphism(J, J, lambda D: -D)
            sage: D = J.lift_x(F(2))
            sage: ι(D) == -D
            True

        TESTS::

            sage: ι.kernel_gens()
            ()
        """
        super().__init__(domain, codomain, 1, (), custom_name=custom_name)
        self._map: PointMap = map

    def _call_(self, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return the image of ``P`` under ``self``.

        This is used by ``self(P)``, through Sage's ``Map.__call__``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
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
        returned unchanged, as points of the base change of ``codomain``. As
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
            sage: J = JacobianG2(x^5 - x)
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
          :meth:`JacobianG2.mobius_isomorphism`);
        - ``'product'``: `(\gamma_1, \gamma_2, \text{swap})` for a product of
          isomorphisms of elliptic curves (see
          :meth:`EllipticProduct.product_isomorphism`);
        - ``'base_change'``: a base change to an extension, whose inverse
          descends points (see :meth:`_base_change`);
        - ``'factors'``: the two isomorphisms of which ``self`` is the
          composite;
        - ``'identity'``: the identity, which is its own inverse.

        OUTPUT: an :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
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
            sage: AbelianSurfaceIsomorphism(J, J, lambda D: -D).dual()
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
            ι = B.product_isomorphism(A, *((γ2, γ1) if swap else (γ1, γ2)),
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

    def __invert__(self) -> AbelianSurfaceIsomorphism:
        r"""
        Return the inverse of ``self``, which is its dual.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: γ = J.transform_to_type_1((x, x^2 - 1))
            sage: D = J.lift_xx(F(2), F(3))
            sage: (~γ)(γ(D)) == D, ~γ is γ.dual()
            (True, True)
        """
        return self.dual()

    def __pow__(self, n: Int,
                modulus: None = None) -> AbelianSurfaceIsomorphism:
        r"""
        Return the `n`-th power of ``self``, an automorphism.

        INPUT:

        - ``n`` -- integer. If `n < 0`, the inverse is used

        OUTPUT: an :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^6 + 1)
            sage: ι = J.mobius_isomorphism(J, (F(0), F(1), F(1), F(0)), F(1))
            sage: D = J.random_element()
            sage: (ι^2)(D) == D, (ι^-1)(ι(D)) == D, (ι^0)(D) == D
            (True, True, True)

        TESTS::

            sage: E = EllipticCurve(F, [-1, 0])
            sage: σ = EllipticProduct(E, EllipticCurve(F, [1, 1])).swap()
            sage: σ^2
            Traceback (most recent call last):
            ...
            ValueError: self must be an automorphism
        """
        if self.domain() is not self.codomain():
            raise ValueError("self must be an automorphism")
        n = Integer(n)
        if n < 0:
            return (~self) ** (-n)
        if n == 0:
            ι = AbelianSurfaceIsomorphism(self.domain(), self.domain(),
                                          lambda P: P)
            ι._dual_ingredients['identity'] = True
            return ι
        ι = self
        for _ in range(n - 1):
            ι = self * ι
        return ι


class AbelianSurfaceHom_scalar(AbelianSurfaceHom):
    r"""
    Multiplication by a nonzero integer `n` on an abelian surface.

    It has reduced degree `|n|` and is its own dual. Its kernel `A[n]` is not
    stored. Instances are created by ``n * φ``.

    INPUT:

    - ``surface`` -- an :class:`AbelianSurface`

    - ``n`` -- nonzero integer

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2(x^5 - x, custom_name="J")
        sage: m = AbelianSurfaceHom_scalar(J, -3); m
        Multiplication by -3 on J
        sage: D = J.lift_xx(F(2), F(3))
        sage: m(D) == -3 * D, m.reduced_degree(), m.dual() is m
        (True, 3, True)
    """
    def __init__(self, surface: AbelianSurface, n: Int):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceHom_scalar` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: AbelianSurfaceHom_scalar(J, 2).kernel_gens()
            ()

        TESTS::

            sage: AbelianSurfaceHom_scalar(J, 0)
            Traceback (most recent call last):
            ...
            ValueError: n must be nonzero
        """
        n = Integer(n)
        if n == 0:
            raise ValueError("n must be nonzero")
        super().__init__(surface, surface, abs(n))
        self._n: Integer = n

    def _call_(self, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return `nP`.

        This is used by :meth:`AbelianSurfaceHom.__call__`.

        INPUT:

        - ``P`` -- a point of the surface

        OUTPUT: the point `nP`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P = A.random_element()
            sage: AbelianSurfaceHom_scalar(A, 5)._call_(P) == 5 * P
            True
        """
        return self._n * P

    def _change_ring(self, K: FiniteField) -> AbelianSurfaceHom_scalar:
        r"""
        Return multiplication by `n` on the base change to `K`.

        This is used by :meth:`AbelianSurfaceHom.change_ring`.

        INPUT:

        - ``K`` -- finite field

        OUTPUT: an :class:`AbelianSurfaceHom_scalar`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: mK = AbelianSurfaceHom_scalar(J, 2).change_ring(
            ....:     F.extension(2, 'ζ'))
            sage: D = mK.domain().random_element(); mK(D) == 2 * D
            True
        """
        return AbelianSurfaceHom_scalar(self.domain()._extension(K), self._n)

    def dual(self) -> AbelianSurfaceHom_scalar:
        r"""
        Return the dual of ``self``, which is ``self``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: m = AbelianSurfaceHom_scalar(J, 2); m.dual() is m
            True
        """
        return self

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        This is used by ``repr(self)``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: AbelianSurfaceHom_scalar(JacobianG2(x^5 - x), 2)
            Multiplication by 2 on Jacobian of y^2 = x^5 + 6142*x over
            GF(6143^2)
        """
        return f"Multiplication by {self._n} on {self.domain()}"


class AbelianSurfaceHom_composite(AbelianSurfaceHom):
    r"""
    A composite of morphisms of principally polarised abelian surfaces.

    The factors are stored in the order in which they are applied. A point is
    mapped through each in turn. This mirrors
    :class:`~sage.schemes.elliptic_curves.hom_composite.EllipticCurveHom_composite`.
    Instances are created by ``*`` and by :meth:`from_factors`.

    INPUT:

    - ``factors`` -- nonempty list of :class:`AbelianSurfaceHom`, each with
      domain the codomain of the previous one

    - ``kernel_gens`` -- tuple (default: ``()``). Generators of the kernel,
      stored and not computed

    - ``custom_name`` -- string (default: ``None``); a name for ``self``

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2(x^5 - x)
        sage: ψ = J.isogeny22((x, x^2 - 1))
        sage: φ = ψ.codomain().isogeny22() * ψ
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
        kernel_gens: KernelGens = (),
        *,
        custom_name: str | None = None
    ):
        r"""
        Initialise ``self``.

        See :class:`AbelianSurfaceHom_composite` for the input.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: ι = AbelianSurfaceIsomorphism(J, J, lambda D: -D)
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
                         kernel_gens, custom_name=custom_name)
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

        - ``kernel_gens`` -- tuple (default: ``()``). Generators of the kernel
          of the composite

        OUTPUT: an :class:`AbelianSurfaceHom_composite`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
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
            sage: J = JacobianG2(x^5 - x)
            sage: ψ = J.isogeny22((x, x^2 - 1))
            sage: φ = ψ.codomain().isogeny22() * ψ
            sage: [ψ.reduced_degree() for ψ in φ.factors()]
            [2, 2]

        TESTS::

            sage: φ.list() is φ.factors()
            True
        """
        return self._factors

    list = chain = factors

    def __len__(self) -> int:
        r"""
        Return the number of factors of ``self``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: χ = φ.codomain().isogeny22() * φ
            sage: len(χ), len(χ) == len(χ.factors())
            (2, True)
        """
        return len(self._factors)

    def _call_(self, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return the image of ``P``, mapped through each factor in turn.

        This is used by ``self(P)``, through Sage's ``Map.__call__``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: ψ = J.isogeny22((x, x^2 - 1))
            sage: φ = ψ.codomain().isogeny22() * ψ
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
            sage: J = JacobianG2(x^5 - x)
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
            sage: J = JacobianG2(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1))
            sage: ψ = φ.codomain().isogeny22()
            sage: χ = ψ * φ; χdual = χ.dual()
            sage: D = J.lift_xx(F(2), F(3))
            sage: χdual(χ(D)) == 4 * D
            True
            sage: D2 = χ.codomain().random_element()
            sage: χ(χdual(D2)) == 4 * D2
            True

        TESTS::

            sage: χdual.dual() is χ, χdual.kernel_gens()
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


# names used before the classes above followed Sage's conventions
PPAS_Isogeny = AbelianSurfaceHom
PPAS_22Isogeny = AbelianSurfaceIsogeny22
PPAS_Isomorphism = AbelianSurfaceIsomorphism
