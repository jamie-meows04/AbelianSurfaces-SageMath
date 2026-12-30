r"""
Abelian surfaces and their isogenies

This module is the base of the package ``abelian_surface``, which extends
Sage's functionality for computing with principally polarised abelian
surfaces over finite fields and the isogenies between them. The package has
the modules

- ``abelian_surface``: the common base class :class:`AbelianSurface`, the
  type aliases and some helper functions,
- ``jacobian_g2``: Jacobians of genus-2 hyperelliptic curves
  (:class:`JacobianG2`),
- ``elliptic_product``: products of two elliptic curves
  (:class:`EllipticProduct`),
- ``elliptic_product_point_set``: the sets of points of these products
  (:class:`EllipticProductPointSet`), and
- ``abelian_surface_hom``: the isogenies and isomorphisms between these
  surfaces.

For `2 \times 2` quaternion matrices under the Ibukiyama--Katsura--Oort (IKO)
correspondence [CDKLPT2025]_, see :class:`IKO` in the module
``klpt2.iko``.

The package implements polarised `(2,2)`-isogenies between principally
polarised abelian surfaces over finite fields, of all four kinds:

- Richelot isogenies between Jacobians
  (:meth:`JacobianG2.richelot22`), after a change of
  model to a type-1 equation
  (:meth:`JacobianG2.transform_to_type_1`), following
  [Kun2024]_;
- splitting isogenies from a Jacobian to a product of elliptic curves
  (:meth:`JacobianG2.split22`), following [OP2022]_ and
  [Smi2005]_;
- products of `2`-isogenies of elliptic curves
  (:meth:`EllipticProduct.product22`);
- gluing isogenies from a product of elliptic curves to a Jacobian
  (:meth:`EllipticProduct.gluing22`), following [OP2022]_.

Points of Jacobians are divisor classes in Mumford representation, and
isogenies are evaluated on them directly at the level of the Jacobian, i.e.,
neither on the curve nor on the Kummer surface. Kernels which are not rational
are handled by computing over an extension of the base field.

.. RUBRIC:: Conventions

Let `\mathcal{C}: y^2 = f(x)` be a genus-2 curve over `\GF{q}` with `\deg f =
6` and leading coefficient `c`. If `c` is a square, `\mathcal{C}` has two
points at infinity `\infty_\pm = (1 : \pm\alpha : 0)`, where `\alpha^2 = c` and
`\alpha` is chosen so that `\alpha < -\alpha` in Sage's ordering of `\GF{q}`.
Write `D_\infty = \infty_+ + \infty_-`, and `D_\infty = 2\infty` if `\deg f =
5`, with `\infty = (1 : 0 : 0)`. A divisor class with Mumford coordinates `(u,
v)` and weight `w` is written `(u, v : w)`. It is the class of

.. MATH::

    D_0 + w \infty_+ + (2 - \deg u - w) \infty_- - D_\infty,

where `D_0` is the affine effective divisor cut out by `(u, v)`. Thus `w` is
the number of copies of `\infty_+` in the effective part. This is the balanced
representation of [GHM2008]_, which Sage also uses. For example, `(1, 0 :
1)` is zero and `(1, 0 : 2)` is `[\infty_+ - \infty_-]`. The order of
`\pm\alpha`, and hence the meaning of `\infty_+`, may change under an extension
of the base field. Base change maps take this into account.

Whenever a pair of square roots `\pm r` is needed, they are ordered so that the
smaller one in Sage's ordering comes first.

EXAMPLES:

A Richelot isogeny, evaluated on a divisor class::

    sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
    sage: x = polygen(F)
    sage: J = JacobianG2(x^6 + 2*x^5 + 3*x + 7)
    sage: φ = J.isogeny22(J.isogeny22_kernels()[0])
    sage: D = J.lift_xx(F(2), F(3))
    sage: φ(D + D) == φ(D) + φ(D)
    True

A gluing isogeny from a product of elliptic curves::

    sage: E1 = EllipticCurve(F, [-1, 0])
    sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
    sage: A = EllipticProduct(E1, E2)
    sage: φ = A.isogeny22(A.isogeny22_kernels()[-1])
    sage: φ.codomain()
    Jacobian of y^2 = ... over GF(6143^2)

REFERENCES:

- [Kun2024]_ S. Kunzweiler, *Efficient computation of* `(2^n,
  2^n)`*-isogenies*. Designs, Codes and Cryptography 92 (2024), 1761--1802.
  :doi:`10.1007/s10623-024-01366-1`, https://ia.cr/2022/990. Code:
  https://github.com/sabrinakunzweiler/richelot-isogenies (CC0).
- [OP2022]_ R. Oudompheng and G. Pope, *A note on reimplementing the
  Castryck--Decru attack and lessons learned for SageMath*. Cryptology ePrint
  Archive, Paper 2022/1283, https://ia.cr/2022/1283. Code:
  https://github.com/GiacomoPope/Castryck-Decru-SageMath (MIT licence).
- [Smi2005]_ B. Smith, *Explicit endomorphisms and correspondences*. PhD
  thesis, University of Sydney, 2005.
- [CDKLPT2025]_ https://ia.cr/2025/372 (IKO correspondence and KLPT`^2`).
- [DJP2014]_ L. De Feo, D. Jao and J. Plût, *Towards quantum-resistant
  cryptosystems from supersingular elliptic curve isogenies*. Journal of
  Mathematical Cryptology 8 (2014), 209--247. :doi:`10.1515/jmc-2012-0015`.
- [SIKE]_ *Supersingular Isogeny Key Encapsulation*, specification,
  https://sike.org/files/SIDH-spec.pdf (Algorithm 60, optimal strategy).
- [GHM2008]_ S. D. Galbraith, M. Harrison and D. J. Mireles Morales,
  *Efficient hyperelliptic arithmetic using balanced representation for
  divisors*. In: Algorithmic Number Theory -- ANTS VIII, Lecture Notes in
  Computer Science 5011, Springer (2008). :doi:`10.1007/978-3-540-79456-1_23`.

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

from collections.abc import Callable, Iterable
from functools import cache, wraps
from inspect import Parameter, signature
from itertools import combinations
from itertools import product as iproduct
from typing import TYPE_CHECKING, Any, TypeAlias

from sage.groups.additive_abelian.additive_abelian_wrapper import (
    AdditiveAbelianGroupWrapper, basis_from_generators)
from sage.groups.generic import order_from_multiple
from sage.matrix.constructor import matrix
from sage.matrix.matrix_generic_dense import Matrix_generic_dense
from sage.matrix.symplectic_basis import symplectic_basis_over_ZZ
from sage.misc.cachefunc import cached_method
from sage.misc.misc_c import prod
from sage.rings.finite_rings.element_base import FiniteRingElement
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_element import Polynomial
from sage.schemes.elliptic_curves.ell_point import (
    EllipticCurvePoint_finite_field)
from sage.schemes.hyperelliptic_curves.jacobian_morphism import (
    MumfordDivisorClassField)
from sage.schemes.weighted_projective.weighted_projective_point import (
    SchemeMorphism_point_weighted_projective_ring as ProjectivePoint)

try:
    from .abelian_surface_hom import (
        AbelianSurfaceHom, AbelianSurfaceHom_composite,
        AbelianSurfaceIsomorphism)
except ImportError:
    from abelian_surface.abelian_surface_hom import (
        AbelianSurfaceHom, AbelianSurfaceHom_composite,
        AbelianSurfaceIsomorphism)

if TYPE_CHECKING:
    from .elliptic_product_point_set import ProductPoint


#: an integer argument, which may be a Python ``int``
Int: TypeAlias = int | Integer
#: an element of the base field (or of an extension)
FieldElt: TypeAlias = FiniteRingElement
#: a point of an elliptic curve
EllipticCurvePoint: TypeAlias = EllipticCurvePoint_finite_field
#: a divisor class of a :class:`JacobianG2`
JacobianPoint: TypeAlias = MumfordDivisorClassField
#: Mumford coordinates `(u, v)` of a divisor class
MumfordPair: TypeAlias = tuple[Polynomial, Polynomial]
#: a pair of Mumford pairs, the divisor `E - E'` in
#: :meth:`JacobianG2._miller_loop`
DivisorPair: TypeAlias = tuple[MumfordPair, MumfordPair]
#: a `(2,2)`-kernel of a Jacobian, as divisor classes or quadratic factors
Kernel22: TypeAlias = tuple[JacobianPoint | Polynomial, ...]
#: a factorisation `f = c G_1 G_2 G_3` into quadratics (or a linear factor)
QuadraticSplitting: TypeAlias = tuple[Polynomial, Polynomial, Polynomial]
#: a divisor on a curve, as a dictionary from points to multiplicities
DivisorDict: TypeAlias = dict[ProjectivePoint, int]
#: a function `d \prod_i (y - v_i) / u'_i`, as ``(num, yv, den)``, see
#: :meth:`JacobianG2._cantor_with_function`
MillerFunction: TypeAlias = tuple[list[Polynomial], list[Polynomial],
                                  list[Polynomial]]
#: a dense matrix, e.g. over a quaternion algebra or ``Zmod(n)``
Mat: TypeAlias = Matrix_generic_dense

# Type aliases involving the classes of the other modules of this package.
# They are strings (forward references), since those modules import this one.

#: a point of an :class:`AbelianSurface`
SurfacePoint: TypeAlias = "JacobianPoint | ProductPoint"
#: a tuple of points
Points: TypeAlias = "tuple[SurfacePoint, ...]"
#: generators of the kernel of an isogeny
KernelGens: TypeAlias = "tuple[SurfacePoint, ...]"
#: a basis `(P_1, P_2, Q_1, Q_2)` of an `n`-torsion subgroup
TorsionBasis: TypeAlias = (
    "tuple[SurfacePoint, SurfacePoint, SurfacePoint, SurfacePoint]")
#: a function on points, defining an isogeny or isomorphism
PointMap: TypeAlias = "Callable[[SurfacePoint], SurfacePoint]"



def sum(data: Iterable) -> Any:
    r"""
    Return the sum of the elements of ``data``.

    Unlike the builtin :func:`sum`, this does not start from the integer `0`,
    so it can be used for elements of groups which do not coerce from `\ZZ`,
    such as points of :class:`EllipticProduct`. The empty sum is ``0``.

    INPUT:

    - ``data`` -- iterable of elements of an additive group

    EXAMPLES::

        sage: sum([1, 2, 3])
        6
        sage: E = EllipticCurve(GF(11), [1, 0])
        sage: P = E.lift_x(GF(11)(5))
        sage: sum([P, P]) == 2 * P
        True

    TESTS::

        sage: sum([])
        0
    """
    result = 0
    for p in data:
        if not result:
            result = p
        else:
            result += p
    return result


def dot(v1: Iterable, v2: Iterable) -> Any:
    r"""
    Return the dot product of ``v1`` and ``v2``.

    INPUT:

    - ``v1`` -- sequence of elements of an additive group, or of a ring

    - ``v2`` -- sequence of the same length, whose entries can multiply those
      of ``v1``

    EXAMPLES::

        sage: dot([1, 2, 3], [4, 5, 6])
        32
        sage: E = EllipticCurve(GF(11), [1, 0])
        sage: P = E.lift_x(GF(11)(5))
        sage: dot([P, P], [1, 2]) == 3 * P
        True

    TESTS::

        sage: dot([1, 2], [3])
        Traceback (most recent call last):
        ...
        ValueError: Vectors must be of the same length.
    """
    if len(v1) != len(v2):
        raise ValueError("Vectors must be of the same length.")
    return sum(v1[i] * v2[i] for i in range(len(v1)))


def _over_point_field(method: Callable) -> Callable:
    r"""
    Return a wrapper allowing ``method`` to accept points over an extension.

    If a point among the arguments of ``method``, or in a list or tuple
    among them, is defined over an extension `K` of the base field, then
    ``method`` is called on the base change of the surface to `K` instead.
    The other points are base changed to `K` too.

    This is used by :meth:`AbelianSurface.division_points`,
    :meth:`AbelianSurface.halve`, :meth:`JacobianG2.weil_pairing`,
    :meth:`JacobianG2.support`, :meth:`JacobianG2.positive_support`,
    :meth:`EllipticProduct.weil_pairing` and
    :meth:`EllipticProduct.division_points`.

    INPUT:

    - ``method`` -- a method of an :class:`AbelianSurface`

    OUTPUT: the method with the dispatch described above

    EXAMPLES:

    Points of order `2` defined over `\GF{p^4}` but not over `\GF{p^2}`::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2((x^2 - ω - 2) * (x^2 - 3) * (x^2 - 5))
        sage: K.<ζ> = F.extension(2)
        sage: JK = J.change_ring(K)
        sage: y = polygen(K)
        sage: r = (y^2 - ω - 2).roots()[0][0]
        sage: T = JK((y - r) * (y - F(3).sqrt()), 0)
        sage: U = JK((y - r) * (y - F(5).sqrt()), 0)
        sage: J.weil_pairing(T, U, 2) == JK.weil_pairing(T, U, 2)
        True
        sage: V = J(x^2 - 3, 0)
        sage: J.weil_pairing(V, T, 2) == JK.weil_pairing(JK(V), T, 2)
        True
        sage: J.support(T) == JK.support(T)
        True
        sage: J.positive_support(T) == JK.positive_support(T)
        True

    On an elliptic product::

        sage: E = EllipticCurve(F, [1, 0])
        sage: A = EllipticProduct(E, E)
        sage: AK = A.change_ring(K)
        sage: P = AK(E.change_ring(K).lift_x(ζ + 1), 0)
        sage: n = P[0].order()
        sage: A.weil_pairing(P, 2*P, n) == AK.weil_pairing(P, 2*P, n)
        True
        sage: len(A.division_points(P, 2)) == len(AK.division_points(P, 2))
        True

    Halving over the extension::

        sage: F.<ω> = GF((103, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2((x^2 - ω - 2) * (x^2 - 3) * (x^2 - 5))
        sage: JK = J.change_ring(F.extension(2, 'ζ'))
        sage: R = 2 * JK.random_element()
        sage: Hs = J.division_points(R, 2)
        sage: len(Hs), all(2 * H == R for H in Hs)
        (16, True)
        sage: 2 * J.halve(R)[0] == R
        True
    """
    def is_point(P: object) -> bool:
        from .elliptic_product_point_set import EllipticProductPointSet
        return hasattr(P, 'uv') or isinstance(P, EllipticProductPointSet.Element)

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        F = self.base_ring()
        points = [P for a in args
                  for P in (a if isinstance(a, list | tuple) else (a,))
                  if is_point(P)]
        K = max((self._point_field(P) for P in points),
                key=lambda L: L.degree(), default=F)
        if K.degree() <= F.degree():
            return method(self, *args, **kwargs)
        S = self.change_ring(K)

        def lift(a):
            if isinstance(a, list | tuple):
                return type(a)(lift(b) for b in a)
            if is_point(a) and self._point_field(a) != K:
                return S.base_change_point(a)
            return a

        return getattr(S, method.__name__)(*(lift(a) for a in args),
                                           **kwargs)

    return wrapper


def _named(method: Callable) -> Callable:
    r"""
    Return a wrapper adding the keyword-only arguments ``custom_name`` and
    ``codomain_name`` to ``method``.

    The wrapper renames the map returned by ``method`` to ``custom_name`` and
    its codomain to ``codomain_name``, when they are given. A codomain which
    is the surface itself is not renamed: ``codomain_name`` then raises a
    ``ValueError``.

    This is used by :meth:`AbelianSurface.isogeny`,
    :meth:`JacobianG2.isogeny22`, :meth:`JacobianG2.richelot22`,
    :meth:`JacobianG2.classical_richelot22`, :meth:`JacobianG2.split22`,
    :meth:`EllipticProduct.isogeny22`, :meth:`EllipticProduct.product22`,
    :meth:`EllipticProduct.anti_isometry22` and
    :meth:`EllipticProduct.gluing22`.

    INPUT:

    - ``method`` -- a method of an :class:`AbelianSurface` returning an
      :class:`AbelianSurfaceHom`

    OUTPUT: the method with the two keyword arguments described above

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2(x^5 - x, custom_name="J")
        sage: φ = J.isogeny22((x, x^2 - 1), custom_name="φ",
        ....:                 codomain_name="J'")
        sage: φ, φ.codomain()
        (φ, J')
        sage: φ._repr_()
        "(2,2)-isogeny from J to J'"

    TESTS::

        sage: E = EllipticCurve(F, [-1, 0])
        sage: A = EllipticProduct(E, E)
        sage: P1, P2, _ = A.E1_points_of_order_2()
        sage: A.anti_isometry22((A(P1, P1), A(P2, P2)), codomain_name="B")
        Traceback (most recent call last):
        ...
        ValueError: the codomain is the domain; rename it directly
        sage: 'custom_name' in signature(J.richelot22).parameters
        True
    """
    @wraps(method)
    def wrapper(self, *args, custom_name: str | None = None,
                codomain_name: str | None = None, **kwargs):
        φ = method(self, *args, **kwargs)
        if codomain_name is not None:
            if φ.codomain() is self:
                raise ValueError("the codomain is the domain; "
                                 "rename it directly")
            φ.codomain().rename(codomain_name)
        if custom_name is not None:
            φ.rename(custom_name)
        return φ

    # show the new arguments in signature() and help()
    names = [Parameter(name, Parameter.KEYWORD_ONLY, default=None,
                       annotation='str | None')
             for name in ('custom_name', 'codomain_name')]
    sig = signature(method)
    wrapper.__signature__ = sig.replace(
        parameters=[*sig.parameters.values(), *names])
    return wrapper


def _sqrts(a: FieldElt) -> tuple[FieldElt, ...]:
    r"""
    Return the square roots of ``a``, the smaller one first, or ``()`` if
    ``a`` is not a square.

    Over `\GF{p^2} = \GF{p}[\omega]/(\omega^2 + 1)` with `p \equiv 3
    \pmod 4`, this uses two exponentiations in `\GF{p}`: if `a = x +
    y\omega`, then `s = \sqrt{x^2 + y^2} = (x^2 + y^2)^{(p+1)/4}`, `t =
    \sqrt{(x \pm s)/2}` and `\sqrt{a} = t + (y/2t)\omega`. This is much
    faster than Sage's ``sqrt``, which uses Tonelli--Shanks and is slow when
    `p + 1` is divisible by a large power of `2`. Other fields use Sage.

    This is used by :meth:`JacobianG2.isogeny22`,
    :meth:`JacobianG2.transform_to_type_1`,
    :meth:`JacobianG2.split22`,
    :meth:`JacobianG2.sqrt_lc`,
    :meth:`JacobianG2.random_element` and
    :meth:`JacobianG2.support`.

    INPUT:

    - ``a`` -- element of a finite field

    OUTPUT: a tuple of zero, one or two elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _sqrts
        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: _sqrts(F(4))
        (2, 6141)
        sage: _sqrts(3 + ω) == tuple(sorted((3 + ω).sqrt(all=True)))
        True

    TESTS::

        sage: all(_sqrts(a) == (tuple(sorted(a.sqrt(all=True)))
        ....:                   if a.is_square() else ())
        ....:     for a in [F.random_element() for _ in range(100)])
        True
        sage: _sqrts(F(0)), _sqrts(GF(7)(2))
        ((0,), (3, 4))
        sage: _sqrts(GF(7)(3))
        ()
    """
    F = a.parent()
    if not a:
        return (a,)
    p = F.characteristic()
    if (F.degree() != 2 or p % 4 != 3
            or F.modulus() != F.modulus().parent()([1, 0, 1])):
        return tuple(sorted(a.sqrt(all=True))) if a.is_square() else ()
    e, ω = (p + 1) // 4, F.gen()
    x, y = [F(c) for c in a.polynomial().padded_list(2)]
    if not y:
        r = x ** e
        if r * r != x:
            r = ω * (-x) ** e
    else:
        n = x * x + y * y
        s = n ** e
        h = (x + s) / 2
        t = h ** e
        if t * t != h:
            h = (x - s) / 2
            t = h ** e
        r = t + y / (2 * t) * ω if t else F(0)
    if r * r != a:
        return ()
    return tuple(sorted((r, -r)))


class AbelianSurface:
    r"""
    Common base class of principally polarised abelian surfaces.

    This is a mixin of :class:`JacobianG2` and :class:`EllipticProduct`, each
    with its standard polarisation. It collects what does not depend on the
    model: isogenies of `2`-power degree computed as chains of `(2,2)`-steps,
    and isotropy tests for the Weil pairing, and the group structure of the
    rational points (:meth:`abelian_group`, :meth:`torsion_basis`,
    :meth:`symplectic_torsion_basis`, :meth:`division_points`). Each subclass
    provides ``isogeny22``, ``base_ring``, ``weil_pairing``,
    ``frobenius_polynomial``, ``random_element`` and :meth:`_weil_pairing_2`.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = JacobianG2(x^5 - x)
        sage: E = EllipticCurve(F, [-1, 0])
        sage: A = EllipticProduct(E, E)
        sage: isinstance(J, AbelianSurface), isinstance(A, AbelianSurface)
        (True, True)

    TESTS::

        sage: J.is_isotropic([J(x, 0), J(x^2 - 1, 0)])
        True
    """

    @_named
    def isogeny(
        self,
        kernel_gens: KernelGens,
        check: bool = True
    ) -> AbelianSurfaceHom:
        r"""
        Return the isogeny from ``self`` with kernel generated by
        ``kernel_gens``.

        By default, the isogeny is computed as a chain of `(2,2)`-isogenies:

        - Two generators `(P, Q)`, both of order `2^n`, generating a maximal
          isotropic subgroup of `\mathcal{A}[2^n]`, give a `(2^n,
          2^n)`-isogeny. At each step the kernel of the next `(2,2)`-isogeny is
          `(2^{m-1} P, 2^{m-1} Q)`, where `2^m` is the current order of `P` and
          `Q`. `P` and `Q` are then pushed through it, so `n` steps are needed.

        - Three generators `(P, Q, R)` of orders `(2^e, 2^{e-f}, 2^f)` give a
          `(2^e, 2^{e-f}, 2^f)`-isogeny: first the `(2^{e-f}, 2^{e-f})`-isogeny
          `\varphi_1` with kernel `(2^f P, Q)`, then the `(2^f, 2^f)`-isogeny
          with kernel `(\varphi_1(P), \varphi_1(R))`.

        Each `(2,2)`-step is a Richelot, splitting, gluing, product or
        anti-isometry step, computed by the ``isogeny22`` method of its
        domain, which chooses between
        :meth:`~JacobianG2.richelot22`,
        :meth:`~JacobianG2.split22`,
        :meth:`~EllipticProduct.product22`, :meth:`~EllipticProduct.gluing22`
        and :meth:`~EllipticProduct.anti_isometry22`, and passes to an
        extension of the base field when the kernel of the step is not
        rational. The steps are composed with ``*``.

        With ``check=True``, every step checks that its kernel is two distinct
        nonzero points of order `2` spanning an isotropic subgroup
        (`O(1)` per step), and the
        orders of the generators are checked. This proves that the kernel is a
        maximal isotropic subgroup of the stated shape: the composite of the
        steps is then a polarised isogeny of degree `2^{2n}` (resp. `2^{2e}`)
        which kills ``kernel_gens``, and independence at each step shows that
        ``kernel_gens`` generate a subgroup of that size, so the subgroup is
        its whole kernel, which is maximal isotropic.

        INPUT:

        - ``kernel_gens`` -- either two points of order `2^n` generating a
          maximal isotropic subgroup of ``self[2^n]``, or three points of
          orders `(2^e, 2^{e-f}, 2^f)` generating a maximal isotropic subgroup
          of ``self[2^e]``

        - ``check`` -- boolean (default: ``True``); whether to check that the
          kernel is a maximal isotropic subgroup of the stated shape. The
          check costs `O(1)` per step (see above), so it can
          only be turned off for speed when the kernel is known to be valid.
          An invalid kernel then gives a wrong result or an error

        - ``custom_name``, ``codomain_name`` -- string (default: ``None``);
          names for the result and its codomain

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `2^n`, resp.
        `2^e`

        EXAMPLES:

        A `(2^5, 2^5)`-isogeny of a product of elliptic curves, which glues
        and usually stays among Jacobians (for some bases, the codomain is a
        product again)::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: T = [T for T in E(0).division_points(3) if T][0]
            sage: E3 = E.isogeny(T).codomain()
            sage: P1, Q1 = E.torsion_basis(2^5)
            sage: P2, Q2 = E3.torsion_basis(2^5)
            sage: c = (~P1.weil_pairing(Q1, 2^5)).log(P2.weil_pairing(Q2, 2^5))
            sage: A = EllipticProduct(E, E3)
            sage: K = (A(P1, P2), A(Q1, c * Q2))
            sage: φ = A.isogeny(K); φ
            (32,32)-isogeny from Product of ... to ...
            sage: [φ(G) == φ.codomain()() for G in K]
            [True, True]

        By Kani's lemma, the kernel `\{(\sigma(P), \gamma(P))\}` of a
        `3`-isogeny `\sigma` and the endomorphism `\gamma = 5 + 2i` of degree
        `29 = 2^5 - 3` gives an isogeny which splits again at the end::

            sage: σ = E.isogeny(T)
            sage: def γ(P):
            ....:     return 5 * P + 2 * (E(-P[0], ω * P[1]) if P else P)
            sage: B = EllipticProduct(σ.codomain(), E)
            sage: L = (B(σ(P1), γ(P1)), B(σ(Q1), γ(Q1)))
            sage: ψ = B.isogeny(L); ψ.codomain()
            Product of ...

        From the Jacobian after the first gluing step::

            sage: γ1 = A.isogeny22(tuple(16 * G for G in K))
            sage: J = γ1.codomain()
            sage: KJ = tuple(γ1(G) for G in K)
            sage: φJ = J.isogeny(KJ); φJ.reduced_degree()
            16
            sage: D1, D2 = J.lift_xx(F(2), F(3)), J.lift_xx(F(5), F(7))
            sage: φJ(D1 + D2) == φJ(D1) + φJ(D2)
            True

        A `(2^5, 2^3, 2^2)`-isogeny and a single step::

            sage: X, Y, Z = A(P1, P2), A(Q1, c * Q2), A(P1, E3(0))
            sage: A.isogeny((X, 4 * Y, 8 * Z)).reduced_degree()
            32
            sage: type(A.isogeny((16 * X, 16 * Y)))
            <class '...GluingIsogeny22'>

        TESTS::

            sage: A.isogeny((X, 2 * Y))
            Traceback (most recent call last):
            ...
            ValueError: the kernel generators must have the same order
            sage: A.isogeny((X, A(Q1, E3(0))))
            Traceback (most recent call last):
            ...
            ValueError: the kernel is not isotropic
            sage: J.isogeny((J(), J())).reduced_degree()
            1
            sage: S, T = A.lift_xx(F(3), F(5)), A.lift_xx(F(7), F(11))
            sage: φ(S + T) == φ(S) + φ(T)
            True
            sage: A.isogeny((X, Y, Z))
            Traceback (most recent call last):
            ...
            ValueError: the orders of the kernel generators must be
            (2^e, 2^(e-f), 2^f)
            sage: A.isogeny((A.zero(), A.zero())).degrd()
            1
        """
        kernel_gens = tuple(kernel_gens)
        # calculate orders of the kernel gens and check validity
        ns = [self.two_power_order_exponent(G) for G in kernel_gens]
        if len(kernel_gens) == 2:
            if ns[0] != ns[1]:
                raise ValueError("the kernel generators must have the "
                                 "same order")
            return self._isogeny_2n2n(kernel_gens, ns[0], kernel_gens,
                                      check)
        if len(kernel_gens) != 3:
            raise ValueError("there must be two or three kernel "
                             "generators")
        e, ef, f = ns
        if ef != e - f or f > e:
            raise ValueError("the orders of the kernel generators must be "
                             "(2^e, 2^(e-f), 2^f)")
        P, Q, R = kernel_gens
        φ1 = self._isogeny_2n2n((2 ** f * P, Q), e - f, kernel_gens,
                                check)
        P1, R1 = φ1(P), φ1(R)
        if check and (self.two_power_order_exponent(P1) != f
                      or self.two_power_order_exponent(R1) != f):
            raise ValueError("the kernel is not of type "
                             "(2^e, 2^(e-f), 2^f)")
        φ2 = φ1.codomain()._isogeny_2n2n((P1, R1), f, kernel_gens, check)
        return φ1.post_compose(φ2, kernel_gens)
        # method = self._ISOGENY_STEPS.get(algorithm)
        # return getattr(self, method)(kernel_gens)

    @staticmethod
    def two_power_order_exponent(P: SurfacePoint) -> Integer:
        r"""
        Return `n` such that the point ``P`` has order `2^n`.

        The order is found by doubling, so this costs `n` doublings.

        INPUT:

        - ``P`` -- a divisor class of a
          :class:`JacobianG2` or a point of an
          :class:`EllipticProduct`

        OUTPUT: a nonnegative integer

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: P, Q = E.torsion_basis(2^5)
            sage: A = EllipticProduct(E, E)
            sage: A.two_power_order_exponent(A(P, 2 * Q))
            5
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: J.two_power_order_exponent(J(x, 0))
            1

        TESTS::

            sage: A.two_power_order_exponent(A.zero())
            0
            sage: A.two_power_order_exponent(A(E.lift_x(F(3)), E(0)))
            Traceback (most recent call last):
            ...
            ValueError: the point does not have order a power of 2
        """
        try:
            q = P.parent().value_ring().cardinality()
        except AttributeError:
            q = P[0].curve().base_ring().cardinality()
        # #A(F_q) ≤ (√q + 1)⁴, so the order has at most 2*log2(q) + 4 bits
        bound = 2 * q.nbits() + 4
        n = 0
        # double until zero
        while P:
            if n > bound:
                raise ValueError("the point does not have order a power of 2")
            P = 2 * P
            n += 1
        return Integer(n)

    def _isogeny_2n2n(
        self,
        gens: Points,
        n: Integer,
        kernel_gens: KernelGens,
        check: bool = True
    ) -> AbelianSurfaceHom:
        r"""
        Return the `(2^n, 2^n)`-isogeny from ``self`` with kernel generated by
        ``gens``.

        See :meth:`AbelianSurface.isogeny` for the method.

        This is used by :meth:`AbelianSurface.isogeny`.

        INPUT:

        - ``gens`` -- pair of points of order `2^n` of ``self`` generating a
          maximal isotropic subgroup of its `2^n`-torsion

        - ``n`` -- nonnegative integer

        - ``kernel_gens`` -- generators of the kernel of the whole isogeny,
          which are stored in the output and returned by
          :meth:`AbelianSurfaceHom.kernel_gens`. They are not used in the
          computation, and they are needed to recompute the isogeny over an
          extension field (base change). They differ from ``gens`` only if
          this call computes one stage of an isogeny with kernel of type
          `(2^e, 2^{e-f}, 2^f)`, whose kernel is generated by three points

        - ``check`` -- boolean (default: ``True``); whether to check that
          each step has two distinct nonzero isotropic generators of order
          `2`

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `2^n`. The
        identity isomorphism if `n = 0`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: E3 = EllipticCurve(F, [2341, 5740])
            sage: A = EllipticProduct(E, E3)
            sage: P1, Q1 = E(ω, ω - 1), E(2643, 2642*ω)
            sage: P2, Q2 = E3(3808, 5661), E3(4267, 400*ω)
            sage: K = (A(P1, P2), A(Q1, Q2))
            sage: A.is_isotropic(K)
            True
            sage: φ = A._isogeny_2n2n(K, 2, K)
            sage: φ.degrd(), len([ψ for ψ in φ.list() if ψ.degrd() == 2])
            (4, 2)

        TESTS::

            sage: ι = A._isogeny_2n2n(K, 0, K)
            sage: ι.reduced_degree(), len(ι.list())
            (1, 1)
        """
        domain = self
        φ = AbelianSurfaceIsomorphism(domain, domain, lambda P: P)
        φ._dual_ingredients['identity'] = True

        from .jacobian_g2 import JacobianG2

        def step(domain, K, H=None):
            if check:
                # two distinct nonzero isotropic points of order 2
                G, H2 = K
                if not G or not H2 or G == H2:
                    raise ValueError("the kernel generators of order 2 must "
                                     "be distinct and nonzero")
                if domain._weil_pairing_2(G, H2) != 1:
                    raise ValueError("the kernel is not isotropic")
            if H is not None and isinstance(domain, JacobianG2):
                return domain.isogeny22(K, _halves=H)
            return domain.isogeny22(K)

        if n == 0:
            φ._kernel_gens = tuple(kernel_gens)
            return φ
        # The first n - 1 steps are the leaves of a strategy.
        # The points at the leaves have order 4, so the kernel is K = 2H.
        # The 4-torsion points H save the square roots of the change to a
        # type-1 model.
        # The image of the last H is the last kernel.
        # The steps are composed once at the end.
        split = AbelianSurface._optimal_strategy(n - 1)
        steps = []
        stack = []
        H, k = tuple(gens), n - 1
        for m in range(n - 1):
            # doubling
            while k > 1:
                s = split[k]
                stack.append((H, s))
                H, k = tuple(2 ** s * G for G in H), k - s
            # get the small isogeny
            ψ = step(domain, tuple(2 * G for G in H), H)
            steps.append(ψ)
            # push G through the small isogeny
            stack = [(tuple(ψ(G) for G in P), j) for P, j in stack]
            domain = ψ.codomain()
            if stack:
                H, k = stack.pop()
            else:
                H = tuple(ψ(G) for G in H)
        steps.append(step(domain, H))
        φ = (steps[0] if n == 1
             else AbelianSurfaceHom_composite.from_factors(steps))
        φ._kernel_gens = tuple(kernel_gens)
        return φ

    #: Relative costs of doubling a point and of evaluating a
    #: `(2,2)`-isogeny at a point, used by :meth:`_optimal_strategy`
    #: (measured on genus 2 Jacobians over a 251-bit field: 0.26 ms and
    #: 0.76 ms).
    _strategy_costs = (1, 3)

    @staticmethod
    @cache
    def _optimal_strategy(n: int, costs: tuple | None = None
                          ) -> tuple[int, ...]:
        r"""
        Return the splits of an optimal strategy for a chain of ``n``
        `(2,2)`-isogenies.

        A chain of `k` steps from a kernel generator `G` of order `2^k` is
        computed as follows: double `G` `s` times and save `G`, compute the
        first `k - s` steps from `2^s G`, pushing `G` (and every other saved
        point) through each of them, and compute the last `s` steps from the
        image of `G`. With the costs `D` of a doubling and `E` of an
        evaluation, the cost satisfies `C(1) = 0` and

        .. MATH::

            C(k) = \min_{0 < s < k} \big( C(s) + C(k - s) + sD + (k - s)E
            \big).

        The output ``split`` has ``split[k]`` the best `s` for `k \geq 2`.
        With `D = E` the best split is balanced and `C(n) \approx (n/2)
        \log_2 n` doublings and evaluations, instead of `n(n - 1)/2`
        doublings for the naive chain. This is the strategy of [DJP2014]_
        (see also Algorithm 60 of the [SIKE]_ specification), as used for
        `(2^n, 2^n)`-chains in [Kun2024]_, Remark 5, and in the function
        ``optimised_strategy_kummer`` of the code accompanying [Kun2024]_,
        which has the same recurrence with a different cost ratio.

        This is used by :meth:`_isogeny_2n2n`.

        INPUT:

        - ``n`` -- nonnegative integer

        - ``costs`` -- pair `(D, E)` (default:
          :attr:`_strategy_costs`)

        OUTPUT: a tuple of length `n + 1`

        EXAMPLES::

            sage: AbelianSurface._optimal_strategy(8, (1, 1))
            (0, 0, 1, 1, 2, 2, 2, 3, 4)

        Expensive doublings give fewer doublings at each split::

            sage: AbelianSurface._optimal_strategy(8, (4, 1))
            (0, 0, 1, 1, 1, 1, 1, 2, 2)
        """
        D, E = AbelianSurface._strategy_costs if costs is None else costs
        C, split = [0, 0], [0, 0]
        for k in range(2, n + 1):
            C.append(min(C[s] + C[k - s] + s * D + (k - s) * E
                         for s in range(1, k)))
            split.append(min(s for s in range(1, k)
                             if C[s] + C[k - s] + s * D + (k - s) * E
                             == C[k]))
        return tuple(split[:n + 1])

    @staticmethod
    def _repr_field(F: FiniteField) -> str:
        r"""
        Return a short string for the finite field ``F``, such as ``GF(101)``
        or ``GF(101^2)``.

        This is used by :meth:`JacobianG2._repr_` and
        :meth:`EllipticProduct._repr_`.

        INPUT:

        - ``F`` -- a finite field

        OUTPUT: a string

        EXAMPLES::

            sage: AbelianSurface._repr_field(GF(101))
            'GF(101)'
            sage: AbelianSurface._repr_field(GF((101, 2)))
            'GF(101^2)'
        """
        p, k = F.characteristic(), F.degree()
        return f"GF({p})" if k == 1 else f"GF({p}^{k})"

    def is_isotropic(self, kernel_gens: KernelGens) -> bool:
        r"""
        Return whether ``kernel_gens`` generate an isotropic subgroup for the
        Weil pairing of the standard polarisation of ``self``.

        For points of order at most `2` this is `O(1)` (see
        :meth:`_weil_pairing_2`). Otherwise it computes the Weil pairings
        (:meth:`weil_pairing`) of all pairs of generators.

        INPUT:

        - ``kernel_gens`` -- points of ``self`` of `2`-power order

        OUTPUT: boolean

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: P, Q = E.torsion_basis(2^4)
            sage: A = EllipticProduct(E, E)
            sage: A.is_isotropic([A(P, P), A(Q, -Q)])
            True
            sage: A.is_isotropic([A(P, P), A(Q, Q)])
            False
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: J.is_isotropic([J(x, 0), J(x^2 - 1, 0)])
            True
            sage: J.is_isotropic([J(x, 0), J(x - 1, 0)])
            False

        TESTS::

            sage: A.is_isotropic([A(P, P)]), A.is_isotropic([])
            (True, True)

        Points of higher order, on a product and on a Jacobian::

            sage: T = [T for T in E(0).division_points(3) if T][0]
            sage: E3 = E.isogeny(T).codomain()
            sage: P1, Q1 = E.torsion_basis(8)
            sage: P2, Q2 = E3.torsion_basis(8)
            sage: c = (~P1.weil_pairing(Q1, 8)).log(P2.weil_pairing(Q2, 8))
            sage: B = EllipticProduct(E, E3)
            sage: K = (B(P1, P2), B(Q1, c * Q2))
            sage: B.is_isotropic(K)
            True
            sage: B.is_isotropic((B(P1, E3(0)), B(Q1, E3(0))))
            False
            sage: γ = B.isogeny22(tuple(4 * G for G in K))
            sage: J = γ.codomain()
            sage: J.is_isotropic(tuple(γ(G) for G in K))
            True
            sage: J.is_isotropic((γ(K[0]), γ(B(Q1, (c + 2) * Q2))))
            False
            sage: J.is_isotropic((γ(K[0]),) * 4)
            True
        """
        kernel_gens = tuple(kernel_gens)
        n = max((self.two_power_order_exponent(G) for G in kernel_gens),
                default=0)
        if n <= 1:
            return all(self._weil_pairing_2(G, H) == 1
                       for G, H in combinations(kernel_gens, 2))
        N = 2 ** n
        return all(self.weil_pairing(G, H, N) == 1
                   for G, H in combinations(kernel_gens, 2))

    def cardinality(self) -> Integer:
        r"""
        Return the number of rational points of ``self``.

        This is `\chi(1)`, where `\chi` is :meth:`frobenius_polynomial`.

        .. NOTE::

            This counts the points of the surface by computing the Frobenius
            polynomial, which is slow when the base field is large. The result
            is cached.

        OUTPUT: a positive integer

        EXAMPLES::

            sage: F = GF(101); x = polygen(F)
            sage: J = JacobianG2(x^5 + 3*x + 1)
            sage: J.cardinality() == J.curve().frobenius_polynomial()(1)
            True
            sage: E = EllipticCurve(F, [1, 0])
            sage: EllipticProduct(E, E).cardinality() == E.order()^2
            True

        TESTS::

            sage: J.cardinality() * J.random_element() == J()
            True
        """
        return Integer(self.frobenius_polynomial()(1))

    order = cardinality

    def _order_of(self, P: SurfacePoint) -> Integer:
        r"""
        Return the order of the point ``P`` of ``self``.

        This is used by :meth:`AbelianSurfaceHom.matrix_on_subgroup`.

        INPUT:

        - ``P`` -- a point of ``self``

        OUTPUT: a positive integer

        EXAMPLES::

            sage: F = GF(101); x = polygen(F)
            sage: J = JacobianG2(x^5 + 3*x + 1)
            sage: J._order_of(J(x, 1)) == J(x, 1).order()
            True

        TESTS::

            sage: J._order_of(J())
            1
        """
        return order_from_multiple(P, self.cardinality(), operation='+')

    def _subgroup_from_random(self, order: Integer, cofactor: Integer
                              ) -> AdditiveAbelianGroupWrapper:
        r"""
        Return an explicit basis of a subgroup `H \subseteq
        \mathcal{A}(\GF{q})` of rational points of ``self``, given `\#H`
        (``order``) and a cofactor `m` (``cofactor``) with `m
        \mathcal{A}(\GF{q}) \subseteq H`.

        Random points are multiplied by `m` and added to a basis until the
        subgroup they generate has `\#H` elements.

        This is used by :meth:`AbelianSurface.abelian_group`,
        :meth:`AbelianSurface.torsion_basis` and
        :meth:`AbelianSurface.division_points`.

        .. NOTE::

            Sage's ``basis_from_generators`` takes discrete logarithms in the
            subgroup, so this is slow when the subgroup is large.

        INPUT:

        - ``order`` -- positive integer. The order of the subgroup, all of
          whose points are killed by ``order``

        - ``cofactor`` -- positive integer such that ``cofactor`` times any
          point lies in the subgroup

        OUTPUT: an ``AdditiveAbelianGroupWrapper``

        EXAMPLES::

            sage: F = GF(101); x = polygen(F)
            sage: J = JacobianG2(x^5 + 3*x + 1)
            sage: N = J.cardinality()
            sage: J._subgroup_from_random(N, 1).order() == N
            True

        TESTS::

            sage: J._subgroup_from_random(1, N).order()
            1
        """
        universe = self.zero().parent()
        gens, ords = [], []
        while prod(ords) != order:
            # take a random element and multiply by the cofactor to get a point
            # in H
            P = cofactor * self.random_element()
            gens.append(P)
            ords.append(order_from_multiple(P, order, operation='+'))
            # reduce the basis
            gens, ords = basis_from_generators(gens, ords)
            gens, ords = list(gens), list(ords)
        return AdditiveAbelianGroupWrapper(universe, gens, ords)

    @cached_method
    def abelian_group(self) -> AdditiveAbelianGroupWrapper:
        r"""
        Return the group of rational points of ``self`` as an abstract
        abelian group, with an explicit basis.

        As for elliptic curves, this is an ``AdditiveAbelianGroupWrapper``:
        its ``gens()`` form a basis (use ``.element()`` to get the points),
        and it provides ``discrete_log`` and ``torsion_subgroup``. It is found
        from random points (see :meth:`random_element`) and needs
        :meth:`cardinality`.

        .. NOTE::

            This needs :meth:`cardinality` and discrete logarithms in the whole
            group, so it is slow for large groups. When only a smooth part is
            needed, use :meth:`torsion_basis` or :meth:`division_points`.

        OUTPUT: an ``AdditiveAbelianGroupWrapper``

        EXAMPLES::

            sage: F = GF(101); x = polygen(F)
            sage: J = JacobianG2(x^5 + 3*x + 1)
            sage: G = J.abelian_group()
            sage: G.order() == J.cardinality()
            True
            sage: P = J.random_element()
            sage: P == sum(a * g.element() for a, g in
            ....:          zip(G.discrete_log(P), G.gens()))
            True

        TESTS::

            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A.abelian_group().order() == E.order()^2
            True
        """
        return self._subgroup_from_random(self.cardinality(), 1)

    @cached_method
    def _primary_subgroup(self, n: Integer) -> AdditiveAbelianGroupWrapper:
        r"""
        Return the subgroup of rational points of ``self`` whose order is
        divisible only by primes dividing ``n``.

        Unlike :meth:`abelian_group`, discrete logarithms only take place in
        this subgroup, so this is fast when ``n`` is smooth, whatever the
        size of the other prime factors of :meth:`cardinality`. For each
        prime `\ell \mid n`, the `\ell`-primary part is first assumed to be
        homocyclic, `(\ZZ/\ell^e)^4`, and a basis is found with Weil pairings
        (see :meth:`_torsion_basis_prime_power`). Otherwise, it is generated
        by random points with Sage's ``basis_from_generators``.

        This is used by :meth:`AbelianSurface.torsion_basis` and
        :meth:`AbelianSurface.division_points`.

        .. NOTE::

            The fallback to random points is slow when the primary part is
            large and not homocyclic.

        INPUT:

        - ``n`` -- positive integer

        OUTPUT: an ``AdditiveAbelianGroupWrapper``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A._primary_subgroup(2).invariants()
            (2048, 2048, 2048, 2048)

        TESTS::

            sage: A._primary_subgroup(5).order()
            1
        """
        n = Integer(n)
        N = self.cardinality()
        q = self.base_ring().cardinality()
        gens, ords = [], []
        for ℓ in n.prime_factors():
            a = N.valuation(ℓ)
            if not a:
                continue
            m = N // ℓ ** a
            basis = None
            # cheap and necessary but insufficient condition for homocyclicity
            if a % 4 == 0 and (q - 1) % ℓ ** (a // 4) == 0:
                # if not homocycilc, then no basis is returned and we fall back
                # to random points
                basis = self._torsion_basis_prime_power(ℓ, a // 4, m, a)
            if basis is not None:
                gens += basis
                ords += [ℓ ** (a // 4)] * 4
            else:
                # not homocyclic
                H = self._subgroup_from_random(ℓ ** a, m)
                gens += [g.element() for g in H.gens()]
                ords += list(H.generator_orders())
        return AdditiveAbelianGroupWrapper(self.zero().parent(), gens, ords)

    def torsion_basis(self, n: Int) -> TorsionBasis:
        r"""
        Return a basis of the `n`-torsion subgroup of ``self``.

        As for elliptic curves, the `n`-torsion must be rational. For each
        prime power `\ell^v \| n`, random points are mapped into the
        `\ell`-primary subgroup `H` and then into `\mathcal{A}[\ell^v]` by
        multiplying by `\ell` until their order is at most `\ell^v`. A basis
        is extracted from these, which only needs discrete logarithms in
        `\mathcal{A}[\ell^v]`. This succeeds quickly when `H` is homocyclic,
        e.g., for superspecial surfaces over `\GF{p^2}` with Frobenius `\pm
        p`. Otherwise it falls back to :meth:`_primary_subgroup`.

        .. NOTE::

            The fallback to :meth:`_primary_subgroup`, which is used when the
            `\ell`-primary part is not homocyclic, can be slow.

        INPUT:

        - ``n`` -- positive integer

        OUTPUT: a tuple of four points of order `n`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: γ = A.isogeny22(A.isogeny22_kernels()[-1])
            sage: J = γ.codomain()
            sage: J.frobenius_polynomial.cache is not None
            True
            sage: B = J.torsion_basis(8)
            sage: [J._order_of(P) for P in B]
            [8, 8, 8, 8]

        TESTS::

            sage: J.torsion_basis(5)
            Traceback (most recent call last):
            ...
            ValueError: the 5-torsion is not rational
        """
        n = Integer(n)
        N = self.cardinality()
        basis = [self()] * 4
        for ℓ, v in n.factor():
            a = N.valuation(ℓ)
            if a < 4 * v or (self.base_ring().cardinality() - 1) % ℓ ** v:
                # the weil pairing needs the ℓ^v-th roots of unity
                raise ValueError(f"the {n}-torsion is not rational")
            gens = self._torsion_basis_prime_power(ℓ, v, N // ℓ ** a, a)
            if gens is None:
                # fallback
                H = self._primary_subgroup(ℓ).torsion_subgroup(ℓ ** v)
                if list(H.generator_orders()) != [ℓ ** v] * 4:
                    raise ValueError(f"the {n}-torsion is not rational")
                gens = [g.element() for g in H.gens()]
            basis = [B + G for B, G in zip(basis, gens)]
        return tuple(basis)

    def _torsion_basis_prime_power(self, ℓ: Integer, v: Integer,
                                   m: Integer, a: Integer
                                   ) -> list[SurfacePoint] | None:
        r"""
        Try to find a basis of `\mathcal{A}[\ell^v]` from random points.

        Each candidate point is `m` times a random point (so it lies in the
        `\ell`-primary subgroup, of order `\ell^a`), multiplied by `\ell`
        until it is killed by `\ell^v`. Four candidates of order `\ell^v`
        form a basis if and only if the Pfaffian of the matrix of their Weil
        pairings is a unit modulo `\ell`.

        This is used by :meth:`AbelianSurface.torsion_basis` and
        :meth:`AbelianSurface.division_points`.

        INPUT:

        - ``ℓ`` -- prime; ``v`` -- positive integer

        - ``m``, ``a`` -- the cardinality of ``self`` is `m \ell^a` with `m`
          coprime to `\ell`

        OUTPUT: a list of four points, or ``None`` if no basis was found
        after a few tries

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: B = A._torsion_basis_prime_power(2, 3, 3^4, 44)
            sage: [A._order_of(P) for P in B]
            [8, 8, 8, 8]

        TESTS::

            sage: B = A._torsion_basis_prime_power(3, 1, 2^44, 4)
            sage: [A._order_of(P) for P in B]
            [3, 3, 3, 3]
        """
        n = Integer(ℓ) ** v
        ζ = self.base_ring().zeta(n)
        for _ in range(10):
            gens = []
            for _ in range(40):
                if len(gens) == 4:
                    break
                # ord(T)=ℓ^e divides ℓ^a. find e, then
                # ℓ^(e-v) T has order exactly ℓ^v (when e≥v)
                multiples = [m * self.random_element()]
                while multiples[-1]:
                    multiples.append(ℓ * multiples[-1])
                e = len(multiples) - 1
                if e >= v:
                    gens.append(multiples[e - v])
            if len(gens) < 4:
                return None
            # gram matrix of the weil pairing
            G = self._pairing_logs(gens, gens, n, ζ)
            # G is invertible mod ℓ ⟺ pfaffian is a unit
            if (G[0, 1] * G[2, 3] - G[0, 2] * G[1, 3]
                    + G[0, 3] * G[1, 2]).is_unit():
                return gens
        return None

    def _pairing_logs(self, points: Points, others: Points, n: Integer,
                      ζ: FieldElt) -> Mat:
        r"""
        Return the matrix of discrete logarithms in base ``ζ`` of the
        `n`-Weil pairings of ``points`` with ``others``.

        This is used by :meth:`AbelianSurface.torsion_basis`,
        :meth:`AbelianSurface.symplectic_torsion_basis`,
        :meth:`AbelianSurface.division_points` and
        :meth:`AbelianSurfaceHom.matrix_on_subgroup`.

        .. NOTE::

            Each entry is a discrete logarithm in `\mu_n`, which is slow unless
            `n` is smooth.

        INPUT:

        - ``points``, ``others`` -- tuples of points of order dividing `n`

        - ``n`` -- positive integer

        - ``ζ`` -- primitive `n`-th root of unity

        OUTPUT: a matrix over ``Zmod(n)``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: P, Q = E.torsion_basis(4)
            sage: A = EllipticProduct(E, E)
            sage: B = (A(P, 0), A(Q, 0))
            sage: ζ = P.weil_pairing(Q, 4)
            sage: A._pairing_logs(B, B, 4, ζ)
            [0 1]
            [3 0]

        TESTS::

            sage: A._pairing_logs((), B, 4, ζ)
            []
        """
        n = Integer(n)

        def pairing_log(i, j):
            e = self.weil_pairing(points[i], others[j], n)
            return e.log(ζ, n) if e != 1 else 0
        return matrix(Zmod(n), len(points), len(others), pairing_log)

    def symplectic_torsion_basis(self, n: Int) -> TorsionBasis:
        r"""
        Return a symplectic basis of the `n`-torsion subgroup of ``self``.

        This is `(P_1, P_2, Q_1, Q_2)` with `e_n(P_i, Q_j) =
        \zeta^{\delta_{ij}}` and `e_n(P_1, P_2) = e_n(Q_1, Q_2) = 1`, where
        `\zeta` is the primitive `n`-th root of unity ``zeta(n)`` of the base
        field. Since `\zeta` depends only on the field, the matrix `M` of an
        isogeny of reduced degree `d` on such bases (see
        :meth:`AbelianSurfaceHom.matrix_on_subgroup`) satisfies `M^T \Omega M
        = d \Omega`. It is found from :meth:`torsion_basis` by reducing the
        Gram matrix of the Weil pairing (:meth:`weil_pairing`) with Sage's
        ``symplectic_basis_over_ZZ``.

        .. NOTE::

            This costs as much as :meth:`torsion_basis`, plus discrete
            logarithms of Weil pairing values, which are slow unless `n` is
            smooth.

        INPUT:

        - ``n`` -- positive integer such that the `n`-torsion is rational

        OUTPUT: a tuple of four points of order `n`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: γ = A.isogeny22(A.isogeny22_kernels()[-1])
            sage: J = γ.codomain()
            sage: P1, P2, Q1, Q2 = J.symplectic_torsion_basis(8)
            sage: ζ = J.weil_pairing(P1, Q1, 8); ζ == F.zeta(8)
            True
            sage: [J.weil_pairing(X, Y, 8) for X, Y in [(P2, Q2), (P1, P2),
            ....:      (Q1, Q2), (P1, Q2), (P2, Q1)]] == [ζ, 1, 1, 1, 1]
            True

        TESTS::

            sage: n = 2^3 * 3
            sage: P1, P2, Q1, Q2 = A.symplectic_torsion_basis(n)
            sage: G = A._pairing_logs((P1, P2, Q1, Q2), (P1, P2, Q1, Q2), n,
            ....:                     F.zeta(n))
            sage: G == matrix(G.base_ring(), [[0, 0, 1, 0], [0, 0, 0, 1],
            ....:                             [-1, 0, 0, 0], [0, -1, 0, 0]])
            True
        """
        n = Integer(n)
        B = self.torsion_basis(n)
        ζ = self.base_ring().zeta(n)
        # gram matrix of the weil pairing
        G = self._pairing_logs(B, B, n, ζ).lift_centered()
        G = matrix(ZZ, 4, 4, lambda i, j: G[i, j] if i < j else
                   -G[j, i] if i > j else 0)
        # S = C G C^T with S = [[0, D], [-D, 0]], D = diag(d₁, d₂),
        # dᵢ ∈ (ℤ/nℤ)*, and C in GL₄(ℤ)
        S, C = symplectic_basis_over_ZZ(G)
        basis = [sum(c * P for c, P in zip(row, B) if c) or self()
                 for row in C]
        # rescale Pᵢ so that the basis pairing is exactly ζ, not ζ^{dᵢ}
        for i in range(2):
            basis[i] = Integer(S[i, i + 2]).inverse_mod(n) * basis[i]
        return tuple(basis)

    def _basis_coordinates(self, points: Points, basis: Points,
                           n: Integer) -> Mat:
        r"""
        Return the coordinates of ``points`` in ``basis``, a basis of the
        `n`-torsion of ``self``.

        If `G` is the matrix of the discrete logarithms of `e_n(B_i, B_j)`
        and `g` that of `e_n(B_i, P)`, then the coordinates of `P` are `G^{-1}
        g` modulo `n`.

        This is used by :meth:`AbelianSurfaceHom.matrix_on_subgroup`.

        INPUT:

        - ``points`` -- tuple of points of order dividing `n`

        - ``basis`` -- basis `(B_1, \ldots, B_4)` of the `n`-torsion

        - ``n`` -- positive integer

        OUTPUT: a `4 \times k` matrix over ``Zmod(n)`` whose `i`-th column
        holds the coordinates of the `i`-th point

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: B = A.torsion_basis(16)
            sage: P = 3 * B[0] + 5 * B[3]
            sage: A._basis_coordinates((P, B[1]), B, 16)
            [3 0]
            [0 1]
            [0 0]
            [5 0]

        TESTS::

            sage: A._basis_coordinates((), B, 16)
            []
        """
        n = Integer(n)
        ζ = self.base_ring().zeta(n)
        G = self._pairing_logs(basis, basis, n, ζ)
        return ~G * self._pairing_logs(basis, points, n, ζ)

    @_over_point_field
    def division_points(self, P: SurfacePoint, n: Int
                        ) -> list[SurfacePoint]:
        r"""
        Return the rational points `Q` of ``self`` with `nQ = P`.

        Points over an extension of the base field are handled over that
        extension.

        Write `|\mathcal{A}(\GF{q})| = n' m`, where `n'` is divisible only by
        primes dividing `n` and `m` is coprime to `n`, and split `P = P_{n'} +
        P_m` accordingly. Dividing `P_m` by `n` is a multiplication by the
        inverse of `n` modulo `m`.

        For `P_{n'}`, let `H \cong \bigoplus_i \ZZ / d_i` be the `n`-primary
        subgroup (see :meth:`_primary_subgroup`), with generators `h_i`, and
        write `P_{n'} = \sum_i a_i h_i` using a discrete logarithm. A point
        `Q = \sum_i x_i h_i` satisfies `nQ = P_{n'}` if and only if `n x_i
        \equiv a_i \pmod{d_i}` for every `i`. With `g_i = \gcd(n, d_i)`, this
        congruence is solvable if and only if `g_i` divides `a_i`, and then it
        has `g_i` solutions modulo `d_i`. If some congruence is not solvable
        there is no division point. Otherwise there are `\prod_i g_i` division
        points, which differ by the elements of `\mathcal{A}[n](\GF{q})`.

        .. NOTE::

            This needs :meth:`cardinality` and discrete logarithms in the
            `n`-primary subgroup, so it is slow when `n` has large prime
            factors or the primary part is not homocyclic.

        INPUT:

        - ``P`` -- a point of ``self``

        - ``n`` -- positive integer

        OUTPUT: a list of points, empty if there is none

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: γ = A.isogeny22(A.isogeny22_kernels()[-1])
            sage: J = γ.codomain()
            sage: P = J.random_element()
            sage: Qs = J.division_points(4 * P, 4)
            sage: len(Qs), P in Qs, all(4 * Q == 4 * P for Q in Qs)
            (256, True, True)
            sage: len(J.division_points(2 * P, 2)) == 16
            True

        TESTS::

            sage: F = GF(101); x = polygen(F)
            sage: J = JacobianG2(x^5 + 3*x + 1)
            sage: P = J.random_element()
            sage: all(3 * Q == 3 * P for Q in J.division_points(3 * P, 3))
            True
            sage: J.division_points(P, 1) == [P]
            True
        """
        n = Integer(n)
        if n == 1:
            return [P]
        N = self.cardinality()
        H = self._primary_subgroup(n)
        n_part = H.order()
        m = N // n_part
        if n_part == 1:
            return [n.inverse_mod(m) * P]
        _, s, t = n_part.xgcd(m)
        P_m, P_n = (s * n_part) * P, (t * m) * P
        Q_m = (n.inverse_mod(m) if m > 1 else 0) * P_m
        coords = H.discrete_log(P_n)
        base, steps = [], []

        # Solve n xᵢ = aᵢ mod dᵢ for each cyclic factor ⟨hᵢ⟩ of H.
        # Let aᵢ be the coordinate of Pₙ along hᵢ and dᵢ the order of hᵢ.
        # Let g = gcd(n, dᵢ). There is a solution iff g divides aᵢ.
        # Then xᵢ = x₀ + k (dᵢ / g) for k = 0, ..., g - 1.
        # The list base collects the particular solutions x₀ hᵢ.
        # The list steps collects the g shifts k (dᵢ / g) hᵢ.
        for a, d, h in zip(coords, H.generator_orders(), H.gens()):
            g = n.gcd(d)
            if a % g:
                return []
            dg = d // g
            x0 = (a // g) * (n // g).inverse_mod(dg) % dg if dg > 1 else 0
            base.append(x0 * h.element())
            steps.append([k * dg * h.element() for k in range(g)])
        Q = Q_m + sum(base) if base else Q_m
        return [Q + sum(ks) if ks else Q for ks in iproduct(*steps)]

    @_over_point_field
    def halve(self, P: SurfacePoint) -> list[SurfacePoint]:
        r"""
        Return the rational points `Q` of ``self`` with `2Q = P`.

        Points over an extension of the base field are handled over that
        extension.

        See :meth:`division_points`.

        .. NOTE::

            This has the same cost as :meth:`division_points`.

        INPUT:

        - ``P`` -- a point of ``self``

        OUTPUT: a list of points, empty if there is none

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P = A(E.random_point(), E.random_point())
            sage: Qs = A.halve(2 * P); len(Qs), P in Qs
            (16, True)

        TESTS::

            sage: T = A(E.lift_x(F(0)), 0)
            sage: len(A.halve(T)), all(2 * Q == T for Q in A.halve(T))
            (16, True)
        """
        return self.division_points(P, 2)

    @staticmethod
    def _point_field(P: SurfacePoint) -> FiniteField:
        r"""
        Return the field of definition of the model of the point ``P``.

        This is the base field of the surface whose point ``P`` is, which
        may be an extension of the base field of the surface it is passed
        to.

        This is used by :meth:`AbelianSurfaceHom.__call__`.

        INPUT:

        - ``P`` -- a divisor class or a point of an elliptic product

        OUTPUT: a finite field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: K = F.extension(2, 'β')
            sage: P = J.change_ring(K).random_element()
            sage: J._point_field(P) is K, J._point_field(J()) is F
            (True, True)

        TESTS::

            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: A._point_field(A.change_ring(K)()) is K
            True
        """
        if hasattr(P, 'uv'):
            return P.uv()[0].base_ring()
        return P[0].curve().base_ring()

    def _extension(self, K: FiniteField) -> AbelianSurface:
        r"""
        Return ``self`` over the larger of `K` and the base field.

        This is ``self`` if `K` is a subfield of the base field, and the
        cached :meth:`change_ring` otherwise, so that the base changes of
        composable maps compose.

        This is used by :meth:`AbelianSurfaceHom.change_ring`.

        INPUT:

        - ``K`` -- finite field, a subfield or an extension of the base field

        OUTPUT: an :class:`AbelianSurface`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = JacobianG2(x^5 - x)
            sage: K = F.extension(2, 'β')
            sage: J._extension(K) is J.change_ring(K)
            True
            sage: J._extension(F) is J._extension(F.prime_subfield()) is J
            True

        TESTS::

            sage: JK = J.change_ring(K)
            sage: JK._extension(F) is JK
            True
            sage: J._extension(GF(6143^4))
            Traceback (most recent call last):
            ...
            TypeError: no coercion from Finite Field in ω of size 6143^2 to
            Finite Field in z4 of size 6143^4: ...
        """
        F = self.base_ring()
        if K is F or F.has_coerce_map_from(K):
            return self
        if not K.has_coerce_map_from(F):
            raise TypeError(f"no coercion from {F} to {K}: points over {K} "
                            f"cannot be mapped to a surface over {F}; use a "
                            f"field constructed with .extension() from "
                            f"both")
        return self.change_ring(K)
