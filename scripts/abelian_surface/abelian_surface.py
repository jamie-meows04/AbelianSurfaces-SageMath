r"""
Abelian surfaces and their `(2,2)`-isogenies

This module extends Sage's functionality for computing with

- Jacobians of genus-2 hyperelliptic curves
  (:class:`HyperellipticJacobian_g2_generic`),
- products of two elliptic curves (:class:`EllipticProduct`), and
- `2 \times 2` quaternion matrices under the Ibukiyama--Katsura--Oort (IKO)
  correspondence: see :class:`IKO` in the module ``klpt2.iko``.

The isogenies and isomorphisms between these surfaces are in the module
``abelian_surface_hom``.

It implements polarised `(2,2)`-isogenies between principally polarised abelian
surfaces over finite fields, of all four kinds:

- Richelot isogenies between Jacobians
  (:meth:`HyperellipticJacobian_g2_generic.richelot22`), after a change of
  model to a type-1 equation
  (:meth:`HyperellipticJacobian_g2_generic.transform_to_type_1`), following
  [Kun2024]_;
- splitting isogenies from a Jacobian to a product of elliptic curves
  (:meth:`HyperellipticJacobian_g2_generic.split22`), following [OP2022]_ and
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
Write `D_\infty = \infty_+ + \infty_-`. A divisor class with Mumford
coordinates `(u, v)` and weight `w` is written `(u, v : w)`; it is the class of

.. MATH::

    D_0 + w \infty_+ + (2 - \deg u - w) \infty_- - D_\infty,

where `D_0` is the affine effective divisor cut out by `(u, v)`. Thus `w` is
the number of copies of `\infty_+` in the effective part. For example, `(1, 0 :
1)` is zero and `(1, 0 : 2)` is `[\infty_+ - \infty_-]`. The order of
`\pm\alpha`, and hence the meaning of `\infty_+`, may change under an extension
of the base field; base change maps take this into account.

Whenever a pair of square roots `\pm r` is needed, they are ordered so that the
smaller one in Sage's ordering comes first.

EXAMPLES:

A Richelot isogeny, evaluated on a divisor class::

    sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
    sage: x = polygen(F)
    sage: J = HyperellipticJacobian_g2_generic(x^6 + 2*x^5 + 3*x + 7)
    sage: φ = J.isogeny22(J.max_iso_22_subgroup_gens()[0])
    sage: D = J.lift_xx(F(2), F(3))
    sage: φ(D + D) == φ(D) + φ(D)
    True

A gluing isogeny followed by a splitting isogeny::

    sage: E1 = EllipticCurve(F, [-1, 0])
    sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
    sage: A = EllipticProduct(E1, E2)
    sage: φ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
    sage: φ.codomain()
    Jacobian of Hyperelliptic Curve over Finite Field in ω of size 6143^2
    defined by y^2 = ...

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

AUTHORS:

- Jamie Low Jiaqi (2026): initial version. The splitting and gluing
  isogenies adapt code of G. Pope, R. Oudompheng and L. Panny [OP2022]_ (MIT
  licence, reproduced in the header of this file).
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
# The splitting and gluing (2,2)-isogenies (split22, gluing22 and their
# helpers) are adapted from FromJacToProd and FromProdToJac in
# richelot_aux.py of https://github.com/GiacomoPope/Castryck-Decru-SageMath,
# which is distributed under the following licence:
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

from collections.abc import Callable, Iterable
from functools import cache
from itertools import combinations, permutations
from typing import TYPE_CHECKING, Any, TypeAlias

from sage.arith.functions import lcm
from sage.arith.misc import gcd
from sage.categories.commutative_additive_groups import (
    CommutativeAdditiveGroups)
from sage.categories.commutative_rings import CommutativeRings
from sage.categories.schemes import AbelianVarieties, Jacobians
from sage.groups.perm_gps.permgroup_named import SymmetricGroup
from sage.matrix.constructor import matrix, Matrix
from sage.matrix.matrix_generic_dense import Matrix_generic_dense
from sage.categories.category import Category
from sage.misc.cachefunc import cached_method
from sage.misc.misc_c import prod
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.element_base import FiniteRingElement
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_element import Polynomial
from sage.rings.polynomial.polynomial_ring import PolynomialRing_generic
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.schemes.elliptic_curves.constructor import EllipticCurve
from sage.schemes.elliptic_curves.ell_finite_field import (
    EllipticCurve_finite_field)
from sage.schemes.elliptic_curves.ell_point import (
    EllipticCurvePoint_finite_field)
from sage.schemes.generic.homset import SchemeHomset_points
from sage.schemes.generic.morphism import SchemeMorphism_point
from sage.schemes.generic.scheme import Scheme
from sage.schemes.hyperelliptic_curves.constructor import HyperellipticCurve
from sage.schemes.hyperelliptic_curves.hyperelliptic_g2 import (
    HyperellipticCurve_g2_finite_field)
from sage.schemes.hyperelliptic_curves.jacobian_g2_generic import (
    HyperellipticJacobian_g2_generic)
from sage.schemes.hyperelliptic_curves.jacobian_morphism import (
    MumfordDivisorClassField)
from sage.schemes.weighted_projective.weighted_projective_point import (
    SchemeMorphism_point_weighted_projective_ring as ProjectivePoint)
from sage.sets.cartesian_product import CartesianProduct
from sage.structure.element import Element
from sage.structure.unique_representation import UniqueRepresentation
from sage.structure.element import get_coercion_model

try:
    from .abelian_surface_hom import (
        AbelianSurfaceHom, AbelianSurfaceHom_composite,
        AbelianSurfaceIsogeny22, AbelianSurfaceIsomorphism,
        AntiIsometryIsogeny22, GluingIsogeny22, ProductIsogeny22,
        RichelotIsogeny22, SplittingIsogeny22)
except ImportError:
    from abelian_surface.abelian_surface_hom import (
        AbelianSurfaceHom, AbelianSurfaceHom_composite,
        AbelianSurfaceIsogeny22, AbelianSurfaceIsomorphism,
        AntiIsometryIsogeny22, GluingIsogeny22, ProductIsogeny22,
        RichelotIsogeny22, SplittingIsogeny22)

if TYPE_CHECKING:
    from sage.groups.additive_abelian.additive_abelian_wrapper import (
        AdditiveAbelianGroupWrapper)

# Type aliases. Those involving classes of this module (``ProductPoint``,
# ``SurfacePoint``, ``Points``, ``KernelGens``, ``TorsionBasis``,
# and ``PointMap``) are defined at the end of the module;
# annotations are evaluated lazily (``from __future__ import annotations``),
# so they can be used before.

#: an integer argument, which may be a Python ``int``
Int: TypeAlias = int | Integer
#: an element of the base field (or of an extension)
FieldElt: TypeAlias = FiniteRingElement
#: a point of an elliptic curve
EllipticCurvePoint: TypeAlias = EllipticCurvePoint_finite_field
#: a divisor class of a :class:`HyperellipticJacobian_g2_generic`
JacobianPoint: TypeAlias = MumfordDivisorClassField
#: Mumford coordinates `(u, v)` of a divisor class
MumfordPair: TypeAlias = tuple[Polynomial, Polynomial]
#: a pair of Mumford pairs, the divisor `E - E'` in
#: :meth:`HyperellipticJacobian_g2_generic._miller_loop`
DivisorPair: TypeAlias = tuple[MumfordPair, MumfordPair]
#: a `(2,2)`-kernel of a Jacobian, as divisor classes or quadratic factors
Kernel22: TypeAlias = tuple[JacobianPoint | Polynomial, ...]
#: a factorisation `f = c G_1 G_2 G_3` into quadratics (or a linear factor)
QuadraticSplitting: TypeAlias = tuple[Polynomial, Polynomial, Polynomial]
#: a divisor on a curve, as a dictionary from points to multiplicities
DivisorDict: TypeAlias = dict[ProjectivePoint, int]
#: a function `d \prod_i (y - v_i) / u'_i`, as ``(num, yv, den)``, see
#: :meth:`HyperellipticJacobian_g2_generic._cantor_with_function`
MillerFunction: TypeAlias = tuple[list[Polynomial], list[Polynomial],
                                  list[Polynomial]]
#: a dense matrix, e.g. over a quaternion algebra or ``Zmod(n)``
Mat: TypeAlias = Matrix_generic_dense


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

    This is used by :meth:`HyperellipticJacobian_g2_generic.isogeny22`,
    :meth:`HyperellipticJacobian_g2_generic.transform_to_type_1`,
    :meth:`HyperellipticJacobian_g2_generic.split22`,
    :meth:`HyperellipticJacobian_g2_generic.sqrt_lc`,
    :meth:`HyperellipticJacobian_g2_generic.random_element` and
    :meth:`HyperellipticJacobian_g2_generic.support`.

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

    This is a mixin of :class:`HyperellipticJacobian_g2_generic` (with its
    canonical polarisation) and :class:`EllipticProduct` (with the product
    polarisation). It collects what does not depend on the model: isogenies
    of `2`-power degree computed as chains of `(2,2)`-steps, and isotropy
    tests for the Weil pairing, and the group structure of the rational
    points (:meth:`abelian_group`, :meth:`torsion_basis`,
    :meth:`symplectic_torsion_basis`, :meth:`division_points`). Each subclass
    provides ``isogeny22``, ``isomorphism``, ``base_ring``, ``weil_pairing``,
    ``frobenius_polynomial``, ``random_element`` and :meth:`_weil_pairing_2`.

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
        sage: E = EllipticCurve(F, [-1, 0])
        sage: A = EllipticProduct(E, E)
        sage: isinstance(J, AbelianSurface), isinstance(A, AbelianSurface)
        (True, True)

    TESTS::

        sage: J.is_isotropic([J(x, 0), J(x^2 - 1, 0)])
        True
    """

    # step types of :meth:`isogeny`, mapped to the methods computing them;
    # set by each subclass
    _ISOGENY_STEPS: dict[str, str] = {}

    def isogeny(
        self,
        kernel_gens: KernelGens,
        algorithm: str | None = None,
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
          `Q`; `P` and `Q` are then pushed through it, so `n` steps are needed.

        - Three generators `(P, Q, R)` of orders `(2^e, 2^{e-f}, 2^f)` give a
          `(2^e, 2^{e-f}, 2^f)`-isogeny: first the `(2^{e-f}, 2^{e-f})`-isogeny
          `\varphi_1` with kernel `(2^f P, Q)`, then the `(2^f, 2^f)`-isogeny
          with kernel `(\varphi_1(P), \varphi_1(R))`.

        Each `(2,2)`-step is a Richelot, splitting, gluing, product or
        anti-isometry step, computed by the ``isogeny22`` method of its
        domain, which chooses between
        :meth:`~HyperellipticJacobian_g2_generic.richelot22`,
        :meth:`~HyperellipticJacobian_g2_generic.split22`,
        :meth:`~EllipticProduct.product22`, :meth:`~EllipticProduct.gluing22`
        and :meth:`~EllipticProduct.anti_isometry22`, and passes to an
        extension of the base field when the kernel of the step is not
        rational. The steps are composed with ``*``.

        With ``check=True``, every step checks that its kernel is two distinct
        nonzero points of order `2` spanning an isotropic subgroup
        (:meth:`AbelianSurface._check_kernel_22`, `O(1)` per step), and the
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

        - ``algorithm`` -- string or ``None`` (default); ``None`` or
          ``'chain'`` for the chain above, or the name of one step type to
          force it for a kernel of exponent `2`: ``'richelot'``,
          ``'splitting'`` (Jacobians), ``'product'``, ``'gluing'``,
          ``'anti_isometry'`` (products of elliptic curves)

        - ``check`` -- boolean (default: ``True``); whether to check that the
          kernel is a maximal isotropic subgroup of the stated shape. The
          check costs `O(1)` per step (see above), so it can
          only be turned off for speed when the kernel is known to be valid;
          an invalid kernel then gives a wrong result or an error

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
            (32,32)-isogeny from The Cartesian product of (...) to ...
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
            The Cartesian product of (...)

        From the Jacobian after the first gluing step::

            sage: γ1 = A.isogeny22(tuple(16 * G for G in K))
            sage: J = γ1.codomain()
            sage: KJ = tuple(γ1(G) for G in K)
            sage: φJ = J.isogeny(KJ); φJ.reduced_degree()
            16
            sage: D1, D2 = J.lift_xx(F(2), F(3)), J.lift_xx(F(5), F(7))
            sage: φJ(D1 + D2) == φJ(D1) + φJ(D2)
            True

        A `(2^5, 2^3, 2^2)`-isogeny and a single forced step::

            sage: X, Y, Z = A(P1, P2), A(Q1, c * Q2), A(P1, E3(0))
            sage: A.isogeny((X, 4 * Y, 8 * Z)).reduced_degree()
            32
            sage: type(A.isogeny((16 * X, 16 * Y), algorithm='gluing'))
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
            sage: A.isogeny((16 * X, 16 * Y), algorithm='richelot')
            Traceback (most recent call last):
            ...
            ValueError: algorithm 'richelot' does not apply to ...
            sage: A.isogeny((X, Y), algorithm='gluing')
            Traceback (most recent call last):
            ...
            ValueError: a single step needs a kernel of exponent 2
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
        if algorithm is None or algorithm == 'chain':
            kernel_gens = tuple(kernel_gens)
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
        method = self._ISOGENY_STEPS.get(algorithm)
        if method is None:
            raise ValueError(f"algorithm {algorithm!r} does not apply to "
                             f"{self}")
        if any(self.two_power_order_exponent(G) > 1 for G in kernel_gens):
            raise ValueError("a single step needs a kernel of exponent 2")
        if check:
            self._check_kernel_22(kernel_gens)
        return getattr(self, method)(kernel_gens)

    @staticmethod
    def two_power_order_exponent(P: SurfacePoint) -> Integer:
        r"""
        Return `n` such that the point ``P`` has order `2^n`.

        The order is found by doubling, so this costs `n` doublings.

        INPUT:

        - ``P`` -- a divisor class of a
          :class:`HyperellipticJacobian_g2_generic` or a point of an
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
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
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
        # #A(F_q) <= (sqrt(q) + 1)^4, so the order has at most 2*log2(q) + 4
        # bits
        bound = 2 * q.nbits() + 4
        n = 0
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

        - ``kernel_gens`` -- the kernel generators stored in the output

        - ``check`` -- boolean (default: ``True``); whether to check each step
          with :meth:`AbelianSurface._check_kernel_22`

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `2^n`; the
        identity isomorphism if `n = 0`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: T = [T for T in E(0).division_points(3) if T][0]
            sage: E3 = E.isogeny(T).codomain()
            sage: P1, Q1 = E.torsion_basis(4)
            sage: P2, Q2 = E3.torsion_basis(4)
            sage: c = (~P1.weil_pairing(Q1, 4)).log(P2.weil_pairing(Q2, 4))
            sage: A = EllipticProduct(E, E3)
            sage: K = (A(P1, P2), A(Q1, c * Q2))
            sage: φ = A._isogeny_2n2n(K, 2, K)
            sage: φ.degrd(), len([ψ for ψ in φ.list() if ψ.degrd() == 2])
            (4, 2)

        TESTS::

            sage: ι = A._isogeny_2n2n(K, 0, K)
            sage: ι.reduced_degree(), len(ι.list())
            (1, 1)
        """
        domain = self
        φ = domain.isomorphism(domain, lambda P: P)
        φ._dual_ingredients['identity'] = True

        def step(domain, K, H=None):
            if check:
                domain._check_kernel_22(K)
            if H is not None and isinstance(
                    domain, HyperellipticJacobian_g2_generic):
                return domain.isogeny22(K, _halves=H)
            return domain.isogeny22(K)

        if n == 0:
            φ._kernel_gens = tuple(kernel_gens)
            return φ
        # The first n - 1 steps are the leaves of a strategy whose points
        # have order 4 at the leaves: the kernel is K = 2H, and the
        # 4-torsion points H save the square roots of the change to a
        # type-1 model. The image of the last H is the last kernel.
        # The steps are composed once at the end: composing them one by one
        # would rebuild (and check) the list of factors at every step.
        split = AbelianSurface._optimal_strategy(n - 1)
        steps = []
        stack = []
        H, k = tuple(gens), n - 1
        for m in range(n - 1):
            while k > 1:
                s = split[k]
                stack.append((H, s))
                H, k = tuple(2 ** s * G for G in H), k - s
            ψ = step(domain, tuple(2 * G for G in H), H)
            steps.append(ψ)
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
        doublings for the naive chain. This is the strategy of SIDH and
        [Kun2024]_, Remark 5.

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

    def is_isotropic(self, kernel_gens: KernelGens) -> bool:
        r"""
        Return whether ``kernel_gens`` generate an isotropic subgroup for the
        Weil pairing of the principal polarisation of ``self``.

        For points of order at most `2` this is `O(1)` (see
        :meth:`_weil_pairing_2`); otherwise it computes the Weil pairings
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
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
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

        OUTPUT: a positive integer

        EXAMPLES::

            sage: F = GF(101); x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 + 3*x + 1)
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
            sage: J = HyperellipticJacobian_g2_generic(x^5 + 3*x + 1)
            sage: J._order_of(J(x, 1)) == J(x, 1).order()
            True

        TESTS::

            sage: J._order_of(J())
            1
        """
        from sage.groups.generic import order_from_multiple
        return order_from_multiple(P, self.cardinality(), operation='+')

    def _subgroup_from_random(self, order: Integer, cofactor: Integer
                              ) -> AdditiveAbelianGroupWrapper:
        r"""
        Return the subgroup of order ``order`` of ``self``, generated by
        multiples of random points.

        Random points are multiplied by ``cofactor`` and added to a basis until
        the subgroup they generate has ``order`` elements.

        This is used by :meth:`AbelianSurface.abelian_group`,
        :meth:`AbelianSurface.torsion_basis` and
        :meth:`AbelianSurface.division_points`.

        INPUT:

        - ``order`` -- positive integer; the order of the subgroup, all of
          whose points are killed by ``order``

        - ``cofactor`` -- positive integer such that ``cofactor`` times any
          point lies in the subgroup

        OUTPUT: an ``AdditiveAbelianGroupWrapper``

        EXAMPLES::

            sage: F = GF(101); x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 + 3*x + 1)
            sage: N = J.cardinality()
            sage: J._subgroup_from_random(N, 1).order() == N
            True

        TESTS::

            sage: J._subgroup_from_random(1, N).order()
            1
        """
        from sage.groups.additive_abelian.additive_abelian_wrapper import (
            AdditiveAbelianGroupWrapper, basis_from_generators)
        from sage.groups.generic import order_from_multiple
        universe = self.zero().parent()
        gens, ords = [], []
        while prod(ords) != order:
            P = cofactor * self.random_element()
            gens.append(P)
            ords.append(order_from_multiple(P, order, operation='+'))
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

        OUTPUT: an ``AdditiveAbelianGroupWrapper``

        EXAMPLES::

            sage: F = GF(101); x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 + 3*x + 1)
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
        (see :meth:`_torsion_basis_prime_power`); otherwise, it is generated
        by random points with Sage's ``basis_from_generators``.

        This is used by :meth:`AbelianSurface.torsion_basis` and
        :meth:`AbelianSurface.division_points`.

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
        from sage.groups.additive_abelian.additive_abelian_wrapper import (
            AdditiveAbelianGroupWrapper)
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
            if a % 4 == 0 and (q - 1) % ℓ ** (a // 4) == 0:
                basis = self._torsion_basis_prime_power(ℓ, a // 4, m, a)
            if basis is not None:
                gens += basis
                ords += [ℓ ** (a // 4)] * 4
            else:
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
        multiplying by `\ell` until their order is at most `\ell^v`; a basis
        is extracted from these, which only needs discrete logarithms in
        `\mathcal{A}[\ell^v]`. This succeeds quickly when `H` is homocyclic,
        e.g., for superspecial surfaces over `\GF{p^2}` with Frobenius `\pm
        p`. Otherwise it falls back to :meth:`_primary_subgroup`.

        INPUT:

        - ``n`` -- positive integer

        OUTPUT: a tuple of four points of order `n`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: γ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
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
                # the Weil pairing needs the ℓ^v-th roots of unity
                raise ValueError(f"the {n}-torsion is not rational")
            gens = self._torsion_basis_prime_power(ℓ, v, N // ℓ ** a, a)
            if gens is None:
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
                T = m * self.random_element()
                for _ in range(a):
                    if not n * T:
                        break
                    T = ℓ * T
                if (n // ℓ) * T:
                    gens.append(T)
            if len(gens) < 4:
                return None
            G = self._pairing_logs(gens, gens, n, ζ)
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
        from sage.rings.finite_rings.integer_mod_ring import Zmod
        n = Integer(n)

        def log(i, j):
            e = self.weil_pairing(points[i], others[j], n)
            return e.log(ζ, n) if e != 1 else 0
        return matrix(Zmod(n), len(points), len(others), log)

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

        INPUT:

        - ``n`` -- positive integer such that the `n`-torsion is rational

        OUTPUT: a tuple of four points of order `n`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: γ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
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
        from sage.matrix.symplectic_basis import symplectic_basis_over_ZZ
        n = Integer(n)
        B = self.torsion_basis(n)
        ζ = self.base_ring().zeta(n)
        G = self._pairing_logs(B, B, n, ζ).lift_centered()
        G = matrix(ZZ, 4, 4, lambda i, j: G[i, j] if i < j else
                   -G[j, i] if i > j else 0)
        S, C = symplectic_basis_over_ZZ(G)
        basis = [sum(c * P for c, P in zip(row, B) if c) or self()
                 for row in C]
        # S = [[0, D], [-D, 0]] with D = diag(d_1, d_2), units mod n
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

    def division_points(self, P: SurfacePoint, n: Int
                        ) -> list[SurfacePoint]:
        r"""
        Return the rational points `Q` of ``self`` with `nQ = P`.

        Write `|\mathcal{A}(\GF{q})| = n' m`, where `n'` is divisible only by
        primes dividing `n` and `m` is coprime to `n`, and split `P = P_{n'} +
        P_m` accordingly. Dividing `P_m` by `n` is a multiplication, and
        dividing `P_{n'}` is solved with discrete logarithms in the
        `n`-primary subgroup (see :meth:`_primary_subgroup`).

        INPUT:

        - ``P`` -- a point of ``self``

        - ``n`` -- positive integer

        OUTPUT: a list of points, empty if there is none

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: γ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
            sage: J = γ.codomain()
            sage: P = J.random_element()
            sage: Qs = J.division_points(4 * P, 4)
            sage: len(Qs), P in Qs, all(4 * Q == 4 * P for Q in Qs)
            (256, True, True)
            sage: len(J.division_points(P, 2)) in (0, 16)
            True

        TESTS::

            sage: F = GF(101); x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 + 3*x + 1)
            sage: P = J.random_element()
            sage: all(3 * Q == 3 * P for Q in J.division_points(3 * P, 3))
            True
            sage: J.division_points(P, 1) == [P]
            True
        """
        from itertools import product as iproduct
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

    def halve(self, P: SurfacePoint) -> list[SurfacePoint]:
        r"""
        Return the rational points `Q` of ``self`` with `2Q = P`.

        See :meth:`division_points`.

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

    def _check_kernel_22(self, kernel_gens: KernelGens) -> None:
        r"""
        Raise an error unless ``kernel_gens`` are two independent points of
        order `2` spanning an isotropic subgroup.

        This is used by :meth:`AbelianSurface.isogeny`.

        INPUT:

        - ``kernel_gens`` -- pair of points of order dividing `2`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J._check_kernel_22((J(x, 0), J(x^2 - 1, 0)))

        TESTS::

            sage: J._check_kernel_22((J(x, 0), J(x, 0)))
            Traceback (most recent call last):
            ...
            ValueError: the kernel generators of order 2 must be distinct and
            nonzero
            sage: J._check_kernel_22((J(x, 0), J(x - 1, 0)))
            Traceback (most recent call last):
            ...
            ValueError: the kernel is not isotropic
        """
        G, H = kernel_gens
        if not G or not H or G == H:
            raise ValueError("the kernel generators of order 2 must be "
                             "distinct and nonzero")
        if self._weil_pairing_2(G, H) != 1:
            raise ValueError("the kernel is not isotropic")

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
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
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
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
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


class HyperellipticJacobian_g2_generic(AbelianSurface,
                                       HyperellipticJacobian_g2_generic):
    r"""
    The Jacobian of a genus-2 hyperelliptic curve over a finite field.

    This extends Sage's ``HyperellipticJacobian_g2_generic`` with
    `(2,2)`-isogenies (:meth:`isogeny22`), a convention for the points at
    infinity (see the module documentation), and more ways of constructing
    divisor classes (:meth:`__call__`). Only curves `y^2 = f(x)` (i.e., with `h
    = 0`) in odd characteristic are supported.

    INPUT:

    - ``curve`` -- a genus-2 hyperelliptic curve `\mathcal{C}: y^2 = f(x)` over
      a finite field, or the polynomial `f(x)` of degree 5 or 6

    - ``custom_name`` -- string (default: ``None``); a custom string
      representation

    - ``roots`` -- tuple (default: ``None``); the roots of `f(x)`, ordered as
      in :meth:`roots`. If given, computations involving the roots use them,
      which avoids factoring `f(x)`

    - ``type_1_inv`` -- tuple `(A, B, C, E)` (default: ``None``); if given,
      `f(x) = Ex(x^2 - Ax + 1)(x^2 - Bx + C)` is a type-1 equation in the sense
      of [Kun2024]_. The caller is responsible for its correctness

    - ``type_2_inv`` -- tuple `(A, B, C, E)` (default: ``None``); if given,
      `f(x) = (x^2 - 1)(x^2 - A)(Ex^2 - Bx + C)` is a type-2 equation in the
      sense of [Kun2024]_. The caller is responsible for its correctness

    EXAMPLES::

        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: J = HyperellipticJacobian_g2_generic(x^5 - x); J
        Jacobian of Hyperelliptic Curve over Finite Field in ω of size 6143^2
        defined by y^2 = x^5 + 6142*x
        sage: J.curve().roots_at_infinity()
        (0,)

    On a split degree-6 model, the points at infinity are ordered::

        sage: J = HyperellipticJacobian_g2_generic(4*x^6 + x + 1)
        sage: J.curve().roots_at_infinity()
        (2, 6141)

    Sage's methods for Jacobians are available, such as the Kummer surface::

        sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
        sage: K = J.kummer_surface(); K
        Kummer Surface of Jacobian of Hyperelliptic Curve over Finite Field in
        ω of size 6143^2 defined by y^2 = x^5 + 6142*x. The defining equation
        is ...
        sage: [g.degree() for g in K.defining_polynomials()]
        [4]

    TESTS::

        sage: HyperellipticJacobian_g2_generic(1)
        Traceback (most recent call last):
        ...
        ValueError: curve should be of type ...
    """

    def __init__(self,
                 curve: HyperellipticCurve_g2_finite_field | Polynomial,
                 **kwargs: Any):
        r"""
        Initialise ``self``.

        See :class:`HyperellipticJacobian_g2_generic` for the input.

        This fixes the order of the points at infinity: it stores the roots of
        `x^2 - c`, where `c` is the leading coefficient of `f(x)`, in
        increasing order, so that ``self.curve().roots_at_infinity()[0]`` is
        `\alpha` with `\infty_+ = (1 : \alpha : 0)`.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: C = HyperellipticCurve(x^6 + 1)
            sage: J = HyperellipticJacobian_g2_generic(C, custom_name="J")
            sage: J
            J
            sage: J.curve() is C
            True

        TESTS::

            sage: a, b = J.curve().roots_at_infinity()
            sage: a < b and a == -b
            True
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     x^5 + 1, type_1_inv=(1, 2, 3, 4))
            sage: J.type_1_inv, J.type_2_inv
            ((1, 2, 3, 4), None)
        """
        if isinstance(curve, HyperellipticCurve_g2_finite_field):
            self._curve: HyperellipticCurve_g2_finite_field = curve
            f = curve.hyperelliptic_polynomials()[0]
            self._poly: Polynomial = f
        elif isinstance(curve, Polynomial):
            C = HyperellipticCurve(curve)
            self._curve: HyperellipticCurve_g2_finite_field = C
            self._poly: Polynomial = curve
        else:
            raise ValueError(
                "curve should be of type HyperellipticCurve_g2_finite_field or"
                " Polynomial."
            )

        # Fix an ordering of the points at infinity. Sage's split-model
        # arithmetic (``cantor_reduction``) needs ±α anyway, so they are
        # computed once here and every later test of whether a value is α+
        # or α- compares with them, instead of testing v < -v. For h = 0
        # these are the square roots of the x^6 coefficient of f, and
        # :func:`_sqrts` avoids the Tonelli--Shanks square root of Sage's
        # ``roots_at_infinity``, which is slow when 2^k | p + 1 is large.
        f, h = self._curve.hyperelliptic_polynomials()
        if h:
            self._curve._alphas = tuple(
                sorted(self._curve.roots_at_infinity()))
        else:
            self._curve._alphas = _sqrts(f[6])

        F = self._curve.base_ring()
        super().__init__(self._curve, category=Jacobians(F))

        self.type_1_inv: tuple[FieldElt, ...] | None = kwargs.get(
            'type_1_inv')
        self.type_2_inv: tuple[FieldElt, ...] | None = kwargs.get(
            'type_2_inv')
        self._roots: tuple | None = kwargs.get('roots')
        if custom_name := kwargs.get('custom_name'):
            self.rename(custom_name)

        Fx = PolynomialRing(F, 'x')
        self._F: FiniteField = F
        self._Fx: tuple[FiniteField, PolynomialRing_generic, Polynomial] = (
            F, Fx, Fx.gen())
        # base changes of self, by field (see change_ring())
        self._extensions: dict[FiniteField, AbelianSurface] = {}

    @cached_method
    def curve(self) -> HyperellipticCurve_g2_finite_field:
        r"""
        Return the genus-2 hyperelliptic curve `\mathcal{C}` of ``self``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.curve()
            Hyperelliptic Curve over Finite Field in ω of size 6143^2 defined
            by
            y^2 = x^5 + 6142*x

        TESTS::

            sage: J.curve() is J.curve()
            True
        """
        return self._curve

    @cached_method
    def polynomial(self) -> Polynomial:
        r"""
        Return the polynomial `f(x)` defining `\mathcal{C}: y^2 = f(x)`.

        The alias ``poly`` is also available.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.polynomial()
            x^5 + 6142*x

        TESTS::

            sage: J.poly() == J.curve().hyperelliptic_polynomials()[0]
            True
        """
        return self._poly

    poly = polynomial

    @cached_method
    def zero(self) -> JacobianPoint:
        r"""
        Return the zero divisor class of ``self``.

        This is the same as ``self()``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.zero()
            (1, 0)

        On a split degree-6 model, zero has weight `1`::

            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: J.zero()
            (1, 0 : 1)

        TESTS::

            sage: J.zero() == J(1, 0, 1)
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
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.base_ring()
            Finite Field in ω of size 6143^2

        TESTS::

            sage: J.base_field() is F
            True
        """
        return self._curve.base_ring()

    base_field = base_ring

    def change_ring(self, K: FiniteField,
                    **kwargs: Any) -> HyperellipticJacobian_g2_generic:
        r"""
        Return the base change of ``self`` to the field `K`.

        The type-1 and type-2 invariants and the roots of `f(x)` are carried
        over to `K`, unless they are given in ``kwargs``. The alias
        ``base_extend`` is also available.

        Without ``kwargs``, the result is cached: the same surface is
        returned for each `K`, and it is the codomain of the base changes of
        maps to ``self`` (see :meth:`AbelianSurfaceHom.change_ring`).

        Note that the order of the points at infinity is recomputed over `K`,
        so `\infty_+` of the result may be `\infty_-` of ``self``; use
        :meth:`base_change_point` to map divisor classes.

        INPUT:

        - ``K`` -- finite field containing the base field of ``self``

        - ``**kwargs`` -- further keyword arguments for
          :class:`HyperellipticJacobian_g2_generic`

        OUTPUT: a :class:`HyperellipticJacobian_g2_generic` over `K`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: K = F.extension(2, 'ζ')
            sage: J.change_ring(K).base_ring()
            Finite Field in ζ of size 6143^4

        The invariants are carried over::

            sage: J = HyperellipticJacobian_g2_generic(
            ....:     3*x*(x^2 - 3*x + 1)*(x^2 - 5*x + 7),
            ....:     type_1_inv=(3, 5, 7, 3))
            sage: J.change_ring(K).type_1_inv[0].parent() is K
            True

        TESTS::

            sage: J.base_extend(K).polynomial().base_ring() is K
            True
            sage: J.change_ring(K) is J.change_ring(K)
            True
        """
        cached = not kwargs
        if cached and K in self._extensions:
            return self._extensions[K]

        def coerce(data):
            try:
                return tuple(None if c is None else K(c) for c in data)
            except (TypeError, ValueError):
                return None

        for key, value in (('type_1_inv', self.type_1_inv),
                           ('type_2_inv', self.type_2_inv),
                           ('roots', self._roots)):
            if key not in kwargs and value is not None:
                kwargs[key] = coerce(value)
        JK = HyperellipticJacobian_g2_generic(self._curve.change_ring(K),
                                              **kwargs)
        if cached:
            self._extensions[K] = JK
        return JK

    base_extend = change_ring

    @cached_method
    def splitting_field(self) -> FiniteField:
        r"""
        Return the splitting field of `f(x)`.

        This is the smallest extension `K` of the base field over which all
        Weierstraß points of `\mathcal{C}`, and hence all points of order `2`
        of ``self``, are rational. It is the base field itself if `f(x)`
        splits.

        OUTPUT: a finite field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.splitting_field() is F
            True
            sage: f = (x^3 - ω*x - 1) * x * (x - 1)
            sage: HyperellipticJacobian_g2_generic(f).splitting_field()
            Finite Field in ζ of size 6143^6

        TESTS:

        If the roots are given, `f(x)` is not factored::

            sage: J = HyperellipticJacobian_g2_generic(
            ....:     x^5 - x, roots=(0, 1, -1, ω, -ω, None))
            sage: J.splitting_field() is F
            True
        """
        F = self.base_ring()
        if self._roots is not None:
            K = get_coercion_model().common_parent(
                *[r for r in self._roots if r is not None])
            return F if K is ZZ or K == F else K
        k = lcm([g.degree() for g, _ in self._poly.factor()])
        return F if k == 1 else F.extension(k, 'ζ')

    @cached_method
    def extended_surface(self) -> HyperellipticJacobian_g2_generic:
        r"""
        Return the base change of ``self`` to :meth:`splitting_field`.

        If all Weierstraß points are rational, this is ``self``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = (x^2 - ω - 2) * (x^3 - x)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: J.extended_surface().base_ring()
            Finite Field in ζ of size 6143^4

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.extended_surface() is J
            True
        """
        K = self.splitting_field()
        if K == self.base_ring():
            return self
        return self.change_ring(K)

    @cached_method
    def extended_curve(self) -> HyperellipticCurve_g2_finite_field:
        r"""
        Return the base change of `\mathcal{C}` to :meth:`splitting_field`.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = (x^2 - ω - 2) * (x^3 - x)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: J.extended_curve().base_ring()
            Finite Field in ζ of size 6143^4

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.extended_curve() is J.curve()
            True
        """
        return self.extended_surface().curve()

    @cached_method
    def leading_coefficient(self) -> FieldElt:
        r"""
        Return the leading coefficient of `f(x)`.

        The alias ``lc`` is also available.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(3*x^6 + 1)
            sage: J.leading_coefficient()
            3

        TESTS::

            sage: J.lc() == J.polynomial().leading_coefficient()
            True
        """
        return self._poly.leading_coefficient()

    lc = leading_coefficient

    def __call__(self, *args: Any) -> JacobianPoint:
        r"""
        Return the divisor class of ``self`` specified by ``args``.

        INPUT: one of the following.

        - ``()`` -- return zero

        - ``(u, v)`` -- Mumford coordinates; on a split degree-6 model the
          weight is ``2 - u.degree()``, so that ``(x - a, b)`` is `[(a, b) -
          \infty_-]` and ``(1, 0)`` is `[\infty_+ - \infty_-]`

        - ``(u, v, n)`` -- Mumford coordinates and weight `0 \leq n \leq 2 -
          \deg u` (see the module documentation); `n` is ignored on degree-5
          and inert models

        - ``(P,)`` -- a point `P` of `\mathcal{C}`; return `[P - \infty]` if
          `\deg f = 5`, and if `\deg f = 6`, return `[P - \infty_-]` for an
          affine point and `[2P - D_\infty]` for `P = \infty_\pm`

        - ``(P, n)`` -- a point `P` and `n \in \{0, 1, 2\}`, for `\deg f = 6`;
          return `[P - \infty_+]` if `n = 0`, `[P - \infty_-]` if `n = 1`, and
          `[2P - D_\infty]` if `n = 2`

        - ``(P, Q)`` -- two points of `\mathcal{C}`; return `[P - Q]`

        Points can be given as points of `\mathcal{C}`, or by their affine
        coordinates ``(X, Y)`` or projective coordinates ``(X, Y, Z)``.

        OUTPUT: a divisor class of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 + 1); J
            Jacobian of Hyperelliptic Curve over Finite Field in ω of size
            6143^2 defined by y^2 = x^5 + 1
            sage: J(x^2 + 6142*x, 2645*x + 6142)
            (x^2 + 6142*x, 2645*x + 6142)
            sage: J((0, 1), (1, 2644))
            (x^2 + 6142*x, 3498*x + 1)
            sage: J((0, 1)) == J(x, 1)
            True

        On a split degree-6 model, the weight records the points at infinity::

            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: Ip, Im = J.points_at_infinity()
            sage: J(Ip), J(Im)
            ((1, 0 : 2), (1, 0 : 0))
            sage: J(Ip, Im) == J(1, 0, 2)
            True
            sage: P = J.curve()(0, 1)
            sage: J(P) == J(x, 1, 1) == J(P, Im)
            True
            sage: J(P, 0) == J(x, 1, 0) == J(P, Ip)
            True
            sage: J(P, 2) == J(P, 0) + J(P, 1)
            True

        TESTS::

            sage: J() == J(Ip, Ip) == J(Im, Im) == J(1, 0, 1)
            True
            sage: J(Im, Ip) == -J(Ip, Im)
            True
            sage: J(Ip, P) == -J(P, Ip)
            True
            sage: J((0, 1, 1)) == J(P)
            True
        """
        if (not args or args[:2] == (1, 0)
                or hasattr(args[0], "scheme")
                or hasattr(args[0], "splitting_field")):

            if not args:
                return super().__call__()

            if not isinstance(args[0], ProjectivePoint):
                # Mumford divisor
                if (self._poly.degree() == 5
                        or not self._curve.is_split()):
                    # input: (u, v) or (u, v, n); ignore n
                    return super().__call__(*args[:2])
                if len(args) == 3:
                    # input: (u, v, n)
                    return super().__call__(*args)
                # input: (u, v); set n to default (n = 2 – deg u)
                try:
                    d = args[0].degree()
                except AttributeError:
                    d = 0
                return super().__call__(args[0], args[1], 2 - d)

            if len(args) == 1:
                # input: (P,)
                if self._poly.degree() == 5:
                    return super().__call__(args[0])
                elif args[0][2] != 0:
                    # affine point
                    args += (1,)
                else:
                    # P = ∞-
                    args += (2,)

            _, _, x = self._Fx
            if not isinstance(args[1], ProjectivePoint):
                # input: (P, n)
                P, n = args
                if P[2] == 0:
                    # point at infinity; ±α are precomputed in __init__
                    α_plus = self._curve.roots_at_infinity()[0]
                    w = 1 if P[1] == α_plus else 0
                    # P = ∞+ if w == 1 else P = ∞-
                    return super().__call__(
                        1, 0,
                        0 if (w, n) in [(0, 0), (0, 2)] else  # ∞- – ∞+
                        1 if (w, n) in [(0, 1), (1, 0)] else  # 0
                        2 if (w, n) in [(1, 1), (1, 2)] else  # ∞+ – ∞-
                        None
                    )
                u, v = x - P[0], P[1]
                if n < 2:
                    # input: (P, 0) or (P, 1)
                    return self(u, v, n)
                else:
                    # input: (P, 2)
                    return self(u, v, 0) + self(u, v, 1)

            # input: (P, Q)
            P, Q = args
            if self._poly.degree() == 5:
                return super().__call__(*args)
            # degree 6
            if P[2] == 0 or Q[2] == 0:
                # some point at infinity, so the model is split; ±α are
                # precomputed in __init__
                α_plus = self._curve.roots_at_infinity()[0]
            if P[2] == 0:
                # P is a point at infinity
                wP = 1 if P[1] == α_plus else 0
                if Q[2] == 0:
                    # Q is a point at infinity
                    wQ = 1 if Q[1] == α_plus else 0
                    return super().__call__(
                        1, 0,
                        0 if (wP, wQ) == (0, 1) else  # ∞- – ∞+
                        2 if (wP, wQ) == (1, 0) else  # ∞+ – ∞-
                        1                             # 0
                    )
                # -[Q – P] where Q ≠ ∞± and P = ∞±
                u, v = x - Q[0], Q[1]
                return -super().__call__(u, v, 1 - wP)
            elif Q[2] == 0:
                # [P – Q] where P ≠ ∞± and Q = ∞±
                wQ = 1 if Q[1] == α_plus else 0
                u, v = x - P[0], P[1]
                return super().__call__(u, v, 1 - wQ)
            elif P == Q:
                return super().__call__()
            return super().__call__(*args)

        if not isinstance(args[0], list | tuple):
            # 1 set of coordinates (x:y:z)
            args = [args]
        assert len(args) <= 2, (
            "At most two sets of coordinates can be provided."
        )
        # TODO: extend field when necessary
        points = [self._curve(*c) for c in args]
        return self(*points)

    @cached_method
    def points_of_order_2(self) -> tuple[JacobianPoint, ...]:
        r"""
        Return the 15 points of order `2` of ``self``.

        These are the classes `[W_i - W_j]` for pairs of distinct Weierstraß
        points (see :meth:`weierstrass_points`). If not all Weierstraß points
        are rational, they are points of :meth:`extended_surface`.

        OUTPUT: a tuple of 15 divisor classes

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: T = J.points_of_order_2()
            sage: len(T), all(2 * P == 0 for P in T), len(set(T))
            (15, True, 15)

        TESTS::

            sage: f = (x^2 - ω - 2) * (x^3 - x)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: T = J.points_of_order_2()
            sage: all(2 * P == 0 for P in T)
            True
            sage: T[0].parent().base_ring().degree()
            4
        """
        J = self.extended_surface()
        return tuple(J(P, Q) for P, Q in
                     combinations(self.weierstrass_points(), 2))

    @cached_method
    def roots(self) -> tuple[FieldElt, ...]:
        r"""
        Return the roots of `f(x)`.

        The roots of each irreducible factor of `f(x)` are listed together, in
        increasing order; they lie in :meth:`splitting_field`. If `f(x)` has
        degree `5`, the point at infinity is a Weierstraß point, and its
        `x`-coordinate `\infty` is represented by ``None``.

        OUTPUT: a tuple of length 6

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = (x^2 - ω - 2) * (x^3 - x)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: r = J.roots(); r[:3]
            (0, 6142, 1)
            sage: r[3].parent()
            Finite Field in ζ of size 6143^4
            sage: r[5] is None
            True

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic(x^6 - 1)
            sage: all(J.polynomial()(r) == 0 for r in J.roots())
            True
        """
        if self._roots is None:
            K = self.splitting_field()
            roots = []
            for factor, _ in self._poly.factor():
                if factor.degree() == 1:
                    roots.append(-factor[0] / factor[1])
                else:
                    roots += sorted(factor.roots(ring=K,
                                                 multiplicities=False))
            if len(roots) == 5:
                roots.append(None)
            self._roots = tuple(roots)
        return self._roots

    @cached_method
    def weierstrass_points(self) -> tuple[ProjectivePoint, ...]:
        r"""
        Return the six Weierstraß points of `\mathcal{C}`.

        The points are listed in the order of :meth:`roots`, with `(1 : 0 : 0)`
        for the root ``None``. If all roots are rational, the points lie on
        `\mathcal{C}`; otherwise they lie on :meth:`extended_curve`.

        OUTPUT: a tuple of six points

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: W = J.weierstrass_points(); W
            ((0 : 0 : 1), (6142 : 0 : 1), (1 : 0 : 1), (6142*ω : 0 : 1),
             (ω : 0 : 1), (1 : 0 : 0))
            sage: W[0].scheme() is J.curve()
            True

        A non-rational root::

            sage: f = (x^2 - ω - 2) * (x^3 - x)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: J.weierstrass_points()[-1].scheme().base_ring().degree()
            4

        TESTS::

            sage: all(P[1] == 0 for P in J.weierstrass_points())
            True
        """
        roots = self.roots()
        F = self.base_ring()
        if all(r is None or F.has_coerce_map_from(r.parent())
               for r in roots):
            C = self._curve
        else:
            C = self.extended_curve()
        return tuple(C(r, 0) if r is not None else C(1, 0, 0)
                     for r in roots)

    @cached_method
    def quadratic_splittings(self) -> tuple[QuadraticSplitting, ...]:
        r"""
        Return the 15 quadratic splittings of `f(x)`.

        A quadratic splitting is a factorisation `f = c\, g_1 g_2 g_3` into
        monic polynomials of degree at most `2`; when `\deg f = 5`, one factor
        is linear (its other root being `\infty`). The quadratic splittings
        correspond to the 15 `(2,2)`-subgroups of ``self``: the subgroup of
        `(g_1, g_2, g_3)` is `\{0, [g_1], [g_2], [g_3]\}`, where `[g]` is the
        divisor class with Mumford coordinates `(g, 0)`.

        A splitting is defined over the base field if each of its factors is,
        even if their roots are not rational; otherwise it is defined over
        :meth:`splitting_field`.

        OUTPUT: a tuple of 15 triples `(g_1, g_2, g_3)`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.quadratic_splittings()[0]
            (x^2 + x, x^2 + (ω + 6142)*x + 6142*ω, x + 6142*ω)

        Some splittings descend to the base field although `f(x)` does not
        split::

            sage: f = (x^2 - ω - 2) * (x^3 - x)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: qs = J.quadratic_splittings()
            sage: sum(all(g.base_ring() is F for g in s) for s in qs)
            3

        TESTS::

            sage: all(prod(s).monic() == J.polynomial().monic() for s in qs)
            True
        """
        _, Fx, _ = self._Fx
        xK = PolynomialRing(self.splitting_field(), 'x').gen()
        result = []
        for π in [(0, 1, 2, 3, 4, 5),
                  (0, 1, 2, 4, 3, 5),
                  (0, 1, 2, 5, 3, 4),
                  (0, 2, 1, 3, 4, 5),
                  (0, 2, 1, 4, 3, 5),
                  (0, 2, 1, 5, 3, 4),
                  (0, 3, 1, 2, 4, 5),
                  (0, 3, 1, 4, 2, 5),
                  (0, 3, 1, 5, 2, 4),
                  (0, 4, 1, 2, 3, 5),
                  (0, 4, 1, 3, 2, 5),
                  (0, 4, 1, 5, 2, 3),
                  (0, 5, 1, 2, 3, 4),
                  (0, 5, 1, 3, 2, 4),
                  (0, 5, 1, 4, 2, 3)]:
            raw = [(xK - self.roots()[i]) if self.roots()[i] is not None
                   else 1 for i in π]
            output = tuple(raw[2 * i] * raw[2 * i + 1] for i in range(3))
            try:
                # descend to the base field when possible
                output = tuple(Fx(g) for g in output)
            except (TypeError, ValueError):
                pass
            result.append(output)
        return tuple(result)

    @cached_method
    def max_iso_22_subgroup_gens(self) -> tuple[KernelGens, ...]:
        r"""
        Return generators of each of the 15 `(2,2)`-subgroups of ``self``.

        A `(2,2)`-subgroup is a maximal isotropic subgroup of the `2`-torsion
        of ``self`` with respect to the Weil pairing of the canonical principal
        polarisation; it is the kernel of a `(2,2)`-isogeny. The `i`-th
        subgroup is generated by `[g_1]` and `[g_2]`, where `(g_1, g_2, g_3)`
        is the `i`-th entry of :meth:`quadratic_splittings`. Subgroups which
        are not defined over the base field are given by points of
        :meth:`extended_surface`.

        OUTPUT: a tuple of 15 pairs of divisor classes

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: G = J.max_iso_22_subgroup_gens()
            sage: len(G), G[0]
            (15, ((x^2 + x, 0), (x^2 + (ω + 6142)*x + 6142*ω, 0)))

        TESTS::

            sage: all(2 * P == 0 and 2 * Q == 0 and P != Q for P, Q in G)
            True
        """
        result = []
        for qs in self.quadratic_splittings():
            if qs[0].base_ring() == self.base_ring():
                J = self
            else:
                J = self.extended_surface()
            result.append((J(qs[0], 0), J(qs[1], 0)))
        return tuple(result)

    def transform_to_type_1(
        self,
        kernel: Kernel22 = (),
        _4_torsion_point: (JacobianPoint | MumfordPair | None) = None
    ) -> AbelianSurfaceIsomorphism:
        r"""
        Return an isomorphism from ``self`` to a Jacobian with a type-1
        equation.

        The codomain is the Jacobian of `y^2 = Ex(x^2 - Ax + 1)(x^2 - Bx + C)`,
        and the isomorphism maps the `(2,2)`-subgroup ``kernel`` to the
        standard subgroup `\langle [x], [x^2 - Ax + 1] \rangle`, as in
        [Kun2024]_, Proposition 9. Divisor classes are mapped by a Möbius
        transformation of their Mumford coordinates, without computing their
        support.

        This needs the roots of `g_1` and, without ``_4_torsion_point``, a
        square root of the product `\beta_1\beta_2` of the roots of the
        transformed `g_2`. No polynomial is factored in the following cases:

        - if `\deg f = 5`, then `g_1` is taken to be the linear factor;
        - if ``self`` has type-2 invariants `(A, B, C, E)` and `g_1` is `x^2 -
          1` or `x^2 - A`, its roots are `\pm 1` or `\pm\sqrt{A}`; if moreover
          `\{g_1, g_2\} = \{x^2 - 1, x^2 - A\}`, then `\beta_1\beta_2 = 1`.

        If a required root is not in the base field, or if ``kernel`` is only
        defined over an extension, the codomain is defined over a suitable
        extension `K`, and divisor classes of ``self`` are base changed to `K`
        automatically.

        INPUT:

        - ``kernel`` -- (default: ``()``) a `(2,2)`-subgroup, in any of the
          forms accepted by :meth:`isogeny22`

        - ``_4_torsion_point`` -- divisor class or pair of polynomials
          (default: ``None``); a point `T` with `2T = [g_1]`, used to avoid the
          square root of `\beta_1\beta_2` ([Kun2024]_, Corollary 5)

        OUTPUT: a :class:`AbelianSurfaceIsomorphism` whose codomain has type-1
        invariants

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = (x^2 - 2) * (x^2 - 3) * (x^2 - 5)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: γ = J.transform_to_type_1((x^2 - 2, x^2 - 3))
            sage: A, B, C, E = γ.codomain().type_1_inv
            sage: g = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: γ.codomain().polynomial() == g
            True
            sage: γ(J(x^2 - 2, 0)) == γ.codomain()(x, 0)
            True
            sage: xs = (F(t) for t in range(1, 99) if f(t).is_square())
            sage: D = J.lift_xx(next(xs), next(xs))
            sage: γ(D + D) == γ(D) + γ(D)
            True

        The roots of `g_1 = x^2 - \omega - 2` are not in `\GF{p^2}`::

            sage: f = (x^2 - ω - 2) * (x^2 - 3) * (x^2 - 5)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: γ = J.transform_to_type_1((x^2 - ω - 2, x^2 - 3))
            sage: γ.codomain().base_ring().degree()
            4
            sage: xs = (F(t) for t in range(1, 99) if f(t).is_square())
            sage: D = J.lift_xx(next(xs), next(xs))
            sage: γ(D + D) == γ(D) + γ(D)
            True

        TESTS:

        Divisor classes supported at infinity, on a degree-5 model and on a
        type-2 model::

            sage: f = (x^2 - 2) * (x^2 - 3) * (x^2 - 5)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: γ = J.transform_to_type_1((x^2 - 2, x^2 - 3))
            sage: I = J(1, 0, 2)
            sage: γ(I + I) == 2 * γ(I) and γ(-I) == -γ(I)
            True
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: γ = J.transform_to_type_1((x, x^2 - 1))
            sage: γ(J(x, 0)) == γ.codomain()(x, 0)
            True
            sage: A, B, C, E = F(4), F(5), F(7), F(1)
            sage: f = (x^2 - 1) * (x^2 - A) * (E*x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_2_inv=(A, B, C, E))
            sage: γ = J.transform_to_type_1((x^2 - 1, x^2 - A))
            sage: γ.codomain().base_ring() is F
            True
        """
        g1, g2, g3 = self._quadratic_splitting(kernel)
        K = g1.base_ring()
        if K != self.base_ring():
            return self._via_extension(K, 'transform_to_type_1',
                                       (g1, g2, g3), _4_torsion_point)
        F, _, x = self._Fx

        if self._poly.degree() == 6:
            roots = self._type_2_roots(g1)
            if roots is None:
                disc = g1[1] ** 2 - 4 * g1[0]
                sqrts = _sqrts(disc)
                if not sqrts:
                    # the roots of g1 lie in a quadratic extension
                    return self._via_extension(F.extension(2, 'ζ'),
                                               'transform_to_type_1',
                                               (g1, g2, g3), _4_torsion_point)
                sqrt_disc = sqrts[0]
                roots = ((-g1[1] - sqrt_disc) / 2, (-g1[1] + sqrt_disc) / 2)
            α1, α2 = sorted(roots)
            Δ = α2 - α1
            δ = ~Δ
            m1 = (F(1), -α2, F(1), -α1)  # Möbius transformation coefficients
        else:
            if g2.degree() == 1:
                g1, g2 = g2, g1
            elif g3.degree() == 1:
                g1, g3 = g3, g1
            α = -g1[0] / g1[1]
            Δ = δ = F(1)
            m1 = (F(1), -α, F(0), F(1))  # Möbius transformation coefficients

        def pullback_table(m):
            # the products num^k den^(n-k) for n = 2, 3, computed once for
            # each Möbius transformation, so that a pullback only needs
            # scalar multiplications
            a_, b_, c_, d_ = m
            num, den = d_ * x - b_, a_ - c_ * x
            nums, dens = [x.parent().one()], [x.parent().one()]
            for _ in range(3):
                nums.append(nums[-1] * num)
                dens.append(dens[-1] * den)
            return {n: [nums[k] * dens[n - k] for k in range(n + 1)]
                    for n in (2, 3)}

        def pullback(T, p, n):
            return sum(p[k] * T[n][k] for k in range(n + 1))

        T1 = pullback_table(m1)
        h2, h3 = [pullback(T1, g, 2) for g in (g2, g3)]
        η2, η3 = 1 / h2[2], 1 / h3[2]
        β, ββ = h2[0] * η2, -h2[1] * η2  # β1β2, β1+β2
        γ, γγ = h3[0] * η3, -h3[1] * η3  # γ1γ2, γ1+γ2
        cg = self.lc() * h2[2] * h3[2] * δ ** 4

        sqrtβ = None
        if _4_torsion_point:
            Tu, Tv = _4_torsion_point
            u = pullback(T1, Tu, 2).monic()
            # Since u is 4-torsion and codomain is ramified, deg(u)=2
            v = (pullback(T1, Tv, 3) * δ ** 3) % u
            a0, a1, b0, b1 = u[0], u[1], v[0], v[1]
            num = ((a0 * b1 - a1 * b0) * β * b0
                   + cg * a0 ** 2 * (a0 - β) ** 2)
            den = b0 ** 2 * β + cg * a0 ** 2 * (a0 - β) * (-a1 - ββ)
            sqrtβ = num / den
        if not sqrtβ and β.is_one():
            # e.g. g1, g2 = x^2 - 1, x^2 - A on a type-2 curve
            sqrtβ = min(β, -β)
        if not sqrtβ:
            sqrts = _sqrts(β)
            if not sqrts:
                return self._via_extension(F.extension(2, 'ζ'),
                                           'transform_to_type_1',
                                           (g1, g2, g3), _4_torsion_point)
            sqrtβ = sqrts[0]
        σ = a = ~sqrtβ

        E = cg * sqrtβ ** 5
        A = ββ * a
        B = γγ * a
        C = γ * a ** 2
        codomain = HyperellipticJacobian_g2_generic(
            E * x * (x ** 2 - A * x + 1) * (x ** 2 - B * x + C),
            type_1_inv=(A, B, C, E)
        )

        m, ε = (a * m1[0], a * m1[1], m1[2], m1[3]), (δ * sqrtβ) ** 3
        T = pullback_table(m)

        def φ(P: JacobianPoint):
            Pu, Pv = P.uv()
            w = getattr(P, '_n', 1)
            d = Pu.degree()
            # Split into 3 cases: supported on 0, 1, or 2 affine points
            # Pullback is only needed when there are 2 affine points

            if d == 0:
                # Either zero or supported at only points at infinity
                if self._poly.degree() == 5 or w == 1:
                    # P is zero
                    return codomain()
                # ∞± = (1:±√E:0) ↦ (1:±√E:1) ↦ (σ:±√E:1) = O±
                Q = codomain._curve(σ, self.sqrt_lc())  # O+
                R = codomain._curve(σ, -self.sqrt_lc())  # O-
                # w == 0: [∞- – ∞+] ↦ [O- – O+]
                # w == 2: [∞+ – ∞-] ↦ [O+ – O-]
                return codomain(Q, R) if w == 2 else codomain(R, Q)

            if d == 1:
                a, b = -Pu[0], Pv[0]
                μ = m[2] * a + m[3]  # denominator
                if μ == 0:  # image at infinity
                    Q = codomain._curve(1, 0, 0)
                else:  # affine image
                    δ = ~μ
                    a_, b_ = (m[0] * a + m[1]) * δ, b * δ ** 3
                    Q = codomain._curve(a_, b_)

                if self._poly.degree() == 5:  # Ramified model
                    return codomain(Q)
                else:  # Split model
                    # Subtract the image of the correct point at infinity
                    y = self.sqrt_lc() if w == 0 else -self.sqrt_lc()
                    R = codomain._curve(σ, y)
                    return codomain(Q, R)

            # d == 2, i.e., support on 2 affine points
            u = pullback(T, Pu, 2).monic()
            v = (pullback(T, Pv, 3) * ε) % u
            # if u.degree() == 1:
            #     # P is supported on two points, but one is mapped to ∞ in the
            #     # codomain curve
            #     a = -Pu[1] + m1[3]/m1[2]
            #     b = Pv(a)
            #     Q = codomain._curve(a,b)
            #     return codomain(Q)
            return codomain(u, v)
        ι = self.isomorphism(codomain, φ)
        # (x, y) ↦ ((m0 x + m1)/(m2 x + m3), e y/(m2 x + m3)^3)
        ι._dual_ingredients['mobius'] = (
            m, ε * (m[0] * m[3] - m[1] * m[2]) ** 3)
        return ι

    def isomorphism(
        self,
        codomain: HyperellipticJacobian_g2_generic,
        map: PointMap
    ) -> AbelianSurfaceIsomorphism:
        r"""
        Return the isomorphism from ``self`` to ``codomain`` given by ``map``.

        No check is made that ``map`` is an isomorphism of principally
        polarised abelian surfaces.

        INPUT:

        - ``codomain`` -- a :class:`HyperellipticJacobian_g2_generic`

        - ``map`` -- function from divisor classes of ``self`` to those of
          ``codomain``

        OUTPUT: a :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: ι = J.isomorphism(J, lambda D: -D); ι
            Polarised isomorphism from Jacobian of Hyperelliptic Curve over
            Finite Field in ω of size 6143^2 defined by y^2 = x^5 + 6142*x to
            Jacobian of Hyperelliptic Curve over Finite Field in ω of size
            6143^2
            defined by y^2 = x^5 + 6142*x
            sage: D = J.lift_x(F(2))
            sage: ι(D) == -D
            True

        TESTS::

            sage: ι.degree(), ι.domain() is J
            (1, True)
        """
        return AbelianSurfaceIsomorphism(self, codomain, map)

    def mobius_isomorphism(
        self,
        codomain: HyperellipticJacobian_g2_generic,
        M: tuple[FieldElt, ...],
        e: FieldElt
    ) -> AbelianSurfaceIsomorphism:
        r"""
        Return the isomorphism to ``codomain`` induced by the curve
        isomorphism `(x, y) \mapsto ((ax + b)/(cx + d), ey/(cx + d)^3)`.

        If `f` and `f'` are the polynomials of ``self`` and ``codomain``, this
        needs `f'(ax + b, cx + d) = e^2 f(x)`, where `f'(X, Z)` is the sextic
        form of `f'`; this is not checked. A divisor class with `\deg u = 2`
        whose image also has `\deg u = 2` is mapped by a Möbius
        transformation of its Mumford coordinates, as in
        :meth:`transform_to_type_1`:

        .. MATH::

            u'(X) = \sum_k u_k (dX - b)^k (a - cX)^{2-k}, \quad
            v'(X) = \frac{e}{\det M^3} \sum_k v_k (dX - b)^k (a - cX)^{3-k}
            \bmod u',

        with `u'` made monic. Other divisor classes `D` are mapped as `\iota(D
        + T) - \iota(T)` for a random `T`.

        INPUT:

        - ``codomain`` -- a :class:`HyperellipticJacobian_g2_generic` over
          the base field of ``self``

        - ``M`` -- tuple `(a, b, c, d)` with `ad - bc \neq 0`

        - ``e`` -- nonzero field element

        OUTPUT: a :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: ι = J.mobius_isomorphism(J, (0, 1, 1, 0), ω)
            sage: D = J.lift_xx(F(2), F(3))
            sage: ι(D + D) == ι(D) + ι(D)
            True
            sage: ι(J(x^2 - 1, 0)) == J(x^2 - 1, 0)
            True

        TESTS:

        Divisor classes with `\deg u < 2`, or with an image with `\deg u <
        2`::

            sage: ι(J(x, 0)) == J(x, 0)
            True
            sage: ι(J(x - ω, 0)) == J(x + ω, 0) + J(x, 0)
            True
            sage: E = J.lift_x(F(5)) + J(x, 0)
            sage: ι(E) - ι(J(x, 0)) == ι(J.lift_x(F(5)))
            True
            sage: (ι.dual() * ι)(D) == D
            True
        """
        a, b, c, d = M
        F, _, x = self._Fx
        ε = e / (a * d - b * c) ** 3
        num, den = d * x - b, a - c * x

        def pullback(p, n):
            return sum(p[k] * num ** k * den ** (n - k) for k in range(n + 1))

        def fast(P):
            u, v = P.uv()
            if u.degree() != 2:
                return None
            U = pullback(u, 2)
            if U.degree() != 2:
                return None
            U = U.monic()
            return codomain(U, (pullback(v, 3) * ε) % U)

        shifts = []  # pairs (T, ι(T)) for the generic case

        def ι(P: JacobianPoint) -> JacobianPoint:
            Q = fast(P)
            if Q is not None:
                return Q
            if P == self():
                return codomain()
            for i in range(20):
                if i < len(shifts):
                    T, ιT = shifts[i]
                else:
                    T = self.random_element()
                    ιT = fast(T)
                    if ιT is None:
                        continue
                    shifts.append((T, ιT))
                Q = fast(P + T)
                if Q is not None:
                    return Q - ιT
            raise RuntimeError("no suitable shift found")

        φ = self.isomorphism(codomain, ι)
        φ._dual_ingredients['mobius'] = (tuple(M), e)
        return φ

    def isomorphisms(
        self,
        other: HyperellipticJacobian_g2_generic
    ) -> list[AbelianSurfaceIsomorphism]:
        r"""
        Return the isomorphisms from ``self`` to ``other`` induced by
        isomorphisms of their curves over the base field.

        The curve isomorphisms are `(x, y) \mapsto ((ax + b)/(cx + d), ey/(cx
        + d)^3)` (see :meth:`mobius_isomorphism`). The Möbius transformation
        maps the roots of `f` to those of `f'`, so it is determined by the
        images of three roots; each of the `120` choices is tested, and `e` is
        a square root of `f'(ax + b, cx + d)/f(x)`. Each isomorphism of curves
        appears together with its composite with the hyperelliptic involution,
        which induces `-1`.

        INPUT:

        - ``other`` -- a :class:`HyperellipticJacobian_g2_generic` over the
          base field of ``self``

        OUTPUT: a list of :class:`AbelianSurfaceIsomorphism`, empty if the
        curves are not isomorphic over the base field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic((x^2 - 2) * (x^2 - 3)
            ....:                                      * (x^2 - 5))
            sage: J2 = HyperellipticJacobian_g2_generic((x^2 - 2) * (x^2 - 3)
            ....:                                       * (x^2 - 5) * 4)
            sage: isos = J.isomorphisms(J2); len(isos)
            4
            sage: D = J.lift_xx(F(4), F(6))
            sage: all(ι(D + D) == ι(D) + ι(D) for ι in isos)
            True

        TESTS::

            sage: J3 = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.isomorphisms(J3)
            []
        """
        F, Fx, x = self._Fx
        L = self.splitting_field()
        if other.splitting_field() is not L:
            return []
        f, g = self._poly, other._poly

        def point(r):
            # the root r of f, or ∞ for None, as a vector of P^1(L)
            return vector(L, (1, 0) if r is None else (r, 1))

        rs = [point(r) for r in self.roots()]
        ss = [point(s) for s in other.roots()]

        def frame(p, q, r):
            # the matrix mapping (1:0), (0:1), (1:1) to p, q, r
            A = Matrix(L, [p, q]).transpose()
            λ = A.solve_right(r)
            return Matrix(L, [λ[0] * p, λ[1] * q]).transpose()

        def proportional(p, q):
            return p[0] * q[1] == p[1] * q[0]

        Hr_inv = ~frame(*rs[:3])
        Ms = []
        for i, j, k in permutations(range(6), 3):
            N = frame(ss[i], ss[j], ss[k]) * Hr_inv
            if not all(any(proportional(N * r, s) for s in ss)
                       for r in rs[3:]):
                continue
            # normalise and descend to the base field
            t = next(c for c in N.list() if c)
            try:
                M = tuple(F(c / t) for c in N.list())
            except (TypeError, ValueError):
                continue
            if M not in Ms:
                Ms.append(M)

        isos = []
        for a, b, c, d in Ms:
            h = sum(g[n] * (a * x + b) ** n * (c * x + d) ** (6 - n)
                    for n in range(7))
            e2 = h.leading_coefficient() / f.leading_coefficient()
            if h.degree() != f.degree() or h != e2 * f:
                continue
            isos += [self.mobius_isomorphism(other, (a, b, c, d), e)
                     for e in _sqrts(e2)]
        return isos

    @cached_method
    def invariants(self) -> tuple[FieldElt, ...]:
        r"""
        Return the absolute Igusa invariants of `\mathcal{C}`.

        These are computed with Sage's ``absolute_igusa_invariants_kohel``; two
        genus-2 curves over an algebraically closed field are isomorphic if and
        only if their absolute Igusa invariants agree.

        OUTPUT: a tuple of three elements of the base field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 3*x + 1)
            sage: len(J.invariants())
            3

        TESTS:

        The invariants do not depend on the model::

            sage: f = J.polynomial()
            sage: g = f.reverse()  # the model x -> 1/x
            sage: J2 = HyperellipticJacobian_g2_generic(g)
            sage: J2.invariants() == J.invariants()
            True
        """
        return self._curve.absolute_igusa_invariants_kohel()

    def lift_x(self,
               x0: FieldElt,
               weight: Int = 1) -> JacobianPoint:
        r"""
        Return a divisor class `[P - \infty]` or `[P - \infty_\pm]` with `x(P)
        = x_0`.

        The point `P = (x_0, y_0)` is found with Sage's ``lift_x`` on
        `\mathcal{C}`, which chooses one of the two square roots `\pm y_0`.

        INPUT:

        - ``x0`` -- element of the base field such that `f(x_0)` is a square

        - ``weight`` -- integer (default: ``1``); ignored if `\deg f = 5`. If
          `\deg f = 6`, return `[P - \infty_-]` if ``weight`` is `1`, and `[P -
          \infty_+]` if ``weight`` is `0`

        OUTPUT: a divisor class with `u = x - x_0`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: D = J.lift_x(F(2)); D[0]
            x + 6141
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: D1, D0 = J.lift_x(F(2)), J.lift_x(F(2), 0)
            sage: D1 - D0 == J(1, 0, 2)
            True

        TESTS::

            sage: D1._n, D0._n
            (1, 0)
        """
        a, b, _ = self._curve.lift_x(x0)
        _, _, x = self._Fx
        if self._poly.degree() == 6:
            return self(x - a, b, weight)
        else:
            return self(x - a, b)

    def lift_xx(self,
                x1: FieldElt,
                x2: FieldElt) -> JacobianPoint:
        r"""
        Return a divisor class `[P_1 - P_2]` with `x(P_i) = x_i`.

        The points `P_i = (x_i, y_i)` are found with Sage's ``lift_x`` on
        `\mathcal{C}`, which chooses one of the two square roots `\pm y_i`. If
        `x_1 = x_2`, return zero.

        INPUT:

        - ``x1``, ``x2`` -- elements of the base field such that `f(x_1)` and
          `f(x_2)` are squares

        OUTPUT: a divisor class

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: D = J.lift_xx(F(2), F(3))
            sage: D[0]
            x^2 + 6138*x + 6
            sage: D == J.lift_x(F(2)) - J.lift_x(F(3))
            True

        TESTS::

            sage: J.lift_xx(F(2), F(2))
            (1, 0)
        """
        if x1 == x2:
            return self()
        return self(self._curve.lift_x(x1), self._curve.lift_x(x2))

    @cached_method
    def sqrt_lc(self) -> FieldElt:
        r"""
        Return the smaller square root of the leading coefficient of `f(x)`.

        If `\deg f = 6`, this is `\alpha` with `\infty_+ = (1 : \alpha : 0)`.

        OUTPUT: an element of the base field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(4*x^6 + 1)
            sage: J.sqrt_lc()
            2
            sage: J.sqrt_lc() == J.curve().roots_at_infinity()[0]
            True

        TESTS:

        The leading coefficient must be a square::

            sage: F = GF(7); x = polygen(F)
            sage: HyperellipticJacobian_g2_generic(3*x^6 + 1).sqrt_lc()
            Traceback (most recent call last):
            ...
            ValueError: min() iterable argument is empty
        """
        if self._poly.degree() == 6 and self._curve.is_split():
            # Sorted and cached by ``__init__``: no square root needed
            return self._curve.roots_at_infinity()[0]
        return min(_sqrts(self.lc()))

    @cached_method
    def points_at_infinity(self) -> tuple[ProjectivePoint, ...]:
        r"""
        Return the points at infinity of `\mathcal{C}`.

        If `\deg f = 5`, this is `(\infty,)` with `\infty = (1 : 0 : 0)`. If
        `\deg f = 6` and the leading coefficient is a square, this is
        `(\infty_+, \infty_-)` with `\infty_\pm = (1 : \pm\alpha : 0)` and
        `\alpha` as in :meth:`sqrt_lc`.

        OUTPUT: a tuple of one or two points of `\mathcal{C}`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.points_at_infinity()
            ((1 : 0 : 0),)
            sage: J = HyperellipticJacobian_g2_generic(4*x^6 + 1)
            sage: J.points_at_infinity()
            ((1 : 2 : 0), (1 : 6141 : 0))

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic(4*x^6 + 1)
            sage: Ip, Im = J.points_at_infinity()
            sage: J(Ip, Im) == J(1, 0, 2)
            True
        """
        if self._poly.degree() == 5:
            return (self._curve(1, 0, 0),)
        else:
            α = self.sqrt_lc()
            return (self._curve(1, α, 0), self._curve(1, -α, 0))

    def _quadratic_splitting(
        self,
        kernel: Kernel22 = ()
    ) -> QuadraticSplitting:
        r"""
        Return the quadratic splitting of the `(2,2)`-subgroup ``kernel``.

        This is used by :meth:`isogeny22`, :meth:`split22` and
        :meth:`transform_to_type_1`.

        INPUT:

        - ``kernel`` -- (default: ``()``) a `(2,2)`-subgroup, in any of the
          forms accepted by :meth:`isogeny22`

        OUTPUT: a triple `(g_1, g_2, g_3)` of monic polynomials of degree at
        most `2` whose product is `f(x)` up to a constant. They are defined
        over the field of definition of ``kernel``, which may be an extension
        of the base field. If ``kernel`` is ``()``, this is the first entry of
        :meth:`quadratic_splittings`.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J._quadratic_splitting((x, x^2 - 1))
            (x, x^2 + 6142, x^2 + 1)
            sage: J._quadratic_splitting((J(x, 0), J(x^2 - 1, 0)))
            (x, x^2 + 6142, x^2 + 1)

        TESTS::

            sage: J._quadratic_splitting() == J.quadratic_splittings()[0]
            True
            sage: J._quadratic_splitting((2*x, x^2 - 1, x^2 + 1))
            (x, x^2 + 6142, x^2 + 1)
        """
        if len(kernel) == 0:
            return self.quadratic_splittings()[0]
        gs = [g if isinstance(g, Polynomial) else g[0] for g in kernel]
        R = get_coercion_model().common_parent(*gs)
        gs = [R(g).monic() for g in gs]
        if len(gs) == 2:
            g1, g2 = gs
            gs.append((R(self._poly) // (g1 * g2)).monic())
        return tuple(gs)

    @staticmethod
    def _is_split_kernel(gs: QuadraticSplitting) -> bool:
        r"""
        Return whether the quadratic splitting ``gs`` is the kernel of a
        splitting isogeny.

        The `(2,2)`-isogeny with kernel `(g_1, g_2, g_3)` has a product of
        elliptic curves as codomain if and only if the `3 \times 3` matrix of
        coefficients of the `g_i` is singular.

        This is used by :meth:`isogeny22`.

        INPUT:

        - ``gs`` -- triple of polynomials of degree at most `2`

        OUTPUT: boolean

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic
            sage: J._is_split_kernel((x, x^2 - 3*x + 1, x^2 - 5*x + 1))
            True
            sage: J._is_split_kernel((x, x^2 - 3*x + 1, x^2 - 5*x + 2))
            False

        TESTS::

            sage: J._is_split_kernel((x^2 - 1, x^2 - 2, x^2 - 3))
            True
        """
        return not Matrix([g.padded_list(3) for g in gs]).det()

    def _type_1_splitting(self) -> QuadraticSplitting:
        r"""
        Return the quadratic splitting of the standard kernel of a type-1
        curve.

        If ``self`` has type-1 invariants `(A, B, C, E)`, this is `(x, x^2 - Ax
        + 1, x^2 - Bx + C)`.

        This is used by :meth:`isogeny22` and :meth:`split22`.

        OUTPUT: a triple of polynomials

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = F(3), F(5), F(7), F(1)
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(A, B, C, E))
            sage: J._type_1_splitting()
            (x, x^2 + 6140*x + 1, x^2 + 6138*x + 7)

        TESTS::

            sage: prod(J._type_1_splitting()) * E == f
            True
        """
        A, B, C, _ = self.type_1_inv
        _, _, x = self._Fx
        return (x, x ** 2 - A * x + 1, x ** 2 - B * x + C)

    def _is_type_1_kernel(self, kernel: Kernel22) -> bool:
        r"""
        Return whether ``kernel`` is the standard kernel of a type-1 curve.

        The standard kernel is `\langle [x], [x^2 - Ax + 1] \rangle`. The empty
        kernel ``()`` counts as the standard kernel. Return ``False`` if
        ``self`` has no type-1 invariants.

        This is used by :meth:`isogeny22` and :meth:`split22`.

        INPUT:

        - ``kernel`` -- a `(2,2)`-subgroup, in any of the forms accepted by
          :meth:`isogeny22`

        OUTPUT: boolean

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = F(3), F(5), F(7), F(1)
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(A, B, C, E))
            sage: J._is_type_1_kernel(())
            True
            sage: J._is_type_1_kernel((x^2 - B*x + C, x))
            True
            sage: J._is_type_1_kernel(J.quadratic_splittings()[1])
            False

        TESTS::

            sage: HyperellipticJacobian_g2_generic(f)._is_type_1_kernel(())
            False
        """
        if self.type_1_inv is None:
            return False
        if len(kernel) == 0:
            return True
        return set(self._quadratic_splitting(kernel)) == set(
            self._type_1_splitting())

    def _type_2_roots(
        self, g: Polynomial
    ) -> tuple[FieldElt, FieldElt] | None:
        r"""
        Return the roots of the monic quadratic ``g``, read off the type-2
        invariants of ``self``.

        If ``self`` is given by the type-2 equation `y^2 = (x^2 - 1)(x^2 -
        A)(Ex^2 - Bx + C)` of [Kun2024]_, the roots of `x^2 - 1` are `\pm 1`
        and those of `x^2 - A` are `\pm\sqrt{A}`. A factor `(x \mp 1)(x -
        r)` has the roots `\pm 1` and `\pm g(0)`, with no square root. By
        [Kun2024]_, Lemma 17, every step of a `(2^n, 2^n)`-isogeny after a
        Richelot isogeny has such a factor in its kernel, since the kernel
        meets the dual kernel `\langle [x^2 - 1], [x^2 - A] \rangle`
        trivially.

        This is used by :meth:`isogeny22` and :meth:`transform_to_type_1`.

        INPUT:

        - ``g`` -- monic polynomial

        OUTPUT: the pair of roots of ``g`` in increasing order, or ``None`` if
        ``self`` has no type-2 invariants, if ``g`` is neither of these
        factors, or if `A` is not a square

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = F(4), F(5), F(7), F(1)
            sage: f = (x^2 - 1) * (x^2 - A) * (E*x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_2_inv=(A, B, C, E))
            sage: J._type_2_roots(x^2 - 1)
            (1, 6142)
            sage: J._type_2_roots(x^2 - 4)
            (2, 6141)
            sage: J._type_2_roots(x^2 - 5*x + 7) is None
            True
            sage: J._type_2_roots((x + 1) * (x - 3))
            (3, 6142)

        TESTS::

            sage: J2 = HyperellipticJacobian_g2_generic(f)
            sage: J2._type_2_roots(x^2 - 1) is None
            True
            sage: J._type_2_roots(x - 1) is None
            True
        """
        if self.type_2_inv is None or g.degree() != 2:
            return None
        A = self.type_2_inv[0]
        one = g.base_ring().one()
        for r in (one, -one):
            if not g(r):
                return tuple(sorted((r, g[0] / r)))
        if not g[1] and g[0] == -A and _sqrts(A):
            return _sqrts(A)
        return None

    def base_change_point(
        self,
        P: JacobianPoint | MumfordPair
    ) -> JacobianPoint:
        r"""
        Return the divisor class ``P``, defined over a subfield, as a divisor
        class of ``self``.

        This also descends a divisor class over an extension whose Mumford
        polynomials have coefficients in the base field of ``self``; it is used
        this way by the duals of isogenies computed over an extension.

        On a split degree-6 model, the weight of ``P`` is adjusted when
        `\infty_+` of the model of ``P`` is `\infty_-` of ``self``, which can
        happen because the order of `\pm\alpha` depends on the field. Divisor
        classes from an inert model, which have no points at infinity over
        their field, are given the weight `(2 - \deg u)/2`.

        INPUT:

        - ``P`` -- divisor class, or pair `(u, v)` of Mumford polynomials,
          defined over a subfield of the base field of ``self``

        OUTPUT: a divisor class of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: K = F.extension(2, 'ζ')
            sage: JK = J.change_ring(K)
            sage: P = JK.base_change_point(J(x^2 - 1, 0))
            sage: P.parent() is JK.point_homset()
            True
            sage: J.base_change_point(P) == J(x^2 - 1, 0)
            True

        The weight is adjusted when `\infty_+` of the subfield model is
        `\infty_-` of ``self``::

            sage: J = HyperellipticJacobian_g2_generic(5*x^6 + x + 1)
            sage: JK = J.change_ring(K)
            sage: a, aK = (H.curve().roots_at_infinity()[0] for H in (J, JK))
            sage: K(a) == aK
            False
            sage: JK.base_change_point(J(1, 0, 2)) == JK(1, 0, 0)
            True

        TESTS:

        From an inert model to a split one::

            sage: J = HyperellipticJacobian_g2_generic((ω + 2)*x^6 + x + 1)
            sage: J.curve().is_split()
            False
            sage: JK = J.change_ring(K)
            sage: JK.base_change_point(J()) == JK()
            True
        """
        _, R, _ = self._Fx
        u, v = P.uv() if hasattr(P, 'uv') else P
        u, v = R(u), R(v)
        if self._poly.degree() == 6 and self._curve.is_split():
            n = getattr(P, '_n', None)
            src = (P.parent().curve().roots_at_infinity()
                   if hasattr(P, 'parent') else ())
            if n is None or len(src) != 2:
                # P comes from an inert model, where only the
                # weight (2 - deg u) / 2 occurs
                n = (2 - u.degree()) // 2
            # Both models cache their sorted ±α, so compare directly
            elif self._curve.roots_at_infinity()[0] != src[0]:
                # The order of ±α depends on the field: ∞+ of the subfield
                # model may be ∞- here, and the weight counts ∞+
                n = 2 - u.degree() - n
            return self(u, v, n)
        return self(u, v)

    def _coerce_arg(self, arg: Any) -> Any:
        r"""
        Return ``arg``, defined over a subfield, over the base field of
        ``self``.

        This is used to pass the arguments of a method to its base change in
        :meth:`_via_extension`.

        This is used by :meth:`isogeny22`, :meth:`split22`,
        :meth:`transform_to_type_1` and :meth:`EllipticProduct.isogeny22`,
        through ``_via_extension``.

        INPUT:

        - ``arg`` -- ``None``, an integer, a polynomial, a divisor class, a
          field element, or a tuple or list of these

        OUTPUT: the same data over the base field of ``self``; tuples and lists
        are returned as tuples

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: JK = J.change_ring(F.extension(2, 'ζ'))
            sage: g, D, c = JK._coerce_arg((x^2 - 1, J(x, 0), ω))
            sage: g.base_ring() is c.parent() is JK.base_ring()
            True
            sage: D.parent() is JK.point_homset()
            True

        TESTS::

            sage: JK._coerce_arg(None) is None, JK._coerce_arg(2)
            (True, 2)
        """
        if arg is None or isinstance(arg, (int, Integer)):
            return arg
        if isinstance(arg, Polynomial):
            return self._Fx[1](arg)
        if hasattr(arg, 'uv'):
            return self.base_change_point(arg)
        if isinstance(arg, (tuple, list)):
            return tuple(self._coerce_arg(a) for a in arg)
        return self.base_ring()(arg)

    def _via_extension(self, K: FiniteField, method: str,
                       *args: Any) -> AbelianSurfaceHom:
        r"""
        Return ``method`` computed on the base change of ``self`` to `K`.

        The result is precomposed with the base change map from ``self``, so
        that it accepts divisor classes of ``self``.

        This is used by :meth:`isogeny22`, :meth:`split22` and
        :meth:`transform_to_type_1`, when the kernel is not rational.

        INPUT:

        - ``K`` -- finite field extending the base field

        - ``method`` -- string; the name of a method of
          :class:`HyperellipticJacobian_g2_generic` returning an isogeny or an
          isomorphism

        - ``*args`` -- the arguments of ``method``, over the base field or `K`;
          they are coerced to `K`

        OUTPUT: a :class:`AbelianSurfaceHom` with domain ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: K = F.extension(2, 'ζ')
            sage: φ = J._via_extension(K, 'isogeny22', (x, x^2 - 1))
            sage: φ.domain() is J, φ.codomain().base_ring() is K
            (True, True)
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ(2 * D) == 2 * φ(D)
            True

        TESTS::

            sage: φ(J(x, 0)) == φ.codomain()()
            True
        """
        JK = self.change_ring(K)
        φ = getattr(JK, method)(*JK._coerce_arg(args))
        ι = self.isomorphism(JK, JK.base_change_point)
        ι._dual_ingredients['base_change'] = True
        return ι.post_compose(φ, φ._kernel_gens)

    _ISOGENY_STEPS = {'richelot': '_richelot_step',
                      'splitting': '_splitting_step'}

    @staticmethod
    def _weil_pairing_2(G: JacobianPoint,
                        H: JacobianPoint) -> int:
        r"""
        Return the `2`-Weil pairing `e_2(G, H) = \pm 1` of two divisor
        classes of order dividing `2`.

        A point of order `2` is `[\sum_{i \in S} W_i - \frac{|S|}{2}
        D_\infty]` for a set `S` of Weierstrass points of even size (with the
        point at infinity on a model of degree `5`), determined up to
        complement, and `e_2(G, H) = (-1)^{|S \cap T|}`. In Mumford form
        `(u, 0)` the finite part of `S` is the set of roots of `u`, and `S`
        contains the point at infinity if and only if `\deg u` is odd. So
        `|S \cap T| = \deg\gcd(u_G, u_H)`, plus `1` if both degrees are odd;
        no roots are computed.

        This is used by :meth:`AbelianSurface.is_isotropic` and
        :meth:`AbelianSurface.isogeny`.

        INPUT:

        - ``G``, ``H`` -- divisor classes of order dividing `2`

        OUTPUT: ``1`` or ``-1``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J._weil_pairing_2(J(x, 0), J(x^2 - 1, 0))
            1
            sage: J._weil_pairing_2(J(x, 0), J(x - 1, 0))
            -1
            sage: J._weil_pairing_2(J(x^2 + 1, 0), J(x^2 - x, 0))
            1

        TESTS::

            sage: J._weil_pairing_2(J(), J(x, 0))
            1
        """
        u, w = G[0], H[0]
        k = gcd(u, w).degree() + (u.degree() % 2) * (w.degree() % 2)
        return 1 if k % 2 == 0 else -1

    def _richelot_step(self, kernel_gens: KernelGens) -> AbelianSurfaceHom:
        r"""
        Return the `(2,2)`-isogeny with kernel ``kernel_gens``, checking that
        its codomain is a Jacobian.

        This is used by :meth:`AbelianSurface.isogeny` with
        ``algorithm='richelot'``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J._richelot_step((J(x, 0), J(x^2 - 1, 0))).codomain()
            Jacobian of Hyperelliptic Curve ...

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic(
            ....:     (x^2 - 2) * (x^2 - 3) * (x^2 - 5))
            sage: J._richelot_step((J(x^2 - 2, 0), J(x^2 - 3, 0)))
            Traceback (most recent call last):
            ...
            ValueError: the codomain is a product; use algorithm='splitting'
        """
        if self._is_split_kernel(self._quadratic_splitting(kernel_gens)):
            raise ValueError("the codomain is a product; use "
                             "algorithm='splitting'")
        return self.isogeny22(kernel_gens)

    def _splitting_step(self, kernel_gens: KernelGens) -> AbelianSurfaceHom:
        r"""
        Return the `(2,2)`-isogeny with kernel ``kernel_gens``, checking that
        its codomain is a product of elliptic curves.

        This is used by :meth:`AbelianSurface.isogeny` with
        ``algorithm='splitting'``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     (x^2 - 2) * (x^2 - 3) * (x^2 - 5))
            sage: φ = J._splitting_step((J(x^2 - 2, 0), J(x^2 - 3, 0)))
            sage: isinstance(φ.codomain(), EllipticProduct)
            True

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J._splitting_step((J(x, 0), J(x^2 - 1, 0)))
            Traceback (most recent call last):
            ...
            ValueError: the codomain is not a product; use algorithm='richelot'
        """
        if not self._is_split_kernel(self._quadratic_splitting(kernel_gens)):
            raise ValueError("the codomain is not a product; use "
                             "algorithm='richelot'")
        return self.isogeny22(kernel_gens)

    def isogeny22(
        self,
        kernel_gens: Kernel22 = (),
        _4_torsion_point: (JacobianPoint | MumfordPair | None) = None,
        _halves: tuple[JacobianPoint, JacobianPoint] | None = None
    ) -> AbelianSurfaceHom:
        r"""
        Return the `(2,2)`-isogeny from ``self`` with kernel ``kernel_gens``.

        Depending on the kernel, this is

        - :meth:`split22`, if the codomain is a product of elliptic curves;
        - :meth:`richelot22`, if ``self`` has type-1 invariants and the kernel
          is its standard kernel;
        - otherwise, :meth:`transform_to_type_1` followed by
          :meth:`richelot22`. On a type-2 curve, the kernel is reordered so
          that :meth:`transform_to_type_1` can read the roots of `g_1` off the
          invariants.

        The kernel need not be rational. If its quadratic splitting is only
        defined over an extension `K` of the base field, or if a square root
        needed on the way does not exist, the isogeny is computed over an
        extension. Its domain is still ``self``: divisor classes of ``self``
        are base changed automatically.

        INPUT:

        - ``kernel_gens`` -- (default: ``()``) a `(2,2)`-subgroup of ``self``,
          given by one of

          - ``()``, the standard kernel if ``self`` has type-1 invariants, and
            the first entry of :meth:`quadratic_splittings` otherwise;
          - a quadratic splitting `(g_1, g_2, g_3)` as in
            :meth:`quadratic_splittings`, or two of its polynomials;
          - two or three divisor classes `[g_1] = (g_1, 0)`, `[g_2]`, `[g_3]`,
            as in :meth:`max_iso_22_subgroup_gens`

        - ``_4_torsion_point`` -- divisor class or pair of polynomials
          (default: ``None``); a point `T` with `2T = [g_1]`, which saves a
          square root in :meth:`transform_to_type_1`

        - ``_halves`` -- pair of divisor classes `(H_1, H_2)` (default:
          ``None``) with `2H_i` equal to the two divisor classes of
          ``kernel_gens``; then `g_1` is chosen among the three kernel
          elements so that its roots are read off the type-2 invariants
          and `T` is the matching one of `H_1`, `H_2`, `H_1 + H_2`. On a
          type-2 curve this needs no square root at all (see
          :meth:`_type_2_roots`).

        OUTPUT: a :class:`AbelianSurfaceHom` of reduced degree `2`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: φ = J.isogeny22((x, x^2 - 1)); φ
            (2,2)-isogeny from Jacobian of Hyperelliptic Curve over Finite
            Field
            in ω of size 6143^2 defined by y^2 = x^5 + 6142*x to Jacobian of
            Hyperelliptic Curve over Finite Field in ω of size 6143^2 defined
            by
            y^2 = ...
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ(2 * D) == 2 * φ(D)
            True

        A kernel which is not rational::

            sage: g1, g2 = x^2 - ω - 2, (x - 1) * (x - 4)
            sage: f = g1 * g2 * (x - 2) * (x - 3)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: g1.is_irreducible()
            True
            sage: φ = J.isogeny22((g1, g2))
            sage: φ.codomain().base_ring().degree()
            4
            sage: xs = (F(t) for t in range(5, 99) if f(t).is_square())
            sage: D = J.lift_xx(next(xs), next(xs))
            sage: φ(2 * D) == 2 * φ(D)
            True

        A splitting isogeny::

            sage: f = (x^2 - 2) * (x^2 - 3) * (x^2 - 5)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: J.isogeny22((x^2 - 2, x^2 - 3)).codomain()
            The Cartesian product of (Elliptic Curve defined by ...)

        TESTS:

        The kernel is mapped to zero::

            sage: J = HyperellipticJacobian_g2_generic(x^6 + 2*x^5 + 3*x + 7)
            sage: for G in J.max_iso_22_subgroup_gens()[:3]:
            ....:     φ = J.isogeny22(G)
            ....:     assert all(φ(P) == φ.codomain()() for P in G)
        """
        if self._is_type_1_kernel(kernel_gens):
            if self.type_1_inv[2] == 1:
                return self.split22()
            return self.richelot22()
        gs = self._quadratic_splitting(kernel_gens)
        K = gs[0].base_ring()
        if K != self.base_ring():
            return self._via_extension(K, 'isogeny22', gs, _4_torsion_point)
        if self._is_split_kernel(gs):
            return self.split22(gs)
        halves = {}
        if _4_torsion_point is None and _halves is not None:
            K1, K2 = kernel_gens[:2]
            H1, H2 = _halves
            halves = {K.uv()[0]: H.uv() for K, H in
                      ((K1, H1), (K2, H2), (K1 + K2, H1 + H2))}
        if _4_torsion_point is None and self.type_2_inv is not None:
            # order the splitting so that the roots of g1 are read off the
            # type-2 invariants, with a known half if possible, else as
            # (x^2 - 1, x^2 - A, *), so that β1β2 = 1 if both are in it
            gs = tuple(sorted(gs, key=lambda g: (
                self._type_2_roots(g) is None, g not in halves,
                g[0] != -1)))
        if _4_torsion_point is None and gs[0] in halves:
            _4_torsion_point = halves[gs[0]]
        γ = self.transform_to_type_1(gs, _4_torsion_point)
        φ = γ.codomain().richelot22()
        return γ.post_compose(φ, (self(gs[0], 0), self(gs[1], 0)))

    def richelot22(self) -> AbelianSurfaceIsogeny22:
        r"""
        Return the Richelot isogeny with the standard kernel of a type-1 curve.

        ``self`` must have type-1 invariants `(A, B, C, E)` with `C \neq 1`,
        i.e., `\mathcal{C}: y^2 = Ex(x^2 - Ax + 1)(x^2 - Bx + C)`. The kernel
        is `\langle [x], [x^2 - Ax + 1] \rangle`, and the codomain is the
        Jacobian of the type-2 curve

        .. MATH::

            y^2 = (x^2 - 1)(x^2 - A')(E'x^2 - B'x + C'),

        with `(A', B', C', E')` as in [Kun2024]_, Proposition 10. Divisor
        classes are mapped with the explicit formulae of [Kun2024]_: Theorem 15
        in general, and the propositions of Section 4 in the special cases
        listed in its Table 1. This includes a case not covered in [Kun2024]_:
        inputs satisfying the conditions of Theorem 15 whose image has support
        at infinity, which are detected by `b_3'^2 = E' b_\mathrm{den}^2` and
        mapped in closed form.

        The `y`-coordinate in [Kun2024]_, Proposition 27, has the opposite sign
        of the one used here; the one used here agrees with the verification
        code in Appendix B of [Kun2024]_.

        OUTPUT: a :class:`RichelotIsogeny22` whose codomain has type-2
        invariants

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = F(3), F(5), F(7), F(1)
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(A, B, C, E))
            sage: φ = J.richelot22()
            sage: φ.codomain().type_2_inv
            (7, 2, 4098, 2048)
            sage: φ(J(x, 0)) == φ.codomain()()
            True
            sage: D = J.lift_xx(F(2), F(4))
            sage: φ(3 * D) == 3 * φ(D)
            True

        An input in the general case of [Kun2024]_, Theorem 15, whose image has
        support at infinity::

            sage: F.<ω> = GF((19, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, C, E = 12*ω + 8, 2*ω + 11, F(18), 6*ω + 4
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + C)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(A, B, C, E))
            sage: D = J(x^2 + (7*ω + 1)*x + 7*ω + 2, (3*ω + 1)*x + 17*ω + 13)
            sage: J.richelot22()(D)
            (x + 6*ω + 15, 12*ω + 8 : 0)

        TESTS::

            sage: f = x * (x^2 - 3*x + 1) * (x^2 - 5*x + 1)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(3, 5, 1, 1))
            sage: J.richelot22()
            Traceback (most recent call last):
            ...
            ValueError: the kernel splits (C = 1); use split22()
            sage: HyperellipticJacobian_g2_generic(f).richelot22()
            Traceback (most recent call last):
            ...
            ValueError: self must be given by a type-1 equation
        """
        F, Fx, x = self._Fx
        if self.type_1_inv is None:
            raise ValueError("self must be given by a type-1 equation")
        A, B, C, E = self.type_1_inv
        if C == 1:
            raise ValueError("the kernel splits (C = 1); use split22()")
        δ = 1 / (E * (1 - C))
        Aʼ, Bʼ, Cʼ, Eʼ = C, 2 / E, (B - A * C) * δ, (A - B) * δ
        type_2_inv = Aʼ, Bʼ, Cʼ, Eʼ
        f = (x ** 2 - 1) * (x ** 2 - Aʼ) * (Eʼ * x ** 2 - Bʼ * x + Cʼ)
        codomain = HyperellipticJacobian_g2_generic(
            f, type_2_inv=type_2_inv
        )

        def φ(P: JacobianPoint | MumfordPair) \
                -> JacobianPoint:
            a, b = P
            a0, a1, a2, b0, b1 = a[0], a[1], a[2], b[0], b[1]
            if a2 == 0:
                # degree ≤1
                if a1 == 0:
                    # degree 0
                    return codomain()
                elif b0 == 0:
                    # Weierstrass point; Proposition 12
                    if a0 == 0:
                        return codomain()
                    if a0 ** 2 + A * a0 + 1 == 0:
                        return codomain(x ** 2 - 1, 0)
                    if a0 ** 2 + B * a0 + C == 0:
                        return codomain(x ** 2 - Aʼ, 0)
                    raise ValueError(
                        "The Mumford divisors of P are invalid.")
                elif a0 ** 2 + B * a0 + 1 == 0:
                    # Point at infinity; Proposition 21
                    v2 = (B - A) * a0 / b0
                    inv2 = ~F(2)
                    ap = x - B * inv2
                    bp = (v2 * (B ** 2 - 4 * C) * (B + 2 * a0) *
                          inv2 ** 3)
                    # v2 = ±α of the codomain, whose ±α are precomputed
                    α_plus = codomain.curve().roots_at_infinity()[0]
                    n = 1 if v2 == α_plus else 0
                    JP = codomain(ap, bp, n)  # This is DP – D∞
                    JQ = codomain(x ** 2 - C, 0)  # This is DQ – D∞
                    return JP + JQ
                else:
                    # Non-Weierstrass point; Proposition 14
                    u = -a0
                    u2 = u ** 2
                    u3 = u2 * u
                    Bu = B * u
                    δ = 1 / (u2 - Bu + 1)
                    ap1 = 2 * (C - 1) * u * δ
                    ap0 = (-C * u2 + Bu - C) * δ
                    k = u * (1 - C) * (u2 - A * u + 1) * δ * δ / b0
                    bp1 = k * (
                        2 * u3 - B * u2 + (-B ** 2 + 4 * C - 2) * u + B
                    )
                    bp0 = -k * (
                        B * u3 + (-B ** 2 + 2 * C) * u2 - Bu + 2 * C
                    )
                    JP = codomain(x ** 2 + ap1 * x + ap0,
                                  bp1 * x + bp0)  # This is DP – D∞
                    JQ = codomain(x ** 2 - Aʼ, 0)  # This is DQ – D∞
                    return JP + JQ
            else:
                # degree 2
                if b == 0:
                    # 2 Weierstrass points; Extension of Proposition 12
                    if (a1, a0) in [
                            (-A, 1), (-B, C)]:  # Kernel element
                        return codomain()
                    if a1 ** 2 - 4 * a0 == 0:  # 2 identical points
                        return codomain()
                    resα = (a0 * A ** 2 + (a0 + 1) * a1 * A
                            + (a0 - 1) ** 2 + a1 ** 2)
                    resβ = (a0 * B ** 2 + (a0 + C) * a1 * B
                            + (a0 - C) ** 2 + C * a1 ** 2)
                    JP = (codomain(x ** 2 - 1, 0) if resα == 0
                          else codomain())
                    JQ = (codomain(x ** 2 - Aʼ, 0) if resβ == 0
                          else codomain())
                    return JP + JQ
                # Point at infinity
                elif (a0 * B ** 2 + (a0 + 1) * a1 * B + (a0 - 1) ** 2
                      + a1 ** 2 == 0):
                    if (a1, a0) == (-B, 1):
                        # Proposition 24; v below is ±α of the codomain,
                        # whose ±α are precomputed
                        α_plus = codomain.curve().roots_at_infinity()[0]
                        if B == 2:
                            v = (A - 2) / b0
                            n = 0 if v == α_plus else 1
                            return 2 * codomain(x - 1, 0, n)
                        elif B == -2:
                            v = (A - 2) / b0
                            n = 1 if v == α_plus else 0
                            return 2 * codomain(x + 1, 0, n)
                        elif b0 == 0:
                            v = (A - B) * b1
                            return codomain(1, 0, 2 if v == α_plus else 0)
                        else:
                            inv2 = ~F(2)
                            ap = (x - B * inv2) ** 2
                            bp = (4 * C - B ** 2) * (B - A) * inv2 ** 2
                            return codomain(ap, bp / b0)
                    else:
                        # Proposition 23
                        s = -gcd(a, x ** 2 - B * x + 1)[0]
                        t = b1 * s + b0
                        inv2 = ~F(2)
                        ap = x - B * inv2
                        v2 = (A - B) * s / t
                        bp = ((B ** 2 - 4 * C) * (B - 2 * s) * v2
                              * inv2 ** 3)
                        # v2 = ±α of the codomain, whose ±α are precomputed
                        α_plus = codomain.curve().roots_at_infinity()[0]
                        n = 1 if v2 == α_plus else 0
                        JQ = codomain(ap, bp, n)

                        u = a0 / s
                        if u == s:
                            JP = JQ
                        elif self._poly(u) == 0:
                            r = -b0 / b1
                            ap = (x ** 2 - Aʼ
                                  if r == 0
                                  else x ** 2 - Bʼ / Eʼ * x + Cʼ / Eʼ
                                  if r ** 2 - A * r + 1 == 0
                                  else 1)
                            # ap = 1 is zero; codomain(1, 0) would have
                            # the default weight 2, i.e. [∞+ – ∞-]
                            JP = codomain(ap, 0) if ap != 1 else codomain()
                        else:
                            u2 = u ** 2
                            u3 = u2 * u
                            Bu = B * u
                            δ = 1 / (u2 - Bu + 1)
                            ap1 = 2 * (C - 1) * u * δ
                            ap0 = (-C * u2 + Bu - C) * δ
                            k = u * (1 - C) * (u2 - A *
                                               u + 1) * δ * δ / b(u)
                            bp1 = k * (2 * u3 - B * u2 +
                                       (-B ** 2 + 4 * C - 2) * u + B)
                            bp0 = (B * u3 + (-B ** 2 + 2 * C) * u2
                                   - Bu + 2 * C) * -k
                            JP = codomain(x ** 2 + ap1 * x + ap0,
                                          bp1 * x + bp0)  # DP – D∞
                        return JP + JQ
                elif -b1 * (a1 * b0 - a0 * b1) + b0 ** 2 == 0:
                    # 1 Weierstrass and 1 non-Weierstrass point;
                    # Corollary 19
                    r = -b0 / b1
                    u = -a1 - r  # modified from the paper
                    v = b(u)  # modified from the paper
                    u2 = u ** 2
                    u3 = u2 * u
                    Bu = B * u
                    δ = 1 / (u2 - Bu + 1)
                    ap1 = 2 * (C - 1) * u * δ
                    ap0 = (-C * u2 + Bu - C) * δ
                    k = u * (1 - C) * (u2 - A * u + 1) * δ * δ / v
                    bp1 = k * (2 * u3 - B * u2 +
                               (-B ** 2 + 4 * C - 2) * u + B)
                    bp0 = -k * (B * u3 + (-B ** 2 + 2 * C)
                                * u2 - Bu + 2 * C)
                    aq = (x ** 2 - Aʼ
                          if r == 0
                          else x ** 2 - Bʼ / Eʼ * x + Cʼ / Eʼ
                          if r ** 2 - A * r + 1 == 0
                          else 1)
                    JP = codomain(x ** 2 + ap1 * x + ap0,
                                  bp1 * x + bp0)  # DP – D∞
                    JQ = codomain(aq, 0) if aq != 1 else codomain()
                    return JP + JQ
                elif 4 * a0 == a1 ** 2:
                    # Shared support; Proposition 26
                    inv2 = ~F(2)
                    u = -a1 * inv2
                    u2 = u ** 2
                    u3 = u2 * u
                    Bu = B * u
                    δ = 1 / (u2 - Bu + 1)
                    ap1 = 2 * (C - 1) * u * δ
                    ap0 = (-C * u2 + Bu - C) * δ
                    k = u * (1 - C) * (u2 - A * u + 1) * δ * δ / b(u)
                    bp1 = k * (
                        2 * u3 - B * u2 + (-B ** 2 + 4 * C - 2) * u + B
                    )
                    bp0 = -k * (
                        B * u3 + (-B ** 2 + 2 * C) * u2 - Bu + 2 * C
                    )
                    return codomain(x ** 2 + ap1 * x + ap0,
                                    bp1 * x + bp0) * 2  # [2P – 2D∞]
                elif a0 == 1:
                    # Shared support; Proposition 27
                    assert a1 not in [2, -A, -B]
                    α = b1 - a1 * b0
                    β = a1 + B
                    γ = 2 * b0 * (C - 1)
                    d0 = (B * α + 2 * b0 * C) * β - B * γ
                    δ1 = 1 / ((2 * α + b0 * B) * β - 2 * γ)
                    # The statement of [Kun2024], Prop. 27, has
                    # (B^2-4C)(C-1); its verification code in Appendix B
                    # (and our tests) give the opposite sign
                    y = (B ** 2 - 4 * C) * (1 - C) * (a1 + A) * δ1
                    # [2P – D∞] with P = (xP, y): u = (x - xP)^2 and v the
                    # tangent line at P
                    xP = d0 * δ1
                    if not y:
                        return codomain()
                    fʼ = codomain.polynomial().derivative()
                    return codomain((x - xP) ** 2,
                                    y + fʼ(xP) / (2 * y) * (x - xP))
                else:
                    # 2 non-Weierstrass points; Theorem 15
                    μ = a1 * b0 - a0 * b1
                    t1 = (a0 - 1) ** 2 + a1 ** 2
                    t2 = (a0 + 1) * a1
                    # a0ʼ = C * (C * t1 + B * t2) + B ** 2 * a0
                    a1ʼ = (C - 1) * (2 * C * t2 + 4 * B * a0)
                    a2ʼ = (-2 * C * t1 - B * (C + 1) * t2
                           + 2 * (2 * (C - 1) ** 2 - B ** 2) * a0)
                    a3ʼ = 2 * (1 - C) * (t2 + 2 * B * a0)
                    a4ʼ = t1 + B * (t2 + B * a0)
                    b0ʼ = (μ * (C * (t1 + A * a1) + B * a0 * (a1 + A))
                           + a0 * b0 * (a0 - 1) * (A * C - B))
                    b1ʼ = (a0 * (2 * (C - 1) * (a1 * μ - a0 * b0)
                                 + ((C - 2) * A + B) * μ
                                 + (A * B - 2) * b0 + B * b1)
                           + C * (A * ((t2 - a1) * b0 + μ)
                                  + b0 * (t1 + 2 * a0)))
                    b2ʼ = (-μ * (t1 + B * (t2 - a1)
                                 + A * (B * a0 + a1))
                           + a0 * ((B - A) * (a0 - 1) * b0
                                   + 2 * (C - 1) * (b0 * A + b1 + μ)))
                    b3ʼ = (((A * a0 + t2) * B + t1) * -b0
                           + (B - A) * (μ + a0 ** 2 * b1))
                    bden = (1 - a0) * (b0 ** 2 - b1 * μ)
                    if b3ʼ ** 2 == Eʼ * bden ** 2:
                        # The image has support at infinity: bʼ has leading
                        # coefficient ℓ = ±√Eʼ, so the x^6 coefficient of
                        # f' - bʼ^2 cancels and its reduction by aʼ has
                        # degree < 2. Only possible on split codomains.
                        ib = ~bden
                        ib2 = ib * ib
                        # ±α are precomputed (and sorted) when the codomain
                        # is built, so compare with α+ instead of testing
                        # ℓ < -ℓ
                        α_plus = codomain.curve().roots_at_infinity()[0]
                        plus = b3ʼ * ib == α_plus
                        c5 = -Bʼ - 2 * b3ʼ * b2ʼ * ib2
                        if not c5:
                            # also the x^5 coefficient cancels: deg u = 0,
                            # image [∞- – ∞+] if ℓ = α+, [∞+ – ∞-] if ℓ = α-
                            return codomain(Fx.one(), Fx.zero(),
                                            0 if plus else 2)
                        # deg u = 1: image [R – ∞+] if ℓ = α+, [R – ∞-] if
                        # ℓ = α-, with R = (r, -bʼ(r))
                        c4 = (Cʼ - (1 + Aʼ) * Eʼ
                              - (b2ʼ ** 2 + 2 * b3ʼ * b1ʼ) * ib2)
                        r = (c5 * a3ʼ / a4ʼ - c4) / c5
                        y = -(((b3ʼ * r + b2ʼ) * r + b1ʼ) * r + b0ʼ) * ib
                        return codomain(x - r, Fx(y), 0 if plus else 1)
                    aʼ = (a4ʼ * x ** 4 + a3ʼ * x ** 3 +
                          a2ʼ * x ** 2 + a1ʼ * x + a0) / a4ʼ
                    bʼ = (b3ʼ * x ** 3 + b2ʼ * x ** 2
                          + b1ʼ * x + b0ʼ) / bden
                    # aʼ is only used through exact divisions by it,
                    # which do not depend on its two lowest coefficients
                    V = codomain.point_homset()
                    if codomain.curve().is_split():
                        # (aʼ, bʼ) is E - 2D∞ with deg E = 4; the reduced
                        # u has degree 2, so the weight is 0
                        u, v, _ = V.cantor_reduction(aʼ, bʼ, -1)
                        return codomain(u, v, 0)
                    u, v = V.cantor_reduction(aʼ, bʼ)
                    return codomain(u, v)

        kernel_gens = (self(x, 0), self(x ** 2 - A * x + 1, 0))
        ψ = RichelotIsogeny22(self, codomain, kernel_gens, φ)
        ψ._dual_ingredients['kernel'] = (codomain(x ** 2 - 1, 0),
                                         codomain(x ** 2 - Aʼ, 0))
        return ψ

    def split22(
        self,
        kernel_gens: Kernel22 = ()
    ) -> AbelianSurfaceHom:
        r"""
        Return the splitting `(2,2)`-isogeny with kernel ``kernel_gens``.

        The codomain is a product `\mathcal{E}_1 \times \mathcal{E}_2` of
        elliptic curves. This is adapted from ``FromJacToProd`` of [OP2022]_
        (MIT licence), which follows [Smi2005]_, Section 8.3, with these
        changes:

        - the homography is found with at most one square root (none if its
          discriminant is `1`, e.g. for type-1 curves) instead of ``roots()``;
          if the square root does not exist, the isogeny is computed over a
          quadratic extension;
        - divisor classes are mapped without rebuilding a Jacobian or checking
          that points lie on the curves;
        - divisor classes with `\deg u < 2` (including all weights on degree-6
          models), and the cases in which ``FromJacToProd`` divides by zero,
          are mapped with closed-form chord formulae, without factoring `u`.

        INPUT:

        - ``kernel_gens`` -- (default: ``()``) the kernel, in any of the forms
          accepted by :meth:`isogeny22`; ``()`` is the standard kernel of a
          type-1 curve with `C = 1`. Its quadratic splitting `(G_1, G_2, G_3)`
          must have a singular coefficient matrix (see
          :meth:`_is_split_kernel`)

        OUTPUT: a :class:`SplittingIsogeny22`, or an :class:`AbelianSurfaceHom`
        if computed over an extension

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: A, B, E = F(3), F(5), F(7)
            sage: f = E * x * (x^2 - A*x + 1) * (x^2 - B*x + 1)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     f, type_1_inv=(A, B, 1, E))
            sage: φ = J.split22()
            sage: φ.codomain()
            The Cartesian product of (Elliptic Curve defined by ...)
            sage: all(φ(P) == φ.codomain()() for P in φ._kernel_gens)
            True
            sage: D = J.lift_xx(F(2), F(3))
            sage: φ(3 * D) == 3 * φ(D)
            True

        On a degree-6 model, divisor classes at infinity are mapped too::

            sage: f = (x^2 - 2) * (x^2 - 3) * (x^2 - 5)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: φ = J.split22((x^2 - 2, x^2 - 3))
            sage: I = J(1, 0, 2)
            sage: φ(I + I) == φ(I) + φ(I)
            True

        TESTS::

            sage: J.split22((x^2 - 2, x^2 - 5 + x))
            Traceback (most recent call last):
            ...
            ValueError: the kernel is not a quadratic splitting of f
        """
        if self._is_type_1_kernel(kernel_gens):
            G1, G2, G3 = self._type_1_splitting()
        else:
            G1, G2, G3 = self._quadratic_splitting(kernel_gens)
        K = G1.base_ring()
        if K != self.base_ring():
            return self._via_extension(K, 'split22', (G1, G2, G3))

        f = self._poly
        F, R, x = self._Fx
        G3 = G3 * (f.leading_coefficient()
                   / (G1 * G2 * G3).leading_coefficient())
        if G1 * G2 * G3 != f:
            raise ValueError("the kernel is not a quadratic splitting of f")
        M = Matrix(F, [G.padded_list(3) for G in (G1, G2, G3)])
        if M.det():
            raise ValueError("the kernel does not split")

        # Find the homography x = (a*X+b)/(X+d), i.e. X = (b-d*x)/(x-a)
        u, v, w = M.right_kernel().gen()
        if u:
            d = u / 2
            q0 = w * d / 2
            disc = v * v - 4 * q0  # the roots of X^2-v*X+q0 are a*d and b
            if disc.is_one():
                sq = disc
            elif _sqrts(disc):
                sq = _sqrts(disc)[0]
            else:
                return self._via_extension(
                    F.extension(2, 'ζ'), 'split22', (G1, G2, G3))
            # order the roots a*d < b as in the convention for square roots
            ad, b = sorted([(v + sq) / 2, (v - sq) / 2])
            a = ad / d
        else:
            d = F.zero()
            b = v
            a = w / (2 * b)
        det3 = (b - a * d) ** 3

        # The coefficients of x^2 are M * (1, a, a^2)
        # The coefficients of 1 are M * (d^2, b*d, b^2)
        H11, H21, H31 = M * vector([1, a, a * a])
        H10, H20, H30 = M * vector([d * d, b * d, b * b])

        p1 = (H11 * x + H10) * (H21 * x + H20) * (H31 * x + H30)
        p2 = (H11 + H10 * x) * (H21 + H20 * x) * (H31 + H30 * x)
        # We will need to map to actual elliptic curve
        p1norm = ((x + H10 * H21 * H31) * (x + H20 * H11 * H31)
                  * (x + H30 * H11 * H21))
        p2norm = ((x + H11 * H20 * H30) * (x + H21 * H10 * H30)
                  * (x + H31 * H10 * H20))
        E1 = EllipticCurve(F, [0, p1norm[2], 0, p1norm[1], p1norm[0]])
        E2 = EllipticCurve(F, [0, p2norm[2], 0, p2norm[1], p2norm[0]])
        codomain = EllipticProduct(E1, E2)
        λ1, λ2 = p1[3], p2[3]  # H11*H21*H31, H10*H20*H30
        c1, c2 = (p1[2], p1[1], λ1), (p2[2], p2[1], λ2)  # X^2, X, X^3
        iλ1, iλ2 = ~λ1, ~λ2
        O1, O2, one = E1(0), E2(0), F.one()

        def to_E1(X, Y):
            # from y^2 = p1 to y^2 = p1norm
            return E1.point([λ1 * X, λ1 * Y, one], check=False)

        def to_E2(X, Y):
            # from y^2 = p2 to y^2 = p2norm
            return E2.point([λ2 * X, λ2 * Y, one], check=False)

        # As upstream, the image of P is -π(P), where π is the map of
        # curves, i.e. the third intersection point of the chord through
        # the images of the support.

        def chord(s, p, v1, v0, cc, iλ):
            # Third intersection point of y^2 = λX^3 + c2X^2 + c1X + c0,
            # cc = (c2, c1, λ), with the chord through (xi^2, yi), where
            # x1+x2 = s, x1*x2 = p and yi = v1*xi+v0. None stands for O.
            if s:
                m = v1 / s  # (y1-y2)/(x1^2-x2^2)
                k = v0 + v1 * p / s  # yi - m*xi^2
                X3 = (m * m - cc[0]) * iλ - (s * s - 2 * p)
                return X3, m * X3 + k
            # x2 = -x1, so the images are equal or opposite
            if not v0:
                return None
            X1 = -p
            m = ((3 * X1 * cc[2] + 2 * cc[0]) * X1 + cc[1]) / (2 * v0)
            X3 = (m * m - cc[0]) * iλ - 2 * X1
            return X3, m * (X3 - X1) + v0

        def image_pair(s, p, v1, v0):
            # Image of P1+P2 on y^2 = h2(X), after the homography
            Q = chord(s, p, v1, v0, c1, iλ1)
            P1 = O1 if Q is None else to_E1(*Q)
            if not p:
                # one support point has X = 0, which maps to O on E2
                if not s:
                    return P1, O2
                return P1, to_E2(1 / s ** 2, -(v1 * s + v0) / s ** 3)
            # X ↦ 1/X, y ↦ y/X^3, then as for E1
            ip = 1 / p
            s_, p_ = s * ip, ip
            w1 = v1 * s_ + v0 * (s_ * s_ - p_)
            w0 = -(v1 + v0 * s_) * p_
            Q = chord(s_, p_, w1, w0, c2, iλ2)
            return P1, O2 if Q is None else to_E2(*Q)

        def image_point(x0, y0):
            # Image of a single affine point (x0, y0)
            if x0 == a:
                # (x0, y0) ↦ (1 : y0 : 0) on y^2 = h2(X)
                return O1, to_E2(0, -y0)
            t = 1 / (x0 - a)
            X = (b - d * x0) * t
            Y = -y0 * det3 * t ** 3
            P2 = O2 if not X else to_E2(1 / (X * X), Y / X ** 3)
            return to_E1(X * X, Y), P2

        # Images of the points at infinity ∞± = (1 : α± : 0), which map to
        # (-d, α± * (b-a*d)^3) on y^2 = h2(X)
        deg6 = f.degree() == 6
        images_at_infinity = {}

        def infinity(plus):
            if plus not in images_at_infinity:
                if deg6:
                    α = self._curve.roots_at_infinity()[0 if plus else 1]
                else:
                    α = F.zero()
                X, Y = -d, -α * det3
                P2 = O2 if not X else to_E2(1 / (X * X), Y / X ** 3)
                images_at_infinity[plus] = (to_E1(X * X, Y), P2)
            return images_at_infinity[plus]

        def φ(D: JacobianPoint) -> ProductPoint:
            U, V = D.uv()
            deg = U.degree()

            if deg == 2:
                u0, u1 = U[0], U[1]
                if not u0 + (u1 + a) * a:
                    # one support point at x = a; the other is rational
                    x2 = -u1 - a
                    P1, P2 = image_point(a, V(a))
                    Q1, Q2 = image_point(x2, V(x2))
                    return codomain(P1 + Q1, P2 + Q2)
                # To map a divisor, perform the change of coordinates
                # on Mumford coordinates
                U_ = (u0 * (x + d) ** 2 + u1 * (a * x + b) * (x + d)
                      + (a * x + b) ** 2)
                V_ = V[0] * (x + d) ** 3 + V[1] * (a * x + b) * (x + d) ** 2
                V_ = V_ % U_
                v1, v0 = V_[1], V_[0]
                # prepare symmetric functions
                s = - U_[1] / U_[2]
                p = U_[0] / U_[2]
                if not v0 or not p:
                    return codomain(*image_pair(s, p, v1, v0))
                # compute Mumford coordinates on E1
                # Points x1, x2 map to x1^2, x2^2
                U1 = x ** 2 - (s * s - 2 * p) * x + p ** 2
                # y = v1 x + v0 becomes (y - v0)^2 = v1^2 x^2
                # so 2v0 y-v0^2 = p1 - v1^2 xH^2 = p1 - v1^2 xE1
                V1 = (p1 - v1 ** 2 * x + v0 ** 2) / (2 * v0)
                # Reduce Mumford coordinates to get a E1 point
                V1 = V1 % U1
                U1red = (p1 - V1 ** 2) // U1
                if not U1red[1]:
                    return codomain(*image_pair(s, p, v1, v0))
                xP1 = -U1red[0] / U1red[1]
                yP1 = V1(xP1)
                # Same for E2
                # Points x1, x2 map to 1/x1^2, 1/x2^2
                U2 = x ** 2 - (s * s - 2 * p) / p ** 2 * x + 1 / p ** 2
                # yE = y1/x1^3, xE = 1/x1^2
                # means yE = y1 x1 xE^2
                # (yE - y1 x1 xE^2)(yE - y2 x2 xE^2) = 0
                # p2 - yE (x1 y1 + x2 y2) xE^2 + (x1 y1 x2 y2 xE^4) = 0
                V21 = x ** 2 * (v1 * (s * s - 2 * p) + v0 * s)
                V20 = p2 + x ** 4 * (p * (v1 ** 2 * p + v1 * v0 * s + v0 ** 2))
                # V21 * y = V20
                g, V21inv, _ = V21.xgcd(U2)
                if g.degree():
                    return codomain(*image_pair(s, p, v1, v0))
                V2 = (V21inv * V20) % U2
                # Reduce coordinates
                U2red = (p2 - V2 ** 2) // U2
                if not U2red[1]:
                    return codomain(*image_pair(s, p, v1, v0))
                xP2 = -U2red[0] / U2red[1]
                yP2 = V2(xP2)
                return codomain(to_E1(xP1, yP1), to_E2(xP2, yP2))

            n = getattr(D, '_n', None)
            if deg == 1:
                # [P - ∞-] if n = 1, [P - ∞+] if n = 0, [P - ∞] if deg f = 5
                P1, P2 = image_point(-U[0], V[0])
                Q1, Q2 = infinity(n == 0)
                return codomain(P1 - Q1, P2 - Q2)

            # deg == 0: (n - 1)[∞+ - ∞-] on split degree-6 models, else zero
            if not deg6 or n is None or n == 1:
                return codomain()
            P1, P2 = infinity(True)
            Q1, Q2 = infinity(False)
            e = n - 1
            return codomain(e * (P1 - Q1), e * (P2 - Q2))

        kernel_gens = (self(G1.monic(), 0), self(G2.monic(), 0))
        ψ = SplittingIsogeny22(self, codomain, kernel_gens, φ)
        ψ._dual_ingredients['kernel'] = tuple(
            codomain(E1.lift_x(-r1), E2.lift_x(-r2)) for r1, r2 in
            ((H10 * H21 * H31, H11 * H20 * H30),
             (H20 * H11 * H31, H21 * H10 * H30)))
        return ψ

    @staticmethod
    def jacobian_from_invariants(
        igusa_clebsch: Iterable[FieldElt]
    ) -> HyperellipticJacobian_g2_generic:
        r"""
        Return the Jacobian of a genus-2 curve with the given Igusa--Clebsch
        invariants.

        The curve is found with Mestre's algorithm, as implemented by Sage's
        ``HyperellipticCurve_from_invariants`` (with ``reduced=False``). It is
        defined over the field of the invariants, and is determined up to
        isomorphism over the algebraic closure (and up to twist over the
        field).

        Mestre's algorithm needs the reduced automorphism group of the curve to
        be trivial: for curves with extra automorphisms (such as many
        superspecial ones) its conic is singular and Sage raises an error,
        which is reported here as a ``NotImplementedError``.

        INPUT:

        - ``igusa_clebsch`` -- the Igusa--Clebsch invariants `(I_2, I_4, I_6,
          I_{10})`, with `I_{10} \neq 0`

        OUTPUT: a :class:`HyperellipticJacobian_g2_generic`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 3*x^5 + 7*x + ω)
            sage: ic = J.curve().igusa_clebsch_invariants()
            sage: J2 = J.jacobian_from_invariants(ic)
            sage: J2.is_isomorphic(J)
            True

        TESTS::

            sage: J.jacobian_from_invariants([F(1), F(2), F(3), F(0)])
            Traceback (most recent call last):
            ...
            ValueError: I10 must be nonzero

        A curve with extra automorphisms::

            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: J.jacobian_from_invariants(
            ....:     J.curve().igusa_clebsch_invariants())
            Traceback (most recent call last):
            ...
            NotImplementedError: Mestre's algorithm does not apply to curves
            with extra automorphisms
        """
        from sage.schemes.hyperelliptic_curves.mestre import (
            HyperellipticCurve_from_invariants)
        igusa_clebsch = list(igusa_clebsch)
        if not igusa_clebsch[3]:
            raise ValueError("I10 must be nonzero")
        try:
            C = HyperellipticCurve_from_invariants(igusa_clebsch,
                                                   reduced=False)
        except (ValueError, TypeError) as e:
            # Mestre's conic is singular (ValueError) or zero (TypeError)
            if "not smooth" not in str(e) and "degree 2" not in str(e):
                raise
            raise NotImplementedError("Mestre's algorithm does not apply to "
                                      "curves with extra automorphisms") from e
        return HyperellipticJacobian_g2_generic(
            C.hyperelliptic_polynomials()[0])

    @staticmethod
    def _cantor_with_function(
        f: Polynomial, D1: MumfordPair, D2: MumfordPair
    ) -> tuple[Polynomial, Polynomial, MillerFunction]:
        r"""
        Return the reduced sum of two divisors on `y^2 = f(x)`, `\deg f = 5`,
        and the function relating it to the unreduced sum.

        This is Cantor's algorithm, which also records the function `h` with
        `\mathrm{div}(h) = E_1 + E_2 - E_3 - (\deg E_1 + \deg E_2 - \deg E_3)
        \infty`, where `E_i` is the effective divisor cut out by the Mumford
        pair `D_i` and `D_3` is the result. It is `h = d \prod_i (y - v_i) /
        u'_i`, where `d = \gcd(u_1, u_2, v_1 + v_2)` comes from the composition
        and each reduction step replaces `(u, v)` by `(u', -v \bmod u')` with
        `u' = (f - v^2)/u` made monic.

        This is used by :meth:`weil_pairing`, through :meth:`_miller_loop`.

        INPUT:

        - ``f`` -- polynomial of degree `5`

        - ``D1``, ``D2`` -- Mumford pairs `(u, v)`

        OUTPUT: a tuple ``(u, v, h)``, where ``h`` is ``(num, yv, den)``: lists
        of the polynomials `d`, `v_i` and `u'_i` above

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: D = J.lift_xx(F(2), F(3))
            sage: f = J.polynomial()
            sage: u, v, h = J._cantor_with_function(f, D.uv(), D.uv())
            sage: J(u, v) == 2 * D
            True

        TESTS::

            sage: u, v, h = J._cantor_with_function(J.polynomial(), D.uv(),
            ....:                                 (-D).uv())
            sage: u, v
            (1, 0)
        """
        (a1, b1), (a2, b2) = D1, D2
        d0, e1, e2 = a1.xgcd(a2)
        d, c1, c2 = d0.xgcd(b1 + b2)
        s1, s2, s3 = c1 * e1, c1 * e2, c2
        u = a1 * a2 // d ** 2
        v = ((s1 * a1 * b2 + s2 * a2 * b1 + s3 * (b1 * b2 + f)) // d) % u
        yv, den = [], []
        while u.degree() > 2:
            u2 = ((f - v ** 2) // u).monic()
            yv.append(v)
            den.append(u2)
            v = (-v) % u2
            u = u2
        return u, v, ([d], yv, den)

    @staticmethod
    def _evaluate_at(h: MillerFunction,
                     Y: DivisorPair) -> tuple[FieldElt, FieldElt]:
        r"""
        Return a function from :meth:`_cantor_with_function` evaluated at a
        degree-0 divisor `E - E'`, as a fraction.

        The value at an effective divisor `E` cut out by `(u, v)` is computed
        with resultants: `\mathrm{Res}(u, g)` for a polynomial `g(x)` and
        `\mathrm{Res}(u, v - w)` for `y - w(x)`, so the points of `E` are never
        computed. The points at infinity cancel because `E` and `E'` have the
        same degree.

        This is used by :meth:`weil_pairing`, through :meth:`_miller_loop`.

        INPUT:

        - ``h`` -- the function ``(num, yv, den)``

        - ``Y`` -- a pair of Mumford pairs `((u, v), (u', v'))` with `\deg u =
          \deg u'`

        OUTPUT: a pair ``(numerator, denominator)``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: D = J.lift_xx(F(2), F(3))
            sage: f = J.polynomial()
            sage: h = J._cantor_with_function(f, D.uv(), D.uv())[2]
            sage: S, T = J.lift_xx(F(5), F(7)), J.lift_xx(F(11), F(13))
            sage: a, b = J._evaluate_at(h, (S.uv(), T.uv()))
            sage: a != 0 and b != 0
            True

        TESTS:

        The value of a constant function is `1`::

            sage: a, b = J._evaluate_at(([x^0], [], []), (S.uv(), T.uv()))
            sage: a / b
            1
        """
        num, yv, den = h

        def at(u, v):
            top = prod(u.resultant(g) for g in num)
            top *= prod(u.resultant(v - w) for w in yv)
            return top, prod(u.resultant(g) for g in den)

        (r1, s1), (r2, s2) = at(*Y[0]), at(*Y[1])
        return r1 * s2, s1 * r2

    @staticmethod
    def _miller_loop(
        f: Polynomial, D: MumfordPair, S: MumfordPair, Y: DivisorPair,
        n: Integer
    ) -> tuple[FieldElt, FieldElt, DivisorPair]:
        r"""
        Return the Miller function of the divisor `X = E_{D+S} - E_S` evaluated
        at ``Y``, and `X`.

        Here `D` has order dividing `n`, and `E_P` is the effective divisor cut
        out by the Mumford pair of `P`. The function `f_X` has divisor `n X`;
        it is computed by double-and-add, multiplying the functions of
        :meth:`_cantor_with_function` evaluated at ``Y``.

        This is used by :meth:`weil_pairing`.

        INPUT:

        - ``f`` -- polynomial of degree `5`

        - ``D``, ``S`` -- Mumford pairs, with `\deg u_{D+S} = \deg u_S`

        - ``Y`` -- pair of Mumford pairs, as in :meth:`_evaluate_at`

        - ``n`` -- positive integer with `n D = 0`

        OUTPUT: a tuple ``(numerator, denominator, X)``, where ``X`` is the
        pair of Mumford pairs of `E_{D+S}` and `E_S`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: D = J(x, 0)
            sage: S, T, U = (J.lift_xx(F(a), F(a + 1)) for a in (5, 7, 11))
            sage: a, b, X = J._miller_loop(J.polynomial(), D.uv(), S.uv(),
            ....:                        (T.uv(), U.uv()), 2)
            sage: X == ((D + S).uv(), S.uv())
            True

        TESTS::

            sage: J._miller_loop(J.polynomial(), D.uv(), S.uv(),
            ....:                (T.uv(), U.uv()), 3)
            Traceback (most recent call last):
            ...
            ValueError: n * D is not zero
        """
        cantor = HyperellipticJacobian_g2_generic._cantor_with_function
        evaluate = HyperellipticJacobian_g2_generic._evaluate_at
        u, v, h0 = cantor(f, D, S)
        X = ((u, v), S)
        # div(1/h0) = E_D + E_S - E_{D+S} - (...) ∞, which is E_D - X up to ∞
        a, b = evaluate(h0, Y)
        f1 = (b, a)
        T, val = D, f1
        for bit in Integer(n).bits()[-2::-1]:
            tu, tv, h = cantor(f, T, T)
            T = (tu, tv)
            a, b = evaluate(h, Y)
            val = (val[0] ** 2 * a, val[1] ** 2 * b)
            if bit:
                tu, tv, h = cantor(f, T, D)
                T = (tu, tv)
                a, b = evaluate(h, Y)
                val = (val[0] * f1[0] * a, val[1] * f1[1] * b)
        if T[0] != 1:
            raise ValueError("n * D is not zero")
        return val[0], val[1], X

    def random_element(self) -> JacobianPoint:
        r"""
        Return a random divisor class of ``self``.

        This is the class of `P_1 + P_2 - D_\infty` (or `P_1 + P_2 - 2\infty`
        if `\deg f = 5`) for two random affine points `P_1 \neq \pm P_2` of
        `\mathcal{C}`, so `\deg u = 2` and `u` splits. Such classes generate
        the group, but are not uniformly distributed.

        OUTPUT: a divisor class of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 3*x + 1)
            sage: D = J.random_element()
            sage: u, v = D.uv()
            sage: u.degree(), len(u.roots())
            (2, 2)

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: u, v = J.random_element().uv()
            sage: (v^2 - J.polynomial()) % u == 0
            True
        """
        F, R, x = self._Fx
        f = self._poly
        while True:
            x1, x2 = F.random_element(), F.random_element()
            y1, y2 = f(x1), f(x2)
            r1, r2 = _sqrts(y1), _sqrts(y2)
            if x1 == x2 or not r1 or not r2:
                continue
            y1, y2 = (r[ZZ.random_element(len(r))] for r in (r1, r2))
            u = (x - x1) * (x - x2)
            v = y1 + (y2 - y1) / (x2 - x1) * (x - x1)
            return self(u, v)

    @cached_method
    def _ramified_model(self) -> AbelianSurfaceIsomorphism:
        r"""
        Return an isomorphism from ``self`` to the Jacobian of a degree-5
        model of `\mathcal{C}`.

        If `\deg f = 6`, let `r` be a root of `f`, rational if possible and
        otherwise in the extension of smallest degree. The change of variables
        `x = r + 1/z`, `y = w/z^3` gives the model `w^2 = g(z) = z^6 f(r +
        1/z)`, of degree `5`, which sends `(r, 0)` to its point at infinity
        `\infty'` and `\infty_\pm` to `P_\pm = (0, \pm\alpha)`. A divisor class
        `D_0 + w \infty_+ + (2 - \deg u - w) \infty_- - D_\infty` is sent to
        the image of `D_0` (without `(r, 0)`) plus `(2w + \deg u - 2) [P_+ -
        \infty']`, because `P_+ + P_- - 2\infty'` is the divisor of `z`. If
        `\deg f = 5`, this is the identity of ``self``.

        Sage's methods which need an odd-degree model (such as the Cartier
        matrix) and the Weil pairing (:meth:`weil_pairing`) use this model.

        This is used by :meth:`weil_pairing`.

        OUTPUT: a :class:`AbelianSurfaceIsomorphism`, whose codomain may be
        defined over an extension of the base field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic((x - 1)*(x^5 + x + 3))
            sage: ι = J._ramified_model()
            sage: ι.codomain()
            Jacobian of Hyperelliptic Curve over Finite Field in ω of size
            6143^2 defined by y^2 = 5952*x^5 + 5533*x^4 + 5830*x^3 + 1603*x^2
            + 1081*x + 1
            sage: D, E = J.random_element(), J.random_element()
            sage: ι(D + E) == ι(D) + ι(E)
            True

        TESTS:

        The points at infinity and the Weierstrass point `(r, 0)`::

            sage: Ip, Im = J.points_at_infinity()
            sage: ι(J(Ip, Im)) + ι(J(Im, Ip)) == ι.codomain()()
            True
            sage: 2 * J(x - 1, 0) == J(1, 0, 2)
            True
            sage: 2 * ι(J(x - 1, 0)) == ι(J(1, 0, 2))
            True
            sage: all(ι(J(1, 0, n)) == (n - 1) * ι(J(1, 0, 2))
            ....:     for n in range(3))
            True

        A model without rational roots, and an inert one::

            sage: J = HyperellipticJacobian_g2_generic(x^6 + ω*x + 1)
            sage: [g.degree() for g, _ in J.polynomial().factor()]
            [3, 3]
            sage: ι = J._ramified_model(); ι.codomain().base_ring()
            Finite Field in r of size 6143^6
            sage: D, E = J.random_element(), J.random_element()
            sage: ι(D + E) == ι(D) + ι(E)
            True
            sage: f = (ω + 2)*(x^2 - 1)*(x^4 + x + 3)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: ι = J._ramified_model()
            sage: D, E = J.random_element(), J.random_element()
            sage: ι(D + E) == ι(D) + ι(E), ι(J()) == ι.codomain()()
            (True, True)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J._ramified_model().codomain() is J
            True
        """
        f = self._poly
        if f.degree() == 5:
            ι = self.isomorphism(self, lambda P: P)
            ι._dual_ingredients['identity'] = True
            return ι
        F = self.base_ring()
        g0 = min((g for g, _ in f.factor()), key=lambda g: g.degree())
        K = F if g0.degree() == 1 else F.extension(g0.degree(), 'r')
        r = g0.change_ring(K).roots()[0][0]
        Rz = PolynomialRing(K, 'z')
        z = Rz.gen()

        def substitute(h, d):
            # z^d h(r + 1/z)
            return Rz.sum(c * (r * z + 1) ** i * z ** (d - i)
                          for i, c in enumerate(h.list()))

        codomain = HyperellipticJacobian_g2_generic(
            substitute(f.change_ring(K), 6))
        split = self._curve.is_split()
        if split:
            P_plus = codomain(codomain.curve()(0, K(self.sqrt_lc())))

        def ι(P: JacobianPoint) -> JacobianPoint:
            u, v = P.uv()
            d = u.degree()
            u, v = u.change_ring(K), (v % P.uv()[0]).change_ring(K)
            x = u.parent().gen()
            if u(r) == 0:
                u = u // (x - r)
            if u.degree():
                u_new = substitute(u, u.degree()).monic()
                image = codomain(u_new, substitute(v, 3) % u_new)
            else:
                image = codomain()
            if split:
                image += (2 * P._n + d - 2) * P_plus
            return image

        return self.isomorphism(codomain, ι)

    def weil_pairing(self, P: JacobianPoint,
                     Q: JacobianPoint, n: Int
                     ) -> FieldElt:
        r"""
        Return the `n`-Weil pairing `e_n(P, Q)` of the canonical principal
        polarisation.

        It is computed with Miller's algorithm on the degree-5 model of
        :meth:`_ramified_model`: `e_n(P, Q) = f_X(Y) / f_Y(X)`, where `X =
        E_{P+S} - E_S` and `Y = E_{Q+T} - E_T` for random `S` and `T`, `E_D`
        is the effective divisor cut out by the Mumford pair of `D`, and
        `\mathrm{div}(f_X) = nX`. The functions are evaluated with resultants,
        so no point of `X` or `Y` is computed. This is compatible with
        :meth:`EllipticCurvePoint_field.weil_pairing`: for a polarised
        isogeny `\varphi` of reduced degree `d`, `e_n(\varphi(P), \varphi(Q))
        = e_n(P, Q)^d`.

        INPUT:

        - ``P``, ``Q`` -- divisor classes of ``self`` with `nP = nQ = 0`

        - ``n`` -- positive integer

        OUTPUT: an `n`-th root of unity of the base field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: T = [T for T in E(0).division_points(3) if T][0]
            sage: E3 = E.isogeny(T).codomain()
            sage: P1, Q1 = E.torsion_basis(8)
            sage: P2, Q2 = E3.torsion_basis(8)
            sage: c = (~P1.weil_pairing(Q1, 8)).log(P2.weil_pairing(Q2, 8))
            sage: A = EllipticProduct(E, E3)
            sage: γ = A.isogeny22((A(4*P1, 4*P2), A(4*Q1, 4*c*Q2)))
            sage: J = γ.codomain()
            sage: X, Y = A(P1, Q2), A(Q1, P2)
            sage: e = J.weil_pairing(γ(X), γ(Y), 8)
            sage: e == A.weil_pairing(X, Y, 8)^2
            True
            sage: e^4 == 1, J.weil_pairing(γ(Y), γ(X), 8) == ~e
            (True, True)

        TESTS:

        Agreement with :meth:`_weil_pairing_2`::

            sage: T2 = J.points_of_order_2()
            sage: all(J.weil_pairing(G, H, 2) == J._weil_pairing_2(G, H)
            ....:     for G in T2[:5] for H in T2)
            True
            sage: J.weil_pairing(J(), T2[0], 2), J.weil_pairing(J(), J(), 1)
            (1, 1)
            sage: J.weil_pairing(J.random_element(), T2[0], 2)
            Traceback (most recent call last):
            ...
            ValueError: points must both be n-torsion
        """
        n = Integer(n)
        F = self.base_ring()
        if n * P or n * Q:
            raise ValueError("points must both be n-torsion")
        if n == 1 or not P or not Q or P == Q:
            return F.one()
        ι = self._ramified_model()
        J5 = ι.codomain()
        P, Q = ι(P), ι(Q)
        f = J5.polynomial()
        for _ in range(100):
            S, T = J5.random_element(), J5.random_element()
            PS, QT = P + S, Q + T
            if PS.uv()[0].degree() != 2 or QT.uv()[0].degree() != 2:
                continue
            try:
                a, b, X = self._miller_loop(f, P.uv(), S.uv(),
                                            (QT.uv(), T.uv()), n)
                c, d, _ = self._miller_loop(f, Q.uv(), T.uv(), X, n)
            except ZeroDivisionError:
                continue
            if a and b and c and d:
                return F(a * d / (b * c))
        raise RuntimeError("no random divisors with disjoint supports found")

    @cached_method
    def frobenius_polynomial(self) -> Polynomial:
        r"""
        Return the characteristic polynomial of the Frobenius endomorphism of
        ``self``, relative to the base field.

        This is computed by Sage's ``frobenius_polynomial`` of `\mathcal{C}`,
        and cached. Isogenies whose domain and codomain have the same base
        field pass the cached value on, since isogenous abelian varieties have
        the same Frobenius polynomial.

        OUTPUT: a polynomial of degree `4` over `\ZZ`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.frobenius_polynomial()  # long time
            x^4 + 24572*x^3 + 226418694*x^2 + 927260024828*x + 1424039583129601

        TESTS:

        The value is passed on through isogenies over the same field::

            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: χ = A.frobenius_polynomial()
            sage: γ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
            sage: J = γ.codomain(); J.frobenius_polynomial() is χ
            True
            sage: φ = J.isogeny22(J.max_iso_22_subgroup_gens()[0])
            sage: φ.codomain().base_ring() is F
            True
            sage: φ.codomain().frobenius_polynomial.cache is χ
            True
        """
        return self._curve.frobenius_polynomial()

    def is_superspecial(self, algorithm: str | None = None) -> bool:
        r"""
        Return whether ``self`` is superspecial.

        This holds when the Cartier--Manin matrix of `\mathcal{C}` vanishes,
        i.e., when the coefficients of `x^{ip - j}` in `f(x)^{(p-1)/2}` are
        zero for `i, j \in \{1, 2\}`, where `p` is the characteristic. This
        works for models of degree `5` and `6`.

        INPUT:

        - ``algorithm`` -- string (default: ``None``); one of

          - ``'power'``: compute `f(x)^{(p-1)/2}` in full with NTL. This
            needs `O(p)` memory, and NTL refuses polynomials of degree above
            about `2^{23}`, i.e., `p` above about `3 \cdot 10^6`;
          - ``'recurrence'``: compute only the four coefficients needed, by
            the linear recurrence below, in `O(p)` operations and `O(1)`
            memory. It works for any `p`, and
            for `p > 2^{12}` it is about as fast as ``'power'`` on models of
            degree `5` and up to twice as fast on models of degree `6`;
          - ``None``: ``'power'`` for `p < 2^{12}` and ``'recurrence'``
            otherwise.

        The recurrence: write `f = \sum_{i=0}^d a_i x^i` and `g = f^n =
        \sum_k b_k x^k`, with `n = (p - 1)/2`. From `f g' = n f' g`,

        .. MATH::

            a_0 k b_k = \sum_{i=1}^{d} (n i - k + i) a_i b_{k-i},

        which gives `b_1, \ldots, b_{p-1}` from `b_0 = a_0^n` if `a_0 \neq 0`.
        The recurrence breaks down at `k = p`, so the entries `b_{2p-1},
        b_{2p-2}` are read off the reverse `x^D f(1/x)` instead, where `D \in
        \{5, 6\}` is the degree of the model: they are its coefficients of
        index `Dn - 2p + 1, Dn - 2p + 2 < p`. To get `a_0 \neq 0`, the model
        is first translated by `x \mapsto x + c` with `f(c) \neq 0`, which
        conjugates the Cartier--Manin matrix, so its vanishing is unchanged.
        Over `\GF{p}` and `\GF{p^2}`, the recurrence runs on Python integers,
        which is several times faster than on field elements.

        .. NOTE::

            Both algorithms take time linear in `p`: ``'recurrence'`` takes
            about `5` seconds for `p \approx 10^6` and `20` seconds for `p
            \approx 4 \cdot 10^6`. This method is not efficient enough to
            be practical for `p > 4 \cdot 10^6`, and in particular not for
            cryptographic `p`.

        OUTPUT: boolean

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: HyperellipticJacobian_g2_generic(x^5 - x).is_superspecial()
            True
            sage: J = HyperellipticJacobian_g2_generic(x^5 + x + 1)
            sage: J.is_superspecial()
            False

        The two algorithms agree::

            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.is_superspecial(algorithm='recurrence')
            True
            sage: f = x^6 + 3*x^5 + 7*x + ω
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: [J.is_superspecial(algorithm=a)
            ....:  for a in ('power', 'recurrence')]
            [False, False]

        TESTS:

        Codomains of isogenies from a superspecial surface are
        superspecial::

            sage: E = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E, E)
            sage: γ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
            sage: J = γ.codomain(); J.polynomial().degree()
            6
            sage: J.is_superspecial()
            True
            sage: J.is_superspecial(algorithm='recurrence')
            True
            sage: J._ramified_model().codomain().curve().a_number()
            2

        A model with `f(0) = 0` and a base field of degree `3`::

            sage: K = GF(7^3, 'a'); y = polygen(K)
            sage: J = HyperellipticJacobian_g2_generic(y^5 - y)
            sage: J.is_superspecial(), J.is_superspecial('recurrence')
            (True, True)

        ::

            sage: J.is_superspecial('kani')
            Traceback (most recent call last):
            ...
            ValueError: algorithm must be 'power', 'recurrence' or None
        """
        p = self.base_ring().characteristic()
        if algorithm is None:
            algorithm = 'power' if p < 2 ** 12 else 'recurrence'
        if algorithm == 'power':
            h = self._poly ** ((p - 1) // 2)
            return all(not h[i * p - j] for i in (1, 2) for j in (1, 2))
        if algorithm == 'recurrence':
            F = self.base_ring()
            f = self._poly
            x = f.parent().gen()
            c = next(c for c in F if f(c))
            f = f(x + c)
            D = 6 if f.degree() == 6 else 5
            n = (p - 1) // 2
            a = f.list()
            ā = (a + [F(0)] * (D + 1 - len(a)))[::-1]
            i1, i2 = D * n - (2 * p - 1), D * n - (2 * p - 2)
            if F.degree() > 2:
                lo = self._recurrence_coefficients(a, n, p - 1)
                hi = self._recurrence_coefficients(ā, n, max(i1, i2))
                return not any((lo[p - 1], lo[p - 2], hi[i1], hi[i2]))
            if F.degree() == 2:
                m = F.modulus()
                c0, c1 = int(m[0]), int(m[1])
            else:
                c0, c1 = 0, 0

            def pair(e):
                v = (e.polynomial().list() + [0, 0])[:2]
                return (int(v[0]), int(v[1]))

            q = F.cardinality()
            lo = self._recurrence_coefficients_int(
                [pair(e) for e in a], n, p, q, c0, c1, p - 1)
            hi = self._recurrence_coefficients_int(
                [pair(e) for e in ā], n, p, q, c0, c1, max(i1, i2))
            # the entries are pairs of integers, zero if and only if both are
            return not any(any(t) for t in (lo[p - 1], lo[p - 2], hi[i1],
                                             hi[i2]))
        raise ValueError("algorithm must be 'power', 'recurrence' or None")

    @staticmethod
    def _recurrence_coefficients(a: list[FieldElt], n: Int, K: Int
                                 ) -> list[FieldElt]:
        r"""
        Return the coefficients `b_0, \ldots, b_K` of `(\sum_i a_i x^i)^n`,
        for `a_0 \neq 0` and `K` less than the characteristic.

        This is used by :meth:`is_superspecial`, over fields of degree above
        `2`.

        EXAMPLES::

            sage: F = GF(7^3, 'a'); a = F.gen()
            sage: y = polygen(F); f = 1 + a*y + y^3
            sage: HyperellipticJacobian_g2_generic._recurrence_coefficients(
            ....:     f.list(), 3, 6) == (f^3).list()[:7]
            True
        """
        d = len(a) - 1
        F = a[0].parent()
        terms = [(i, a[i]) for i in range(1, d + 1) if a[i]]
        b = [a[0] ** n]
        a0_inv = 1 / a[0]
        for k in range(1, K + 1):
            s = F(0)
            for i, ai in terms:
                if i > k:
                    break
                s += (n * i - k + i) * ai * b[k - i]
            b.append(s * a0_inv / k)
        return b

    @staticmethod
    def _recurrence_coefficients_int(a: list[tuple[int, int]], n: Int,
                                     p: Int, q: Int, c0: int, c1: int,
                                     K: Int) -> list[tuple[int, int]]:
        r"""
        Return the coefficients `b_0, \ldots, b_K` of `(\sum_i a_i x^i)^n`
        over `\GF{p}[\omega]/(\omega^2 + c_1\omega + c_0)`, for `a_0 \neq 0`
        and `K < p`.

        Elements are pairs `(u, v)` of Python integers for `u + v\omega`, and
        `q = p^2` is the size of the field; for `\GF{p}`, take `q = p`, `c_0 =
        c_1 = 0` and `v = 0`. This is used by :meth:`is_superspecial`.

        EXAMPLES::

            sage: F.<ω> = GF((7, 2), modulus=x^2 + 1); y = polygen(F)
            sage: f = 2 + ω*y + y^2
            sage: J = HyperellipticJacobian_g2_generic
            sage: b = J._recurrence_coefficients_int(
            ....:     [(2, 0), (0, 1), (1, 0)], 3, 7, 49, 1, 0, 6)
            sage: [u + v*ω for u, v in b] == (f^3).list()
            True
        """
        n, p, q = int(n), int(p), int(q)

        def mul(x, y):
            t = x[1] * y[1]
            return ((x[0] * y[0] - t * c0) % p,
                    (x[0] * y[1] + x[1] * y[0] - t * c1) % p)

        def power(x, e):
            r = (1, 0)
            while e:
                if e & 1:
                    r = mul(r, x)
                x = mul(x, x)
                e >>= 1
            return r

        terms = [(i, u, v) for i, (u, v) in enumerate(a) if i and (u or v)]
        b = [power(a[0], n)]
        a0_inv = power(a[0], q - 2)
        for k in range(1, int(K) + 1):
            s0 = s1 = 0
            for i, u, v in terms:
                if i > k:
                    break
                y0, y1 = b[k - i]
                m = n * i - k + i
                t = v * y1
                s0 += m * (u * y0 - t * c0)
                s1 += m * (u * y1 + v * y0 - t * c1)
            w = pow(k, -1, p)
            b.append(mul((s0 * w % p, s1 * w % p), a0_inv))
        return b

    def is_isomorphic(self, other: AbelianSurface) -> bool:
        r"""
        Return whether ``self`` and ``other`` are isomorphic as principally
        polarised abelian surfaces over the algebraic closure.

        Unlike :meth:`EllipticCurve_generic.is_isomorphic`, which works over
        the base field, this is geometric: twists are isomorphic. Two
        Jacobians are isomorphic if and only if their curves are, i.e., if
        and only if their Igusa--Clebsch invariants `(I_2, I_4, I_6, I_{10})`
        agree in the weighted projective space with weights `(1, 2, 3, 5)`.
        This holds if and only if `I_i^j I'_j{}^i = I'_i{}^j I_j^i` for all
        `i, j`. A Jacobian is never isomorphic to a product of elliptic curves.

        INPUT:

        - ``other`` -- an :class:`AbelianSurface` over the same field

        OUTPUT: boolean

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = x^6 + 3*x^5 + 7*x + ω
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: J2 = HyperellipticJacobian_g2_generic(f(2*x + 1) * 5)
            sage: J.is_isomorphic(J2)
            True
            sage: J.is_isomorphic(HyperellipticJacobian_g2_generic(f + 1))
            False

        TESTS:

        The model of the codomain of an isogeny does not matter::

            sage: J3 = HyperellipticJacobian_g2_generic(f.reverse())
            sage: J.is_isomorphic(J3), J3.is_isomorphic(J)
            (True, True)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: J.is_isomorphic(EllipticProduct(E, E))
            False
        """
        if not isinstance(other, HyperellipticJacobian_g2_generic):
            return False
        a = self._curve.igusa_clebsch_invariants()
        b = other.curve().igusa_clebsch_invariants()
        weights = (1, 2, 3, 5)
        return all(a[i] ** weights[j] * b[j] ** weights[i]
                   == b[i] ** weights[j] * a[j] ** weights[i]
                   for i, j in combinations(range(4), 2))

    def _support_data(self, P: JacobianPoint,
                      at_infinity: tuple[int, ...]
                      ) -> tuple[DivisorDict, tuple[ProjectivePoint, ...]]:
        r"""
        Return the points needed to write down a divisor supported on the
        roots of `u` and on the points at infinity.

        The points are defined over the base field when possible, and
        otherwise over its quadratic extension, in which case a warning is
        printed. This happens when `u` does not split, or when
        ``at_infinity`` has a nonzero entry on an inert degree-6 model.

        This is used by :meth:`support` and :meth:`positive_support`.

        INPUT:

        - ``P`` -- divisor class of ``self``

        - ``at_infinity`` -- tuple of multiplicities, one for each point at
          infinity (`(\infty_+, \infty_-)` if `\deg f = 6`, `(\infty,)` if
          `\deg f = 5`)

        OUTPUT: a dictionary mapping the affine points of `D` to their
        multiplicities, where `u` is the first Mumford polynomial of ``P``,
        and the tuple of points at infinity

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: J._support_data(J(x, 1, 1), (0, 1))
            ({(0 : 1 : 1): 1}, ((1 : 1 : 0), (1 : 6142 : 0)))

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic((ω + 2)*x^6 + x + 1)
            sage: J._support_data(J(), (1, 1))[1][0].scheme().base_ring()
            [WARN] Field extension required.
            Finite Field in ζ of size 6143^4
        """
        u, v = P.uv()
        roots = u.roots()
        inert = self._poly.degree() == 6 and not self._curve.is_split()
        if (sum(m for _, m in roots) < u.degree()
                or (inert and any(at_infinity))):
            print("[WARN] Field extension required.")
            K = u.base_ring().extension(2, 'ζ')
            roots = u.roots(ring=K)
            C = self._curve.change_ring(K)
        else:
            C = self._curve
        affine = {C(r, v(r)): m for r, m in roots}
        if self._poly.degree() == 5:
            infinity = (C(1, 0, 0),)
        elif not any(at_infinity):
            infinity = ()
        elif inert:
            # Over the quadratic extension, ∞± = (1 : ±α : 0) with α the
            # smaller square root of the leading coefficient
            α = min(_sqrts(C.base_ring()(self.lc())))
            infinity = (C(1, α, 0), C(1, -α, 0))
        else:
            infinity = tuple(C(*pt) for pt in self.points_at_infinity())
        return affine, infinity

    def _infinity_multiplicities(self, P: JacobianPoint) -> tuple[int, int]:
        r"""
        Return the multiplicities of the points at infinity in the effective
        divisor `D` of :meth:`positive_support`.

        On a degree-6 model, `D` contains `\infty_+` with multiplicity the
        weight `n` of ``P`` and `\infty_-` with multiplicity
        `2 - \deg u - n`. On an inert model, the weight is
        `(2 - \deg u)/2`, so that `D = D_\infty` if `u = 1`.

        This is used by :meth:`support` and :meth:`positive_support`.

        INPUT:

        - ``P`` -- divisor class of ``self``, with `\deg f = 6`

        OUTPUT: a pair of nonnegative integers

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: [J._infinity_multiplicities(J(1, 0, n)) for n in range(3)]
            [(0, 2), (1, 1), (2, 0)]
            sage: J._infinity_multiplicities(J(x, 1, 1))
            (1, 0)

        TESTS::

            sage: J = HyperellipticJacobian_g2_generic((ω + 2)*x^6 + x + 1)
            sage: J._infinity_multiplicities(J())
            (1, 1)
        """
        d = P.uv()[0].degree()
        n = getattr(P, '_n', None)
        if n is None or not self._curve.is_split():
            n = (2 - d) // 2
        return (n, 2 - d - n)

    @cached_method
    def support(self, P: JacobianPoint) -> DivisorDict:
        r"""
        Return the support of the divisor ``P``.

        ``P`` is represented by the divisor `D - D_\infty` of degree `0` given
        by the module documentation, where `D` is effective of degree `2` (or
        `D - (\deg D) \infty` if `\deg f = 5`). If `u` does not split over the
        base field, or if `\infty_\pm` occur on an inert degree-6 model, the
        points lie on a quadratic extension of `\mathcal{C}` and a warning is
        printed.

        INPUT:

        - ``P`` -- divisor class of ``self``

        OUTPUT: a dictionary mapping points to their (nonzero) multiplicities

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J.support(J(x^2 - 1, 0))
            {(1 : 0 : 0): -2, (1 : 0 : 1): 1, (6142 : 0 : 1): 1}
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: J.support(J(1, 0, 2))
            {(1 : 1 : 0): 1, (1 : 6142 : 0): -1}

        TESTS::

            sage: J.support(J())
            {}
            sage: J.support(J(x, 1, 1))
            {(0 : 1 : 1): 1, (1 : 6142 : 0): -1}

        On an inert model, the points at infinity are defined over the
        quadratic extension::

            sage: f = (ω + 2)*(x^2 - 1)*(x^4 + x + 3)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: J.support(J())
            {}
            sage: S = J.support(J(x^2 - 1, 0)); len(S), sum(S.values())
            [WARN] Field extension required.
            (4, 0)
        """
        d = P.uv()[0].degree()
        if self._poly.degree() == 5:
            multiplicities = (-d,)
        else:
            multiplicities = tuple(m - 1
                                   for m in self._infinity_multiplicities(P))
        support, infinity = self._support_data(P, multiplicities)
        for pt, m in zip(infinity, multiplicities):
            if m:
                support[pt] = m
        return support

    @cached_method
    def positive_support(self, P: JacobianPoint) -> DivisorDict:
        r"""
        Return the effective divisor `D` of degree `2` representing ``P``.

        ``P`` is the class of `D - D_\infty` (see the module documentation), or
        of `D - (\deg D) \infty` if `\deg f = 5`; this returns `D` without its
        points at infinity when `\deg f = 5`. In particular, the zero class
        gives `D_\infty` on a degree-6 model. If `u` does not split over the
        base field, or if `\infty_\pm` occur on an inert degree-6 model, the
        points lie on a quadratic extension of `\mathcal{C}` and a warning is
        printed.

        INPUT:

        - ``P`` -- divisor class of ``self``

        OUTPUT: a dictionary mapping points to their multiplicities

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: J.positive_support(J(x, 1, 1))
            {(0 : 1 : 1): 1, (1 : 1 : 0): 1}
            sage: J.positive_support(J(1, 0, 0))
            {(1 : 6142 : 0): 2}

        TESTS::

            sage: J.positive_support(J())
            {(1 : 1 : 0): 1, (1 : 6142 : 0): 1}
            sage: J5 = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J5.positive_support(J5())
            {}

        On an inert model, `D_\infty` is defined over the quadratic
        extension::

            sage: f = (ω + 2)*(x^2 - 1)*(x^4 + x + 3)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: J.positive_support(J(x^2 - 1, 0))
            {(1 : 0 : 1): 1, (6142 : 0 : 1): 1}
            sage: sum(J.positive_support(J()).values())
            [WARN] Field extension required.
            2
        """
        if self._poly.degree() == 5:
            return self._support_data(P, (0,))[0]
        multiplicities = self._infinity_multiplicities(P)
        positive_support, infinity = self._support_data(P, multiplicities)
        for pt, m in zip(infinity, multiplicities):
            if m:
                positive_support[pt] = m
        return positive_support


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
        Abelian group of points on The Cartesian product of (Elliptic Curve
        defined by y^2 = x^3 + 6142*x over Finite Field in ω of size 6143^2,
        Elliptic Curve defined by y^2 = x^3 + 6142*x over Finite Field in ω
        of size 6143^2)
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

        def __add__(self, other: Any) -> ProductPoint:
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

        def __radd__(self, other: Any) -> ProductPoint:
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
                 base: Any = ZZ):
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

    def _element_constructor_(self, *v: Any) -> ProductPoint:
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


class EllipticProduct(AbelianSurface, UniqueRepresentation, Scheme):
    r"""
    The product `\mathcal{E}_1 \times \mathcal{E}_2` of two elliptic curves
    over a finite field, with the product principal polarisation.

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
        The Cartesian product of (Elliptic Curve defined by y^2 = x^3 + 6142*x
        over Finite Field in ω of size 6143^2, Elliptic Curve defined by
        y^2 = x^3 + 6142*x^2 + 6139*x + 4 over Finite Field in ω of size
        6143^2)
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
                 **kwargs: Any):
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

        This is used by ``repr(self)``.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: EllipticProduct(E, E)
            The Cartesian product of (Elliptic Curve defined by y^2 = x^3 +
            6142*x over Finite Field in ω of size 6143^2, Elliptic Curve
            defined by y^2 = x^3 + 6142*x over Finite Field in ω of size
            6143^2)
        """
        return f"The Cartesian product of {self.cartesian_factors()}"

    def _point_homset(self, *args: Any, **kwds: Any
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

    def change_ring(self, K: FiniteField, **kwargs: Any) -> EllipticProduct:
        r"""
        Return the base change of ``self`` to the field `K`.

        The alias ``base_extend`` is also available.

        Without ``kwargs``, the result is cached: the same surface is
        returned for each `K`, and it is the codomain of the base changes of
        maps to ``self`` (see :meth:`AbelianSurfaceHom.change_ring`).

        INPUT:

        - ``K`` -- finite field containing the base field of ``self``

        - ``**kwargs`` -- further keyword arguments for
          :class:`EllipticProduct`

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
        """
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

        This is the same as ``self(*v)``; see :meth:`__call__`.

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
        the base field of ``self``; it is used this way by the duals of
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

    _ISOGENY_STEPS = {'product': 'product22', 'gluing': 'gluing22',
                      'anti_isometry': 'anti_isometry22'}

    @staticmethod
    def _weil_pairing_2(
        G: ProductPoint,
        H: ProductPoint
    ) -> int:
        r"""
        Return the `2`-Weil pairing `e_2(G, H) = \pm 1` of two points of order
        dividing `2`, for the product polarisation.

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
            sage: φ = A._via_extension(K, A.max_iso_22_subgroup_gens()[0])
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
        ι = self.isomorphism(AK, AK.base_change_point)
        ι._dual_ingredients['base_change'] = True
        return ι.post_compose(φ, kernel_gens)

    def __call__(self, *args: Any) -> ProductPoint:
        r"""
        Return the point of ``self`` specified by ``args``.

        INPUT: one of the following.

        - ``()`` or ``(0,)`` -- return zero

        - ``(P, Q)`` -- points of `\mathcal{E}_1` and `\mathcal{E}_2`; return
          `(P, Q)`. Each point can be given as a point, as ``0`` for the point
          at infinity, or by its affine coordinates ``(X, Y)`` or projective
          coordinates ``(X, Y, Z)``. The pair can also be given as a single
          list or tuple ``([P, Q],)``

        - ``(K,)`` -- a finite field `K` containing the base field; return
          the group of `K`-rational points (see :meth:`point_homset`)

        - ``(X,)`` -- a scheme `X`; return the set of scheme morphisms from
          `X` to ``self``

        OUTPUT: a point of ``self``, in ``self(F)`` for the base field `F`,
        or a set of points or morphisms as above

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
              From: The Cartesian product of ...
              To:   The Cartesian product of ...
        """
        if len(args) == 1:
            S = args[0]
            if isinstance(S, (int, Integer)) and S == 0:
                args = ()
            elif (hasattr(S, 'parent')
                  and S.parent() is self.point_homset()):
                # a point of self, e.g. from AdditiveAbelianGroupWrapper
                return S
            elif isinstance(S, (list, tuple)):
                args = tuple(S)
            elif S in CommutativeRings() or isinstance(S, Scheme):
                return Scheme.__call__(self, S)
        if not args:
            args = (0, 0)
        return self.point_homset()(args)

    def weil_pairing(
        self,
        P: ProductPoint,
        Q: ProductPoint,
        n: Int
    ) -> FieldElt:
        r"""
        Return the `n`-Weil pairing `e_n(P, Q)` of the product polarisation.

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

            sage: γ = A.isogeny22(A.max_iso_22_subgroup_gens()[-1])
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

        This is used by :meth:`torsion_basis` and :meth:`torsion_gens`.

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
        # E[n] is likely not rational; Sage raises the right error
        return E.torsion_basis(n)

    def torsion_basis(self, n: Int,
                      algorithm: str | None = None) -> TorsionBasis:
        r"""
        Return a basis of the `n`-torsion subgroup of ``self``.

        It is `((P_1, O), (O, P_2), (Q_1, O), (O, Q_2))`, where `(P_i, Q_i)`
        is a basis of `\mathcal{E}_i[n]`; the `n`-torsion must be rational.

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
        """
        P1, Q1 = self._curve_torsion_basis(self.E1, n, algorithm)
        P2, Q2 = self._curve_torsion_basis(self.E2, n, algorithm)
        O1, O2 = self()
        return (self(P1, O2), self(O1, P2), self(Q1, O2), self(O1, Q2))

    def symplectic_torsion_basis(self, n: Int) -> TorsionBasis:
        r"""
        Return a symplectic basis of the `n`-torsion subgroup of ``self``.

        This is the basis of :meth:`torsion_basis` with `Q_1` and `Q_2` scaled
        so that `e_n(P_i, Q_i) = \zeta`, where `\zeta` is ``zeta(n)`` of the
        base field; see :meth:`AbelianSurface.symplectic_torsion_basis`.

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

    def division_points(self, P: ProductPoint,
                        n: Int) -> list[ProductPoint]:
        r"""
        Return the rational points `Q` of ``self`` with `nQ = P`.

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

        The product polarisation determines the factors up to order, so this
        holds if and only if ``other`` is a product of elliptic curves with
        the same `j`-invariants, up to order. See also
        :meth:`HyperellipticJacobian_g2_generic.is_isomorphic`.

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
            sage: A.is_isomorphic(HyperellipticJacobian_g2_generic(x^5 - x))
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

        It preserves the product polarisation.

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
        return self._product_isomorphism(codomain, None, None, True)

    @cached_method
    def torsion_gens(self, n: Int) -> (
        tuple[ProductPoint, ...]
    ):
        r"""
        Return four generators of the `n`-torsion subgroup of ``self``.

        They are `(P_1, O)`, `(Q_1, O)`, `(O, P_2)` and `(O, Q_2)`, where
        `(P_i, Q_i)` is a basis of `\mathcal{E}_i[n]`. For `n = 2`, `P_i` and
        `Q_i` are the first two points of order `2` of `\mathcal{E}_i` (see
        :meth:`E1_points_of_order_2`), and if these are not all rational, the
        generators are points of :meth:`extended_surface`. For `n > 2`, the
        `n`-torsion must be rational.

        INPUT:

        - ``n`` -- positive integer

        OUTPUT: a tuple of four points, or ``(0,)`` if `n = 1`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: T = A.torsion_gens(2)
            sage: all(2 * P == A() for P in T)
            True
            sage: T[0]
            ((0 : 0 : 1), (0 : 1 : 0))

        TESTS::

            sage: A.torsion_gens(1)
            (((0 : 1 : 0), (0 : 1 : 0)),)
            sage: A.torsion_gens(0)
            Traceback (most recent call last):
            ...
            ValueError: n must be a positive integer.
        """
        if n <= 0:
            raise ValueError("n must be a positive integer.")
        if n == 1:
            return (self(),)

        A = self.extended_surface() if n == 2 else self
        O1, O2 = A()
        if n == 2:
            P1, Q1, _ = self.E1_points_of_order_2()
            P2, Q2, _ = self.E2_points_of_order_2()
        else:
            P1, Q1 = self._curve_torsion_basis(self.E1, n)
            P2, Q2 = self._curve_torsion_basis(self.E2, n)

        return tuple(
            A(x, y) for (x, y) in [(P1, O2), (Q1, O2), (O1, P2), (O1, Q2)]
        )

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
    def max_iso_22_subgroup_gens(self) -> tuple[KernelGens, ...]:
        r"""
        Return generators of each of the 15 `(2,2)`-subgroups of ``self``.

        A `(2,2)`-subgroup is a maximal isotropic subgroup of the `2`-torsion
        of ``self`` with respect to the Weil pairing of the product
        polarisation; it is the kernel of a `(2,2)`-isogeny. The first 9 are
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
            sage: G = A.max_iso_22_subgroup_gens()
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

    def isomorphism(
                self,
                codomain: EllipticProduct,
                map: PointMap
            ) -> AbelianSurfaceIsomorphism:
        r"""
        Return the isomorphism from ``self`` to ``codomain`` given by ``map``.

        No check is made that ``map`` is an isomorphism of principally
        polarised abelian surfaces.

        INPUT:

        - ``codomain`` -- an :class:`EllipticProduct`

        - ``map`` -- function from points of ``self`` to points of ``codomain``

        OUTPUT: a :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: B = EllipticProduct(E2, E1)
            sage: σ = A.isomorphism(B, lambda P: B(P[1], P[0]))
            sage: P = A.lift_xx(F(3), F(5))
            sage: σ(P) == B(P[1], P[0])
            True

        TESTS::

            sage: σ.degree(), σ.codomain() is B
            (1, True)
        """
        return AbelianSurfaceIsomorphism(self, codomain, map)

    def _product_isomorphism(
        self,
        codomain: EllipticProduct,
        γ1: Any,
        γ2: Any,
        swap: bool = False
    ) -> AbelianSurfaceIsomorphism:
        r"""
        Return the isomorphism `(P, Q) \mapsto (\gamma_1(P), \gamma_2(Q))`,
        or `(P, Q) \mapsto (\gamma_2(Q), \gamma_1(P))` if ``swap``, from
        ``self`` to ``codomain``.

        The isomorphisms `\gamma_i` are saved in the dual ingredients, so that
        the inverse is found without a search.

        This is used by :meth:`isomorphisms`, :meth:`swap` and
        :meth:`AbelianSurfaceIsomorphism.dual`.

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
            sage: ι = A._product_isomorphism(A, γ, None)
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
        φ = self.isomorphism(codomain, ι)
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

        These are all the isomorphisms preserving the product polarisations.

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
            isos += [self._product_isomorphism(other, γ1, γ2, swap)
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
            sage: G = A.max_iso_22_subgroup_gens()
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
        isogeny is computed there; points of ``self`` are base changed
        automatically.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a `(2,2)`-subgroup, e.g.
          an entry of :meth:`max_iso_22_subgroup_gens`

        OUTPUT: a :class:`AbelianSurfaceHom` of reduced degree `2`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: ker = A.max_iso_22_subgroup_gens()
            sage: φ = A.isogeny22(ker[0]); φ.codomain()
            The Cartesian product of (...)
            sage: φ = A.isogeny22(ker[-1]); φ.codomain()
            Jacobian of Hyperelliptic Curve over Finite Field in ω of size
            6143^2 defined by y^2 = ...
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
        multiplications, instead of a search through the isomorphisms. It is
        also exactly the case where the gluing of [OP2022]_ degenerates: the
        system ``M * (R, S, T) = (1, 1, 1)`` in :meth:`gluing22` is then
        singular or has `R = 0`.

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
            sage: B._is_anti_isometry_kernel(B.max_iso_22_subgroup_gens()[-1])
            False

        TESTS:

        Every non-product kernel of `\mathcal{E}_1 \times \mathcal{E}_1` with
        `j(\mathcal{E}_1) = 1728` is the graph of a group isomorphism; exactly
        those induced by an automorphism are anti-isometries::

            sage: ks = A.max_iso_22_subgroup_gens()[9:]
            sage: ψs = [K for K in ks if A._is_anti_isometry_kernel(K)]
            sage: len(ks), len(ψs)
            (6, 2)
        """
        (P1, Q1), (P2, Q2) = kernel_gens
        P3, Q3 = kernel_gens[0] + kernel_gens[1]
        α1, α2, α3 = P1[0], P2[0], P3[0]
        β1, β2, β3 = Q1[0], Q2[0], Q3[0]
        return (β1 - β2) * (α1 - α3) == (β1 - β3) * (α1 - α2)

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
        the product polarisation since `\hat\gamma \gamma = 1`. Among the
        isomorphisms `\mathcal{E}_1 \to \mathcal{E}_2` (at most `6`), the one
        mapping the kernel correctly is chosen; if it is only defined over a
        quadratic extension, the isogeny is computed there.

        INPUT:

        - ``kernel_gens`` -- pair of points `(P_1, Q_1), (P_2, Q_2)` of order
          `2` with `Q_i = \gamma(P_i)`; see :meth:`_is_anti_isometry_kernel`

        - ``_extended`` -- boolean (default: ``False``); for internal use, set
          on the quadratic extension where `\gamma` must exist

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
            sage: B.anti_isometry22(B.max_iso_22_subgroup_gens()[0])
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
        ι = self.isomorphism(AK, AK.base_change_point)
        ι._dual_ingredients['base_change'] = True
        return ι.post_compose(φ, kernel_gens)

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

        computed with Vélu's formulae.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a product
          `(2,2)`-subgroup

        OUTPUT: a :class:`AbelianSurfaceIsogeny22`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: A = EllipticProduct(E1, E1)
            sage: (P, _), (_, Q) = A.torsion_gens(2)[::2]
            sage: φ = A.product22(A.torsion_gens(2)[::2])
            sage: φ(A(P, Q)) == φ.codomain()()
            True

        TESTS::

            sage: A.product22(A.max_iso_22_subgroup_gens()[-1])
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
        [OP2022]_; the code is adapted from theirs (MIT licence).

        INPUT:

        - ``kernel_gens`` -- pair of points generating a `(2,2)`-subgroup which
          is not a product

        OUTPUT: a :class:`GluingIsogeny22`

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: φ = A.gluing22(A.max_iso_22_subgroup_gens()[-1])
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
            sage: φ = A.gluing22(A.max_iso_22_subgroup_gens()[-1])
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

        # Gluing isogeny. The formulae solve R αβ + S α + T β = 1 for the
        # Möbius map ψ: α_i ↦ β_i, which fails when ψ(0) = 0. Shifting the
        # x-coordinates of E1 by c, this happens only for c = -ψ^(-1)(0), so
        # c = 0 or c = 1 works.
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
        codomain = HyperellipticJacobian_g2_generic(f)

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
                # ∞± = (1 : α± : 0), so its pullback is 2∞±. ±α are
                # precomputed with the codomain, so compare with α+.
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


# Type aliases involving the classes above (see the top of the module)

#: a point of an :class:`EllipticProduct`
ProductPoint: TypeAlias = EllipticProductPointSet.Element
#: a point of an :class:`AbelianSurface`
SurfacePoint: TypeAlias = JacobianPoint | ProductPoint
#: a tuple of points
Points: TypeAlias = tuple[SurfacePoint, ...]
#: generators of the kernel of an isogeny
KernelGens: TypeAlias = tuple[SurfacePoint, ...]
#: a basis `(P_1, P_2, Q_1, Q_2)` of an `n`-torsion subgroup
TorsionBasis: TypeAlias = tuple[SurfacePoint, SurfacePoint, SurfacePoint,
                                SurfacePoint]
#: a function on points, defining an isogeny or isomorphism
PointMap: TypeAlias = Callable[[SurfacePoint], SurfacePoint]
