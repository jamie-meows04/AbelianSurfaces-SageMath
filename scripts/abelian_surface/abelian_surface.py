r"""
Abelian surfaces and their `(2,2)`- and `(3,3)`-isogenies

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

It also implements `(3,3)`-isogenies, dispatched by
:meth:`HyperellipticJacobian_g2_generic.isogeny33` and
:meth:`EllipticProduct.isogeny33`, of five kinds:

- isogenies between Jacobians
  (:meth:`HyperellipticJacobian_g2_generic.jacobian33`), after a change of
  model to a quintic equation
  (:meth:`HyperellipticJacobian_g2_generic.transform_to_quintic`), by closed
  formulae for the image of `[P - \infty]`;
- splitting isogenies from a Jacobian to a product of elliptic curves
  (:meth:`HyperellipticJacobian_g2_generic.split33`), by degree-`3` covers of
  the elliptic curves;
- gluing isogenies from a product of elliptic curves to a Jacobian
  (:meth:`EllipticProduct.gluing33`), certified by the splitting of the
  codomain;
- products of `3`-isogenies of elliptic curves
  (:meth:`EllipticProduct.product33`);
- the endomorphisms `(Q, R) \mapsto (Q + \hat\psi(R), R - \psi(Q))` of
  `\mathcal{E}_1 \times \mathcal{E}_2`, for a `2`-isogeny `\psi:
  \mathcal{E}_1 \to \mathcal{E}_2` (:meth:`EllipticProduct.anti_isometry33`).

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

A `(3,3)`-isogeny and its dual::

    sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
    sage: x = polygen(F)
    sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
    sage: φ = J.isogeny33(J.max_iso_33_subgroup_gens()[0])
    sage: φ.reduced_degree()
    3
    sage: D = J.random_element(); φ.dual()(φ(D)) == 3 * D
    True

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
from itertools import chain, combinations, permutations, product
from typing import TYPE_CHECKING, Any, TypeAlias

from sage.arith.functions import lcm
from sage.arith.misc import gcd
from sage.categories.commutative_additive_groups import (
    CommutativeAdditiveGroups)
from sage.categories.commutative_rings import CommutativeRings
from cypari2.handle_error import PariError
from sage.categories.schemes import AbelianVarieties, Jacobians
from sage.groups.perm_gps.permgroup_named import SymmetricGroup
from sage.matrix.constructor import matrix, Matrix
from sage.matrix.matrix_generic_dense import Matrix_generic_dense
from sage.categories.category import Category
from sage.libs.pari import pari
from sage.misc.cachefunc import cached_method
from sage.misc.misc_c import prod
from sage.modules.free_module import VectorSpace
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.element_base import FiniteRingElement
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.finite_rings.finite_field_constructor import GF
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
        AntiIsometryIsogeny, AntiIsometryIsogeny33,
        GluingIsogeny, GluingIsogeny33, JacobianIsogeny33, ProductIsogeny22,
        ProductIsogeny33, RichelotIsogeny, SplittingIsogeny,
        SplittingIsogeny33)
except ImportError:
    from abelian_surface.abelian_surface_hom import (
        AbelianSurfaceHom, AbelianSurfaceHom_composite,
        AbelianSurfaceIsogeny22, AbelianSurfaceIsomorphism,
        AntiIsometryIsogeny, AntiIsometryIsogeny33,
        GluingIsogeny, GluingIsogeny33, JacobianIsogeny33, ProductIsogeny22,
        ProductIsogeny33, RichelotIsogeny, SplittingIsogeny,
        SplittingIsogeny33)

if TYPE_CHECKING:
    from sage.groups.additive_abelian.additive_abelian_wrapper import (
        AdditiveAbelianGroupWrapper)
    from cypari2.gen import Gen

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

# Coefficient-list helpers for the `(3,3)`-isogenies. Small polynomials are
# lists of field elements, lowest degree first: over large fields, Sage's
# conversions between field elements and polynomials cost as much as many
# field multiplications.


def _horner(cl: list, z: FieldElt) -> FieldElt:
    r"""
    Return the value at ``z`` of the polynomial with coefficient list ``cl``.

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic` and :class:`EllipticProduct`.

    INPUT:

    - ``cl`` -- nonempty list of field elements, lowest degree first

    - ``z`` -- field element

    OUTPUT: a field element

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _horner
        sage: F = GF(11)
        sage: _horner([F(1), F(2), F(3)], F(2))
        6

    TESTS::

        sage: _horner([F(5)], F(7))
        5
    """
    r = cl[-1]
    for c in cl[-2::-1]:
        r = r * z + c
    return r


def _horner2(cl: list, z: FieldElt) -> tuple[FieldElt, FieldElt]:
    r"""
    Return the value and the derivative at ``z`` of the polynomial with
    coefficient list ``cl``.

    This is used by :meth:`HyperellipticJacobian_g2_generic._tangent33`.

    INPUT:

    - ``cl`` -- nonempty list of field elements, lowest degree first

    - ``z`` -- field element

    OUTPUT: a pair of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _horner2
        sage: F = GF(11)
        sage: _horner2([F(1), F(2), F(3)], F(2))
        (6, 3)

    TESTS::

        sage: _horner2([F(4)], F(1))
        (4, 0)
    """
    r, d = cl[-1], cl[-1] - cl[-1]
    for c in cl[-2::-1]:
        d = d * z + r
        r = r * z + c
    return r, d


def _pmul(a: list, b: list) -> list:
    r"""
    Return the product of two polynomials given by coefficient lists.

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic` and :class:`EllipticProduct`.

    INPUT:

    - ``a``, ``b`` -- nonempty lists of field elements, lowest degree first

    OUTPUT: a list of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _pmul
        sage: F = GF(11)
        sage: _pmul([F(1), F(1)], [F(-1), F(1)])
        [10, 0, 1]

    TESTS::

        sage: _pmul([F(2)], [F(3), F(4)])
        [6, 8]
    """
    out = [None] * (len(a) + len(b) - 1)
    for i, s in enumerate(a):
        for j, t in enumerate(b):
            out[i + j] = s * t if out[i + j] is None else out[i + j] + s * t
    return out


def _padd(*ps: list) -> list:
    r"""
    Return the sum of polynomials given by coefficient lists.

    This is used by :func:`_prod_linear` and
    :meth:`HyperellipticJacobian_g2_generic._lift33`.

    INPUT:

    - ``ps`` -- nonempty lists of field elements, lowest degree first

    OUTPUT: a list of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _padd
        sage: F = GF(11)
        sage: _padd([F(1), F(2)], [F(3)], [F(0), F(0), F(5)])
        [4, 2, 5]

    TESTS::

        sage: _padd([F(1)])
        [1]
    """
    out = [None] * max(len(p) for p in ps)
    for p in ps:
        for i, c in enumerate(p):
            out[i] = c if out[i] is None else out[i] + c
    return out


def _trim(a: list) -> list:
    r"""
    Return a copy of the coefficient list ``a`` without its leading zeros.

    This is used by :func:`_pgcd` and the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic`.

    INPUT:

    - ``a`` -- list of field elements, lowest degree first

    OUTPUT: a list of field elements, empty for the zero polynomial

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _trim
        sage: F = GF(11)
        sage: _trim([F(1), F(2), F(0), F(0)])
        [1, 2]

    TESTS::

        sage: _trim([F(0)])
        []
    """
    a = list(a)
    while a and a[-1].is_zero():
        a.pop()
    return a


def _pgcd(a: list, b: list) -> list:
    r"""
    Return a gcd of two polynomials given by coefficient lists, by
    Euclid's algorithm.

    This is used by :meth:`HyperellipticJacobian_g2_generic._square_pencil33`.

    INPUT:

    - ``a``, ``b`` -- lists of field elements, lowest degree first

    OUTPUT: a list of field elements (not normalised)

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _pgcd
        sage: F = GF(11)
        sage: g = _pgcd([F(-1), F(0), F(1)], [F(1), F(1)]); g
        [1, 1]

    TESTS::

        sage: _pgcd([F(1), F(1)], [F(2), F(1)])
        [10]
    """
    a, b = _trim(a), _trim(b)
    while b:
        ib, db = ~b[-1], len(b) - 1
        while len(a) - 1 >= db:
            q, sh = a[-1] * ib, len(a) - 1 - db
            for k in range(db + 1):
                a[sh + k] -= q * b[k]
            a = _trim(a)
            if not a:
                break
        a, b = b, a
    return a


def _batch_inv(xs: list) -> list:
    r"""
    Return the inverses of nonzero field elements with one inversion
    (Montgomery's trick).

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic`.

    INPUT:

    - ``xs`` -- nonempty list of nonzero field elements

    OUTPUT: a list of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _batch_inv
        sage: F = GF(11)
        sage: _batch_inv([F(2), F(3), F(4)])
        [6, 4, 3]

    TESTS::

        sage: _batch_inv([F(5)])
        [9]
    """
    pre = [xs[0]]
    for v in xs[1:]:
        pre.append(pre[-1] * v)
    inv = ~pre[-1]
    out = [None] * len(xs)
    for i in range(len(xs) - 1, 0, -1):
        out[i] = inv * pre[i - 1]
        inv = inv * xs[i]
    out[0] = inv
    return out


def _synth_div(cl: list, e: FieldElt) -> list:
    r"""
    Return the quotient of the polynomial with coefficient list ``cl`` by `x
    - e`, assuming that the remainder is zero.

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic`.

    INPUT:

    - ``cl`` -- list of at least two field elements, lowest degree first

    - ``e`` -- field element

    OUTPUT: a list of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _synth_div
        sage: F = GF(11)
        sage: _synth_div([F(-1), F(0), F(1)], F(1))
        [1, 1]

    TESTS::

        sage: _synth_div([F(-3), F(1)], F(3))
        [1]
    """
    q = [cl[-1]]
    for c in cl[-2:0:-1]:
        q.append(c + e * q[-1])
    return q[::-1]


def _prod_linear(roots: Iterable, F: FiniteField) -> list:
    r"""
    Return the coefficient list of `\prod_{r} (x - r)` over the roots `r`.

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic` and :class:`EllipticProduct`.

    INPUT:

    - ``roots`` -- iterable of elements of ``F``

    - ``F`` -- finite field

    OUTPUT: a list of elements of ``F``, lowest degree first

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _prod_linear
        sage: F = GF(11)
        sage: _prod_linear([F(1), F(2)], F)
        [2, 8, 1]

    TESTS::

        sage: _prod_linear([], F)
        [1]
    """
    out = [F.one()]
    for a in roots:
        out = _padd([F.zero()] + out, [-a * c for c in out])
    return out


def _rref_kernel(rows: list, ncols: int,
                 F: FiniteField) -> tuple[list, list]:
    r"""
    Return a basis of the right kernel of a small matrix, by Gauss--Jordan
    elimination in plain field arithmetic.

    For large fields, Sage's generic dense matrices cost much more than the
    arithmetic itself. The basis vector ``basis[i]`` has a `1` in column
    ``free[i]`` and `0` in the other free columns.

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic`.

    INPUT:

    - ``rows`` -- list of rows, each a list of ``ncols`` elements of ``F``

    - ``ncols`` -- integer

    - ``F`` -- finite field

    OUTPUT: a pair ``(basis, free)`` of lists

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _rref_kernel
        sage: F = GF(11)
        sage: _rref_kernel([[F(1), F(2), F(3)]], 3, F)
        ([[9, 1, 0], [8, 0, 1]], [1, 2])

    TESTS::

        sage: _rref_kernel([[F(1), F(0)], [F(0), F(1)]], 2, F)
        ([], [])
    """
    A = [list(r) for r in rows]
    piv = []
    r = 0
    for c in range(ncols):
        if r == len(A):
            break
        k = next((i for i in range(r, len(A)) if not A[i][c].is_zero()),
                 None)
        if k is None:
            continue
        A[r], A[k] = A[k], A[r]
        inv = ~A[r][c]
        A[r] = [a * inv for a in A[r]]
        for i in range(len(A)):
            if i != r and not A[i][c].is_zero():
                m = A[i][c]
                A[i] = [a - m * b for a, b in zip(A[i], A[r])]
        piv.append(c)
        r += 1
    free = [c for c in range(ncols) if c not in piv]
    zero, one = F.zero(), F.one()
    basis = []
    for j in free:
        v = [zero] * ncols
        v[j] = one
        for i, c in enumerate(piv):
            v[c] = -A[i][j]
        basis.append(v)
    return basis, free


def _pari_poly(cl: list) -> Gen:
    r"""
    Return the PARI polynomial with coefficient list ``cl``.

    PARI polynomials over a finite field share the representation of its
    elements, so products of polynomials of moderate degree avoid Sage's
    conversions.

    This is used by :meth:`HyperellipticJacobian_g2_generic._lift33` and
    :meth:`HyperellipticJacobian_g2_generic._certificate33`.

    INPUT:

    - ``cl`` -- nonempty list of field elements, lowest degree first

    OUTPUT: a PARI polynomial

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _pari_poly
        sage: F = GF(11)
        sage: _pari_poly([F(1), F(2)])
        Mod(2, 11)*x + Mod(1, 11)

    TESTS::

        sage: _pari_poly([F(3)]).poldegree()
        0
    """
    return pari([a.__pari__() for a in cl]).Polrev()


def _pari_coeffs(P: Gen, F: FiniteField) -> list:
    r"""
    Return the coefficient list of the PARI polynomial ``P`` over ``F``.

    This is used by :meth:`HyperellipticJacobian_g2_generic._lift33`.

    INPUT:

    - ``P`` -- PARI polynomial with coefficients in ``F``

    - ``F`` -- finite field

    OUTPUT: a list of elements of ``F``, lowest degree first

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import (
        ....:     _pari_coeffs, _pari_poly)
        sage: F = GF(11)
        sage: _pari_coeffs(_pari_poly([F(1), F(2)]), F)
        [1, 2]

    TESTS::

        sage: _pari_coeffs(_pari_poly([F(1), F(2)]), F)[0].parent() is F
        True
    """
    return [F(a) for a in P.Vecrev()]


def _distinct_roots(g: Polynomial) -> list:
    r"""
    Return the distinct roots in its base field of the polynomial ``g``.

    PARI's ``polrootsmod`` is used: Sage's ``roots`` runs a primality test of
    the characteristic on every call, which costs a few milliseconds for
    primes of `128` bits.

    This is used by :meth:`EllipticProduct.gluing33` and its helpers.

    INPUT:

    - ``g`` -- polynomial over a finite field

    OUTPUT: a list of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _distinct_roots
        sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
        sage: x = polygen(F)
        sage: sorted(_distinct_roots((x - ω) * (x - 1)^2))
        [1, ω]

    TESTS::

        sage: _distinct_roots(x^0)
        []
    """
    if g.degree() <= 0:
        return []
    F = g.base_ring()
    try:
        return [F(z) for z in pari(g).polrootsmod()]
    except (PariError, TypeError, ValueError):
        return g.roots(multiplicities=False)


# Arithmetic in A = F[t]/(t^2 + u1 t + u0), whose elements are pairs (a, b)
# standing for a + b t; it evaluates rational functions at the two points of
# a divisor class with Mumford coordinates (t^2 + u1 t + u0, v1 t + v0)
# without finding their x-coordinates.


def _polymod2(c: list, u1: FieldElt, u0: FieldElt) -> tuple:
    r"""
    Return the remainder of the polynomial with coefficient list ``c`` modulo
    `t^2 + u_1t + u_0`, as an element of `A = \GF{q}[t]/(t^2 + u_1t + u_0)`.

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic`.

    INPUT:

    - ``c`` -- list of field elements, lowest degree first

    - ``u1``, ``u0`` -- field elements

    OUTPUT: a pair `(r_0, r_1)` for `r_0 + r_1t`

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _polymod2
        sage: F = GF(11)
        sage: _polymod2([F(1), F(0), F(1)], F(0), F(1))
        (0, 0)

    TESTS::

        sage: _polymod2([F(3), F(4)], F(1), F(1))
        (3, 4)
    """
    c = list(c)
    for k in range(len(c) - 1, 1, -1):
        a = c[k]
        c[k - 1] = c[k - 1] - a * u1
        c[k - 2] = c[k - 2] - a * u0
    zero = u1 - u1
    return (c[0] if c else zero, c[1] if len(c) > 1 else zero)


def _amul(s: tuple, t: tuple, u1: FieldElt, u0: FieldElt) -> tuple:
    r"""
    Return the product of two elements of `A = \GF{q}[t]/(t^2 + u_1t +
    u_0)`, by Karatsuba.

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic`.

    INPUT:

    - ``s``, ``t`` -- pairs of field elements

    - ``u1``, ``u0`` -- field elements

    OUTPUT: a pair of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _amul
        sage: F = GF(11)
        sage: _amul((F(0), F(1)), (F(0), F(1)), F(0), F(1))
        (10, 0)

    TESTS::

        sage: _amul((F(2), F(0)), (F(3), F(5)), F(1), F(1))
        (6, 10)
    """
    a, b = s
    c, d = t
    ac, bd = a * c, b * d
    m = (a + b) * (c + d)
    return (ac - bd * u0, m - ac - bd - bd * u1)


def _aconj(s: tuple, u1: FieldElt) -> tuple:
    r"""
    Return the conjugate of an element of `A = \GF{q}[t]/(t^2 + u_1t + u_0)`,
    which swaps the two roots of `t^2 + u_1t + u_0`.

    This is used by :meth:`HyperellipticJacobian_g2_generic._is_killed33`
    and :meth:`HyperellipticJacobian_g2_generic._eval33_divisor`.

    INPUT:

    - ``s`` -- pair of field elements

    - ``u1`` -- field element

    OUTPUT: a pair of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _aconj
        sage: F = GF(11)
        sage: _aconj((F(0), F(1)), F(3))
        (8, 10)

    TESTS::

        sage: _aconj((F(2), F(0)), F(3))
        (2, 0)
    """
    a, b = s
    return (a - b * u1, -b)


def _anorm(s: tuple, u1: FieldElt, u0: FieldElt) -> FieldElt:
    r"""
    Return the norm of an element of `A = \GF{q}[t]/(t^2 + u_1t + u_0)`.

    This is used by :func:`_ainv` and
    :meth:`HyperellipticJacobian_g2_generic._eval33_divisor`.

    INPUT:

    - ``s`` -- pair of field elements

    - ``u1``, ``u0`` -- field elements

    OUTPUT: a field element

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _anorm
        sage: F = GF(11)
        sage: _anorm((F(0), F(1)), F(0), F(1))
        1

    TESTS::

        sage: _anorm((F(3), F(0)), F(5), F(7))
        9
    """
    a, b = s
    return a * (a - b * u1) + b * b * u0


def _ainv(s: tuple, u1: FieldElt, u0: FieldElt) -> tuple:
    r"""
    Return the inverse of an element of `A = \GF{q}[t]/(t^2 + u_1t + u_0)`.

    This is used by the `(3,3)`-isogeny methods of
    :class:`HyperellipticJacobian_g2_generic`.

    INPUT:

    - ``s`` -- pair of field elements

    - ``u1``, ``u0`` -- field elements

    OUTPUT: a pair of field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _ainv, _amul
        sage: F = GF(11)
        sage: s = (F(2), F(3))
        sage: _amul(s, _ainv(s, F(1), F(4)), F(1), F(4))
        (1, 0)

    TESTS:

    A zero divisor of `A`::

        sage: _ainv((F(1), F(1)), F(0), F(-1))
        Traceback (most recent call last):
        ...
        ZeroDivisionError: zero divisor in F[t]/(u)
    """
    n = _anorm(s, u1, u0)
    if n.is_zero():
        raise ZeroDivisionError("zero divisor in F[t]/(u)")
    ni = ~n
    a, b = s
    return ((a - b * u1) * ni, -b * ni)


def _pdivmod(a: list, m: list) -> tuple[list, list]:
    r"""
    Return the quotient and remainder of the polynomial with coefficient
    list ``a`` by the monic polynomial with coefficient list ``m``.

    This is used by the `(3,3)`-gluing methods of :class:`EllipticProduct`.

    INPUT:

    - ``a`` -- list of field elements, lowest degree first

    - ``m`` -- list of field elements of a monic polynomial of degree at
      least `1`

    OUTPUT: a pair of lists, the remainder of length `\deg m`

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _pdivmod
        sage: F = GF(11)
        sage: _pdivmod([F(1), F(0), F(0), F(1)], [F(1), F(1)])
        ([1, 10, 1], [0])

    TESTS::

        sage: _pdivmod([F(3)], [F(1), F(0), F(1)])
        ([], [3, 0])
    """
    d = len(m) - 1
    r = list(a)
    if len(r) <= d:
        zero = m[0] - m[0]
        return [], r + [zero] * (d - len(r))
    q = [None] * (len(r) - d)
    for k in range(len(r) - 1, d - 1, -1):
        c = r[k]
        q[k - d] = c
        if c:
            for j in range(d):
                r[k - d + j] -= c * m[j]
    return q, r[:d]


def _pinvmod(a: list, m: list) -> list:
    r"""
    Return the inverse of the polynomial with coefficient list ``a`` modulo
    the monic polynomial with coefficient list ``m``.

    This is the extended Euclidean algorithm on coefficient lists. It is used
    by the `(3,3)`-gluing methods of :class:`EllipticProduct`.

    INPUT:

    - ``a`` -- list of field elements, of degree less than `\deg m`

    - ``m`` -- list of field elements of a monic polynomial

    OUTPUT: a list of `\deg m` field elements

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import (_pinvmod,
        ....:                                              _pdivmod, _pmul)
        sage: F = GF(11); m = [F(1), F(0), F(2), F(1)]
        sage: b = _pinvmod([F(3), F(1)], m)
        sage: _pdivmod(_pmul(b, [F(3), F(1)]), m)[1]
        [1, 0, 0]

    TESTS::

        sage: _pinvmod([F(0), F(1)], [F(0), F(1), F(1)])
        Traceback (most recent call last):
        ...
        ZeroDivisionError: not invertible modulo m
    """
    d = len(m) - 1
    zero, one = m[0] - m[0], m[-1]
    r0, r1 = list(m), _trim(a)
    s0, s1 = [zero], [one]
    while len(r1) > 1:
        # r0 = qt r1 + rem
        il = ~r1[-1]
        r = list(r0)
        qt = [zero] * (len(r) - len(r1) + 1)
        for k in range(len(r) - 1, len(r1) - 2, -1):
            c = r[k] * il
            qt[k - len(r1) + 1] = c
            for j in range(len(r1)):
                r[k - len(r1) + 1 + j] -= c * r1[j]
        r0, r1 = r1, _trim(r[:len(r1) - 1])
        s0, s1 = s1, _padd(s0, [-c for c in _pmul(qt, s1)])
    if not r1:
        raise ZeroDivisionError("not invertible modulo m")
    ic = ~r1[0]
    out = [c * ic for c in s1][:d]
    return out + [zero] * (d - len(out))


def _common_root(qs: list) -> FieldElt | None:
    r"""
    Return the common root of quadratics `At^2 + Bt + C`, given as triples
    `(A, B, C)`, or ``None`` if they have none or more than one.

    Two quadratics with exactly one common root `t` give `t = (A_1C_2 -
    A_2C_1)/(A_2B_1 - A_1B_2)`, and the others are checked.

    This is used by :meth:`EllipticProduct._glue33_covers`.

    INPUT:

    - ``qs`` -- list of triples of field elements

    OUTPUT: a field element or ``None``

    EXAMPLES::

        sage: from abelian_surface.abelian_surface import _common_root
        sage: F = GF(11)
        sage: _common_root([(F(1), F(-3), F(2)), (F(1), F(-5), F(6))])
        2

    TESTS::

        sage: _common_root([(F(1), F(-3), F(2)), (F(1), F(-3), F(2))]) is None
        True
    """
    for i in range(len(qs)):
        for j in range(i + 1, len(qs)):
            (A1, B1, C1), (A2, B2, C2) = qs[i], qs[j]
            den = A2 * B1 - A1 * B2
            if den.is_zero():
                continue
            t = (A1 * C2 - A2 * C1) / den
            if all(((A * t + B) * t + C).is_zero() for A, B, C in qs):
                return t
    return None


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

        By default, the isogeny is computed as a chain of `(2,2)`-isogenies
        by :meth:`_isogeny_chain`: each step is a Richelot, splitting, gluing,
        product or anti-isometry step, chosen by the ``isogeny22`` method of
        its domain.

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
          check costs `O(1)` per step (see :meth:`_isogeny_chain`), so it can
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
            <class '...GluingIsogeny'>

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
        """
        if algorithm is None or algorithm == 'chain':
            return self._isogeny_chain(kernel_gens, check=check)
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

    def _isogeny_chain(
        self,
        kernel_gens: KernelGens,
        check: bool = True
    ) -> AbelianSurfaceHom:
        r"""
        Return the isogeny from ``self`` with kernel generated by
        ``kernel_gens``, as a chain of `(2,2)`-isogenies.

        This is the implementation of :meth:`AbelianSurface.isogeny`.

        - Two generators `(P, Q)`, both of order `2^n`, generating a maximal
          isotropic subgroup of `\mathcal{A}[2^n]`, give a `(2^n,
          2^n)`-isogeny. At each step the kernel of the next `(2,2)`-isogeny is
          `(2^{m-1} P, 2^{m-1} Q)`, where `2^m` is the current order of `P` and
          `Q`; `P` and `Q` are then pushed through it, so `n` steps are needed.

        - Three generators `(P, Q, R)` of orders `(2^e, 2^{e-f}, 2^f)` give a
          `(2^e, 2^{e-f}, 2^f)`-isogeny: first the `(2^{e-f}, 2^{e-f})`-isogeny
          `\varphi_1` with kernel `(2^f P, Q)`, then the `(2^f, 2^f)`-isogeny
          with kernel `(\varphi_1(P), \varphi_1(R))`.

        Each `(2,2)`-step is computed by the ``isogeny22`` method of its
        domain, which chooses between
        :meth:`~HyperellipticJacobian_g2_generic.richelot22`,
        :meth:`~HyperellipticJacobian_g2_generic.split22`,
        :meth:`~EllipticProduct.product22` and
        :meth:`~EllipticProduct.gluing22`, and passes to an extension of the
        base field when the kernel of the step is not rational. The steps are
        composed with ``*``.

        With ``check=True``, every step checks that its kernel is two distinct
        nonzero points of order `2` spanning an isotropic subgroup
        (:meth:`AbelianSurface._check_kernel_22`, `O(1)` per step), and the
        orders of the generators are checked. This proves that the kernel is a
        maximal isotropic subgroup of the stated shape: the composite of the
        steps is then a polarised isogeny of degree `2^{2n}` (resp. `2^{2e}`)
        which kills ``kernel_gens``, and independence at each step shows that
        ``kernel_gens`` generate a subgroup of that size, so the subgroup is
        its whole kernel, which is maximal isotropic.

        This is used by :meth:`AbelianSurface.isogeny` (the default algorithm).

        INPUT:

        - ``kernel_gens`` -- tuple of two or three points of ``self``, as above

        - ``check`` -- boolean (default: ``True``); whether to check that the
          kernel is maximal isotropic of the stated shape, as above

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `2^n`, resp.
        `2^e`

        EXAMPLES:

        A `(2^5, 2^5)`-isogeny from a product of elliptic curves, with an
        isotropic kernel which is not a product::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: T = [T for T in E(0).division_points(3) if T][0]
            sage: E3 = E.isogeny(T).codomain()
            sage: P1, Q1 = E.torsion_basis(2^5)
            sage: P2, Q2 = E3.torsion_basis(2^5)
            sage: e1, e2 = P1.weil_pairing(Q1, 2^5), P2.weil_pairing(Q2, 2^5)
            sage: c = (~e1).log(e2)  # so that e1 * e2^c = 1
            sage: A = EllipticProduct(E, E3)
            sage: K = (A(P1, P2), A(Q1, c * Q2))
            sage: φ = A._isogeny_chain(K); φ
            (32,32)-isogeny from The Cartesian product of (...) to ...
            sage: [φ(G) == φ.codomain()() for G in K]
            [True, True]
            sage: S, T = A.lift_xx(F(3), F(5)), A.lift_xx(F(7), F(11))
            sage: φ(S + T) == φ(S) + φ(T)
            True

        A `(2^5, 2^3, 2^2)`-isogeny::

            sage: X, Y, Z = A(P1, P2), A(Q1, c * Q2), A(P1, E3(0))
            sage: K = (X, 4 * Y, 8 * Z)
            sage: [A.two_power_order_exponent(G) for G in K]
            [5, 3, 2]
            sage: φ = A._isogeny_chain(K); φ.degrd()
            32
            sage: [φ(G) == φ.codomain()() for G in K]
            [True, True, True]

        TESTS::

            sage: A._isogeny_chain((A(P1, P2), A(2 * Q1, E3(0))))
            Traceback (most recent call last):
            ...
            ValueError: the kernel generators must have the same order
            sage: A._isogeny_chain((X, Y, Z))
            Traceback (most recent call last):
            ...
            ValueError: the orders of the kernel generators must be
            (2^e, 2^(e-f), 2^f)
            sage: A._isogeny_chain((A.zero(), A.zero())).degrd()
            1
        """
        kernel_gens = tuple(kernel_gens)
        ns = [self.two_power_order_exponent(G) for G in kernel_gens]
        if len(kernel_gens) == 2:
            if ns[0] != ns[1]:
                raise ValueError("the kernel generators must have the same "
                                 "order")
            return self._isogeny_2n2n(kernel_gens, ns[0], kernel_gens, check)
        if len(kernel_gens) != 3:
            raise ValueError("there must be two or three kernel generators")
        e, ef, f = ns
        if ef != e - f or f > e:
            raise ValueError("the orders of the kernel generators must be "
                             "(2^e, 2^(e-f), 2^f)")
        P, Q, R = kernel_gens
        φ1 = self._isogeny_2n2n((2 ** f * P, Q), e - f, kernel_gens, check)
        P1, R1 = φ1(P), φ1(R)
        if check and (self.two_power_order_exponent(P1) != f
                      or self.two_power_order_exponent(R1) != f):
            raise ValueError("the kernel is not of type (2^e, 2^(e-f), 2^f)")
        φ2 = φ1.codomain()._isogeny_2n2n((P1, R1), f, kernel_gens, check)
        return φ1.post_compose(φ2, kernel_gens)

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

        See :meth:`_isogeny_chain`.

        This is used by :meth:`AbelianSurface.isogeny`, through
        :meth:`_isogeny_chain`.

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
        """
        kernel_gens = tuple(kernel_gens)
        n = max((self.two_power_order_exponent(G) for G in kernel_gens),
                default=0)
        if n <= 1:
            return all(self._weil_pairing_2(G, H) == 1
                       for G, H in combinations(kernel_gens, 2))
        return self._is_isotropic(kernel_gens, n)

    def _is_isotropic(self, kernel_gens: KernelGens, n: Integer) -> bool:
        r"""
        Return whether ``kernel_gens``, of exponent `2^n`, generate an
        isotropic subgroup, using :meth:`weil_pairing`.

        This is used by :meth:`AbelianSurface.is_isotropic`.

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: T = [T for T in E(0).division_points(3) if T][0]
            sage: E3 = E.isogeny(T).codomain()
            sage: P1, Q1 = E.torsion_basis(8)
            sage: P2, Q2 = E3.torsion_basis(8)
            sage: c = (~P1.weil_pairing(Q1, 8)).log(P2.weil_pairing(Q2, 8))
            sage: A = EllipticProduct(E, E3)
            sage: K = (A(P1, P2), A(Q1, c * Q2))
            sage: A._is_isotropic(K, 3)
            True
            sage: γ = A.isogeny22(tuple(4 * G for G in K))
            sage: J = γ.codomain()
            sage: J._is_isotropic(tuple(γ(G) for G in K), 2)
            True
            sage: J._is_isotropic((γ(K[0]), γ(A(Q1, (c + 2) * Q2))), 2)
            False

        TESTS::

            sage: A._is_isotropic((A(P1, E3(0)), A(Q1, E3(0))), 3)
            False
            sage: J._is_isotropic((γ(K[0]),) * 4, 2)
            True
        """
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

    @staticmethod
    @cache
    def _lagrangian_subspaces33() -> tuple:
        r"""
        Return bases of the `40` Lagrangian planes of `\GF{3}^4` with the
        standard symplectic form `\begin{pmatrix} 0 & I \\ -I & 0
        \end{pmatrix}`.

        The planes which are products of a line in the span of `e_1, e_3`
        and a line in the span of `e_2, e_4` come first; for a symplectic
        basis of an :class:`EllipticProduct`, these are the products of
        subgroups of the two factors.

        This is used by :meth:`max_iso_33_subgroup_gens`.

        OUTPUT: a tuple of `40` pairs of integer vectors

        EXAMPLES::

            sage: Ls = AbelianSurface._lagrangian_subspaces33(); len(Ls)
            40
            sage: Ls[0]
            ((0, 0, 1, 0), (0, 0, 0, 1))

        TESTS::

            sage: Ω = matrix(GF(3), [[0, 0, 1, 0], [0, 0, 0, 1],
            ....:                    [-1, 0, 0, 0], [0, -1, 0, 0]])
            sage: all(vector(GF(3), a) * Ω * vector(GF(3), b) == 0
            ....:     for a, b in Ls)
            True
        """
        F3 = GF(3)
        Ω = matrix(F3, [[0, 0, 1, 0], [0, 0, 0, 1],
                        [-1, 0, 0, 0], [0, -1, 0, 0]])
        out = []
        for W in VectorSpace(F3, 4).subspaces(2):
            a, b = W.basis()
            if a * Ω * b:
                continue
            span = [i * a + j * b for i in range(3) for j in range(3)]
            v1 = [v for v in span if v and not v[1] and not v[3]]
            v2 = [v for v in span if v and not v[0] and not v[2]]
            if v1 and v2:
                # a product: a generator of each factor
                a, b = min(v1), min(v2)
            out.append((not (v1 and v2), tuple(int(c) for c in a),
                        tuple(int(c) for c in b)))
        out.sort()
        return tuple((a, b) for _, a, b in out)

    @cached_method
    def max_iso_33_subgroup_gens(self) -> tuple[KernelGens, ...]:
        r"""
        Return generators of the `40` maximal isotropic subgroups of the
        `3`-torsion of ``self``.

        These are the kernels of the `(3,3)`-isogenies from ``self`` (see
        ``isogeny33``). They are found from :meth:`symplectic_torsion_basis`,
        so the `3`-torsion must be rational. For an :class:`EllipticProduct`,
        the `16` products of subgroups of the two factors come first.

        OUTPUT: a tuple of `40` pairs of points of order `3`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: Ks = J.max_iso_33_subgroup_gens(); len(Ks)
            40
            sage: P, Q = Ks[0]; 3 * P == 3 * Q == J()
            True
            sage: J.weil_pairing(P, Q, 3)
            1

        TESTS::

            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: Ks = A.max_iso_33_subgroup_gens()
            sage: all(not P[1] and not Q[0] for P, Q in Ks[:16])
            True
            sage: len({frozenset(a * P + b * Q for a in range(3)
            ....:                for b in range(3)) for P, Q in Ks})
            40
        """
        basis = self.symplectic_torsion_basis(3)
        out = []
        for rows in self._lagrangian_subspaces33():
            out.append(tuple(sum(c * P for c, P in zip(row, basis) if c)
                             or self() for row in rows))
        return tuple(out)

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
            m1 = (F(1), -α2, F(1), -α1)  # Möbius transformation coefficients
        else:
            if g2.degree() == 1:
                g1, g2 = g2, g1
            elif g3.degree() == 1:
                g1, g3 = g3, g1
            α = -g1[0] / g1[1]
            Δ = δ = F(1)
            m1 = (F(1), -α, F(0), F(1))  # Möbius transformation coefficients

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

        OUTPUT: a :class:`RichelotIsogeny` whose codomain has type-2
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
        ψ = RichelotIsogeny(self, codomain, kernel_gens, φ)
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

        OUTPUT: a :class:`SplittingIsogeny`, or an :class:`AbelianSurfaceHom`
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
        ψ = SplittingIsogeny(self, codomain, kernel_gens, φ)
        ψ._dual_ingredients['kernel'] = tuple(
            codomain(E1.lift_x(-r1), E2.lift_x(-r2)) for r1, r2 in
            ((H10 * H21 * H31, H11 * H20 * H30),
             (H20 * H11 * H31, H21 * H10 * H30)))
        return ψ

    def transform_to_quintic(
        self,
        root: FieldElt | None = None
    ) -> AbelianSurfaceIsomorphism:
        r"""
        Return an isomorphism from ``self`` to the Jacobian of a quintic model
        of `\mathcal{C}`, which moves the Weierstraß point `(r, 0)` to
        infinity.

        This is the isomorphism induced by `(x, y) \mapsto (1/(x - r), y/(x -
        r)^3)` (see :meth:`mobius_isomorphism`), onto `Y^2 = g(X)` with `g(X)
        = X^6 f(r + 1/X)`, a quintic since `f(r) = 0`. The point at infinity
        of a quintic model goes to `(0, 0)`. If all roots of `f` are
        rational, those of `g` are passed on to the codomain.

        INPUT:

        - ``root`` -- element of the base field or ``None`` (default:
          ``None``); a root `r` of `f`. If ``None``, the first rational root
          in :meth:`roots` is used, and the identity of ``self`` is returned
          if `f` has degree `5`.

        OUTPUT: an :class:`AbelianSurfaceIsomorphism`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: γ = J.transform_to_quintic(); γ.codomain()
            Jacobian of Hyperelliptic Curve over Finite Field in ω of size
            47^2 defined by y^2 = ...
            sage: γ.codomain().polynomial().degree()
            5
            sage: D = J.random_element()
            sage: γ(2 * D) == 2 * γ(D) and γ.dual()(γ(D)) == D
            True

        A quintic model with another Weierstraß point at infinity::

            sage: J5 = γ.codomain(); r = J5.roots()[0]
            sage: δ = J5.transform_to_quintic(r)
            sage: δ.codomain().polynomial().degree()
            5
            sage: E = J5.random_element(); δ(E + E) == δ(E) + δ(E)
            True

        TESTS::

            sage: J5.transform_to_quintic()(E) == E
            True
            sage: J5.transform_to_quintic(F(5))
            Traceback (most recent call last):
            ...
            ValueError: 5 is not a root of the polynomial of the curve
        """
        f = self._poly
        F, Fx, _ = self._Fx
        if root is None:
            if f.degree() == 5:
                ι = self.isomorphism(self, lambda P: P)
                ι._dual_ingredients['identity'] = True
                return ι
            try:
                root = next(F(r) for r in self.roots() if r is not None
                            and F.has_coerce_map_from(r.parent()))
            except StopIteration:
                raise ValueError("the curve has no rational Weierstraß "
                                 "point") from None
        r = F(root)
        if f(r):
            raise ValueError(f"{r} is not a root of the polynomial of the "
                             f"curve")
        # g = sum_k f_k (rX + 1)^k X^(6 - k), on coefficient lists
        g = [F.zero()] * 7
        power = [F.one()]  # (rX + 1)^k
        for k in range(7):
            c = f[k]
            if c:
                for j, b in enumerate(power):
                    g[6 - k + j] += c * b
            power = _padd([F.zero()] + [r * b for b in power], power)
        roots = None
        if self.splitting_field() is F:
            finite = [~(F(s) - r) for s in self.roots()
                      if s is not None and F(s) != r]
            if self._poly.degree() == 5:
                finite.append(F.zero())
            roots = tuple(sorted(finite)) + (None,)
        codomain = HyperellipticJacobian_g2_generic(Fx(g), roots=roots)
        return self.mobius_isomorphism(codomain, (F.zero(), F.one(),
                                                  F.one(), -r), F.one())

    def isogeny33(self, kernel_gens: KernelGens) -> AbelianSurfaceHom:
        r"""
        Return the `(3,3)`-isogeny from ``self`` with kernel generated by
        ``kernel_gens``.

        The isogeny is computed in Mumford coordinates only, with no Kummer
        surface or theta coordinates. Depending on the codomain, it is

        - :meth:`jacobian33`, if the codomain is a Jacobian;
        - :meth:`split33`, if the codomain is a product of elliptic curves.

        The type of the codomain is read off from the zeros of a theta
        function at the `2`-torsion points (see :meth:`_two_torsion_zeros33`),
        which for a product also gives the partition of the Weierstraß points
        that :meth:`split33` needs.

        Both need a quintic model with rational Weierstraß points. On a sextic
        model, :meth:`transform_to_quintic` is applied first. If the kernel or
        the Weierstraß points are only defined over an extension of the base
        field, the isogeny is computed there; divisor classes of ``self`` are
        base changed automatically.

        INPUT:

        - ``kernel_gens`` -- pair of divisor classes generating a maximal
          isotropic subgroup of the `3`-torsion, e.g. an entry of
          :meth:`max_iso_33_subgroup_gens`

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `3`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: Ks = J.max_iso_33_subgroup_gens(); len(Ks)
            40
            sage: φ = J.isogeny33(Ks[0]); φ
            (3,3)-isogeny from Jacobian of Hyperelliptic Curve over Finite
            Field in ω of size 47^2 defined by y^2 = x^6 + 1 to ...
            sage: all(φ(G) == φ.codomain()() for G in Ks[0])
            True
            sage: D = J.random_element(); φ(2 * D) == 2 * φ(D)
            True

        Some of the codomains can be products of elliptic curves::

            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J5 = HyperellipticJacobian_g2_generic(f)
            sage: kinds = [type(J5.isogeny33(K)).__name__
            ....:          for K in J5.max_iso_33_subgroup_gens()]
            sage: sorted((k, kinds.count(k)) for k in set(kinds))
            [('JacobianIsogeny33', 37), ('SplittingIsogeny33', 3)]

        TESTS:

        A kernel over an extension::

            sage: J1 = HyperellipticJacobian_g2_generic(polygen(GF(47))^6 + 1)
            sage: G = J1.change_ring(F).max_iso_33_subgroup_gens()[0]
            sage: φ = J1.isogeny33(G); φ.domain() is J1
            True
            sage: all(φ(T) == φ.codomain()() for T in G)
            True
        """
        F = self.base_ring()
        K = self._point_field(kernel_gens[0])
        if not (K is F or F.has_coerce_map_from(K)):
            return self._via_extension(K, 'isogeny33', kernel_gens)
        L = self.splitting_field()
        if L is not F:
            return self._via_extension(L, 'isogeny33', kernel_gens)
        if self._poly.degree() == 6:
            γ = self.transform_to_quintic()
            φ = γ.codomain().isogeny33(tuple(γ(G) for G in kernel_gens))
            return γ.post_compose(φ, kernel_gens)
        data = self._kernel33_data(kernel_gens)
        Gs = self._section_numerators33(data)
        if Gs is not None:
            es = data[1]
            zeros = self._two_torsion_zeros33(es, Gs)
            if not zeros:
                candidates = self._u_from_section33(data, Gs)
                if candidates:
                    try:
                        return self.jacobian33(kernel_gens, data, candidates)
                    except ArithmeticError:
                        pass
            elif len(zeros) == 1:
                # the codomain is a product of elliptic curves
                i, j = zeros[0]
                try:
                    return self.split33(kernel_gens, data, (es[i], es[j]))
                except (ArithmeticError, ValueError):
                    pass
        # fallback: the square pencils
        candidates = self._u_candidates33(data)
        if candidates is None:
            # the kernel conditions lost rank for this model: move another
            # Weierstraß point to infinity
            for r in self.roots()[:5]:
                γ = self.transform_to_quintic(r)
                J = γ.codomain()
                Ks = tuple(γ(G) for G in kernel_gens)
                if J._u_candidates33(J._kernel33_data(Ks)) is not None:
                    return γ.post_compose(J.isogeny33(Ks), kernel_gens)
            raise ArithmeticError("the kernel conditions have rank < 3 on "
                                  "every quintic model")
        if candidates:
            try:
                return self.jacobian33(kernel_gens, data, candidates)
            except ArithmeticError:
                pass
        return self.split33(kernel_gens, data)

    def _kernel33_data(self, kernel_gens: KernelGens) -> tuple:
        r"""
        Return the data of the kernel of a `(3,3)`-isogeny which
        :meth:`jacobian33` and :meth:`split33` use.

        Up to sign, the eight nonzero elements of the kernel `K = \langle T_1,
        T_2 \rangle` are `\pm T_1`, `\pm T_2`, `\pm(T_1 + T_2)` and `\pm(T_1 -
        T_2)`, and only their polynomials `u_T` are needed. If `u_{T_1}` and
        `u_{T_2}` are coprime of degree `2`, the polynomials `u` of `T_1 \pm
        T_2` come from one composition step in plain field arithmetic (see
        :meth:`_u_of_sum_and_difference33`), with no group operation.

        This is used by :meth:`isogeny33`, :meth:`jacobian33` and
        :meth:`split33`.

        INPUT:

        - ``kernel_gens`` -- pair of divisor classes of order `3`

        OUTPUT: a tuple ``(fl, es, us, gens, (T1, T2))``, where ``fl`` is the
        coefficient list of `f`, ``es`` the list of the five roots of `f`,
        ``us`` the list of the distinct pairs `(u_0, u_1)` with `u_T = x^2 +
        u_1x + u_0`, and ``gens`` the list of the Mumford coefficients `(u_1,
        u_0, v_1, v_0)` of `T_1` and `T_2`

        Usually ``us`` has four entries. It has fewer when two kernel elements
        share `u`, with supports `P + Q` and `P + \bar{Q}`: on `y^2 = x^6 + 1`
        over `\GF{47^2}`, 1 of the 40 kernels gives three.

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: J = J.transform_to_quintic().codomain()
            sage: G = J.max_iso_33_subgroup_gens()[0]
            sage: fl, es, us, gens, Ts = J._kernel33_data(G)
            sage: len(fl), len(es), len(gens), len(us) in (3, 4)
            (6, 5, 2, True)

        TESTS::

            sage: J._kernel33_data((G[0], 2 * G[0]))
            Traceback (most recent call last):
            ...
            ValueError: the generators do not span a group of order 9
            sage: J6 = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: J6._kernel33_data(G)
            Traceback (most recent call last):
            ...
            ValueError: a quintic model is needed (see transform_to_quintic)
        """
        f = self._poly
        F = self.base_ring()
        if f.degree() != 5:
            raise ValueError("a quintic model is needed (see "
                             "transform_to_quintic)")
        if F.characteristic() <= 3:
            raise ValueError("the characteristic must be at least 5")
        if self.splitting_field() is not F:
            raise ValueError("the Weierstraß points must be rational")
        es = [F(r) for r in self.roots() if r is not None]
        fl = f.padded_list(6)
        T1, T2 = kernel_gens
        (u1, v1), (u2, v2) = T1.uv(), T2.uv()
        us = None
        if u1.degree() == 2 and u2.degree() == 2:
            r = self._u_of_sum_and_difference33(
                fl, (u1[1], u1[0], v1[1], v1[0]),
                (u2[1], u2[0], v2[1], v2[0]))
            if r is not None:
                # coprime u's and two results of degree 2: for T1, T2 of
                # order 3, the eight elements ±T1, ±T2, ±(T1 ± T2) are then
                # distinct
                us = [(u1[0], u1[1]), (u2[0], u2[1])] + r
        if us is None:
            pts = [T.uv() for T in (T1, T2, T1 + T2, T1 - T2)]
            signed = set()
            for u, v in pts:
                if u.degree() == 0:
                    raise ValueError("the generators do not span a group of "
                                     "order 9")
                signed.update(((u, v), (u, -v)))
            if len(signed) != 8:
                raise ValueError("the generators do not span a group of "
                                 "order 9")
            us = [(u[0], u[1]) for u, _ in pts if u.degree() == 2]
        distinct = []
        for u0, u1 in us:
            if not any(u0 == a and u1 == b for a, b in distinct):
                distinct.append((u0, u1))
        if any(T.uv()[0].degree() != 2 for T in (T1, T2)):
            raise ValueError("the generators must have deg u = 2")
        gens = [(u[1], u[0], v[1], v[0]) for u, v in (T1.uv(), T2.uv())]
        return fl, es, distinct, gens, (T1, T2)

    @staticmethod
    def _sum_and_difference33(
        fl: list,
        D1: tuple[FieldElt, ...],
        D2: tuple[FieldElt, ...]
    ) -> list | None:
        r"""
        Return the Mumford coefficients of `D_1 + D_2` and of `D_1 - D_2`,
        for reduced divisor classes `D_i` with coprime `u`'s of degree `2`.

        One composition and reduction step of Cantor's algorithm, in plain
        field arithmetic: `v_3 = v_1 + u_1 (u_1^{-1}(\pm v_2 - v_1) \bmod
        u_2)`, `u' = (f - v_3^2)/(u_1u_2)`, made monic, and `v' = -v_3 \bmod
        u'`.

        This is used by :meth:`_u_of_sum_and_difference33` and
        :meth:`_u_from_section33`.

        INPUT:

        - ``fl`` -- coefficient list of `f`, of length `6`

        - ``D1``, ``D2`` -- tuples `(a_1, a_0, b_1, b_0)` for `\langle x^2 +
          a_1x + a_0, b_1x + b_0 \rangle`

        OUTPUT: a list of two tuples `(u_1, u_0, v_1, v_0)`, or ``None`` if
        the `u`'s have a common root or a result has degree less than `2`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = Jac(x^5 + 3*x + 1)
            sage: D, E = J.random_element(), J.random_element()
            sage: def mumford(D):
            ....:     u, v = D.uv()
            ....:     return (u[1], u[0], v[1], v[0])
            sage: r = Jac._sum_and_difference33(J.polynomial().padded_list(6),
            ....:                               mumford(D), mumford(E))
            sage: r is None or r == [mumford(D + E), mumford(D - E)]
            True

        TESTS::

            sage: Jac._sum_and_difference33(J.polynomial().padded_list(6),
            ....:                           mumford(D), mumford(D)) is None
            True
        """
        a1, a0, b1, b0 = D1
        c1, c0, d1, d0 = D2
        s1, s0 = a1 - c1, a0 - c0  # u1 mod u2
        N = s0 * s0 - c1 * s0 * s1 + c0 * s1 * s1  # its norm mod u2
        if N.is_zero():
            return None
        iN = ~N
        i1, i0 = -s1 * iN, (s0 - c1 * s1) * iN  # u1^(-1) mod u2
        U = [a0 * c0, a0 * c1 + a1 * c0, a0 + a1 * c1 + c0, a1 + c1]
        out = []
        for e1, e0 in ((d1, d0), (-d1, -d0)):
            w1, w0 = e1 - b1, e0 - b0
            t2 = i1 * w1
            k1 = i1 * w0 + i0 * w1 - c1 * t2
            k0 = i0 * w0 - c0 * t2
            # v3 = v1 + u1 (k1 x + k0)
            v = [b0 + a0 * k0, b1 + a0 * k1 + a1 * k0, k0 + a1 * k1, k1]
            g = list(fl) + [fl[0] - fl[0]]  # f - v3^2
            for i in range(4):
                for j in range(4):
                    g[i + j] -= v[i] * v[j]
            # exact division by u1 u2 (monic of degree 4)
            q2 = g[6]
            if q2.is_zero():
                return None
            q1 = g[5] - q2 * U[3]
            q0 = g[4] - q2 * U[2] - q1 * U[3]
            iq = ~q2
            u1, u0 = q1 * iq, q0 * iq
            # v' = -(v3 mod u'), with x^3 = (u1^2 - u0) x + u1 u0 mod u'
            out.append((u1, u0,
                        v[2] * u1 - v[1] - v[3] * (u1 * u1 - u0),
                        v[2] * u0 - v[0] - v[3] * u1 * u0))
        return out

    @staticmethod
    def _u_of_sum_and_difference33(
        fl: list,
        D1: tuple[FieldElt, ...],
        D2: tuple[FieldElt, ...]
    ) -> list | None:
        r"""
        Return the polynomials `u` of `D_1 + D_2` and of `D_1 - D_2`, for
        reduced divisor classes `D_i` with coprime `u`'s of degree `2`.

        This is :meth:`_sum_and_difference33` without the `v`'s.

        This is used by :meth:`_kernel33_data`.

        INPUT:

        - ``fl`` -- coefficient list of `f`, of length `6`

        - ``D1``, ``D2`` -- tuples `(a_1, a_0, b_1, b_0)` for `\langle x^2 +
          a_1x + a_0, b_1x + b_0 \rangle`

        OUTPUT: a list of two pairs `(u_0, u_1)`, or ``None`` if the `u`'s
        have a common root or a result has degree less than `2`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = Jac(x^5 + 3*x + 1)
            sage: D, E = J.random_element(), J.random_element()
            sage: (u1, v1), (u2, v2) = D.uv(), E.uv()
            sage: r = Jac._u_of_sum_and_difference33(
            ....:     J.polynomial().padded_list(6),
            ....:     (u1[1], u1[0], v1[1], v1[0]),
            ....:     (u2[1], u2[0], v2[1], v2[0]))
            sage: r is None or (r[0] == tuple((D + E).uv()[0].list()[:2])
            ....:               and r[1] == tuple((D - E).uv()[0].list()[:2]))
            True

        TESTS::

            sage: d = (u1[1], u1[0], v1[1], v1[0])
            sage: Jac._u_of_sum_and_difference33(
            ....:     J.polynomial().padded_list(6), d, d) is None
            True
        """
        r = HyperellipticJacobian_g2_generic._sum_and_difference33(fl, D1, D2)
        return None if r is None else [(u0, u1) for u1, u0, _, _ in r]

    @staticmethod
    def _even_basis33(fl: list, D: tuple[FieldElt, ...]) -> list:
        r"""
        Return the values at a divisor class `D` of a basis of the even
        functions in `L(3\Theta)`, where `\Theta` is the theta divisor `\{[P
        - \infty]\}`.

        For `D = \langle x^2 + u_1x + u_0, v_1x + v_0 \rangle` on `y^2 =
        f(x)` with `\deg f = 5`, the basis is `1, u_1, u_0, k_4, w_8`, where

        .. MATH::

            k_4 = f_5(u_1u_0 - u_1^3) - v_1^2 + f_4u_1^2, \quad
            w_8 = f_5(f_5u_1^2u_0 + v_1v_0 - f_4u_1^3) - f_4v_1^2 +
            f_4^2u_1^2.

        Together with the odd functions `v_1, v_0, u_0v_1 - u_1v_0` and one
        of weight `9`, these span `L(3\Theta)`, which has dimension `9`.

        This is used by :meth:`_kernel_section33`.

        INPUT:

        - ``fl`` -- coefficient list of `f`, of length `6`

        - ``D`` -- tuple `(u_1, u_0, v_1, v_0)`

        OUTPUT: a list of five field elements

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(101)
            sage: x = polygen(F)
            sage: J = Jac(2*x^5 + 3*x^4 + x + 7)
            sage: D = J.random_element()
            sage: (u, v), (_, w) = D.uv(), (-D).uv()
            sage: fl = J.polynomial().padded_list(6)
            sage: b = Jac._even_basis33(fl, (u[1], u[0], v[1], v[0]))
            sage: b == Jac._even_basis33(fl, (u[1], u[0], w[1], w[0]))
            True
            sage: len(b), b[:3] == [1, u[1], u[0]]
            (5, True)
        """
        u1, u0, v1, v0 = D
        f4, f5 = fl[4], fl[5]
        s = u1 * u1
        c = s * u1
        t = v1 * v1
        return [f5.parent().one(), u1, u0,
                f5 * (u1 * u0 - c) - t + f4 * s,
                f5 * (f5 * s * u0 + v1 * v0 - f4 * c) - f4 * t + f4 * f4 * s]

    @staticmethod
    def _kernel_section33(fl: list, Ds: list, F: FiniteField) -> list | None:
        r"""
        Return the coefficients of the even function `h \in L(3\Theta)`
        which vanishes on the kernel of a `(3,3)`-isogeny, in the basis of
        :meth:`_even_basis33`.

        The divisor of `h` is `\phi^*\Theta' - 3\Theta`, where `\Theta'` is
        the theta divisor `\{[P' - \infty']\}` of the codomain. The function
        `h` is the unique even element of `L(3\Theta)`, up to scaling, which
        vanishes at `T_1, T_2, T_1 + T_2, T_1 - T_2`; being even, it then
        vanishes on the whole kernel minus `0`.

        This is used by :meth:`_section_numerators33`.

        INPUT:

        - ``fl`` -- coefficient list of `f`, of length `6`

        - ``Ds`` -- list of the four tuples `(u_1, u_0, v_1, v_0)` of `T_1,
          T_2, T_1 + T_2, T_1 - T_2`

        - ``F`` -- the base field

        OUTPUT: a list of five elements of ``F``, or ``None`` if the
        conditions have rank less than `4`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = Jac(x^6 + 1).transform_to_quintic().codomain()
            sage: T1, T2 = J.max_iso_33_subgroup_gens()[0]
            sage: fl = J.polynomial().padded_list(6)
            sage: def mumford(D):
            ....:     u, v = D.uv()
            ....:     return (u[1], u[0], v[1], v[0])
            sage: Ds = [mumford(T) for T in (T1, T2, T1 + T2, T1 - T2)]
            sage: c = Jac._kernel_section33(fl, Ds, F)
            sage: def h(D):
            ....:     return sum(a * b for a, b in
            ....:                zip(c, Jac._even_basis33(fl, mumford(D))))
            sage: [h(a * T1 + b * T2) for a in range(3) for b in range(3)
            ....:  if a or b]
            [0, 0, 0, 0, 0, 0, 0, 0]
            sage: h(J.random_element()) != 0
            True

        TESTS::

            sage: Jac._kernel_section33(fl, Ds[:3], F) is None
            True
        """
        rows = [HyperellipticJacobian_g2_generic._even_basis33(fl, D)
                for D in Ds]
        ker, _ = _rref_kernel(rows, 5, F)
        return ker[0] if len(ker) == 1 else None

    @staticmethod
    def _section_on_translate33(fl: list, c: list, e: FieldElt) -> list:
        r"""
        Return the numerator of the even function of :meth:`_even_basis33`
        with coefficients ``c``, restricted to a translate of the curve by a
        `2`-torsion point.

        For `P = (x, y)` on the curve and a Weierstraß point `W = (e, 0)`,

        .. MATH::

            h([P + W - 2\infty]) = G(x)/(x - e), \quad \deg G \leq 2,

        for every `h = c_0 + c_1u_1 + c_2u_0 + c_3k_4 + c_4w_8`. In closed
        form, `G = c_0(x - e) + c_1(e^2 - x^2) + c_2(ex^2 - e^2x) -
        c_3(S_0 + S_1x + S_2x^2) - c_4(f_5e + f_4)(R_0 + S_1x + R_2x^2)`
        with

        .. MATH::

            S_2 = f_5e^2 + f_3, \quad S_1 = 2f_5e^3 + 2f_4e^2 + f_3e + f_2,
            \quad S_0 = eS_1 + f_1, \quad R_0 = S_0 - f_5e^4, \quad R_2 =
            S_2 + f_5e^2.

        This is used by :meth:`_section_numerators33`.

        INPUT:

        - ``fl`` -- coefficient list of `f`, of length `6`

        - ``c`` -- list of five field elements

        - ``e`` -- a root of `f`

        OUTPUT: the coefficient list of `G`, of length `3`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF((101, 2))
            sage: x = polygen(F)
            sage: J = Jac(3*(x - 1)*(x - 2)*(x - 3)*(x - 4)*(x - 5))
            sage: fl = J.polynomial().padded_list(6)
            sage: c = [F.random_element() for _ in range(5)]
            sage: G = Jac._section_on_translate33(fl, c, F(2))
            sage: for x0 in (F(7), F(9), F(11)):
            ....:     u, v = J.lift_xx(x0, F(2)).uv()
            ....:     b = Jac._even_basis33(fl, (u[1], u[0], v[1], v[0]))
            ....:     h = sum(a * t for a, t in zip(c, b))
            ....:     print(h == (G[0] + G[1]*x0 + G[2]*x0^2) / (x0 - 2))
            True
            True
            True
        """
        f1, f2, f3, f4, f5 = fl[1:]
        c0, c1, c2, c3, c4 = c
        e2 = e * e
        S2 = f5 * e2 + f3
        S1 = ((f5 + f5) * e + f4 + f4) * e2 + f3 * e + f2
        S0 = S1 * e + f1
        m = c4 * (f5 * e + f4)
        return [c1 * e2 - c0 * e - c3 * S0 - m * (S0 - f5 * e2 * e2),
                c0 - c2 * e2 - (c3 + m) * S1,
                c2 * e - c1 - c3 * S2 - m * (S2 + f5 * e2)]

    def _section_numerators33(self, data: tuple) -> list | None:
        r"""
        Return the numerators `G_1, \ldots, G_5` of the even function `h` of
        :meth:`_kernel_section33` on the five translates of the curve by the
        Weierstraß points.

        For the roots `e_i` of `f` and `W_i = (e_i, 0)`, `h([P + W_i -
        2\infty]) = G_i(x)/(x - e_i)` (see :meth:`_section_on_translate33`).

        This is used by :meth:`isogeny33` and :meth:`_u_from_section33`.

        INPUT:

        - ``data`` -- the output of :meth:`_kernel33_data`

        OUTPUT: a list of five coefficient lists of length `3`, in the order
        of the roots ``data[1]``, or ``None`` if the conditions on `h` have
        rank less than `4`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(
            ....:     x^6 + 1).transform_to_quintic().codomain()
            sage: data = J._kernel33_data(J.max_iso_33_subgroup_gens()[0])
            sage: Gs = J._section_numerators33(data)
            sage: [len(G) for G in Gs]
            [3, 3, 3, 3, 3]
        """
        fl, es, _, gens, Ts = data
        Ds = list(gens)
        r = self._sum_and_difference33(fl, *gens)
        if r is None:
            r = []
            for T in (Ts[0] + Ts[1], Ts[0] - Ts[1]):
                u, v = T.uv()
                if u.degree() != 2:
                    return None
                r.append((u[1], u[0], v[1], v[0]))
        cs = self._kernel_section33(fl, Ds + r, self.base_ring())
        if cs is None:
            return None
        return [self._section_on_translate33(fl, cs, e) for e in es]

    @staticmethod
    def _two_torsion_zeros33(es: list, Gs: list) -> list:
        r"""
        Return the pairs `\{i, j\}` such that the even function `h` of
        :meth:`_kernel_section33` vanishes at the `2`-torsion point `T_{ij}
        = [W_i + W_j - 2\infty]`.

        This decides the type of the codomain of a `(3,3)`-isogeny
        `\phi`: it is a product of elliptic curves if and only if `h`
        vanishes at exactly one of the ten points `T_{ij}`, and a Jacobian if
        and only if it vanishes at none of them. If the codomain is a
        product, the Weierstraß points `\infty, W_i, W_j` are the poles of
        the first cover of :meth:`split33`.

        The reason is a parity argument. The divisor of `h` is
        `\phi^*\Theta' - 3\Theta`, where `\Theta'` is a symmetric theta
        divisor of the codomain, and `\phi^*\Theta'` and `3\Theta` are
        symmetric divisors of the same line bundle, so their multiplicities
        at each `2`-torsion point have the same parity. Since `\Theta` is
        smooth and contains `0` and the five points `[W_k - \infty]`, but
        no `T_{ij}`, and `\phi` is étale, `\Theta'` contains the images of
        `0` and `[W_k - \infty]` with multiplicity `1` and those `T_{ij}` at
        which `h` vanishes with even multiplicity. A smooth theta divisor
        contains exactly six `2`-torsion points. On a product `E_1 \times
        E_2`, `\Theta' = E_1 \times \{b\} + \{0\} \times E_2` contains
        seven, and its node `(0, b)` has multiplicity `2`.

        On a translate, `h(T_{ij}) = G_i(e_j)/(e_j - e_i)` (see
        :meth:`_section_numerators33`), so only the values `G_i(e_j)` are
        needed.

        This is used by :meth:`isogeny33`.

        INPUT:

        - ``es`` -- list of the five roots of `f`

        - ``Gs`` -- the output of :meth:`_section_numerators33`

        OUTPUT: a list of pairs `(i, j)` of indices into ``es`` with `i < j`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J = Jac(f)
            sage: Ks = J.max_iso_33_subgroup_gens()
            sage: zs = []
            sage: for K in Ks:
            ....:     data = J._kernel33_data(K)
            ....:     zs.append(Jac._two_torsion_zeros33(
            ....:         data[1], J._section_numerators33(data)))
            sage: sorted(len(z) for z in zs) == [0] * 37 + [1] * 3
            True

        The zeros give the poles of the first cover::

            sage: K, z = next((K, z) for K, z in zip(Ks, zs) if z)
            sage: es = J._kernel33_data(K)[1]
            sage: φ = J.split33(K, _poles=(es[z[0][0]], es[z[0][1]]))
            sage: [φ(T) == φ.codomain()() for T in K]
            [True, True]

        TESTS:

        The value at `T_{ij}` agrees with the basis of
        :meth:`_even_basis33`::

            sage: data = J._kernel33_data(Ks[0])
            sage: fl, es, _, gens, Ts = data
            sage: Ds = list(gens) + [Jac._sum_and_difference33(fl, *gens)[k]
            ....:                    for k in range(2)]
            sage: c = Jac._kernel_section33(fl, Ds, F)
            sage: Gs = J._section_numerators33(data)
            sage: def h(i, j):
            ....:     D = (-es[i] - es[j], es[i] * es[j], F(0), F(0))
            ....:     return sum(a * b for a, b in
            ....:                zip(c, Jac._even_basis33(fl, D)))
            sage: all(h(i, j) * (es[j] - es[i])
            ....:     == Gs[i][0] + Gs[i][1]*es[j] + Gs[i][2]*es[j]^2
            ....:     for i in range(5) for j in range(5) if i != j)
            True
        """
        return [(i, j) for i in range(5) for j in range(i + 1, 5)
                if _horner(Gs[i], es[j]).is_zero()]

    def _u_from_section33(self, data: tuple,
                          _Gs: list | None = None) -> list | None:
        r"""
        Return the `u`-part of the image of `[P - \infty]` under a
        `(3,3)`-isogeny to a Jacobian, from the even function of
        :meth:`_kernel_section33`.

        This gives the output of :meth:`_u_candidates33` with no square
        pencils. If `h` is that function, the conic point of
        :meth:`_u_candidates33` for the root `e_i` is `w_i = (x - e_i)
        G_i(x)^2`, where `h([P + W_i - 2\infty]) = G_i(x)/(x - e_i)` (see
        :meth:`_section_on_translate33`). In the basis `(f, w_1, w_2)`, the
        conic through `[f], [w_1], [w_2]` reads `aX_0X_1 + bX_0X_2 +
        cX_1X_2 = 0`; the points `[w_3], [w_4]` give `(a, b, c)`, and
        `[w_5]` is checked. Projection from `[f]` gives

        .. MATH::

            n_1 = \frac{cf + bw_1 - aw_2}{abc}, \quad
            n_0 = \frac{w_1}{a^2bc},

        so that `f(x)X^2 + n_1(x)X + n_0(x)` is `w_1` at `X = 0`. No square
        root is taken.

        This is used by :meth:`isogeny33` and :meth:`jacobian33`.

        INPUT:

        - ``data`` -- the output of :meth:`_kernel33_data`

        - ``_Gs`` -- list or ``None`` (default: ``None``); the output of
          :meth:`_section_numerators33`, if known

        OUTPUT: a list of at most one triple ``(n1, n0, ep)`` (see
        :meth:`_u_candidates33`); it is empty if the conic degenerates,
        which happens when the codomain is a product of elliptic curves. The
        output is ``None`` if the conditions on `h` have rank less than `4`.

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: Ks = J.max_iso_33_subgroup_gens()
            sage: cs = [J._u_from_section33(J._kernel33_data(K)) for K in Ks]
            sage: sorted(len(c) for c in cs) == [0] * 3 + [1] * 37
            True
            sage: kinds = [type(J.isogeny33(K)).__name__ for K in Ks]
            sage: all((len(c) > 0) == (k == 'JacobianIsogeny33')
            ....:     for c, k in zip(cs, kinds))
            True

        TESTS:

        The candidates give the same codomain as the square pencils::

            sage: K = next(K for K, c in zip(Ks, cs) if c)
            sage: data = J._kernel33_data(K)
            sage: φ = J.jacobian33(K, data, J._u_from_section33(data))
            sage: ψ = J.jacobian33(K, data, J._u_candidates33(data))
            sage: (φ.codomain().curve().absolute_igusa_invariants_kohel()
            ....:  == ψ.codomain().curve().absolute_igusa_invariants_kohel())
            True
            sage: n1, n0, ep = cs[Ks.index(K)][0]
            sage: len(n1), len(n0), ep[0]
            (6, 6, 0)
        """
        fl, es = data[0], data[1]
        F = self.base_ring()
        Gs = self._section_numerators33(data) if _Gs is None else _Gs
        if Gs is None:
            return None

        def w(k: int, j: int) -> FieldElt:
            # w_k(e_j) = (e_j - e_k) G_k(e_j)^2
            G, e = Gs[k], es[j]
            g = (G[2] * e + G[1]) * e + G[0]
            return (e - es[k]) * g * g

        def wl(k: int) -> list:
            # the coefficient list of w_k = (x - e_k) G_k^2
            G0, G1, G2 = Gs[k]
            t0, t1 = G0 + G0, G1 + G1
            s = [G0 * G0, t0 * G1, G1 * G1 + t0 * G2, t1 * G2, G2 * G2]
            e = es[k]
            return ([-e * s[0]] + [s[i - 1] - e * s[i] for i in range(1, 5)]
                    + [s[4]])

        w10, w01 = w(1, 0), w(0, 1)
        if w10.is_zero() or w01.is_zero():
            return []
        w1l, w2l = wl(0), wl(1)
        f5 = fl[5]
        if5, sc = ~f5, w10 * w01
        rows = []
        for k in (2, 3, 4):
            # sc w_k = z0 f + z1 w_1 + z2 w_2: z1 and z2 from the values at
            # e_1 and e_2, z0 from the leading coefficient; the value at e_k
            # is checked
            z1, z2 = w(k, 1) * w10, w(k, 0) * w01
            if not (z1 * w(0, k) + z2 * w(1, k)).is_zero():
                return []
            z0 = (sc * Gs[k][2] * Gs[k][2] - z1 * w1l[5] - z2 * w2l[5]) * if5
            rows.append((z0 * z1, z0 * z2, z1 * z2))
        (p1, p2, p3), (q1, q2, q3), (r1, r2, r3) = rows
        a, b, c = p2 * q3 - p3 * q2, p3 * q1 - p1 * q3, p1 * q2 - p2 * q1
        if (not (a * r1 + b * r2 + c * r3).is_zero() or a.is_zero()
                or b.is_zero() or c.is_zero()):
            return []  # no smooth conic through the six points
        d = ~(a * b * c)
        da = d / a
        n1 = [(c * s + b * y - a * z) * d for s, y, z in zip(fl, w1l, w2l)]
        n0 = [y * da for y in w1l]
        if not (n1[5] * n1[5] - F(4) * f5 * n0[5]).is_zero():
            return []  # u' must have a double root at x = ∞
        v = [_horner(n1, e) for e in es]
        if any(t.is_zero() for t in v):
            return []
        ep = [-_horner(n0, e) * it for e, it in zip(es, _batch_inv(v))]
        if len(set(ep)) < 5:
            return []
        return [(n1, n0, ep)]

    @staticmethod
    def _v5_basis33(fl: list, us: list, F: FiniteField) -> list | None:
        r"""
        Return coefficient lists `g_1, g_2` such that the polynomials `n` of
        degree at most `5` with `n/f` taking equal values at the two roots of
        every `u_T` are spanned by `f, g_1, g_2`.

        For `u_T = x^2 + u_1x + u_0`, the condition is that `n \bmod u_T` is
        proportional to `f \bmod u_T`, which is linear in `n`. It also covers
        `u_T = (x - r)^2`, where it reads `(n/f)'(r) = 0`.

        This is used by :meth:`_u_candidates33`.

        INPUT:

        - ``fl`` -- coefficient list of `f`, of length `6`

        - ``us`` -- list of pairs `(u_0, u_1)`

        - ``F`` -- the base field

        OUTPUT: a list of two coefficient lists, or ``None`` if the
        conditions have rank less than `3`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = Jac(x^6 + 1).transform_to_quintic().codomain()
            sage: fl, es, us, gens, _ = J._kernel33_data(
            ....:     J.max_iso_33_subgroup_gens()[0])
            sage: g1, g2 = Jac._v5_basis33(fl, us, F)
            sage: len(g1), len(g2)
            (6, 6)

        TESTS::

            sage: Jac._v5_basis33(fl, us[:1], F) is None
            True
        """
        zero, one = F.zero(), F.one()
        rows = []
        for be, al in us:
            A, B = [zero, one], [one, zero]  # x^j = A_j x + B_j mod u_T
            for j in range(1, 5):
                A.append(B[j] - al * A[j])
                B.append(-be * A[j])
            r1, r0 = zero, zero
            for c, a, b in zip(fl, A, B):
                r1 += c * a
                r0 += c * b
            rows.append([a * r0 - b * r1 for a, b in zip(A, B)])
        ker, free = _rref_kernel(rows, 6, F)
        if len(ker) != 3:
            return None
        # f is a combination of the kernel vectors: drop one with f_j != 0
        k = next(i for i, j in enumerate(free) if not fl[j].is_zero())
        return [v for i, v in enumerate(ker) if i != k]

    @staticmethod
    def _square_pencil33(hA: list, hB: list, F: FiniteField) -> list:
        r"""
        Return the values `t` for which `h = h_A + th_B` is a constant times
        a square, for quartics `h_A, h_B`.

        For `h = h_0 + \cdots + h_4x^4`, put `w = 4h_2h_4 - h_3^2`; then `h`
        is a constant times a square, or has degree at most `2`, if and only
        if `E_1 = 8h_4^2h_1 - h_3w` and `E_2 = 64h_4^3h_0 - w^2` vanish. As
        polynomials in `t` these are a cubic and a quartic, and the values
        are the roots of their gcd. A root with `h_4 = h_3 = 0` is kept only
        if `h_1^2 - 4h_2h_0 = 0`, so that `h` is a constant times a square
        there too.

        This is used by :meth:`_u_candidates33`.

        INPUT:

        - ``hA``, ``hB`` -- coefficient lists of length `5`

        - ``F`` -- the base field

        OUTPUT: a list of elements of ``F``

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(101)
            sage: x = polygen(F)
            sage: hA, hB = x^4 + 2*x^2, x^0
            sage: Jac._square_pencil33(hA.padded_list(5), hB.padded_list(5), F)
            [1]

        TESTS::

            sage: Jac._square_pencil33((x^4 + x).padded_list(5),
            ....:                      (x^3).padded_list(5), F)
            []

        A quadratic member which is not a square is rejected, and a square
        one is kept::

            sage: hB = (-x^4 - x^3).padded_list(5)
            sage: Jac._square_pencil33((x^4 + x^3 + x^2 + 1).padded_list(5),
            ....:                      hB, F)
            []
            sage: Jac._square_pencil33(
            ....:     (x^4 + x^3 + x^2 + 2*x + 1).padded_list(5), hB, F)
            [1]
        """
        A0, A1, A2, A3, A4 = hA
        B0, B1, B2, B3, B4 = hB
        c4, c8, c64 = F(4), F(8), F(64)
        w0 = c4 * A2 * A4 - A3 * A3
        t = A3 * B3
        w1 = c4 * (A2 * B4 + B2 * A4) - t - t
        w2 = c4 * B2 * B4 - B3 * B3
        t = A4 * B4
        p0, p1, p2 = A4 * A4, t + t, B4 * B4  # h4^2
        E1 = [c8 * p0 * A1 - A3 * w0,
              c8 * (p0 * B1 + p1 * A1) - (A3 * w1 + B3 * w0),
              c8 * (p1 * B1 + p2 * A1) - (A3 * w2 + B3 * w1),
              c8 * p2 * B1 - B3 * w2]
        k0, k1 = p0 * A4, p0 * B4 + p1 * A4  # h4^3
        k2, k3 = p1 * B4 + p2 * A4, p2 * B4
        E2 = [c64 * k0 * A0 - w0 * w0,
              c64 * (k0 * B0 + k1 * A0) - (w0 + w0) * w1,
              c64 * (k1 * B0 + k2 * A0) - (w1 * w1 + (w0 + w0) * w2),
              c64 * (k2 * B0 + k3 * A0) - (w1 + w1) * w2,
              c64 * k3 * B0 - w2 * w2]
        g = _pgcd(E1, E2)
        if len(g) <= 1:
            return []
        if len(g) == 2:
            ts = [-g[0] / g[1]]
        elif len(g) == 3:
            a, b, c = g[2], g[1], g[0]
            D = b * b - c4 * a * c
            if not D.is_square():
                return []
            r = D.sqrt()
            i2a = ~(a + a)
            if D.is_zero():
                ts = [-b * i2a]
            else:
                ts = [(-b + r) * i2a, (-b - r) * i2a]
        else:
            ts = _distinct_roots(PolynomialRing(F, 't')(g))

        def square_if_quadratic(t: FieldElt) -> bool:
            # E1 = E2 = 0 holds for every h with h4 = h3 = 0
            h0, h1, h2, h3, h4 = [a + t * b for a, b in zip(hA, hB)]
            return (not (h4.is_zero() and h3.is_zero())
                    or (h1 * h1 - c4 * h2 * h0).is_zero())
        return [t for t in ts if square_if_quadratic(t)]

    @staticmethod
    def _is_square_member33(hA: list, hB: list, t: FieldElt,
                            F: FiniteField) -> bool:
        r"""
        Return whether `h_A + th_B` is a constant times a square, for
        quartics `h_A, h_B` (see :meth:`_square_pencil33`).

        This is used by :meth:`_u_candidates33`.

        INPUT:

        - ``hA``, ``hB`` -- coefficient lists of length `5`

        - ``t`` -- element of ``F``

        - ``F`` -- the base field

        OUTPUT: boolean

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(101)
            sage: x = polygen(F)
            sage: hA, hB = (x^4 + 2*x^2).padded_list(5), (x^0).padded_list(5)
            sage: Jac._is_square_member33(hA, hB, F(1), F)
            True

        TESTS::

            sage: Jac._is_square_member33(hA, hB, F(4), F)
            False

        A quadratic which is not a constant times a square::

            sage: hA = (x^4 + x^3 + x^2 + 1).padded_list(5)
            sage: hB = (-x^4 - x^3).padded_list(5)
            sage: Jac._is_square_member33(hA, hB, F(1), F)
            False
        """
        c4, c8, c64 = F(4), F(8), F(64)
        h0, h1, h2, h3, h4 = [a + t * b for a, b in zip(hA, hB)]
        if h4.is_zero() and h3.is_zero():
            return (h1 * h1 - c4 * h2 * h0).is_zero()
        w = c4 * h2 * h4 - h3 * h3
        return ((c8 * h4 * h4 * h1 - h3 * w).is_zero()
                and (c64 * h4 * h4 * h4 * h0 - w * w).is_zero())

    def _u_candidates33(self, data: tuple) -> list | None:
        r"""
        Return the candidates for the `u`-part of the image of `[P -
        \infty]` under a `(3,3)`-isogeny to a Jacobian.

        The image of `[P - \infty]` is `\langle X^2 + (n_1(x)/f(x))X +
        n_0(x)/f(x), \cdot \rangle`. The polynomials `f, n_1, n_0` span the
        space of :meth:`_v5_basis33`. In its projectivisation, `[f]` and the
        five points `[f(x)e_i'^2 + n_1(x)e_i' + n_0(x)]` lie on a conic, where
        `e_i'` are the roots of the codomain quintic; the `i`-th point is the
        member of the pencil through `[f]` vanishing at `e_i` which is a
        constant times a square after division by `x - e_i` (see
        :meth:`_square_pencil33`). Four pencils determine the conic and the
        fifth is checked. Projection from `[f]` parametrises the conic, which
        gives `n_1`, `n_0` and the `e_i' = -n_0(e_i)/n_1(e_i)` in closed form.
        :meth:`_u_from_section33` finds the conic points with no square
        pencils; this method is its fallback.

        This is used by :meth:`isogeny33` and :meth:`jacobian33`.

        INPUT:

        - ``data`` -- the output of :meth:`_kernel33_data`

        OUTPUT: a list of triples ``(n1, n0, ep)`` of two coefficient lists
        and the list of the `e_i'`; it is empty if no conic passes, which
        happens when the codomain is a product of elliptic curves. The
        output is ``None`` if the kernel conditions have rank less than `3`.

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 1)
            sage: J = J.transform_to_quintic().codomain()
            sage: Ks = J.max_iso_33_subgroup_gens()
            sage: cs = [J._u_candidates33(J._kernel33_data(K)) for K in Ks]
            sage: all(c is not None for c in cs)
            True
            sage: kinds = [type(J.isogeny33(K)).__name__ for K in Ks]
            sage: all((len(c) > 0) == (k == 'JacobianIsogeny33')
            ....:     for c, k in zip(cs, kinds))
            True

        TESTS::

            sage: n1, n0, ep = next(c for c in cs if c)[0]
            sage: len(n1), len(n0), len(ep)
            (6, 6, 5)
        """
        fl, es, us, _, _ = data
        F = self.base_ring()
        basis = self._v5_basis33(fl, us, F)
        if basis is None:
            return None
        g1, g2 = basis
        dirs, hs, pencils = [], [], []
        for k, e in enumerate(es):
            a, b = _horner(g1, e), _horner(g2, e)
            if a.is_zero() and b.is_zero():
                return None
            gi = [b * c1 - a * c2 for c1, c2 in zip(g1, g2)]  # gi(e) = 0
            hA, hB = _synth_div(gi, e), _synth_div(fl, e)
            dirs.append((b, -a))
            hs.append((hA, hB))
            if k < 4:
                ts = self._square_pencil33(hA, hB, F)
                if not ts:
                    return []
                pencils.append(ts)
        f5, c4, out = fl[5], F(4), []
        d5Y, d5Z = dirs[4]
        for combo in product(*pencils):
            # the conic X0 L(Y, Z) + Q(Y, Z) = 0 through O = [f] and the
            # four points (t : dY : dZ) in the basis (f, g1, g2)
            rows = [[t * dy, t * dz, dy * dy, dy * dz, dz * dz]
                    for t, (dy, dz) in zip(combo, dirs)]
            ker, _ = _rref_kernel(rows, 5, F)
            if len(ker) != 1:
                continue
            lY, lZ, qYY, qYZ, qZZ = ker[0]
            L5 = lY * d5Y + lZ * d5Z
            if L5.is_zero():
                continue
            t5 = -(qYY * d5Y * d5Y + qYZ * d5Y * d5Z + qZZ * d5Z * d5Z) / L5
            if not self._is_square_member33(hs[4][0], hs[4][1], t5, F):
                continue  # the sixth point is not on the conic
            v1Y, v1Z = lZ, -lY
            Qv1 = qYY * v1Y * v1Y + qYZ * v1Y * v1Z + qZZ * v1Z * v1Z
            if Qv1.is_zero():
                continue  # degenerate conic
            if not lY.is_zero():
                v0Y, v0Z = ~lY, F.zero()
            else:
                v0Y, v0Z = F.zero(), ~lZ
            Q2 = ((qYY * v1Y * v0Y + qZZ * v1Z * v0Z) * 2
                  + qYZ * (v1Y * v0Z + v1Z * v0Y))
            Qv0 = qYY * v0Y * v0Y + qYZ * v0Y * v0Z + qZZ * v0Z * v0Z
            iq = ~Qv1
            a1, b1, c1 = Q2 * iq, -v1Y * iq, -v1Z * iq
            a0, b0, c0 = Qv0 * iq, -v0Y * iq, -v0Z * iq
            n1 = [a1 * s + b1 * y + c1 * z for s, y, z in zip(fl, g1, g2)]
            n0 = [a0 * s + b0 * y + c0 * z for s, y, z in zip(fl, g1, g2)]
            if not (n1[5] * n1[5] - c4 * f5 * n0[5]).is_zero():
                continue  # u' must have a double root at x = ∞
            v = [_horner(n1, e) for e in es]
            if any(a.is_zero() for a in v):
                continue
            ep = [-_horner(n0, e) * ia for e, ia in zip(es, _batch_inv(v))]
            if len(set(ep)) < 5:
                continue
            out.append((n1, n0, ep))
        return out

    @staticmethod
    def _tangent33(fl: list, n1: list, n0: list, es: list,
                   _by_square_root: bool = False) -> tuple:
        r"""
        Return the action on differentials and the twist of a candidate
        `(3,3)`-isogeny, in closed form.

        If the isogeny pulls `(dX/Y, X\,dX/Y)` back to `(P_1, P_2)\,dx/y` with
        `P_1 = x + r` and `P_2 = X_0x + s`, on the codomain `Y^2 = c
        \prod_i (X - e_i')`, then

        .. MATH::

            c P_1(e_i)^2 = -\frac{f'(e_i) U_x(e_i, e_i')}{g'(e_i') n_1(e_i)},
            \quad c (P_2(e_i) - e_i'P_1(e_i))^2 =
            -\frac{f'(e_i)^2}{n_1(e_i)},

        where `U_x = f'X^2 + n_1'X + n_0'` and `g = \prod_i (X - e_i')`, and
        `X_0 = -n_{1,5}/(2f_5)`. The first identity interpolates to `c(x +
        r)^2`. With `\sigma_i = X_0e_i - e_i'(e_i + r)`, the second reads
        `c(s + \sigma_i)^2 = K_i'`, and two indices with `\sigma_i \neq
        \sigma_j` give `s` by a difference of squares, so no square root is
        taken. If all the `\sigma_i` are equal, then `s = -\sigma_1 \pm
        \sqrt{K_1'/c}`, and both values are returned; the certificate of
        :meth:`jacobian33` decides between them.

        This is used by :meth:`_lift33`.

        INPUT:

        - ``fl``, ``n1``, ``n0`` -- coefficient lists of length `6`

        - ``es`` -- list of the five roots of `f`

        - ``_by_square_root`` -- boolean (default: ``False``); for testing,
          find `s` by the square root even if two `\sigma_i` differ

        OUTPUT: a tuple ``(c, r, ss, X0, ep)``, with ``ss`` the list of the
        values of `s` (one, or two if all the `\sigma_i` are equal) and
        ``ep`` the list of the `e_i'`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = Jac(x^6 + 1).transform_to_quintic().codomain()
            sage: data = next(d for d in (J._kernel33_data(K) for K in
            ....:     J.max_iso_33_subgroup_gens()) if J._u_candidates33(d))
            sage: n1, n0, ep = J._u_candidates33(data)[0]
            sage: try:
            ....:     c, r, ss, X0, epʼ = Jac._tangent33(data[0], n1, n0,
            ....:                                        data[1])
            ....:     ok = epʼ == ep and c != 0 and len(ss) == 1
            ....: except ArithmeticError:
            ....:     ok = True  # a wrong candidate
            sage: ok
            True

        TESTS:

        The square root, used when all the `\sigma_i` are equal, finds the
        same `s`, since the other sign fails the remaining identities::

            sage: φ = next(φ for φ in (J.isogeny33(K) for K in
            ....:     J.max_iso_33_subgroup_gens())
            ....:     if isinstance(φ, JacobianIsogeny33))
            sage: fl, n1l, n0l, _, _ = φ._rep
            sage: es = [r for r in J.roots() if r is not None]
            sage: ss = Jac._tangent33(fl, n1l, n0l, es)[2]
            sage: ssʼ = Jac._tangent33(fl, n1l, n0l, es,
            ....:                      _by_square_root=True)[2]
            sage: ssʼ == ss
            True

        A zero `n_1` is rejected::

            sage: Jac._tangent33(data[0], [F(0)] * 6, n0, data[1])
            Traceback (most recent call last):
            ...
            ZeroDivisionError: n1 vanishes at a Weierstraß point
        """
        F = fl[5].parent()
        fxv, v1, d1, v0, d0 = [], [], [], [], []
        for i, e in enumerate(es):
            d = fl[5]
            for j in range(1, 5):
                d *= e - es[(i + j) % 5]
            fxv.append(d)  # f'(e_i)
            a, b = _horner2(n1, e)
            v1.append(a)
            d1.append(b)
            a, b = _horner2(n0, e)
            v0.append(a)
            d0.append(b)
        if any(a.is_zero() for a in v1):
            raise ZeroDivisionError("n1 vanishes at a Weierstraß point")
        iv1 = _batch_inv(v1)
        ep = [-a * ia for a, ia in zip(v0, iv1)]
        dfp = []
        for i, a in enumerate(ep):
            d = a - ep[(i + 1) % 5]
            for j in range(2, 5):
                d *= a - ep[(i + j) % 5]
            dfp.append(d)
        if any(a.is_zero() for a in dfp):
            raise ArithmeticError("repeated roots of the codomain quintic")
        e0, e1, e2 = es[:3]
        inv = _batch_inv(dfp + [e1 - e0, e2 - e1, e2 - e0])
        K, Kʼ = [], []
        for i, a in enumerate(ep):
            fx = fxv[i]
            K.append(-fx * (fx * a * a + d1[i] * a + d0[i]) * inv[i] * iv1[i])
            Kʼ.append(-fx * fx * iv1[i])
        d01 = (K[1] - K[0]) * inv[5]
        d12 = (K[2] - K[1]) * inv[6]
        c = (d12 - d01) * inv[7]
        if c.is_zero():
            raise ArithmeticError("the twist is zero")
        ic = ~c
        two = F(2)
        r = (d01 - c * (e0 + e1)) * ic / two
        if any(not (c * (e + r) ** 2 - k).is_zero() for e, k in zip(es, K)):
            raise ArithmeticError("c P1^2 does not interpolate the values "
                                  "at the roots")
        X0 = -n1[5] / (two * fl[5])
        σ = [X0 * e - a * (e + r) for e, a in zip(es, ep)]
        pair = None
        if not _by_square_root:
            pair = next(((i, j) for i in range(5) for j in range(i + 1, 5)
                         if σ[i] != σ[j]), None)
        if pair is None:
            # c (s + σ_1)^2 = K'_1: one square root, two candidates
            w = Kʼ[0] * ic
            if not w.is_square():
                raise ArithmeticError("the values of P2 - e' P1 are "
                                      "inconsistent")
            ρ = w.sqrt()
            ss = [-σ[0] + ρ, -σ[0] - ρ]
        else:
            i, j = pair
            ss = [((Kʼ[i] - Kʼ[j]) * ic / (σ[i] - σ[j]) - σ[i] - σ[j])
                  / two]
        ss = [s for s in ss
              if all((c * (s + g) ** 2 - k).is_zero()
                     for g, k in zip(σ, Kʼ))]
        if not ss:
            raise ArithmeticError("the values of P2 - e' P1 are "
                                  "inconsistent")
        return c, r, ss, X0, ep

    @staticmethod
    def _lift33(fl: list, n1l: list, n0l: list, es: list,
                F: FiniteField) -> list:
        r"""
        Return the codomain and the `v`-part of a candidate `(3,3)`-isogeny,
        in closed form.

        With `P_1 = x + r` and `P_2 = X_0x + s` from :meth:`_tangent33`, `D_i
        = n_i'f - n_if'` and `V = fP_2^2 + n_1P_1P_2 + n_0P_1^2`, the image of
        `[P - \infty]` has `v`-part `(m_1(x)X + m_0(x))/y^3` with

        .. MATH::

            m_1 = -\frac{D_1(fP_2 + n_1P_1) - fD_0P_1}{V}, \quad
            m_0 = -\frac{n_0D_1P_1 + fD_0P_2}{V}

        (exact divisions), and the codomain is `Y^2 = c\prod_i (X - e_i')`.
        There is one lift for each value of `s` for which both divisions are
        exact; :meth:`_tangent33` gives at most two values.

        This is used by :meth:`jacobian33`.

        INPUT:

        - ``fl``, ``n1l``, ``n0l`` -- coefficient lists of length `6`

        - ``es`` -- list of the five roots of `f`

        - ``F`` -- the base field

        OUTPUT: a non-empty list of tuples ``(fpl, m1l, m0l, ep)`` of the
        coefficient lists of the codomain quintic, `m_1` and `m_0`, and the
        list of the `e_i'`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = Jac(x^6 + 1).transform_to_quintic().codomain()
            sage: φ = next(φ for φ in (J.isogeny33(K) for K in
            ....:     J.max_iso_33_subgroup_gens())
            ....:     if isinstance(φ, JacobianIsogeny33))
            sage: fl, n1l, n0l, m1l, m0l = φ._rep
            sage: es = [r for r in J.roots() if r is not None]
            sage: fpl, m1, m0, ep = Jac._lift33(fl, n1l, n0l, es, F)[0]
            sage: (m1, m0) == (m1l, m0l)
            True

        TESTS::

            sage: φ.codomain().polynomial().list() == fpl
            True
        """
        c, r, ss, X0, ep = HyperellipticJacobian_g2_generic._tangent33(
            fl, n1l, n0l, es)
        fP, n1, n0 = _pari_poly(fl), _pari_poly(n1l), _pari_poly(n0l)
        P1 = _pari_poly([r, F.one()])
        fx = fP.deriv()
        D1, D0 = n1.deriv() * fP - n1 * fx, n0.deriv() * fP - n0 * fx
        fpl = [c]  # c prod (X - e'_i)
        for a in ep:
            fpl = _padd([F.zero()] + fpl, [-a * b for b in fpl])
        out = []
        for s in ss:
            P2 = _pari_poly([s, X0])
            V = fP * P2 * P2 + (n1 * P2 + n0 * P1) * P1
            q1, r1 = (fP * D0 * P1 - D1 * (fP * P2 + n1 * P1)).divrem(V)
            q0, r0 = (-(n0 * D1 * P1 + fP * D0 * P2)).divrem(V)
            if r1 == 0 and r0 == 0:
                out.append((fpl, _pari_coeffs(q1, F), _pari_coeffs(q0, F),
                            ep))
        if not out:
            raise ArithmeticError("inexact division in the lift")
        return out

    @staticmethod
    def _certificate33(fl: list, fpl: list, n1l: list, n0l: list,
                       m1l: list, m0l: list, es: list) -> bool:
        r"""
        Return whether a candidate rational representation has the shape and
        satisfies the curve equation of a `(3,3)`-isogeny.

        The shape: `\deg n_i \leq 5`, `\deg m_i = 8`, and the codomain
        quintic `g` is squarefree with roots `-n_0(e_i)/n_1(e_i)`. The curve
        equation: `v'^2 \equiv g(X) \bmod u'`, as two identities in
        `\GF{q}[x]` (Horner's rule in `X` modulo `fX^2 + n_1X + n_0`).
        Together with the condition that the generators of the kernel are
        mapped to zero (see :meth:`_is_killed33`), this certifies the
        isogeny.

        This is used by :meth:`jacobian33`.

        INPUT:

        - ``fl``, ``fpl``, ``n1l``, ``n0l``, ``m1l``, ``m0l`` -- coefficient
          lists of `f`, `g`, `n_1`, `n_0`, `m_1` and `m_0`

        - ``es`` -- list of the five roots of `f`

        OUTPUT: boolean

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = Jac(x^6 + 1).transform_to_quintic().codomain()
            sage: φ = next(φ for φ in (J.isogeny33(K) for K in
            ....:     J.max_iso_33_subgroup_gens())
            ....:     if isinstance(φ, JacobianIsogeny33))
            sage: fl, n1l, n0l, m1l, m0l = φ._rep
            sage: fpl = φ.codomain().polynomial().list()
            sage: es = [r for r in J.roots() if r is not None]
            sage: Jac._certificate33(fl, fpl, n1l, n0l, m1l, m0l, es)
            True

        TESTS::

            sage: Jac._certificate33(fl, fpl, n1l, n0l, m1l,
            ....:                    [2 * c for c in m0l], es)
            False
        """
        def deg(cl):
            return len(_trim(cl)) - 1
        if (max(deg(n1l), deg(n0l)) > 5 or max(deg(m1l), deg(m0l)) != 8
                or deg(fpl) != 5):
            return False
        ep = []
        for e in es:
            a = _horner(n1l, e)
            if a.is_zero():
                return False
            ep.append(-_horner(n0l, e) / a)
        if len(set(ep)) != 5 or any(_horner(fpl, a) for a in ep):
            return False
        f, n1, n0, m1, m0 = [_pari_poly(cl)
                             for cl in (fl, n1l, n0l, m1l, m0l)]
        s1, s0 = _pari_poly(fpl[5:6]), _pari_poly(fpl[4:5])
        fk = f ** 0
        for k in range(3, -1, -1):
            fk = fk * f
            s1, s0 = f * s0 - n1 * s1, fpl[k].__pari__() * fk - n0 * s1
        m1s = m1 * m1
        return (2 * f * m1 * m0 - m1s * n1 == s1
                and f * m0 * m0 - m1s * n0 == s0)

    @staticmethod
    def _image_in_A33(rep: tuple, u1: FieldElt, u0: FieldElt,
                      v1: FieldElt, v0: FieldElt) -> tuple:
        r"""
        Return the image under a `(3,3)`-isogeny of the generic point of a
        divisor class, in `A = \GF{q}[t]/(t^2 + u_1t + u_0)`.

        The isogeny is given by its rational representation ``rep`` `= (f,
        n_1, n_0, m_1, m_0)`: the image of `[P - \infty]` is

        .. MATH::

            \langle X^2 + (n_1(x)/f(x))X + n_0(x)/f(x),
            (m_1(x)X + m_0(x))/y^3 \rangle.

        Evaluated at the point `(t, v_1t + v_0)` of the curve over `A`, this
        is `\langle X^2 + a_1X + a_0, B_1X + B_0 \rangle`.

        This is used by :meth:`_is_killed33` and :meth:`_eval33_divisor`.

        INPUT:

        - ``rep`` -- tuple of five coefficient lists

        - ``u1``, ``u0``, ``v1``, ``v0`` -- field elements, the Mumford
          coordinates `(t^2 + u_1t + u_0, v_1t + v_0)` of a divisor class

        OUTPUT: a tuple `(a_1, a_0, B_1, B_0)` of elements of `A`, as pairs

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(11)
            sage: rep = ([F(1), F(0), F(0), F(0), F(0), F(1)], [F(1)],
            ....:        [F(2)], [F(1)], [F(0)])
            sage: Jac._image_in_A33(rep, F(0), F(1), F(1), F(0))[0]
            (6, 5)

        TESTS::

            sage: len(Jac._image_in_A33(rep, F(0), F(1), F(1), F(0)))
            4
        """
        fc, n1c, n0c, m1c, m0c = rep
        fi = _ainv(_polymod2(fc, u1, u0), u1, u0)
        a1 = _amul(_polymod2(n1c, u1, u0), fi, u1, u0)
        a0 = _amul(_polymod2(n0c, u1, u0), fi, u1, u0)
        yf = _amul((v0, v1), _amul(fi, fi, u1, u0), u1, u0)  # 1/y^3
        B1 = _amul(yf, _polymod2(m1c, u1, u0), u1, u0)
        B0 = _amul(yf, _polymod2(m0c, u1, u0), u1, u0)
        return a1, a0, B1, B0

    @staticmethod
    def _is_killed33(rep: tuple, u1: FieldElt, u0: FieldElt, v1: FieldElt,
                     v0: FieldElt) -> bool:
        r"""
        Return whether the `(3,3)`-isogeny with rational representation
        ``rep`` maps the divisor class `\langle t^2 + u_1t + u_0, v_1t + v_0
        \rangle` to zero.

        The images of the two points are opposite if and only if the `u`-part
        of the image of the generic point (see :meth:`_image_in_A33`) lies in
        `\GF{q}` and its `v`-part has trace zero.

        This is used by :meth:`jacobian33`.

        INPUT:

        - ``rep`` -- tuple of five coefficient lists

        - ``u1``, ``u0``, ``v1``, ``v0`` -- field elements

        OUTPUT: boolean

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(11)
            sage: rep = ([F(1), F(0), F(0), F(0), F(0), F(1)], [F(1)],
            ....:        [F(2)], [F(1)], [F(0)])
            sage: Jac._is_killed33(rep, F(0), F(1), F(1), F(0))
            False

        TESTS::

            sage: rep0 = (rep[0], [F(0)], [F(0)], rep[3], rep[4])
            sage: Jac._is_killed33(rep0, F(0), F(1), F(0), F(0))
            True
        """
        a1, a0, B1, B0 = HyperellipticJacobian_g2_generic._image_in_A33(
            rep, u1, u0, v1, v0)
        if not (a1[1].is_zero() and a0[1].is_zero()):
            return False
        c1, c0 = _aconj(B1, u1), _aconj(B0, u1)
        return (c1[0] == -B1[0] and c1[1] == -B1[1]
                and c0[0] == -B0[0] and c0[1] == -B0[1])

    @staticmethod
    def _image_of_point33(rep: tuple, x0: FieldElt,
                          y0: FieldElt) -> tuple:
        r"""
        Return the Mumford coefficients of the image of `[P - \infty]` under
        a `(3,3)`-isogeny, for an affine point `P = (x_0, y_0)`.

        See :meth:`_image_in_A33` for the rational representation ``rep``.

        This is used by :meth:`jacobian33`.

        INPUT:

        - ``rep`` -- tuple of five coefficient lists

        - ``x0``, ``y0`` -- field elements, with `f(x_0) \neq 0`

        OUTPUT: a tuple `(u_1', u_0', v_1', v_0')`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(11)
            sage: rep = ([F(1), F(0), F(0), F(0), F(0), F(1)], [F(1)],
            ....:        [F(2)], [F(1)], [F(0)])
            sage: Jac._image_of_point33(rep, F(1), F(3))
            (6, 1, 9, 0)

        TESTS::

            sage: Jac._image_of_point33(rep, F(-1), F(0))
            Traceback (most recent call last):
            ...
            ZeroDivisionError: the point is a Weierstraß point
        """
        fc, n1c, n0c, m1c, m0c = rep
        fx = _horner(fc, x0)
        if fx.is_zero():
            raise ZeroDivisionError("the point is a Weierstraß point")
        fi = ~fx
        yf = y0 * fi * fi
        return (_horner(n1c, x0) * fi, _horner(n0c, x0) * fi,
                yf * _horner(m1c, x0), yf * _horner(m0c, x0))

    @staticmethod
    def _eval33_divisor(rep: tuple, fpc: list, u1: FieldElt, u0: FieldElt,
                        v1: FieldElt, v0: FieldElt) -> tuple | None:
        r"""
        Return the image under a `(3,3)`-isogeny of the divisor class
        `\langle x^2 + u_1x + u_0, v_1x + v_0 \rangle`, without finding the
        roots of `u`.

        The images of the two points are the generic image `F_t = \langle
        U_t, V_t \rangle` over `A = \GF{q}[t]/(t^2 + u_1t + u_0)` (see
        :meth:`_image_in_A33`) and its conjugate. Their sum is found by
        Cantor's algorithm: composition by the Chinese remainder theorem
        modulo `U_t` and its conjugate, whose result has coefficients in
        `\GF{q}`, and one reduction step. The reduction step also covers
        images with `\deg u' < 2`.

        This is used by :meth:`jacobian33`.

        INPUT:

        - ``rep`` -- tuple of five coefficient lists

        - ``fpc`` -- coefficient list of the codomain quintic

        - ``u1``, ``u0``, ``v1``, ``v0`` -- field elements

        OUTPUT: a pair ``(ul, vl)`` of the coefficient lists of `u'` (monic)
        and `v'`, lowest degree first, or ``None`` for the zero class

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = Jac(x^6 + 1).transform_to_quintic().codomain()
            sage: φ = next(φ for φ in (J.isogeny33(K) for K in
            ....:     J.max_iso_33_subgroup_gens())
            ....:     if isinstance(φ, JacobianIsogeny33))
            sage: fpc = φ.codomain().polynomial().list()
            sage: D = J.random_element(); (u, v) = D.uv()
            sage: try:
            ....:     ul, vl = Jac._eval33_divisor(φ._rep, fpc,
            ....:                                  u[1], u[0], v[1], v[0])
            ....:     ok = φ(D).uv() == (x.parent()(ul), x.parent()(vl))
            ....: except (ArithmeticError, TypeError):
            ....:     ok = True  # a degenerate case
            sage: ok
            True

        TESTS::

            sage: (u, v) = φ.kernel_gens()[0].uv()
            sage: Jac._eval33_divisor(φ._rep, fpc, u[1], u[0], v[1], v[0])

        An image with `\deg u' = 1`: a Weierstraß point plus an element of
        the kernel maps to a Weierstraß point::

            sage: W = J(x - J.roots()[0], x.parent()(0))
            sage: (u, v) = (W + φ.kernel_gens()[0]).uv()
            sage: ul, vl = Jac._eval33_divisor(φ._rep, fpc,
            ....:                              u[1], u[0], v[1], v[0])
            sage: len(ul), vl
            (2, [0])
        """
        F = u1.parent()

        def sub(a, b):
            return (a[0] - b[0], a[1] - b[1])

        def add(a, b):
            return (a[0] + b[0], a[1] + b[1])

        def mul(a, b):
            return _amul(a, b, u1, u0)

        a1, a0, B1, B0 = HyperellipticJacobian_g2_generic._image_in_A33(
            rep, u1, u0, v1, v0)
        a1c, a0c = _aconj(a1, u1), _aconj(a0, u1)
        B1c, B0c = _aconj(B1, u1), _aconj(B0, u1)
        if a1[1].is_zero() and a0[1].is_zero():
            # U_t is conjugation invariant: the images are opposite or equal
            if B1c == (-B1[0], -B1[1]) and B0c == (-B0[0], -B0[1]):
                return None
            raise ArithmeticError("the two images are equal")
        # inverse of U_t modulo its conjugate: U_t = cX + d mod conj(U_t)
        c, d = sub(a1, a1c), sub(a0, a0c)
        cd = mul(c, d)
        N = add(sub(mul(d, d), mul(cd, a1c)), mul(mul(c, c), a0c))
        Ni = _ainv(N, u1, u0)
        g0 = mul(sub(d, mul(c, a1c)), Ni)
        g1 = mul(c, Ni)
        g1 = (-g1[0], -g1[1])
        e1, e0 = sub(B1c, B1), sub(B0c, B0)
        e1g1 = mul(e1, g1)
        W1 = sub(add(mul(e1, g0), mul(e0, g1)), mul(e1g1, a1c))
        W0 = sub(mul(e0, g0), mul(e1g1, a0c))
        # V = V_t + U_t W has coefficients in the base field
        V3 = W1[0]
        V2 = add(W0, mul(a1, W1))[0]
        V1 = add(add(B1, mul(a1, W0)), mul(a0, W1))[0]
        V0 = add(B0, mul(a0, W0))[0]
        # U = U_t conj(U_t), monic of degree 4
        U3 = a1[0] + a1c[0]
        U2 = a0[0] + a0c[0] + _anorm(a1, u1, u0)
        # one reduction step: (f' - V^2)/U = q2 x^2 + q1 x + q0, from the
        # top coefficients only
        q2 = -V3 * V3
        q1 = fpc[5] - 2 * V3 * V2 - q2 * U3
        q0 = fpc[4] - (V2 * V2 + 2 * V3 * V1) - q2 * U2 - q1 * U3
        if q2.is_zero():
            # the image lies on the theta divisor: deg u' <= 1
            if q1.is_zero():
                return None
            up0 = q0 / q1
            # v' = -V mod (x + up0) = -V(-up0)
            return [up0, F.one()], [-_horner([V0, V1, V2, V3], -up0)]
        qi = ~q2
        up1, up0 = q1 * qi, q0 * qi
        r0, r1 = _polymod2([V0, V1, V2, V3], up1, up0)
        return [up0, up1, F.one()], [-r0, -r1]

    def jacobian33(
        self,
        kernel_gens: KernelGens,
        _data: tuple | None = None,
        _candidates: list | None = None
    ) -> JacobianIsogeny33:
        r"""
        Return the `(3,3)`-isogeny with kernel generated by ``kernel_gens``,
        whose codomain is the Jacobian of a genus-2 curve.

        The image of `[P - \infty]` is

        .. MATH::

            \langle X^2 + (n_1(x)/f(x))X + n_0(x)/f(x),
            (m_1(x)X + m_0(x))/y^3 \rangle

        with `\deg n_i \leq 5` and `\deg m_i \leq 8`. The `u`-part comes from
        the even function in `L(3\Theta)` which vanishes on the kernel and a
        conic (see :meth:`_u_from_section33`, with the square pencils of
        :meth:`_u_candidates33` as a fallback), and the `v`-part and the
        codomain from the action on differentials, in closed form (see
        :meth:`_lift33`); no square root is taken. Each candidate is
        certified (see :meth:`_certificate33` and :meth:`_is_killed33`).
        Divisor classes are then mapped without finding the roots of `u` (see
        :meth:`_eval33_divisor`). The roots of the codomain quintic are
        `-n_0(e_i)/n_1(e_i)`, so they are passed on to the codomain.

        This needs a quintic model with rational Weierstraß points; see
        :meth:`isogeny33` for the general case.

        INPUT:

        - ``kernel_gens`` -- pair of divisor classes generating a maximal
          isotropic subgroup of the `3`-torsion, with `\deg u = 2`

        - ``_data`` -- tuple or ``None`` (default: ``None``); the output of
          :meth:`_kernel33_data`, if known

        - ``_candidates`` -- list or ``None`` (default: ``None``); the output
          of :meth:`_u_from_section33` or :meth:`_u_candidates33`, if known

        OUTPUT: a :class:`JacobianIsogeny33`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: Ks = J.max_iso_33_subgroup_gens()
            sage: K = next(K for K in Ks
            ....:          if J._u_candidates33(J._kernel33_data(K)))
            sage: φ = J.jacobian33(K)
            sage: φ.codomain().polynomial().degree()
            5
            sage: [φ(T) == φ.codomain()() for T in K]
            [True, True]
            sage: D, E = J.random_element(), J.random_element()
            sage: φ(D + E) == φ(D) + φ(E)
            True

        The dual isogeny::

            sage: φ.dual()(φ(D)) == 3 * D
            True

        TESTS::

            sage: K = next(K for K in Ks
            ....:          if not J._u_candidates33(J._kernel33_data(K)))
            sage: J.jacobian33(K)
            Traceback (most recent call last):
            ...
            ValueError: the codomain is a product of elliptic curves (see
            split33)
        """
        data = self._kernel33_data(kernel_gens) if _data is None else _data
        fl, es, _, gens, Ts = data
        F, Fx, _ = self._Fx
        candidates = _candidates
        if candidates is None:
            candidates = self._u_from_section33(data)
            if not candidates:
                candidates = self._u_candidates33(data)
        if candidates is None:
            raise ArithmeticError("the kernel conditions have rank < 3 (see "
                                  "isogeny33)")
        if not candidates:
            raise ValueError("the codomain is a product of elliptic curves "
                             "(see split33)")

        def certified() -> tuple | None:
            for n1l, n0l, _ in candidates:
                try:
                    lifts = self._lift33(fl, n1l, n0l, es, F)
                except (ArithmeticError, ValueError):
                    continue
                for fpl, m1l, m0l, ep in lifts:
                    if not self._certificate33(fl, fpl, n1l, n0l, m1l, m0l,
                                               es):
                        continue
                    rep = (fl, n1l, n0l, m1l, m0l)
                    if all(self._is_killed33(rep, *g) for g in gens):
                        return rep, fpl, ep
            return None

        found = certified()
        if found is None:
            raise ArithmeticError("no candidate passed the certificate")
        rep, fpl, ep = found
        # the certificate checked that the e'_i are five distinct roots
        C = HyperellipticCurve(Fx(fpl), check_squarefree=False)
        codomain = HyperellipticJacobian_g2_generic(
            C, roots=tuple(sorted(ep)) + (None,))
        one = F.one()
        zero = codomain()
        kernel = []

        def point(r: tuple) -> JacobianPoint:
            u1, u0, v1, v0 = r
            return codomain(Fx([u0, u1, one]), Fx([v0, v1]))

        def point_image(x0: FieldElt, y0: FieldElt) -> JacobianPoint:
            # [P - ∞] for an affine point P = (x0, y0)
            if _horner(fl, x0).is_zero():
                # F(W_i) = [W'_σ(i) - ∞'], with e'_σ(i) = -n0(e_i)/n1(e_i)
                eʼ = -_horner(rep[2], x0) / _horner(rep[1], x0)
                return codomain(Fx([-eʼ, one]), Fx.zero())
            return point(self._image_of_point33(rep, x0, y0))

        def image(D: JacobianPoint) -> JacobianPoint:
            u, v = D.uv()
            d = u.degree()
            if d == 0:
                return zero
            if d == 1:
                return point_image(-u[0], v[0])
            try:
                r = self._eval33_divisor(rep, fpl, u[1], u[0], v[1], v[0])
            except ArithmeticError:
                # add the images of the points, if they are rational
                rs = u.roots()
                if not rs:
                    raise
                images = []
                for x0, e in rs:
                    images += [point_image(x0, v(x0))] * e
                return images[0] + images[1]
            return zero if r is None else codomain(Fx(r[0]), Fx(r[1]))

        def φ(D: JacobianPoint) -> JacobianPoint:
            try:
                return image(D)
            except (ArithmeticError, ValueError):
                pass
            # φ(D) = φ(D + T) for T in the kernel
            if not kernel:
                T1, T2 = Ts
                kernel.extend(a * T1 + b * T2 for a in range(3)
                              for b in range(3) if a or b)
            for T in kernel:
                try:
                    return image(D + T)
                except (ArithmeticError, ValueError):
                    continue
            raise ArithmeticError("evaluation failed on all kernel "
                                  "translates")

        ψ = JacobianIsogeny33(self, codomain, Ts, φ)
        ψ._rep = rep
        return ψ

    @staticmethod
    def _split33_partitions(fl: list, us: list, es: list, F: FiniteField,
                            pairs: list | None = None) -> list:
        r"""
        Return the partitions of the Weierstraß points which may come from a
        `(3,3)`-isogeny to a product of elliptic curves.

        The image of `[P - \infty]` is `(\psi_1(P), \psi_2(P) + \tau_2)` for
        two covers `\psi_i(x, y) = (a_i(x), yb_i(x))` of degree `3`. The six
        Weierstraß points split into `\{\infty, W_d, W_e\}`, the poles of
        `a_1 = p_1/((x - e_d)(x - e_e))` with `p_1` a monic cubic, and the
        other three, the poles of `a_2 = r^2/h` with `h = \prod (x - e_k)`
        and `r = x - \xi` or `r = 1`. Each `a_i` takes equal values at the
        two roots of every `u_T`, which is linear in its numerator. For the
        right partition these conditions fix `p_1` and `r`.

        This is used by :meth:`split33`.

        INPUT:

        - ``fl`` -- coefficient list of `f`, of length `6`

        - ``us`` -- list of pairs `(u_0, u_1)` (see :meth:`_kernel33_data`)

        - ``es`` -- list of the five roots of `f`

        - ``F`` -- the base field

        - ``pairs`` -- list of pairs of indices into ``es``, or ``None``
          (default: ``None``); the pairs `\{d, e\}` to try, all ten if
          ``None``

        OUTPUT: a list of tuples ``(d, e, p1, r)`` of indices into ``es`` and
        coefficient lists

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J = Jac(f)
            sage: data = next(d for d in (J._kernel33_data(K) for K in
            ....:     J.max_iso_33_subgroup_gens())
            ....:     if not J._u_candidates33(d))
            sage: fl, es, us, _, _ = data
            sage: len(Jac._split33_partitions(fl, us, es, F)) >= 1
            True

        TESTS::

            sage: Jac._split33_partitions(fl, us, es[::-1], F)[0][2][3]
            1

        Only the given pairs are tried::

            sage: d, e = Jac._split33_partitions(fl, us, es, F)[0][:2]
            sage: cs = Jac._split33_partitions(fl, us, es, F, [(d, e)])
            sage: [c[:2] for c in cs] == [(d, e)]
            True
            sage: others = [(i, j) for i in range(5) for j in range(i + 1, 5)
            ....:           if {i, j} != {d, e}]
            sage: Jac._split33_partitions(fl, us, es, F, others)
            []
        """
        rows_q = []
        for be, al in us:
            # x^j = A_j x + B_j mod u, j <= 3
            A = [F.zero(), F.one(), -al, al * al - be]
            B = [F.one(), F.zero(), -be, al * be]
            rows_q.append((al, be, A, B))

        def rows(dl):
            # p mod u proportional to dl mod u, for p of degree <= 3
            out = []
            for al, be, A, B in rows_q:
                r0, r1 = _polymod2(dl, al, be)
                out.append([a * r0 - b * r1 for a, b in zip(A, B)])
            return out

        def solve2(rs, j1, j2, jc):
            # c1 row[j1] + c2 row[j2] = -row[jc] for every row
            for i in range(len(rs)):
                for k in range(i + 1, len(rs)):
                    a, b = rs[i][j1], rs[i][j2]
                    c, d = rs[k][j1], rs[k][j2]
                    det = a * d - b * c
                    if det.is_zero():
                        continue
                    idet = ~det
                    e, g = -rs[i][jc], -rs[k][jc]
                    x1 = (e * d - b * g) * idet
                    x2 = (a * g - e * c) * idet
                    if all((r[j1] * x1 + r[j2] * x2 + r[jc]).is_zero()
                           for r in rs):
                        return x1, x2
                    return None
            return None

        out = []
        c4 = F(4)
        for d, e in combinations(range(5), 2) if pairs is None else pairs:
            q = _prod_linear([es[d], es[e]], F)
            sol = solve2(rows(q), 0, 1, 3)  # p1 = c0 + c1 x + x^3
            if sol is None:
                continue
            h = _prod_linear([es[k] for k in range(5) if k not in (d, e)], F)
            rows2 = rows(h)
            sol2 = solve2(rows2, 0, 1, 2)  # p2 = c0 + c1 x + x^2
            if sol2 is not None:
                c0, c1 = sol2
                if not (c1 * c1 - c4 * c0).is_zero():
                    continue  # p2 must be a square (x - ξ)^2
                r = [c1 / 2, F.one()]
            elif all(row[0].is_zero() for row in rows2):
                r = [F.one()]  # p2 = 1: ξ = ∞
            else:
                continue
            out.append((d, e, [sol[0], sol[1], F.zero(), F.one()], r))
        return out

    @staticmethod
    def _double_root_product33(num: list, den: list, pts: list,
                               F: FiniteField) -> tuple[list, list]:
        r"""
        Return the values of `a = \mathrm{num}/\mathrm{den}` at the points
        ``pts`` and the double roots of the fibres of `a` over them.

        For each `e` in ``pts``, `\mathrm{num} - a(e)\mathrm{den}` must be a
        constant times `(x - e)(x - x_e)^2`.

        This is used by :meth:`split33` and :meth:`EllipticProduct.gluing33`.

        INPUT:

        - ``num``, ``den`` -- coefficient lists, of degree at most `3`

        - ``pts`` -- list of field elements

        - ``F`` -- the base field

        OUTPUT: a pair of lists ``([a(e)], [x_e])``

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(101)
            sage: x = polygen(F)
            sage: num, den = (x - 1) * (x - 2)^2 + 5 * x^2, x^2
            sage: Jac._double_root_product33(num.list(), den.list(), [F(1)], F)
            ([5], [2])

        TESTS::

            sage: Jac._double_root_product33(num.list(), den.list(), [F(3)], F)
            Traceback (most recent call last):
            ...
            ArithmeticError: no double root over a 2-torsion value
        """
        nv = [_horner(num, e) for e in pts]
        dv = [_horner(den, e) for e in pts]
        if any(v.is_zero() for v in dv):
            raise ArithmeticError("the denominator vanishes at a Weierstraß "
                                  "point")
        αs = [a * b for a, b in zip(nv, _batch_inv(dv))]
        xs = []
        n = max(len(num), len(den))
        num = list(num) + [F.zero()] * (n - len(num))
        den = list(den) + [F.zero()] * (n - len(den))
        c4 = F(4)
        for e, a in zip(pts, αs):
            c = _trim([s - a * t for s, t in zip(num, den)])
            if len(c) != 4:
                raise ArithmeticError("expected a cubic")
            g0, g1, g2 = _synth_div(c, e)
            if not (g1 * g1 - c4 * g0 * g2).is_zero():
                raise ArithmeticError("no double root over a 2-torsion "
                                      "value")
            xs.append(-g1 / (2 * g2))
        return αs, xs

    @staticmethod
    def _split33_factors(fl: list, es: list, d: int, e: int, p1: list,
                         r: list, F: FiniteField) -> tuple:
        r"""
        Return the two covers of a `(3,3)`-isogeny to a product of elliptic
        curves, in closed form, for a partition of
        :meth:`_split33_partitions`.

        The covers are `\psi_i(x, y) = (\mathrm{num}_i/\mathrm{den}_i,
        ys_i/\mathrm{den}_i^2)` onto `\mathcal{E}_i: Y^2 = c_ig_i(X)`, with

        .. MATH::

            g_1 = \prod_{k \in S'} (X - a_1(e_k)), \quad c_1 = f_5, \quad
            g_2 = X(X - a_2(e_d))(X - a_2(e_e)), \quad
            c_2 = \frac{f_5}{a_2(e_d)a_2(e_e)},

        where `S'` indexes the roots other than `e_d, e_e`, and `s_i` is the
        product of `x - x_k` over the double roots `x_k` of the fibres of
        `a_i` over the `2`-torsion values (and of `r` for `i = 2`); see
        :meth:`_double_root_product33`.

        This is used by :meth:`split33`.

        INPUT:

        - ``fl`` -- coefficient list of `f`, of length `6`

        - ``es`` -- list of the five roots of `f`

        - ``d``, ``e``, ``p1``, ``r`` -- an entry of
          :meth:`_split33_partitions`

        - ``F`` -- the base field

        OUTPUT: a pair of tuples ``(num, den, s, c, g, α)`` of coefficient
        lists, the twist `c` and the list `\alpha` of the roots of `g`

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J = Jac(f)
            sage: φ = next(φ for φ in (J.isogeny33(K) for K in
            ....:     J.max_iso_33_subgroup_gens())
            ....:     if isinstance(φ, SplittingIsogeny33))
            sage: fac1, fac2 = φ._dual_ingredients['factors']
            sage: len(fac1[1]), len(fac2[1])
            (3, 4)

        TESTS::

            sage: E1 = J._split33_curve(fac1); E1 == φ.codomain().E1
            True
        """
        f5 = fl[5]
        rest = [k for k in range(5) if k not in (d, e)]
        q = _prod_linear([es[d], es[e]], F)
        h = _prod_linear([es[k] for k in rest], F)
        p2 = _pmul(r, r)
        if (any(_horner(p1, es[k]).is_zero() for k in (d, e))
                or any(_horner(r, es[k]).is_zero() for k in rest)):
            raise ArithmeticError("a cover has degree < 3")
        Dbl = HyperellipticJacobian_g2_generic._double_root_product33
        α1, x1 = Dbl(p1, q, [es[k] for k in rest], F)
        α2, x2 = Dbl(p2, h, [es[d], es[e]], F)
        if (len(set(α1)) != 3 or len(set(α2)) != 2
                or any(a.is_zero() for a in α2)):
            raise ArithmeticError("the 2-torsion values are not distinct")
        s1 = _prod_linear(x1, F)
        s2 = _pmul(r, _prod_linear(x2, F))
        c2 = f5 / (α2[0] * α2[1])
        return ((p1, q, s1, f5, _prod_linear(α1, F), α1),
                (p2, h, s2, c2, _prod_linear([F.zero()] + α2, F),
                 [F.zero()] + α2))

    @staticmethod
    def _split33_in_A(fac: tuple, u1: FieldElt, u0: FieldElt, v1: FieldElt,
                      v0: FieldElt) -> tuple:
        r"""
        Return the image under a cover `\psi` of the generic point `(t, v_1t
        + v_0)` of a divisor class, in `A = \GF{q}[t]/(t^2 + u_1t + u_0)`.

        This is used by :meth:`_split33_kills` and :meth:`_split33_sum`.

        INPUT:

        - ``fac`` -- a cover, as returned by :meth:`_split33_factors`

        - ``u1``, ``u0``, ``v1``, ``v0`` -- field elements

        OUTPUT: a pair `(X, Y)` of elements of `A`, as pairs

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(11)
            sage: fac = ([F(0), F(1)], [F(1)], [F(1)])
            sage: Jac._split33_in_A(fac, F(0), F(-4), F(1), F(0))
            ((0, 1), (0, 1))

        TESTS::

            sage: Jac._split33_in_A(fac, F(3), F(2), F(0), F(5))[0]
            (0, 1)
        """
        num, den, s = fac[0], fac[1], fac[2]
        di = _ainv(_polymod2(den, u1, u0), u1, u0)
        X = _amul(_polymod2(num, u1, u0), di, u1, u0)
        Y = _amul(_amul((v0, v1), _polymod2(s, u1, u0), u1, u0),
                  _amul(di, di, u1, u0), u1, u0)
        return X, Y

    @staticmethod
    def _split33_kills(fac: tuple, u1: FieldElt, u0: FieldElt,
                       v1: FieldElt, v0: FieldElt) -> bool:
        r"""
        Return whether the cover `\psi` maps the two points of `\langle x^2 +
        u_1x + u_0, v_1x + v_0 \rangle` to opposite points.

        This holds if and only if the image `(X, Y)` of the generic point
        (see :meth:`_split33_in_A`) has `X \in \GF{q}` and `\mathrm{Tr}(Y) =
        0`.

        This is used by :meth:`split33`.

        INPUT:

        - ``fac`` -- a cover, as returned by :meth:`_split33_factors`

        - ``u1``, ``u0``, ``v1``, ``v0`` -- field elements

        OUTPUT: boolean

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(11)
            sage: fac = ([F(0), F(0), F(1)], [F(1)], [F(1)])
            sage: Jac._split33_kills(fac, F(0), F(-4), F(1), F(0))
            True

        TESTS::

            sage: Jac._split33_kills(fac, F(1), F(-4), F(1), F(0))
            False
        """
        X, Y = HyperellipticJacobian_g2_generic._split33_in_A(
            fac, u1, u0, v1, v0)
        return X[1].is_zero() and (Y[0] + Y[0] - u1 * Y[1]).is_zero()

    @staticmethod
    def _split33_sum(fac: tuple, u1: FieldElt, u0: FieldElt, v1: FieldElt,
                     v0: FieldElt) -> tuple | None:
        r"""
        Return `\psi(P_1) + \psi(P_2)` on `Y^2 = cg(X)`, for the two points
        `P_1, P_2` of `\langle x^2 + u_1x + u_0, v_1x + v_0 \rangle`, by the
        chord and tangent rule in `A = \GF{q}[t]/(t^2 + u_1t + u_0)`.

        This is used by :meth:`split33`.

        INPUT:

        - ``fac`` -- a cover, as returned by :meth:`_split33_factors`

        - ``u1``, ``u0``, ``v1``, ``v0`` -- field elements

        OUTPUT: a pair `(X, Y)` of field elements, or ``None`` for the point
        at infinity

        EXAMPLES::

            sage: from abelian_surface.abelian_surface import (
            ....:     HyperellipticJacobian_g2_generic as Jac)
            sage: F = GF(11)
            sage: fac = ([F(0), F(1)], [F(1)], [F(1)], F(1),
            ....:        [F(0), F(-1), F(0), F(1)])
            sage: Jac._split33_sum(fac, F(-1), F(0), F(0), F(0))
            (10, 0)

        TESTS::

            sage: Jac._split33_sum(fac, F(0), F(-1), F(0), F(0))
            (0, 0)
        """
        X, Y = HyperellipticJacobian_g2_generic._split33_in_A(
            fac, u1, u0, v1, v0)
        c, g = fac[3], fac[4]
        if not X[1].is_zero():
            λ = Y[1] / X[1]
            ν = Y[0] - λ * X[0]
            X3 = λ * λ / c - g[2] - (X[0] + X[0] - u1 * X[1])
            return X3, -(λ * X3 + ν)
        if (Y[0] + Y[0] - u1 * Y[1]).is_zero():
            return None  # opposite points
        if not Y[1].is_zero():
            raise ArithmeticError("inconsistent pair of points")
        # equal points: the tangent at (X0, Y0)
        X0, Y0 = X[0], Y[0]
        if Y0.is_zero():
            return None
        gd = 3 * X0 * X0 + 2 * g[2] * X0 + g[1]
        λ = c * gd / (Y0 + Y0)
        X3 = λ * λ / c - g[2] - X0 - X0
        return X3, -(λ * (X3 - X0) + Y0)

    def _split33_curve(self, fac: tuple) -> EllipticCurve_finite_field:
        r"""
        Return the monic model `Y'^2 = X'^3 + cg_2X'^2 + c^2g_1X' + c^3g_0`
        of the codomain `Y^2 = cg(X)` of a cover, with `X' = cX` and `Y' =
        cY`.

        This is used by :meth:`split33` and :meth:`EllipticProduct.gluing33`.

        INPUT:

        - ``fac`` -- a cover, as returned by :meth:`_split33_factors`

        OUTPUT: an elliptic curve over the base field

        EXAMPLES::

            sage: F = GF(11)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 + x + 1)
            sage: fac = (None, None, None, F(2), [F(1), F(1), F(0), F(1)])
            sage: J._split33_curve(fac)
            Elliptic Curve defined by y^2 = x^3 + 4*x + 8 over Finite Field
            of size 11

        TESTS::

            sage: J._split33_curve(fac).base_ring() is J.base_ring()
            True
        """
        c, g = fac[3], fac[4]
        return EllipticCurve(self.base_ring(),
                             [0, c * g[2], 0, c * c * g[1], c * c * c * g[0]])

    def _split33_pullback(self, fac: tuple,
                          P: EllipticCurvePoint) -> JacobianPoint:
        r"""
        Return the pullback `\psi^*(P) = [\psi^{-1}(P) - \psi^{-1}(O)]` of a
        point `P` under a cover `\psi` of :meth:`split33`.

        The fibre over `P = (X', Y')` is cut out by `u = \mathrm{num} -
        X\,\mathrm{den}` (with `X = X'/c`) and `v = Y\mathrm{den}^2/s \bmod
        u`, together with `\infty` to multiplicity `3 - \deg u`; one
        reduction step gives the divisor class. The fibre over `O` consists
        of the poles of `\psi`.

        This is used by :meth:`_split33_pullback_any`.

        INPUT:

        - ``fac`` -- a cover, as returned by :meth:`_split33_factors`

        - ``P`` -- a point of the monic model of its codomain (see
          :meth:`_split33_curve`)

        OUTPUT: a divisor class of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: φ = next(φ for φ in (J.isogeny33(K) for K in
            ....:     J.max_iso_33_subgroup_gens())
            ....:     if isinstance(φ, SplittingIsogeny33))
            sage: fac1, _ = φ._dual_ingredients['factors']
            sage: P = φ.codomain().E1.random_point()
            sage: try:
            ....:     ok = φ(J._split33_pullback(fac1, P))[0] == 3 * P
            ....: except ZeroDivisionError:
            ....:     ok = True  # the fibre meets a zero of s
            sage: ok
            True

        TESTS::

            sage: J._split33_pullback(fac1, 0 * P) == J()
            True
        """
        f = self._poly
        F, Fx, _ = self._Fx
        if P.is_zero():
            return self()
        num, den, s = (Fx(z) for z in fac[:3])
        # the poles of ψ: den, or the complementary Weierstraß points
        poles = self(Fx(den if den.degree() <= 2 else f // den).monic(),
                     Fx.zero())
        ic = ~fac[3]
        X, Y = P[0] * ic, P[1] * ic
        u = num - X * den
        if u.degree() < 1:
            # the fibre is 3∞ (a cover a_2 = 1/h over X = 0)
            return -poles
        if u.gcd(s).degree() > 0:
            raise ZeroDivisionError("the fibre meets a zero of s")
        v = (Y * den ** 2 * s.inverse_mod(u)) % u
        w, rem = (f - v ** 2).quo_rem(u)
        if rem:
            raise ValueError("the point is not on the codomain")
        w = w.monic()
        return self(w, (-v) % w) - poles

    def _split33_pullback_any(self, fac: tuple, P: EllipticCurvePoint,
                              tries: int = 8) -> JacobianPoint:
        r"""
        Return the pullback of the point `P` under a cover of
        :meth:`split33`, also when its fibre meets a zero of `s`.

        Since `\psi^*` is a homomorphism, `\psi^*(P) = \psi^*(P + Q) -
        \psi^*(Q)` for a random point `Q`; see :meth:`_split33_pullback`.

        This is used by the dual of :meth:`split33` and by
        :meth:`EllipticProduct.gluing33`.

        INPUT:

        - ``fac`` -- a cover, as returned by :meth:`_split33_factors`

        - ``P`` -- a point of the monic model of its codomain

        - ``tries`` -- integer (default: `8`); the number of random shifts

        OUTPUT: a divisor class of ``self``

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: φ = next(φ for φ in (J.isogeny33(K) for K in
            ....:     J.max_iso_33_subgroup_gens())
            ....:     if isinstance(φ, SplittingIsogeny33))
            sage: fac1, _ = φ._dual_ingredients['factors']
            sage: P = φ.codomain().E1.random_point()
            sage: φ(J._split33_pullback_any(fac1, P))[0] == 3 * P
            True

        TESTS::

            sage: Q = φ.codomain().E1.random_point()
            sage: (J._split33_pullback_any(fac1, P + Q) ==
            ....:  J._split33_pullback_any(fac1, P)
            ....:  + J._split33_pullback_any(fac1, Q))
            True
        """
        try:
            return self._split33_pullback(fac, P)
        except ZeroDivisionError:
            pass
        E = P.curve()
        for _ in range(tries):
            Q = E.random_point()
            try:
                return (self._split33_pullback(fac, P + Q)
                        - self._split33_pullback(fac, Q))
            except ZeroDivisionError:
                continue
        raise ArithmeticError(f"degenerate pullback after {tries} shifts")

    def split33(
        self,
        kernel_gens: KernelGens,
        _data: tuple | None = None,
        _poles: tuple | None = None
    ) -> SplittingIsogeny33:
        r"""
        Return the `(3,3)`-isogeny with kernel generated by ``kernel_gens``,
        whose codomain is a product of elliptic curves.

        The image of `[P - \infty]` is `(\psi_1(P), \psi_2(P) + \tau_2)`,
        where `\psi_i: \mathcal{C} \to \mathcal{E}_i` are covers of degree
        `3` with `\psi_i \circ \iota = -\psi_i` for the hyperelliptic
        involution `\iota`, and `\tau_2 = \psi_2(\infty)` is the point `(0,
        0)` of order `2`. The covers come from a partition of the Weierstraß
        points into two triples and linear conditions given by the kernel
        (see :meth:`_split33_partitions`), and are then found in closed form
        with no root finding (see :meth:`_split33_factors`). The candidate
        which maps the kernel to zero is kept. Divisor classes are mapped by
        the chord and tangent rule over `\GF{q}[t]/(u)` (see
        :meth:`_split33_sum`).

        This needs a quintic model with rational Weierstraß points; see
        :meth:`isogeny33` for the general case.

        INPUT:

        - ``kernel_gens`` -- pair of divisor classes generating a maximal
          isotropic subgroup of the `3`-torsion, with `\deg u = 2`

        - ``_data`` -- tuple or ``None`` (default: ``None``); the output of
          :meth:`_kernel33_data`, if known

        - ``_poles`` -- pair of roots of `f` or ``None`` (default:
          ``None``); the finite poles `e_d, e_e` of the first cover, if
          known, so that only this partition is tried

        OUTPUT: a :class:`SplittingIsogeny33`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: f = ((35 + 2*ω)*x^5 + (26 + 38*ω)*x^4 + (20 + 6*ω)*x^3
            ....:      + (39 + 13*ω)*x^2 + (31 + 5*ω)*x + 46 + 6*ω)
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: Ks = J.max_iso_33_subgroup_gens()
            sage: K = next(K for K in Ks
            ....:          if not J._u_candidates33(J._kernel33_data(K)))
            sage: φ = J.split33(K); φ.codomain()
            The Cartesian product of (Elliptic Curve defined by ...)
            sage: [φ(T) == φ.codomain()() for T in K]
            [True, True]
            sage: D, E = J.random_element(), J.random_element()
            sage: φ(D + E) == φ(D) + φ(E)
            True

        The dual isogeny, the sum of the pullbacks of the covers::

            sage: φ.dual()(φ(D)) == 3 * D
            True

        TESTS::

            sage: K = next(K for K in Ks
            ....:          if J._u_candidates33(J._kernel33_data(K)))
            sage: J.split33(K)
            Traceback (most recent call last):
            ...
            ValueError: the codomain is not a product of elliptic curves
        """
        data = self._kernel33_data(kernel_gens) if _data is None else _data
        fl, es, us, gens, Ts = data
        F = self.base_ring()
        pairs = None
        if _poles is not None:
            pairs = [(d, e) for d, e in combinations(range(5), 2)
                     if {es[d], es[e]} == set(_poles)]
        candidates = self._split33_partitions(fl, us, es, F, pairs)
        if not candidates:
            raise ValueError("the codomain is not a product of elliptic "
                             "curves")
        for d, e, p1, r in candidates:
            try:
                facs = self._split33_factors(fl, es, d, e, p1, r, F)
                if all(self._split33_kills(fac, *g)
                       for fac in facs for g in gens):
                    break
            except ArithmeticError:
                continue
        else:
            raise ArithmeticError("no partition passed the certificate")
        E1, E2 = (self._split33_curve(fac) for fac in facs)
        codomain = EllipticProduct(E1, E2, roots=tuple(
            tuple(sorted(fac[3] * a for a in fac[5])) for fac in facs))
        Es = (E1, E2)
        one = F.one()
        τ2 = E2.point([F.zero(), F.zero(), one], check=False)
        kernel = []

        def point(i: int, XY: tuple | None) -> EllipticCurvePoint:
            if XY is None:
                return Es[i](0)
            c = facs[i][3]
            return Es[i].point([c * XY[0], c * XY[1], one], check=False)

        def image(D: JacobianPoint) -> ProductPoint:
            u, v = D.uv()
            d = u.degree()
            if d == 0:
                return codomain()
            if d == 1:
                x0, y0 = -u[0], v[0]
                Ps = []
                for i, fac in enumerate(facs):
                    dn = _horner(fac[1], x0)
                    if dn.is_zero():
                        Ps.append(Es[i](0))
                    else:
                        Ps.append(point(i, (_horner(fac[0], x0) / dn,
                                            y0 * _horner(fac[2], x0)
                                            / (dn * dn))))
                # ψ2(∞) = τ2, so [P - ∞] maps to (ψ1(P), ψ2(P) + τ2)
                return codomain(Ps[0], Ps[1] + τ2)
            args = (u[1], u[0], v[1], v[0])
            return codomain(*(point(i, self._split33_sum(fac, *args))
                              for i, fac in enumerate(facs)))

        def φ(D: JacobianPoint) -> ProductPoint:
            try:
                return image(D)
            except (ArithmeticError, ValueError):
                pass
            # φ(D) = φ(D + T) for T in the kernel
            if not kernel:
                T1, T2 = Ts
                kernel.extend(a * T1 + b * T2 for a in range(3)
                              for b in range(3) if a or b)
            for T in kernel:
                try:
                    return image(D + T)
                except (ArithmeticError, ValueError):
                    continue
            raise ArithmeticError("evaluation failed on all kernel "
                                  "translates")

        ψ = SplittingIsogeny33(self, codomain, Ts, φ)
        ψ._dual_ingredients['factors'] = facs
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
            the linear recurrence of :meth:`_cartier_manin_recurrence`, in
            `O(p)` operations and `O(1)` memory. It works for any `p`, and
            for `p > 2^{12}` it is about as fast as ``'power'`` on models of
            degree `5` and up to twice as fast on models of degree `6`;
          - ``None``: ``'power'`` for `p < 2^{12}` and ``'recurrence'``
            otherwise.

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
            return not any(self._cartier_manin_recurrence())
        raise ValueError("algorithm must be 'power', 'recurrence' or None")

    def _cartier_manin_recurrence(self) -> list[FieldElt]:
        r"""
        Return the entries of the Cartier--Manin matrix of a translate of
        `\mathcal{C}`, computed by a linear recurrence.

        This is used by :meth:`is_superspecial` with
        ``algorithm='recurrence'``.

        Write `f = \sum_{i=0}^d a_i x^i` and `g = f^n = \sum_k b_k x^k`, with
        `n = (p - 1)/2`. From `f g' = n f' g`,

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

        OUTPUT: a list of four elements `b_{p-1}, b_{p-2}, b_{2p-1},
        b_{2p-2}` of the base field

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 - x)
            sage: J._cartier_manin_recurrence()
            [0, 0, 0, 0]
            sage: J = HyperellipticJacobian_g2_generic(x^6 + 3*x^5 + 7*x + ω)
            sage: any(J._cartier_manin_recurrence())
            True

        TESTS:

        Without a translation, the entries agree with the coefficients of
        `f^n`::

            sage: f = x^6 + 3*x^5 + 7*x + ω
            sage: J = HyperellipticJacobian_g2_generic(f)
            sage: p = 6143; h = f^((p - 1) // 2)
            sage: J._cartier_manin_recurrence() == [
            ....:     h[p - 1], h[p - 2], h[2*p - 1], h[2*p - 2]]
            True
        """
        F = self.base_ring()
        p = F.characteristic()
        f = self._poly
        x = f.parent().gen()
        c = next(c for c in F if f(c))
        f = f(x + c)
        D = 6 if f.degree() == 6 else 5
        n = (p - 1) // 2
        a = f.list()
        ā = (a + [F(0)] * (D + 1 - len(a)))[::-1]
        i1, i2 = D * n - (2 * p - 1), D * n - (2 * p - 2)
        if F.degree() <= 2:
            if F.degree() == 2:
                m = F.modulus()
                c0, c1, ω = int(m[0]), int(m[1]), F.gen()
            else:
                c0, c1, ω = 0, 0, F(0)

            def pair(e):
                v = (e.polynomial().list() + [0, 0])[:2]
                return (int(v[0]), int(v[1]))

            def element(t):
                return F(t[0]) + F(t[1]) * ω

            q = F.cardinality()
            lo = self._recurrence_coefficients_int(
                [pair(e) for e in a], n, p, q, c0, c1, p - 1)
            hi = self._recurrence_coefficients_int(
                [pair(e) for e in ā], n, p, q, c0, c1, max(i1, i2))
            return [element(lo[p - 1]), element(lo[p - 2]),
                    element(hi[i1]), element(hi[i2])]
        lo = self._recurrence_coefficients(a, n, p - 1)
        hi = self._recurrence_coefficients(ā, n, max(i1, i2))
        return [lo[p - 1], lo[p - 2], hi[i1], hi[i2]]

    @staticmethod
    def _recurrence_coefficients(a: list[FieldElt], n: Int, K: Int
                                 ) -> list[FieldElt]:
        r"""
        Return the coefficients `b_0, \ldots, b_K` of `(\sum_i a_i x^i)^n`,
        for `a_0 \neq 0` and `K` less than the characteristic.

        This is used by :meth:`is_superspecial`, through
        :meth:`_cartier_manin_recurrence`, over fields of degree above `2`.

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
        c_1 = 0` and `v = 0`. This is used by
        :meth:`is_superspecial`, through :meth:`_cartier_manin_recurrence`.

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

        This is used by :meth:`isogeny22`, :meth:`anti_isometry22`,
        :meth:`isogeny33` and :meth:`gluing33`, when the kernel is not
        rational.

        INPUT:

        - ``K`` -- finite field extending the base field

        - ``kernel_gens`` -- pair of points over `K` generating a
          `(2,2)`-subgroup or a `(3,3)`-subgroup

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
    def _22_subgroup_gens(self) -> tuple[KernelGens, ...]:
        r"""
        Return generators of each of the 35 subgroups of ``self`` isomorphic to
        `(\ZZ/2\ZZ)^2`.

        Only 15 of them are maximal isotropic, i.e., kernels of
        `(2,2)`-isogenies; see :meth:`max_iso_22_subgroup_gens`.

        It is not used by other methods; :meth:`max_iso_22_subgroup_gens`
        returns the 15 maximal isotropic ones.

        OUTPUT: a tuple of 35 pairs of points

        EXAMPLES::

            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E1 = EllipticCurve(F, [-1, 0])
            sage: E2 = EllipticCurve(F, [0, -1, 0, -4, 4])
            sage: A = EllipticProduct(E1, E2)
            sage: G = A._22_subgroup_gens()
            sage: len(G)
            35

        TESTS::

            sage: all(P != Q and 2 * P == A() and 2 * Q == A() for P, Q in G)
            True
        """
        result = []
        T = self.torsion_gens(2)
        for V in VectorSpace(GF(2), 4).subspaces(2):
            v = [[Integer(g) for g in G] for G in V.gens()]
            β = tuple(dot(T, v[i]) for i in range(2))
            result.append(β)
        return tuple(result)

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
    ) -> AntiIsometryIsogeny:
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

        OUTPUT: an :class:`AntiIsometryIsogeny`, or a composite with a base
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
            'AntiIsometryIsogeny'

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
                return AntiIsometryIsogeny(self, self, kernel_gens, φ)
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

        OUTPUT: a :class:`GluingIsogeny`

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
        ψ = GluingIsogeny(self, codomain, kernel_gens, φ)
        ψ._dual_ingredients['kernel'] = (codomain(x ** 2 - α1ʼ, 0),
                                         codomain(x ** 2 - α2ʼ, 0))
        return ψ

    @staticmethod
    def _rational_3_torsion(
        E: EllipticCurve_finite_field
    ) -> list[EllipticCurvePoint]:
        r"""
        Return the nonzero rational points of order `3` of `\mathcal{E}`.

        This is used by :meth:`isogeny33` and the duals of the
        `(3,3)`-isogenies.

        INPUT:

        - ``E`` -- an elliptic curve over a finite field

        OUTPUT: a list of points, of length `0`, `2` or `8`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: len(EllipticProduct._rational_3_torsion(E))
            8

        TESTS::

            sage: E = EllipticCurve(GF(47), [1, 0])
            sage: len(EllipticProduct._rational_3_torsion(E))
            2
            sage: E = EllipticCurve(GF(47), [2, 1])
            sage: EllipticProduct._rational_3_torsion(E)
            []
        """
        out = []
        for X in _distinct_roots(E.division_polynomial(3)):
            if E.is_x_coord(X):
                P = E.lift_x(X)
                out += [P, -P]
        return out

    @staticmethod
    def _ec_isomorphisms33(
        E: EllipticCurve_finite_field,
        Eʼ: EllipticCurve_finite_field
    ) -> list[tuple[FieldElt, FieldElt]]:
        r"""
        Return the isomorphisms `\mathcal{E} \to \mathcal{E}'` over the base
        field, as pairs `(u, r)` for `(x, y) \mapsto ((x - r)/u^2, y/u^3)`.

        Both curves have models `y^2 = x^3 + a_2x^2 + a_4x + a_6`. With the
        invariants `A`, `B` of the short Weierstraß models, `u^4 = A/A'` and
        `u^6 = B/B'`, and `r = (u^2a_2' - a_2)/3`. This avoids Sage's
        isomorphism search, which builds a polynomial ring each time.

        This is used by :meth:`_classify_kernel33` and :meth:`_glue33_try`.

        INPUT:

        - ``E``, ``Eʼ`` -- elliptic curves over the same finite field, with
          `a_1 = a_3 = 0`

        OUTPUT: a list of pairs of field elements

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [0, 1, 0, 2, 3])
            sage: Eʼ = E.change_weierstrass_model(2, 3, 0, 0)
            sage: isos = EllipticProduct._ec_isomorphisms33(E, Eʼ)
            sage: (F(2), F(3)) in isos, len(isos) == len(E.isomorphisms(Eʼ))
            (True, True)
            sage: u, r = isos[-1]; P = E.random_point()
            sage: while P.is_zero(): P = E.random_point()
            sage: Eʼ.is_on_curve((P[0] - r) / u^2, P[1] / u^3)
            True

        TESTS::

            sage: E = EllipticCurve(F, [1, 0])
            sage: len(EllipticProduct._ec_isomorphisms33(E, E))
            4
        """
        if E.j_invariant() != Eʼ.j_invariant():
            return []

        def short(C):
            _, a2, _, a4, a6 = C.a_invariants()
            return (a2, a4 - a2 * a2 / 3,
                    a6 - a2 * a4 / 3 + 2 * a2 ** 3 / 27)

        a2, A, B = short(E)
        a2ʼ, Aʼ, Bʼ = short(Eʼ)
        if A and B:
            u2 = (B / Bʼ) / (A / Aʼ)
            if u2 * u2 != A / Aʼ:
                return []
            us = _sqrts(u2)
        else:
            Fx = PolynomialRing(E.base_ring(), 'x')
            z = Fx.zero()
            us = _distinct_roots(
                Fx([-B / Bʼ, z, z, z, z, z, 1]) if A.is_zero()
                else Fx([-A / Aʼ, z, z, z, 1]))
        return [(u, (u * u * a2ʼ - a2) / 3) for u in us]

    @staticmethod
    def _ec_map33(Eʼ: EllipticCurve_finite_field, u: FieldElt,
                  r: FieldElt) -> Callable:
        r"""
        Return the map `P \mapsto ((x - r)/u^2, y/u^3)` to `\mathcal{E}'`.

        This is used by :meth:`_classify_kernel33`, :meth:`anti_isometry33`
        and :meth:`_glue33_try`.

        INPUT:

        - ``Eʼ`` -- an elliptic curve, the codomain

        - ``u``, ``r`` -- an entry of :meth:`_ec_isomorphisms33`

        OUTPUT: a function from points to points of ``Eʼ``

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: u, r = EllipticProduct._ec_isomorphisms33(E, E)[-1]
            sage: ι = EllipticProduct._ec_map33(E, u, r)
            sage: P, Q = E.random_point(), E.random_point()
            sage: ι(P + Q) == ι(P) + ι(Q)
            True

        TESTS::

            sage: ι(E(0)) == E(0)
            True
        """
        iu2 = ~(u * u)
        iu3 = iu2 / u
        one = u.parent().one()

        def ι(P: EllipticCurvePoint) -> EllipticCurvePoint:
            if P.is_zero():
                return Eʼ(0)
            return Eʼ.point([(P[0] - r) * iu2, P[1] * iu3, one],
                            check=False)
        return ι

    @staticmethod
    def _ec_isomorphism_from_points33(
        E: EllipticCurve_finite_field,
        Eʼ: EllipticCurve_finite_field,
        pairs: list
    ) -> tuple[FieldElt, FieldElt] | None:
        r"""
        Return the isomorphism `\iota: \mathcal{E} \to \mathcal{E}'` with
        `\iota(S) = R` for the pairs `(S, R)` in ``pairs``, as a pair `(u,
        r)` for `(x, y) \mapsto ((x - r)/u^2, y/u^3)`, or ``None`` if there
        is none.

        Both curves have models `y^2 = x^3 + a_2x^2 + a_4x + a_6`, so `r =
        (u^2a_2' - a_2)/3` as in :meth:`_ec_isomorphisms33`. A pair `(S, R)`
        of points of order at least `3` gives `u^2 = (x(S) + a_2/3)/(x(R) +
        a_2'/3)` and `u^3 = y(S)/y(R)`, once `x(R) + a_2'/3 \neq 0`. The
        result is checked on the curve equations and on all pairs. This
        replaces the root finding of :meth:`_ec_isomorphisms33` when the
        images of a few points are known.

        This is used by :meth:`_classify_kernel33` and
        :meth:`anti_isometry33`.

        INPUT:

        - ``E``, ``Eʼ`` -- elliptic curves over the same field, with `a_1 =
          a_3 = 0`

        - ``pairs`` -- list of pairs `(S, R)` of points of ``E`` and ``Eʼ``

        OUTPUT: a pair of field elements, or ``None``

        EXAMPLES::

            sage: E = EllipticCurve(GF(47), [1, 0]); S = E.lift_x(GF(47)(1))
            sage: u, r = GF(47)(5), GF(47)(0)
            sage: Eʼ = EllipticCurve(GF(47), [1 / u^4, 0])
            sage: R = Eʼ(S[0] / u^2, S[1] / u^3)
            sage: iso = EllipticProduct._ec_isomorphism_from_points33
            sage: iso(E, Eʼ, [(S, R)]) == (u, r)
            True
            sage: iso(E, Eʼ, [(S, -R)]) == (-u, r)
            True

        TESTS::

            sage: iso(E, Eʼ, [(S, R), (S, -R)]) is None
            True
        """
        _, a2, _, a4, a6 = E.a_invariants()
        _, a2ʼ, _, a4ʼ, a6ʼ = Eʼ.a_invariants()
        u = u2 = None
        for S, R in pairs:
            if S.is_zero() or R.is_zero():
                continue
            dx = R[0] + a2ʼ / 3
            if dx.is_zero() or R[1].is_zero():
                continue
            u2 = (S[0] + a2 / 3) / dx
            if u2.is_zero():
                return None
            u = S[1] / (R[1] * u2)
            break
        if u is None or u * u != u2:
            return None
        r = (u2 * a2ʼ - a2) / 3
        # (x, y) = (u^2 X + r, u^3 Y) turns E into Eʼ
        u4 = u2 * u2
        if ((3 * r * r + 2 * a2 * r + a4) != u4 * a4ʼ
                or ((r + a2) * r + a4) * r + a6 != u4 * u2 * a6ʼ):
            return None
        ι = EllipticProduct._ec_map33(Eʼ, u, r)
        if any(ι(S) != R for S, R in pairs):
            return None
        return (u, r)

    def _model33(self, kernel_gens: KernelGens,
                 method: str) -> AbelianSurfaceHom | None:
        r"""
        Return the `(3,3)`-isogeny ``method`` computed on a model of ``self``
        with `a_1 = a_3 = 0`, or ``None`` if ``self`` already has such a
        model.

        The `(3,3)`-methods of :class:`EllipticProduct` need factors of the
        form `y^2 = x^3 + a_2x^2 + a_4x + a_6`. Otherwise `y \mapsto y +
        (a_1x + a_3)/2` moves each factor to this form, which leaves `x`
        unchanged, and the isogeny is composed with this isomorphism.

        This is used by :meth:`isogeny33`, :meth:`anti_isometry33` and
        :meth:`gluing33`.

        INPUT:

        - ``kernel_gens`` -- pair of points of ``self``

        - ``method`` -- string; the name of the method to call

        OUTPUT: an :class:`AbelianSurfaceHom` or ``None``

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: Eʼ = E.change_weierstrass_model(1, 3, 1, 2)
            sage: A = EllipticProduct(Eʼ, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if not any(G[1].is_zero() for G in K))
            sage: φ = A._model33(K, 'isogeny33'); φ.domain() is A
            True
            sage: all(φ(G) == φ.codomain()() for G in K)
            True

        TESTS::

            sage: EllipticProduct(E, E)._model33(K, 'isogeny33') is None
            True
        """
        if all(E.a1().is_zero() and E.a3().is_zero()
               for E in (self.E1, self.E2)):
            return None
        Cs, γs = [], []
        for E in (self.E1, self.E2):
            C = E.change_weierstrass_model(1, 0, -E.a1() / 2, -E.a3() / 2)
            Cs.append(C)
            γs.append(E.isomorphism_to(C))
        B = EllipticProduct(*Cs)
        ι = self._product_isomorphism(B, *γs)
        φ = getattr(B, method)(tuple(ι(G) for G in kernel_gens))
        return ι.post_compose(φ, kernel_gens)

    def _classify_kernel33(self, kernel_gens: KernelGens) -> tuple:
        r"""
        Return the kind of the maximal isotropic subgroup of `\mathcal{E}_1[3]
        \times \mathcal{E}_2[3]` generated by ``kernel_gens``.

        There are three kinds (`40` subgroups in all, if the `3`-torsion is
        rational):

        - a product `K_1 \times K_2` (`16`), for :meth:`product33`;
        - the graph of `\psi` on `\mathcal{E}_1[3]`, for a `2`-isogeny `\psi:
          \mathcal{E}_1 \to \mathcal{E}_2`, for :meth:`anti_isometry33`. Its
          quotient is a product by Kani's criterion. If the graph is
          rational, so is `\psi`: for `\sigma` in the Galois group, `\psi -
          \psi^\sigma` vanishes on `\mathcal{E}_1[3]` and has degree at most
          `8 < 9`;
        - any other graph, for :meth:`gluing33`.

        A graph is told apart by its theta section `s` (see
        :meth:`_theta_section33`). The quotient is a product exactly when
        `s` vanishes at one of the nine points `(T_1, T_2)` with both `T_i`
        of order `2`. The pullback of a symmetric theta divisor has even
        multiplicity at these points, and only the theta divisor of a
        product has a point of order `2` of even positive multiplicity, its
        node. The zero is then the unique one, and `\psi = \iota \circ
        \psi_0` with `\ker \psi_0 = \langle T_1 \rangle`. So `\psi_0` comes
        from Vélu's formulae and the isomorphism `\iota` from
        :meth:`_ec_isomorphism_from_points33`, with no root finding. The
        search over the rational `2`-isogenies of `\mathcal{E}_1` runs only
        if the points of order `2` are not rational or these steps fail.

        This is used by :meth:`isogeny33`, :meth:`product33`,
        :meth:`anti_isometry33` and :meth:`gluing33`.

        INPUT:

        - ``kernel_gens`` -- pair of points of ``self``

        OUTPUT: one of ``('product', P, Q)`` with `K_1 = \langle P \rangle`
        and `K_2 = \langle Q \rangle`; ``('anti_isometry', ψ0, (u, r))``
        with `\psi` the composite of the `2`-isogeny ``ψ0`` and an
        isomorphism (see :meth:`_ec_isomorphisms33`); or ``('gluing', s,
        None)`` with `s` the theta section, or ``None`` if it was not
        computed

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: kinds = [A._classify_kernel33(K)[0]
            ....:          for K in A.max_iso_33_subgroup_gens()]
            sage: sorted((k, kinds.count(k)) for k in set(kinds))
            [('anti_isometry', 4), ('gluing', 20), ('product', 16)]

        The `2`-isogeny of an anti-isometry kernel::

            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'anti_isometry')
            sage: _, ψ0, (u, r) = A._classify_kernel33(K)
            sage: ι = A._ec_map33(E, u, r)
            sage: [ι(ψ0(Q)) == R for Q, R in K]
            [True, True]

        TESTS::

            sage: P1, P2, Q1, Q2 = A.symplectic_torsion_basis(3)
            sage: A._classify_kernel33((P1, Q1))
            Traceback (most recent call last):
            ...
            ValueError: the subgroup is not isotropic
            sage: A._classify_kernel33((P1, 2 * P1))
            Traceback (most recent call last):
            ...
            ValueError: the generators do not span a subgroup of order 9 of
            the 3-torsion
        """
        (Q1, R1), (Q2, R2) = kernel_gens

        def order3(P: EllipticCurvePoint) -> bool:
            # P = O or ψ_3(x(P)) = 0, for a model with a1 = a3 = 0
            if P.is_zero():
                return True
            C = P.curve()
            if C.a1() or C.a3():
                return (3 * P).is_zero()
            _, a2, _, a4, a6 = C.a_invariants()
            x = P[0]
            return (((3 * x + 4 * a2) * x + 6 * a4) * x * x + 12 * a6 * x
                    + 4 * a2 * a6 - a4 * a4).is_zero()

        if (not all(order3(T) for T in (Q1, Q2, R1, R2))
                or (Q1.is_zero() and R1.is_zero())
                or (Q2.is_zero() and R2.is_zero())
                or (Q2 == Q1 and R2 == R1) or (Q2 == -Q1 and R2 == -R1)):
            raise ValueError("the generators do not span a subgroup of "
                             "order 9 of the 3-torsion")

        def e(P: EllipticCurvePoint, Q: EllipticCurvePoint) -> FieldElt:
            return 1 if P.is_zero() or Q.is_zero() else P.weil_pairing(Q, 3)
        if e(Q1, Q2) * e(R1, R2) != 1:
            raise ValueError("the subgroup is not isotropic")
        if Q1.is_zero() or Q2.is_zero() or Q2 == Q1 or Q2 == -Q1:
            # the projection to E1 has order 3, so K = K1 x K2
            return ('product', Q1 if Q1 else Q2, R1 if R1 else R2)
        F = self.base_ring()
        if self.splitting_field() is F:
            try:
                s = self._theta_section33(kernel_gens)
            except ValueError:
                s = None
            if s is not None:
                c0, c1, c2, c3, _ = s
                r1, r2 = self.roots()
                zeros = [a for a in r1 for b in r2
                         if (c0 + c1 * a + (c2 + c3 * a) * b).is_zero()]
                if not zeros:
                    return ('gluing', s, None)
                if len(zeros) == 1:
                    # the zero (T1, T2) has <T1> = ker ψ0
                    T1 = self.E1.point([zeros[0], F.zero(), F.one()],
                                       check=False)
                    ψ0 = self.E1.isogeny(T1, algorithm='velu')
                    ur = self._ec_isomorphism_from_points33(
                        ψ0.codomain(), self.E2,
                        [(ψ0(Q1), R1), (ψ0(Q2), R2)])
                    if ur is not None:
                        return ('anti_isometry', ψ0, ur)
        for ψ0 in self.E1.isogenies_prime_degree(2):
            S1, S2 = ψ0(Q1), ψ0(Q2)
            for u, r in self._ec_isomorphisms33(ψ0.codomain(), self.E2):
                ι = self._ec_map33(self.E2, u, r)
                if ι(S1) == R1 and ι(S2) == R2:
                    return ('anti_isometry', ψ0, (u, r))
        return ('gluing', None, None)

    def isogeny33(self, kernel_gens: KernelGens) -> AbelianSurfaceHom:
        r"""
        Return the `(3,3)`-isogeny from ``self`` with kernel generated by
        ``kernel_gens``.

        Depending on the kernel (see :meth:`_classify_kernel33`), this is

        - :meth:`product33`, if the kernel is a product of subgroups of
          `\mathcal{E}_1` and `\mathcal{E}_2`;
        - :meth:`anti_isometry33`, if the kernel is the graph of a
          `2`-isogeny `\mathcal{E}_1 \to \mathcal{E}_2`;
        - :meth:`gluing33` otherwise.

        If the kernel is only defined over an extension of the base field,
        the isogeny is computed there; points of ``self`` are base changed
        automatically.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a maximal isotropic
          subgroup of the `3`-torsion, e.g. an entry of
          :meth:`max_iso_33_subgroup_gens`

        OUTPUT: an :class:`AbelianSurfaceHom` of reduced degree `3`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: Ks = A.max_iso_33_subgroup_gens()
            sage: φs = [A.isogeny33(K) for K in Ks]
            sage: sorted(set(type(φ[-1]).__name__ for φ in φs))
            ['AntiIsometryIsogeny33', 'GluingIsogeny33', 'ProductIsogeny33']
            sage: all(φ(G) == φ.codomain()() for φ, K in zip(φs, Ks)
            ....:     for G in K)
            True
            sage: P = A.random_element()
            sage: all(φ(2 * P) == 2 * φ(P) for φ in φs)
            True

        TESTS::

            sage: all(φ.dual()(φ(P)) == 3 * P for φ in φs[::7])
            True
        """
        F = self.base_ring()
        K = self._point_field(kernel_gens[0])
        if not (K is F or F.has_coerce_map_from(K)):
            return self._via_extension(K, kernel_gens, 'isogeny33')
        φ = self._model33(kernel_gens, 'isogeny33')
        if φ is not None:
            return φ
        data = self._classify_kernel33(kernel_gens)
        if data[0] == 'product':
            return self.product33(kernel_gens, data)
        if data[0] == 'anti_isometry':
            return self.anti_isometry33(kernel_gens, data)
        return self.gluing33(kernel_gens, data)

    def product33(
        self,
        kernel_gens: KernelGens,
        _data: tuple | None = None
    ) -> ProductIsogeny33:
        r"""
        Return the product of `3`-isogenies with kernel ``kernel_gens``.

        If ``kernel_gens`` generates `\langle (P, O) \rangle \times \langle (O,
        Q) \rangle`, this is

        .. MATH::

            \mathcal{E}_1 \times \mathcal{E}_2 \to
            \mathcal{E}_1/\langle P \rangle
            \times \mathcal{E}_2/\langle Q \rangle,

        computed with Vélu's formulae.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a product
          `(3,3)`-subgroup

        - ``_data`` -- tuple or ``None`` (default: ``None``); the output of
          :meth:`_classify_kernel33`, if known

        OUTPUT: a :class:`ProductIsogeny33`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: P1, P2, Q1, Q2 = A.symplectic_torsion_basis(3)
            sage: φ = A.product33((P1, P2))
            sage: φ(P1) == φ(P2) == φ.codomain()()
            True
            sage: P = A.random_element(); φ.dual()(φ(P)) == 3 * P
            True

        TESTS::

            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: A.product33(K)
            Traceback (most recent call last):
            ...
            ValueError: the kernel is not a product
        """
        data = self._classify_kernel33(kernel_gens) if _data is None \
            else _data
        if data[0] != 'product':
            raise ValueError("the kernel is not a product")
        _, P, Q = data
        φ1, φ2 = self.E1.isogeny(P), self.E2.isogeny(Q)
        codomain = EllipticProduct(φ1.codomain(), φ2.codomain())

        def φ(R: ProductPoint) -> ProductPoint:
            return codomain(φ1(R[0]), φ2(R[1]))

        ψ = ProductIsogeny33(self, codomain, kernel_gens, φ)
        ψ._dual_ingredients['isogenies'] = (φ1, φ2)
        return ψ

    def anti_isometry33(
        self,
        kernel_gens: KernelGens,
        _data: tuple | None = None
    ) -> AntiIsometryIsogeny33:
        r"""
        Return the `(3,3)`-isogeny of ``self`` whose kernel is the graph of
        a `2`-isogeny `\psi: \mathcal{E}_1 \to \mathcal{E}_2` on
        `\mathcal{E}_1[3]`.

        This is the endomorphism `(Q, R) \mapsto (Q + \hat\psi(R), R -
        \psi(Q))` of `\mathcal{E}_1 \times \mathcal{E}_2`. In matrix form it
        is `M = \begin{pmatrix} 1 & \hat\psi \\ -\psi & 1 \end{pmatrix}`,
        with `M^\dagger M = 3`, so it respects the product polarisation, and
        its kernel is the graph of `\psi` on `\mathcal{E}_1[3]`.

        Write `\psi = \iota \circ \psi_0` with `\psi_0` of degree `2` and
        `\iota` an isomorphism. If the points of order `2` of
        `\mathcal{E}_1` are rational, the dual of `\psi_0` is the Vélu
        isogeny `V` with kernel `\psi_0(\mathcal{E}_1[2])`, followed by the
        isomorphism `\iota'` with `\iota'(V(\psi_0(Q))) = 2Q` on a basis of
        `\mathcal{E}_1[3]` (see :meth:`_ec_isomorphism_from_points33`).
        Indeed `\iota' \circ V \circ \psi_0` kills `\mathcal{E}_1[2]`, so it
        is `\varepsilon \circ [2]` for an automorphism `\varepsilon`. If
        `\varepsilon \neq 1`, then `\varepsilon - 1` has degree at most `4
        < 9`, so it cannot kill `\mathcal{E}_1[3]`. Otherwise Sage's dual
        isogeny is used.

        INPUT:

        - ``kernel_gens`` -- pair of points `(Q_1, \psi(Q_1)), (Q_2,
          \psi(Q_2))` with `Q_1, Q_2` a basis of `\mathcal{E}_1[3]`

        - ``_data`` -- tuple or ``None`` (default: ``None``); the output of
          :meth:`_classify_kernel33`, if known

        OUTPUT: an :class:`AntiIsometryIsogeny33`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'anti_isometry')
            sage: φ = A.anti_isometry33(K); φ.codomain() is A
            True
            sage: [φ(G) == A() for G in K]
            [True, True]
            sage: P = A.random_element(); φ.dual()(φ(P)) == 3 * P
            True

        The dual of `\psi` from Vélu's formulae agrees with Sage's::

            sage: _, ψ0, (u, r) = A._classify_kernel33(K)
            sage: ι_inv = A._ec_map33(ψ0.codomain(), ~u, -r / (u * u))
            sage: ψ̂ = φ._dual_ingredients['graph'][1]; R = E.random_point()
            sage: ψ̂(R) == ψ0.dual()(ι_inv(R))
            True

        TESTS::

            sage: P1, P2, Q1, Q2 = A.symplectic_torsion_basis(3)
            sage: A.anti_isometry33((P1, P2))
            Traceback (most recent call last):
            ...
            ValueError: the kernel is not the graph of a 2-isogeny E1 -> E2
        """
        φ = self._model33(kernel_gens, 'anti_isometry33')
        if φ is not None:
            return φ
        data = self._classify_kernel33(kernel_gens) if _data is None \
            else _data
        if data[0] != 'anti_isometry':
            raise ValueError("the kernel is not the graph of a 2-isogeny "
                             "E1 -> E2")
        _, ψ0, (u, r) = data
        E1, Eʼ = self.E1, ψ0.codomain()
        ι = self._ec_map33(self.E2, u, r)
        ι_inv = self._ec_map33(Eʼ, ~u, -r / (u * u))
        ψ0_dual = None
        F = self.base_ring()
        if self.splitting_field() is F:
            # a point of order 2 outside ker ψ0 maps to a generator of
            # ψ0(E1[2])
            k = ψ0.kernel_polynomial()[0]
            T = next(ψ0(E1.point([a, F.zero(), F.one()], check=False))
                     for a in self.roots()[0] if a != -k)
            V = Eʼ.isogeny(T, algorithm='velu')
            (Q1, _), (Q2, _) = kernel_gens
            ur = self._ec_isomorphism_from_points33(
                V.codomain(), E1, [(V(ψ0(Q1)), 2 * Q1),
                                   (V(ψ0(Q2)), 2 * Q2)])
            if ur is not None:
                ι1 = self._ec_map33(E1, *ur)

                def ψ0_dual(R: EllipticCurvePoint) -> EllipticCurvePoint:
                    return ι1(V(R))
        if ψ0_dual is None:
            ψ0_dual = ψ0.dual()

        def ψ(Q: EllipticCurvePoint) -> EllipticCurvePoint:
            return ι(ψ0(Q))

        def ψ̂(R: EllipticCurvePoint) -> EllipticCurvePoint:
            return ψ0_dual(ι_inv(R))

        def φ(P: ProductPoint) -> ProductPoint:
            Q, R = P
            return self(Q + ψ̂(R), R - ψ(Q))

        χ = AntiIsometryIsogeny33(self, self, kernel_gens, φ)
        χ._dual_ingredients['graph'] = (ψ, ψ̂)
        return χ

    def _theta_section33(self, kernel_gens: KernelGens) -> list:
        r"""
        Return the coefficients `(c_0, \ldots, c_4)` of the pullback of the
        theta divisor under the `(3,3)`-gluing with kernel `K` generated by
        ``kernel_gens``, normalised with `c_4 = 1`.

        The pullback is the curve `s = c_0 + c_1X_1 + c_2X_2 + c_3X_1X_2 +
        c_4Y_1Y_2 = 0` on `\mathcal{E}_1 \times \mathcal{E}_2`. It contains
        the six points `(O, T)` and `(T, O)` with `T` of order `2`, and their
        translates by `K`. These are `48` linear conditions of rank `4`.
        Since `s` is even, the translates `(Q, R + T)` and `(Q + T, R)` of
        one of `\pm(Q, R)` suffice. They come from the closed form `X(P + T)
        = \alpha + g'(\alpha)/(X(P) - \alpha)` and `Y(P + T) =
        -g'(\alpha)Y(P)/(X(P) - \alpha)^2` for `T = (\alpha, 0)`, with one
        batch inversion per element of `K`. The rows are reduced as they
        come, and elements of `K` are added until the rank is `4`.

        This is used by :meth:`_classify_kernel33` and :meth:`gluing33`.

        INPUT:

        - ``kernel_gens`` -- pair of points of ``self``

        OUTPUT: a list of five field elements, the last one `1`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: s = A._theta_section33(K); len(s), s[4]
            (5, 1)

        TESTS:

        The section vanishes at the translates by `K` of `(O, T)` and `(T,
        O)`::

            sage: c0, c1, c2, c3, c4 = s
            sage: def ev(P1, P2):
            ....:     return (c0 + c1*P1[0] + c2*P2[0] + c3*P1[0]*P2[0]
            ....:             + c4*P1[1]*P2[1])
            sage: T1, T2 = E.lift_x(A.roots()[0][1]), E.lift_x(A.roots()[1][2])
            sage: [ev(P + T1, Q) for P, Q in K], [ev(P, Q + T2) for P, Q in K]
            ([0, 0], [0, 0])
        """
        F = self.base_ring()
        r1, r2 = self.roots()

        def deltas(rs: list) -> list:
            a, b, c = rs
            return [(a - b) * (a - c), (b - a) * (b - c), (c - a) * (c - b)]
        d1, d2 = deltas(r1), deltas(r2)
        (Q1, R1), (Q2, R2) = kernel_gens
        one = F.one()
        # reduced rows (pivot column, row with 1 at the pivot)
        piv = []

        def add_row(row: list) -> None:
            for c, pr in piv:
                m = row[c]
                if m:
                    row = [a - m * b for a, b in zip(row, pr)]
            for c in range(5):
                if row[c]:
                    ic = ~row[c]
                    row = [a * ic for a in row]
                    # keep the earlier rows reduced at the new pivot
                    for k, (c2, pr) in enumerate(piv):
                        m = pr[c]
                        if m:
                            piv[k] = (c2, [a - m * b
                                           for a, b in zip(pr, row)])
                    piv.append((c, row))
                    return

        elements = ((Q1, R1), (Q2, R2), (Q1 + Q2, R1 + R2),
                    (Q1 - Q2, R1 - R2))
        for Q, R in elements:
            if Q.is_zero() or R.is_zero():
                continue
            xq, yq, xr, yr = Q[0], Q[1], R[0], R[1]
            ds = _batch_inv([xr - b for b in r2] + [xq - a for a in r1])
            for b, d, i in zip(r2, d2, ds[:3]):
                X2 = b + d * i
                add_row([one, xq, X2, xq * X2, -yq * d * yr * i * i])
                if len(piv) == 4:
                    break
            if len(piv) < 4:
                for a, d, i in zip(r1, d1, ds[3:]):
                    X1 = a + d * i
                    add_row([one, X1, xr, X1 * xr, -d * yq * i * i * yr])
                    if len(piv) == 4:
                        break
            if len(piv) == 4:
                break
        if len(piv) != 4:
            raise ValueError("the theta conditions have rank less than 4")
        pc = [c for c, _ in piv]
        free = next(c for c in range(5) if c not in pc)
        out = [F.zero()] * 5
        out[free] = one
        for c, row in piv:
            out[c] = -row[free]
        if not out[4]:
            raise ValueError("the theta section has no Y1 Y2 term")
        i4 = ~out[4]
        return [c * i4 for c in out]

    def _theta_conic33(self, s: list) -> tuple:
        r"""
        Return the Weierstraß points of the codomain of a `(3,3)`-gluing,
        read off the conic of the translates of its theta section ``s``.

        Let `(T_1, T_2)` run over the nine pairs of points of order `2`. The
        codomain is a product exactly when `s` vanishes at one of them (see
        :meth:`_classify_kernel33`), and then this method raises an error.

        For `z = ((\alpha, 0), O)` the `Y_1Y_2`-part of `s(P + z)^2(X_1 -
        \alpha)^3` is `-2c_4\delta b_z` with `\delta = g_1'(\alpha)` and

        .. MATH::

            b_z = (c_1\delta - \alpha A_0) + A_0X_1 + (c_3\delta -
            \alpha A_2)X_2 + A_2X_1X_2,

        where `A_0 = c_0 + c_1\alpha` and `A_2 = c_2 + c_3\alpha`. The same
        holds for `z = (O, (\beta, 0))` with the roles of the factors
        swapped. The six `b_z` lie in a plane. Let `z_\infty, z_d, z_e` be
        the three points `(O, T_2)`. In the basis `b_{z_\infty}, b_{z_d},
        b_{z_e}` of the plane, the six points `(Y_0 : Y_1 : Y_2)` lie on a
        conic `aY_0Y_1 + bY_0Y_2 + cY_1Y_2 = 0`. Its parameter `-Y_2/(a(aY_1
        + bY_2))` is the `x`-coordinate of the Weierstraß point of `z` on a
        model of the codomain with the Weierstraß point of `z_\infty` at
        infinity and that of `z_d` at `0`. Only ratios occur, so no scalar
        is normalised.

        This is used by :meth:`_glue33_theta`.

        INPUT:

        - ``s`` -- the output of :meth:`_theta_section33`

        OUTPUT: a tuple ``(e_e, e_S, α, β)``: the parameter `e_e` of `z_e`,
        the list of the parameters of the three points `((\alpha_k, 0), O)`,
        the roots `\alpha_k` of `g_1` in the same order, and the roots
        `(\beta_\infty, \beta_d, \beta_e)` of `g_2`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: ee, eS, α, β = A._theta_conic33(A._theta_section33(K))
            sage: len(set([F(0), ee] + eS))
            5

        TESTS:

        A product codomain::

            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'anti_isometry')
            sage: A._theta_conic33(A._theta_section33(K))
            Traceback (most recent call last):
            ...
            ValueError: the codomain is a product of elliptic curves
        """
        c0, c1, c2, c3, c4 = s
        r1, r2 = self.roots()
        for a in r1:
            A0, A2 = c0 + c1 * a, c2 + c3 * a
            if any((A0 + A2 * b).is_zero() for b in r2):
                raise ValueError("the codomain is a product of elliptic "
                                 "curves")

        def deltas(rs: list) -> list:
            a, b, c = rs
            return [(a - b) * (a - c), (b - a) * (b - c), (c - a) * (c - b)]

        def cross(u: tuple, v: tuple) -> tuple:
            return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0])

        vs1 = []
        for a, d in zip(r1, deltas(r1)):
            A0, A2 = c0 + c1 * a, c2 + c3 * a
            vs1.append((c1 * d - a * A0, A0, c3 * d - a * A2, A2))
        vs2 = []
        for b, d in zip(r2, deltas(r2)):
            C0, C1 = c0 + c2 * b, c1 + c3 * b
            vs2.append((c2 * d - b * C0, c3 * d - b * C1, C0, C1))
        # coordinates in the basis vs2, from three of the four entries
        for rows in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            M = [[m[i] for i in rows] for m in vs2]
            ad = (cross(M[1], M[2]), cross(M[2], M[0]), cross(M[0], M[1]))
            if not sum(M[0][i] * ad[0][i] for i in range(3)).is_zero():
                break
        else:
            raise ArithmeticError("the translates of the theta section do "
                                  "not span a plane")
        coords = []
        for v in vs1:
            w = [v[i] for i in rows]
            coords.append(tuple(sum(r[i] * w[i] for i in range(3))
                                for r in ad))
        (y0, y1, y2), (z0, z1, z2), (w0, w1, w2) = coords
        a, b, c = cross((y0 * y1, y0 * y2, y1 * y2),
                        (z0 * z1, z0 * z2, z1 * z2))
        if (a * b * c).is_zero() or not (a * w0 * w1 + b * w0 * w2
                                         + c * w1 * w2).is_zero():
            raise ArithmeticError("the translates of the theta section do "
                                  "not lie on a smooth conic")
        dens = [a * b] + [a * (a * t1 + b * t2) for _, t1, t2 in coords]
        if any(d.is_zero() for d in dens):
            raise ArithmeticError("two Weierstraß points coincide")
        inv = _batch_inv(dens)
        ee = -inv[0]
        eS = [-t2 * i for (_, _, t2), i in zip(coords, inv[1:])]
        return ee, eS, list(r1), list(r2)

    def _glue33_covers(self, ee: FieldElt, eS: list, α: list,
                       β: list) -> tuple:
        r"""
        Return the two covers of a `(3,3)`-gluing on the monic model `y^2 =
        h(x)q(x)` of its codomain, given its Weierstraß points.

        With `q = x(x - e_e)` and `h = \prod (x - e_k)`, the first cover is
        `a_1 = p_1/q` with `p_1 - \alpha_kq = t(x - e_k)(x - x_k)^2`. The
        conditions `p_1(e_k) = \alpha_kq(e_k)` leave `p_1 = p_0 + th`, and
        each double-root condition is a quadratic in `t`. The right `t` is
        their common root. Rescaling `x` by `t` makes `p_1` and the model
        monic, and then `Y_1 = ys_1/q^2` with `s_1 = \prod (x - x_k)`.

        The second cover is `a_2 = p_2/h` with `p_2 = \beta_\infty h + m`.
        Here `m` is a quadratic with `m(e_j) = (\beta_j - \beta_\infty)h(e_j)`
        for `j = d, e`, which is again a one-parameter family `m = m_0 +
        t_2q`. The conditions are that `m` is a constant times a square and
        that each `p_2 - \beta_jh` has a double root. The case `t_2 = 0` is
        the one where the fibre over `\beta_\infty` is `3\infty`. Then
        `g_2(a_2) = \nu fs_2^2/h^4` with `f = hq` and `\nu =
        \mathrm{lc}(m)(\beta_\infty - \beta_d)(\beta_\infty - \beta_e)`.

        This is used by :meth:`_glue33_theta`.

        INPUT:

        - ``ee``, ``eS``, ``α``, ``β`` -- the output of
          :meth:`_theta_conic33`

        OUTPUT: a tuple ``(es, (p1, q, s1), (p2, h, s2), ν)``: the five
        finite Weierstraß points (`e_d = 0` and `e_e` first), coefficient
        lists of the covers and a field element

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: es, c1, c2, ν = A._glue33_covers(
            ....:     *A._theta_conic33(A._theta_section33(K)))
            sage: x = polygen(F); p1, q, s1 = (x.parent()(c) for c in c1)
            sage: (prod(p1 - a * q for a in A.roots()[0])
            ....:  == prod(x - e for e in es[2:]) * s1^2)
            True
        """
        F = self.base_ring()
        zero, one = F.zero(), F.one()
        # the first cover, on the model with e_d = 0
        q = [zero, -ee, one]
        h = _prod_linear(eS, F)
        qv = [e * (e - ee) for e in eS]
        ea, eb, ec = eS
        dif = _batch_inv([(ea - eb) * (ea - ec), (eb - ea) * (eb - ec),
                          (ec - ea) * (ec - eb)])
        p0 = [zero, zero, zero]
        for k, a in enumerate(α):
            o = [eS[j] for j in range(3) if j != k]
            w = a * qv[k] * dif[k]
            p0 = _padd(p0, [w * o[0] * o[1], -w * (o[0] + o[1]), w])
        qs, data = [], []
        for e, a in zip(eS, α):
            l0, l1 = _synth_div([p0[i] - a * q[i] for i in range(3)], e)
            m0, m1, _ = _synth_div(h, e)
            qs.append((m1 * m1 - 4 * m0, 2 * l1 * m1 - 4 * l0, l1 * l1))
            data.append((l1, m1))
        t = _common_root(qs)
        if t is None or t.is_zero():
            raise ArithmeticError("no unique first cover")
        it2 = ~(t + t)
        xs = [-(l1 + t * m1) * it2 for l1, m1 in data]
        # rescale x by t: then t = 1 and the model y^2 = h q is monic
        ee = t * ee
        eS = [t * e for e in eS]
        xs = [t * z for z in xs]
        q = [zero, -ee, one]
        h = _prod_linear(eS, F)
        s1 = _prod_linear(xs, F)
        # p1 = α_0 q + (x - e_0)(x - x_0)^2
        sq = [xs[0] * xs[0], -2 * xs[0], one]
        p1 = _padd([α[0] * c for c in q], _pmul([-eS[0], one], sq))
        # the second cover
        binf, bd, be = β
        hd, he = _horner(h, zero), _horner(h, ee)
        # m0 = a0 + a1 x with m0(0) = (bd - binf) h(0) and m0(ee) = (be -
        # binf) h(ee)
        a0 = (bd - binf) * hd
        a1 = ((be - binf) * he - a0) / ee
        qs = [(ee * ee, -(2 * a1 * ee + 4 * a0), a1 * a1)]
        dd = []
        for e, bj, other in ((zero, bd, ee), (ee, be, zero)):
            cub = _padd([(binf - bj) * c for c in h], [a0, a1])
            A0, A1, A2 = _synth_div(cub, e)
            # the discriminant of A2 x^2 + (A1 + t2) x + (A0 - t2 other)
            qs.append((one, 2 * A1 + 4 * A2 * other, A1 * A1 - 4 * A2 * A0))
            dd.append((A1, A2))
        t2 = _common_root(qs)
        if t2 is None:
            raise ArithmeticError("no unique second cover")
        m = [a0, a1 - t2 * ee, t2]
        xs2 = [-(A1 + t2) / (A2 + A2) for A1, A2 in dd]
        if t2.is_zero():
            if not a1.is_zero():
                raise ArithmeticError("the second cover is not ramified at "
                                      "infinity")
            μ = a0
        else:
            xs2.append(-m[1] / (t2 + t2))
            μ = t2
        p2 = _padd([binf * c for c in h], m)
        s2 = _prod_linear(xs2, F)
        ν = μ * (binf - bd) * (binf - be)
        return [zero, ee] + eS, (p1, q, s1), (p2, h, s2), ν

    @staticmethod
    def _glue33_fibre(num: list, den: list, sv: list, X: FieldElt,
                      Y: FieldElt, lc: FieldElt) -> tuple[list, list]:
        r"""
        Return the fibre `\psi^{-1}(P)` of a cover `\psi(x, y) =
        (\mathrm{num}/\mathrm{den},\ y\,\mathrm{sv}/\mathrm{den}^2)` over an
        affine point `P = (X, Y)`, as a pair `(u, v)` of degree `3`.

        The fibre is cut out by `u = (\mathrm{num} - X\mathrm{den})/\ell` and
        `y = v(x)` with `v = Y\mathrm{den}^2\mathrm{sv}^{-1} \bmod u`.

        This is used by :meth:`_glue33_kernel_scalar` and
        :meth:`_glue33_theta`.

        INPUT:

        - ``num``, ``den``, ``sv`` -- coefficient lists of degree at most
          `3`; ``num - X den`` must be a cubic

        - ``X``, ``Y`` -- field elements

        - ``lc`` -- the leading coefficient `\ell` of ``num - X den``

        OUTPUT: a pair ``(u, v)`` of coefficient lists of lengths `4` and
        `3`, ``u`` monic

        EXAMPLES::

            sage: F = GF(101)
            sage: EllipticProduct._glue33_fibre([F(0), F(0), F(0), F(1)],
            ....:                               [F(1)], [F(1)], F(1), F(2),
            ....:                               F(1))
            ([100, 0, 0, 1], [2, 0, 0])
        """
        il = ~lc
        zero = X - X
        den4 = list(den) + [zero] * (4 - len(den))
        u = [(a - X * b) * il for a, b in zip(num, den4)]
        d2 = _pdivmod(_pmul(den, den), u)[1]
        sr = _pdivmod(sv, u)[1] if len(sv) > 3 else list(sv)
        w = _pinvmod(sr, u)
        v = [Y * c for c in _pdivmod(_pmul(d2, w), u)[1]]
        return u, v

    @staticmethod
    def _glue33_reduce(fl: list, u: list, v: list) -> tuple[list, list]:
        r"""
        Return the reduction of the degree-`3` pair `(u, v)` on `y^2 =
        f(x)`.

        This is one step of Cantor's reduction: `u' = (f - v^2)/u` made monic
        and `v' = -v \bmod u'`.

        This is used by :meth:`_glue33_theta`.

        INPUT:

        - ``fl`` -- coefficient list of the monic quintic `f`

        - ``u``, ``v`` -- coefficient lists, ``u`` a monic cubic dividing `f
          - v^2`

        OUTPUT: a pair ``(u', v')`` of coefficient lists, ``u'`` monic of
        degree at most `2`

        EXAMPLES::

            sage: F = GF(101); x = polygen(F); f = x^5 + 3*x + 1
            sage: v = 1 + F(3)/2*x - F(9)/8*x^2
            sage: EllipticProduct._glue33_reduce(f.list(), (x^3).list(),
            ....:                                v.list())
            ([16, 95, 1], [82, 81])

        TESTS::

            sage: EllipticProduct._glue33_reduce(f.list(), (x^3).list(),
            ....:                                [F(1)])
            Traceback (most recent call last):
            ...
            ArithmeticError: the point is not on the codomain
        """
        quo, rem = _pdivmod(_padd(fl, [-c for c in _pmul(v, v)]), u)
        if any(rem):
            raise ArithmeticError("the point is not on the codomain")
        quo = _trim(quo)
        if not quo:
            raise ArithmeticError("the fibre lies on y = v(x)")
        iq = ~quo[-1]
        w = [c * iq for c in quo]
        if len(w) == 1:
            return w, []
        return w, _trim(_pdivmod([-c for c in v], w)[1])

    @staticmethod
    def _glue33_add(fl: list, D1: tuple,
                    D2: tuple) -> tuple[list, list] | None:
        r"""
        Return the sum of two divisor classes of degree `2` with coprime
        `u`-polynomials on `y^2 = f(x)`, or ``None`` if they are not of this
        form.

        The composition is `U = u_1u_2` and the cubic `V` with `V \equiv v_i
        \bmod u_i`, computed in `\GF{q}[t]/(u_2)`, and one reduction step
        gives the sum.

        This is used by :meth:`_glue33_theta`.

        INPUT:

        - ``fl`` -- coefficient list of the monic quintic `f`

        - ``D1``, ``D2`` -- pairs ``(u, v)`` of coefficient lists

        OUTPUT: a pair ``(u, v)`` of coefficient lists, or ``None``

        EXAMPLES::

            sage: F = GF(101); x = polygen(F)
            sage: J = HyperellipticJacobian_g2_generic(x^5 + 3*x + 1)
            sage: P, Q = J.random_element(), J.random_element()
            sage: D = [tuple(c.list() for c in R.uv()) for R in (P, Q)]
            sage: S = EllipticProduct._glue33_add((x^5 + 3*x + 1).list(), *D)
            sage: S is None or J(*(x.parent()(c) for c in S)) == P + Q
            True

        TESTS::

            sage: f, D = (x^5 + 3*x + 1).list(), ((x^2 + 1).list(), [F(0)])
            sage: EllipticProduct._glue33_add(f, D, D) is None
            True
        """
        (w1, v1), (w2, v2) = D1, D2
        if len(w1) != 3 or len(w2) != 3:
            return None
        zero = fl[0] - fl[0]
        v1 = list(v1) + [zero] * (2 - len(v1))
        v2 = list(v2) + [zero] * (2 - len(v2))
        a1, a0 = w2[1], w2[0]
        c = (w1[0] - w2[0], w1[1] - w2[1])
        if (c[0] * (c[0] - c[1] * a1) + c[1] * c[1] * a0).is_zero():
            return None
        k = _amul((v2[0] - v1[0], v2[1] - v1[1]), _ainv(c, a1, a0), a1, a0)
        V = _padd(v1, _pmul(w1, [k[0], k[1]]))
        quo, _ = _pdivmod(_padd(fl, [-z for z in _pmul(V, V)]),
                          _pmul(w1, w2))
        quo = _trim(quo)
        if len(quo) != 3:
            return None
        iq = ~quo[-1]
        u = [z * iq for z in quo]
        return u, _pdivmod([-z for z in V], u)[1]

    @staticmethod
    def _glue33_kernel_scalar(c1: tuple, c2: tuple, binf: FieldElt,
                              Q: EllipticCurvePoint, R: EllipticCurvePoint,
                              λ: FieldElt | None = None) -> FieldElt | None:
        r"""
        Return the scalar `\lambda` with `y = \lambda Y_2h^2/s_2` on the
        fibres of the second cover of a `(3,3)`-gluing, from a kernel
        element `(Q, R)`, or ``None``.

        The class `\Phi(Q, R) = [\psi_1^{-1}(Q) + \psi_2^{-1}(R) - 6\infty]`
        vanishes if and only if the six points lie on a curve `y = V(x)`
        with `V` a cubic. Let `(u_1, v_1)` be the fibre of `Q` and `(u_2,
        v_2')` the fibre of `R` for `\lambda = 1`, and let the fibres be
        disjoint. Then the condition says `v_1 + c(u_1 - u_2) = \lambda
        v_2'` for some `c`. These are three linear equations in `c` and
        `\lambda`. If ``λ`` is given, only `c` is solved for, and the result
        says whether `(Q, R)` is in the kernel.

        This is used by :meth:`_glue33_theta`.

        INPUT:

        - ``c1``, ``c2`` -- the covers, as given by :meth:`_glue33_covers`

        - ``binf`` -- `\beta_\infty`, the value of `a_2` at `\infty`

        - ``Q``, ``R`` -- affine points of `\mathcal{E}_1` and
          `\mathcal{E}_2`

        - ``λ`` -- field element or ``None`` (default)

        OUTPUT: a nonzero field element, or ``None`` if the fibres meet or
        the equations have no unique solution

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: c = A._theta_conic33(A._theta_section33(K))
            sage: es, c1, c2, ν = A._glue33_covers(*c)
            sage: λ = A._glue33_kernel_scalar(c1, c2, c[3][0], *K[0])
            sage: ν * λ^2, A._glue33_kernel_scalar(c1, c2, c[3][0], *K[1],
            ....:                                  λ) == λ
            (1, True)

        TESTS::

            sage: μ = A._glue33_kernel_scalar(c1, c2, c[3][0], *K[1], 2 * λ)
            sage: μ is None
            True
        """
        p1, q, s1 = c1
        p2, h, s2 = c2
        fibre = EllipticProduct._glue33_fibre
        try:
            u1, v1 = fibre(p1, q, s1, Q[0], Q[1], Q[0].parent().one())
            u2, v2 = fibre(p2, h, s2, R[0], R[1], binf - R[0])
        except ZeroDivisionError:
            return None
        if len(_pgcd(list(u1), list(u2))) > 1:
            return None
        w = [a - b for a, b in zip(u1[:3], u2[:3])]
        if λ is not None:
            d = [λ * b - a for a, b in zip(v1, v2)]
            # d must be a multiple of w
            ok = all((d[i] * w[j] - d[j] * w[i]).is_zero()
                     for i, j in ((0, 1), (0, 2), (1, 2)))
            return λ if ok and any(w) else None
        for i, j in ((0, 1), (0, 2), (1, 2)):
            det = w[j] * v2[i] - w[i] * v2[j]
            if det.is_zero():
                continue
            c = (v1[i] * v2[j] - v1[j] * v2[i]) / det
            λ = (w[j] * v1[i] - w[i] * v1[j]) / det
            if λ and all((v1[k] + c * w[k] - λ * v2[k]).is_zero()
                         for k in range(3)):
                return λ
            return None
        return None

    def _glue33_theta(self, gens: KernelGens, s: list) -> GluingIsogeny33:
        r"""
        Return the `(3,3)`-gluing with kernel generated by ``gens``, from
        its theta section ``s``.

        The Weierstraß points of the codomain come from the conic of the
        translates of `s` (see :meth:`_theta_conic33`), the covers `\psi_1,
        \psi_2` from their values at the Weierstraß points (see
        :meth:`_glue33_covers`), and the twist of `\psi_2` from a kernel
        element (see :meth:`_glue33_kernel_scalar`). A second kernel element
        certifies the result. Both covers have degree `3`, different poles
        and the right curve identities. So if `\Phi = \psi_1^* + \psi_2^*`
        kills two independent elements of `K`, then `\Phi` is the gluing
        with kernel `K`, by the argument of :meth:`_glue33_try`. The image
        of `(P_1, P_2)` is `[\psi_1^{-1}(P_1) + \psi_2^{-1}(P_2) - 6\infty]`,
        and the covers are kept for the dual (see :meth:`_glue33_dual`).

        This is used by :meth:`gluing33`.

        INPUT:

        - ``gens`` -- pair of points generating a gluing kernel

        - ``s`` -- the output of :meth:`_theta_section33`

        OUTPUT: a :class:`GluingIsogeny33`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: φ = A._glue33_theta(K, A._theta_section33(K))
            sage: [φ(G) == φ.codomain()() for G in K]
            [True, True]
            sage: list(φ._dual_ingredients)
            ['covers']
        """
        F, Fx, _ = self._Fx
        ee, eS, α, β = self._theta_conic33(s)
        es, c1, c2, ν = self._glue33_covers(ee, eS, α, β)
        binf = β[0]
        (Q1, R1), (Q2, R2) = gens
        elements = [(Q1, R1), (Q2, R2), (Q1 + Q2, R1 + R2),
                    (Q1 - Q2, R1 - R2)]
        λ, used = None, None
        for i, (Q, R) in enumerate(elements):
            if Q.is_zero() or R.is_zero():
                continue
            λ = self._glue33_kernel_scalar(c1, c2, binf, Q, R)
            if λ is not None:
                used = i
                break
        if λ is None or not (ν * λ * λ - 1).is_zero():
            raise ArithmeticError("no twist of the second cover kills the "
                                  "kernel")
        # the certificate: a second, independent kernel element
        if not any(not Q.is_zero() and not R.is_zero()
                   and self._glue33_kernel_scalar(c1, c2, binf, Q, R, λ)
                   is not None
                   for i, (Q, R) in enumerate(elements) if i != used):
            raise ArithmeticError("the gluing does not kill the kernel")
        p1, q, s1 = c1
        p2, h, s2 = c2
        iλ = ~λ
        # now Y_2 = y s2/h^2, as for the first cover
        s2 = [iλ * c for c in s2]
        c2 = (p2, h, s2)
        fl = _pmul(h, q)
        J = HyperellipticJacobian_g2_generic(
            Fx(fl), roots=tuple(sorted(es)) + (None,))
        one = F.one()
        fibre, reduce = self._glue33_fibre, self._glue33_reduce
        # the fibres over O, minus 3∞, are both [W_d + W_e - 2∞]
        zq = (list(q), [])
        kernel = []

        def image(P: ProductPoint) -> JacobianPoint:
            P1, P2 = P[0], P[1]
            D1 = zq if P1.is_zero() else reduce(
                fl, *fibre(p1, q, s1, P1[0], P1[1], one))
            D2 = zq if P2.is_zero() else reduce(
                fl, *fibre(p2, h, s2, P2[0], P2[1], binf - P2[0]))
            S = self._glue33_add(fl, D1, D2)
            if S is not None:
                return J(Fx(S[0]), Fx(S[1]))
            return J(Fx(D1[0]), Fx(D1[1])) + J(Fx(D2[0]), Fx(D2[1]))

        def ψ(P: ProductPoint) -> JacobianPoint:
            try:
                return image(P)
            except (ArithmeticError, ValueError):
                pass
            # Φ(P) = Φ(P + T) for T in the kernel
            if not kernel:
                kernel.extend(self(a * Q1 + b * Q2, a * R1 + b * R2)
                              for a in range(3) for b in range(3) if a or b)
            for T in kernel:
                try:
                    return image(P + T)
                except (ArithmeticError, ValueError):
                    continue
            raise ArithmeticError("evaluation failed on all kernel "
                                  "translates")

        χ = GluingIsogeny33(self, J, tuple(gens), ψ)
        χ._dual_ingredients['covers'] = (c1, c2, α, β)
        return χ

    def _glue33_dual(self, φ: GluingIsogeny33) -> SplittingIsogeny33:
        r"""
        Return the dual `(\psi_{1,*}, \psi_{2,*})` of a `(3,3)`-gluing
        ``φ`` built by :meth:`_glue33_theta`.

        A degree-`2` divisor maps to the sums of the images of its two
        points (see
        :meth:`HyperellipticJacobian_g2_generic._split33_sum`). The class
        `[P - \infty]` maps to `(\psi_1(P), \psi_2(P) + \psi_2(\infty))`,
        since `\psi_1(\infty) = O` and `\psi_2(\infty) = (\beta_\infty, 0)`.
        The kernel is generated by the images of `(Q_i, O)` for the first
        coordinates `Q_i` of the kernel generators of ``φ``.

        This is used by :meth:`GluingIsogeny33.dual`.

        INPUT:

        - ``φ`` -- a :class:`GluingIsogeny33` with domain ``self`` whose
          dual ingredients hold the covers

        OUTPUT: a :class:`SplittingIsogeny33`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: φ = A.gluing33(K); φ̂ = A._glue33_dual(φ)
            sage: P = A.random_element(); φ̂(φ(P)) == 3 * P
            True
            sage: D = φ.codomain().random_element(); φ(φ̂(D)) == 3 * D
            True

        TESTS::

            sage: [φ̂(G) == A() for G in φ̂.kernel_gens()]
            [True, True]
        """
        J = φ.codomain()
        (p1, q, s1), (p2, h, s2), α, β = φ._dual_ingredients['covers']
        F = self.base_ring()
        one, zero = F.one(), F.zero()
        facs = ((p1, q, s1, one, _prod_linear(α, F), α),
                (p2, h, s2, one, _prod_linear(β, F), β))
        Es = (self.E1, self.E2)
        T2 = self.E2.point([β[0], zero, one], check=False)
        split_sum = HyperellipticJacobian_g2_generic._split33_sum
        kernel = []

        def point(i: int, XY: tuple | None) -> EllipticCurvePoint:
            if XY is None:
                return Es[i](0)
            return Es[i].point([XY[0], XY[1], one], check=False)

        def image(D: JacobianPoint) -> ProductPoint:
            u, v = D.uv()
            d = u.degree()
            if d == 0:
                return self()
            if d == 1:
                x0, y0 = -u[0], v[0]
                Ps = []
                for i, fac in enumerate(facs):
                    dn = _horner(fac[1], x0)
                    if dn.is_zero():
                        Ps.append(Es[i](0))
                    else:
                        Ps.append(point(i, (_horner(fac[0], x0) / dn,
                                            y0 * _horner(fac[2], x0)
                                            / (dn * dn))))
                return self(Ps[0], Ps[1] + T2)
            args = (u[1], u[0], v[1], v[0])
            return self(*(point(i, split_sum(fac, *args))
                          for i, fac in enumerate(facs)))

        (Q1, _), (Q2, _) = φ.kernel_gens()
        O2 = self.E2(0)
        Ts = (φ(self(Q1, O2)), φ(self(Q2, O2)))

        def φ̂(D: JacobianPoint) -> ProductPoint:
            try:
                return image(D)
            except (ArithmeticError, ValueError):
                pass
            if not kernel:
                kernel.extend(a * Ts[0] + b * Ts[1] for a in range(3)
                              for b in range(3) if a or b)
            for T in kernel:
                try:
                    return image(D + T)
                except (ArithmeticError, ValueError):
                    continue
            raise ArithmeticError("evaluation failed on all kernel "
                                  "translates")

        χ = SplittingIsogeny33(J, self, Ts, φ̂)
        χ.dual.set_cache(φ)
        return χ

    def _fourth_branch_point33(self, s: list) -> FieldElt:
        r"""
        Return the fourth branch point `\gamma` of the `x`-coordinate of the
        first cover of a `(3,3)`-gluing.

        The cover `a_1 = X \circ \psi_1` has degree `3` and is branched over
        the three `x`-coordinates of the points of order `2` of
        `\mathcal{E}_1` and over `\gamma`. Eliminating `Y_1Y_2` from the
        theta section `s` (see :meth:`_theta_section33`) gives the plane
        curve `c_4^2g_1(X_1)g_2(X_2) = B(X_1, X_2)^2`, whose discriminant in
        `X_2` is a constant times `g_1(X_1)(N(X_1) - \gamma D(X_1))`, where
        `X(3P) = N(X_1)/D(X_1)`. Normalise `D` to be monic. Then `N = X_1^9/9
        + O(X_1^7)`, so only the two leading coefficients of the
        discriminant are needed, and they are computed in `k[\varepsilon]/
        (\varepsilon^2)` with `X_1 = 1/\varepsilon`: if the discriminant is
        `d_{12}X_1^{12} + d_{11}X_1^{11} + \cdots` and `g_1 = X_1^3 +
        a_2X_1^2 + \cdots`, then `\gamma = (a_2d_{12} - d_{11})/(9d_{12})`.

        This is used by :meth:`_glue33_by_candidates`.

        INPUT:

        - ``s`` -- the output of :meth:`_theta_section33`

        OUTPUT: an element of the base field

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: γ = A._fourth_branch_point33(A._theta_section33(K))
            sage: γ.parent() is F
            True

        TESTS:

        The value agrees with the full discriminant::

            sage: c0, c1, c2, c3, c4 = A._theta_section33(K)
            sage: R.<X1> = F[]; S.<X2> = R[]
            sage: B = c0 + c1*X1 + c2*X2 + c3*X1*X2
            sage: D = (c4^2 * (X1^3 + X1) * (X2^3 + X2) - B^2).discriminant()
            sage: m3 = E.multiplication_by_m(3, x_only=True)
            sage: N = R(m3.numerator().list())
            sage: Dn = R(m3.denominator().list())
            sage: q, rem = D.quo_rem(X1^3 + X1)
            sage: rem == 0 and q == 9 * q[9] * (N - γ * Dn)
            True

            sage: A._fourth_branch_point33([1, 0, 0, 0, 0])
            Traceback (most recent call last):
            ...
            ValueError: the theta section has no Y1 Y2 term
        """
        c0, c1, c2, c3, c4 = s
        if not c4:
            raise ValueError("the theta section has no Y1 Y2 term")
        a2 = self.E1.a2()
        E2 = self.E2
        k = c4 * c4

        # elements a + bε of k[ε]/(ε^2), with X1 = 1/ε
        def mul(u: tuple, v: tuple) -> tuple:
            return (u[0] * v[0], u[0] * v[1] + u[1] * v[0])

        def lin(*terms: tuple) -> tuple:
            return (sum(c * u[0] for c, u in terms),
                    sum(c * u[1] for c, u in terms))

        # the coefficients of X2^3, ..., X2^0, divided by X1^3
        a = (k, k * a2)
        b = (k * E2.a2(), k * a2 * E2.a2() - c3 * c3)
        c = (k * E2.a4(), k * a2 * E2.a4() - 2 * c1 * c3)
        d = (k * E2.a6(), k * a2 * E2.a6() - c1 * c1)
        bc, ad = mul(b, c), mul(a, d)
        disc = lin((1, mul(bc, bc)), (-4, mul(mul(a, c), mul(c, c))),
                   (-4, mul(mul(b, b), mul(b, d))), (-27, mul(ad, ad)),
                   (18, mul(ad, bc)))
        d12, d11 = disc
        if d12.is_zero():
            raise ValueError("the discriminant does not have degree 12")
        return (a2 * d12 - d11) / (9 * d12)

    @staticmethod
    def _simple_root33(g: Polynomial) -> FieldElt | None:
        r"""
        Return the simple root of a cubic with a double root.

        The double root is `(9ad - bc)/(2(b^2 - 3ac))` for `g = ax^3 + bx^2 +
        cx + d`, and the three roots sum to `-b/a`.

        This is used by :meth:`_glue33_candidates`.

        INPUT:

        - ``g`` -- polynomial

        OUTPUT: a field element, or ``None`` if ``g`` is not a cubic or has a
        triple root

        EXAMPLES::

            sage: x = polygen(GF(101))
            sage: EllipticProduct._simple_root33((x - 3) * (x - 5)^2)
            3

        TESTS::

            sage: EllipticProduct._simple_root33((x - 3)^3) is None
            True
        """
        if g.degree() != 3:
            return None
        a, b, c, d = g[3], g[2], g[1], g[0]
        den = 2 * (b * b - 3 * a * c)
        if den.is_zero():
            return None
        return -b / a - 2 * (9 * a * d - b * c) / den

    def _glue33_candidates(self, γ: FieldElt,
                           all_perms: bool = False) -> tuple[list, bool]:
        r"""
        Return candidates `a_1 = P/Q` for the `x`-coordinate of the first
        cover of a `(3,3)`-gluing, in a sextic model.

        The map `a_1` has degree `3`, is branched over the `x`-coordinates
        `\alpha_1, \alpha_2, \alpha_3` of the points of order `2` of
        `\mathcal{E}_1` and over `\gamma`, and its fibre over each
        `\alpha_k` is `W + 2R` with `W` a Weierstraß point.

        - If `\gamma` is not an `\alpha_k`: put the double point over
          `\alpha_1` at `0`, its simple point at `1` and the double point
          over `\alpha_2` at `\infty`. Then `P - \alpha Q = A(\alpha)x^2(x -
          1) + B(\alpha)(x - e_2)`, and the condition that the fibres over
          `\alpha_3` and `\gamma` have double points is a quartic in `u =
          c(\alpha_3 - \alpha_1)`, where `B/A = c(\alpha - \alpha_1)/(\alpha_2
          - \alpha)`.
        - If `\gamma = \alpha_k`, the fibre over `\alpha_k` is a triple
          point, put at `\infty`: `a_1 = \alpha_k + c/Q` with `Q = x^3 + q_1x
          + q_0`, and `q_1` is a cube root, which is rational for the right
          choice of `c`.

        This is used by :meth:`_glue33_by_candidates`.

        INPUT:

        - ``γ`` -- the fourth branch point (see :meth:`_fourth_branch_point33`)

        - ``all_perms`` -- boolean (default: ``False``); whether to try all
          six orderings of the `\alpha_k`, or stop after the first one which
          gives candidates

        OUTPUT: a pair ``(candidates, triple)``, where ``candidates`` is a
        list of triples ``(P, Q, Sʼ)`` with ``Sʼ`` the list of the simple
        points of the fibres over the `\alpha_k` (``None`` for `\infty`), and
        ``triple`` is whether `\gamma` is an `\alpha_k`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: γ = A._fourth_branch_point33(A._theta_section33(K))
            sage: cands, triple = A._glue33_candidates(γ)
            sage: len(cands) > 0
            True

        TESTS::

            sage: all(Q.degree() == 3 for P, Q, _ in cands)
            True
        """
        F, Fx, x = self._Fx
        α = list(self.roots()[0])
        if γ in α:
            # the fibre over γ = α_k is a triple point, put at ∞
            k = α.index(γ)
            rest = [a for i, a in enumerate(α) if i != k]
            d1, d2 = γ - rest[0], γ - rest[1]
            δ = (rest[0] - rest[1]) / (d1 * d2)
            w = -27 * δ ** 2 / 16
            c = w  # makes the cube root rational: q1^3 = w^3
            q0 = -c * (~d1 + ~d2) / 2
            z = F.zero()
            out = []
            for q1 in _distinct_roots(Fx([-c * c * w, z, z, F.one()])):
                Q = x ** 3 + q1 * x + q0
                if Q.gcd(Q.derivative()).degree() > 0:
                    continue
                P = γ * Q + c
                simple = [self._simple_root33(P - a * Q) for a in rest]
                if all(e is not None for e in simple):
                    out.append((P, Q, simple + [None]))
            return out, True
        out = []
        for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2),
                     (2, 1, 0)):
            α1, α2, α3 = [α[i] for i in perm]
            Aa, Ap, Bb = α2 - α3, α2 - γ, α3 - α1
            if Aa.is_zero() or Ap.is_zero() or Bb.is_zero():
                continue
            ρ = (γ - α1) / Bb
            W = Aa * Ap
            quartic = Fx([-W ** 2, 4 * W * (Ap + ρ * Aa), -18 * ρ * W,
                          F.zero(), 27 * ρ ** 2])
            for u0 in _distinct_roots(quartic):
                if u0.is_zero():
                    continue
                c = u0 / Bb
                e2 = ρ * u0 ** 2 / W
                Q = (x ** 3 - x ** 2 - c * x + c * e2) / (α2 - α1)
                P = α1 * Q + x ** 3 - x ** 2
                if Q.degree() != 3:
                    continue
                e3 = self._simple_root33(P - α3 * Q)
                if e3 is None:
                    continue
                out.append((P, Q, [F.one(), e2, e3]))
            if out and not all_perms:
                break
        return out, False

    def _glue33_quintic_models(self, P: Polynomial, Q: Polynomial,
                               Sʼ: list) -> Iterable:
        r"""
        Yield quintic models of a candidate `(3,3)`-gluing, one for each root
        of `Q` moved to infinity.

        Under `x = r_0 + 1/X`, the cubic `Q` with root `r_0` becomes the
        quadratic `X^3Q(r_0 + 1/X)`, the cubic `P` stays a cubic, a finite
        point `a` goes to `1/(a - r_0)` and `\infty` goes to `0`. The curve is
        `y^2 = \prod_i (x - e_i)` over the Weierstraß points `e_i` (the other
        roots of `Q` and the points of ``Sʼ``), so the first factor is not
        twisted.

        This is used by :meth:`_glue33_by_candidates`.

        INPUT:

        - ``P``, ``Q``, ``Sʼ`` -- an entry of :meth:`_glue33_candidates`

        OUTPUT: an iterator over tuples ``(f, es, p1, q)``: the quintic, its
        roots and the cover `a_1 = p_1/q` with `p_1` and `q` monic

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: γ = A._fourth_branch_point33(A._theta_section33(K))
            sage: P, Q, Sʼ = A._glue33_candidates(γ)[0][0]
            sage: f, es, p1, q = next(A._glue33_quintic_models(P, Q, Sʼ))
            sage: f.degree(), len(es), p1.degree(), q.degree()
            (5, 5, 3, 2)

        TESTS::

            sage: all(f(e) == 0 for e in es)
            True
        """
        F, Fx, _ = self._Fx
        rq = _distinct_roots(Q)
        if len(rq) != 3:
            return
        Pl, Ql = P.padded_list(4), Q.padded_list(4)
        binom = ((1,), (1, 1), (1, 2, 1), (1, 3, 3, 1))
        for r0 in rq:
            others = [a for a in rq if a != r0]
            pts = others + list(Sʼ)
            if any(a is not None and a == r0 for a in pts):
                continue
            es = [F.zero() if a is None else ~(a - r0) for a in pts]
            if len(set(es)) != 5:
                continue
            pw = [F.one(), r0, r0 * r0, r0 * r0 * r0]

            def transform(cs):
                # X^3 poly(r0 + 1/X): (r0 X + 1)^k X^(3 - k)
                out = [F.zero()] * 4
                for k in range(4):
                    if cs[k].is_zero():
                        continue
                    for j in range(k + 1):
                        out[3 - k + j] += cs[k] * binom[k][j] * pw[j]
                return out

            ql, pl = transform(Ql), transform(Pl)
            if not ql[3].is_zero() or ql[2].is_zero() or pl[3].is_zero():
                continue
            iq, ip = ~ql[2], ~pl[3]
            yield (Fx(_prod_linear(es, F)), es, Fx([c * ip for c in pl]),
                   Fx([c * iq for c in ql[:3]]))

    def _glue33_complement_js(self, es: list, q: Polynomial) -> list:
        r"""
        Return the possible `j`-invariants of the second factor of a
        candidate `(3,3)`-gluing, without its certificate.

        In the quintic model, `a_1 = p_1/q` has poles `\infty, W_d, W_e`, and
        the second cover is `a_2 = (x - \xi)^2/h` with `h` the product of `x -
        e_k` over the other three roots. Its fibres over `a_2(e_d)` and
        `a_2(e_e)` contain double points, so `\xi` is a common root of two
        discriminants (or `\xi = \infty`). The factor is then `Y^2 =
        cX(X - a_2(e_d))(X - a_2(e_e))`. These conditions are only necessary,
        so the right candidate has `j(\mathcal{E}_2)` in the list.

        This is used by :meth:`_glue33_by_candidates`, to rank the
        candidates.

        INPUT:

        - ``es`` -- list of the five roots of the quintic

        - ``q`` -- the denominator of `a_1`

        OUTPUT: a list of field elements

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: φ = A.gluing33(K)
            sage: f = φ.codomain().polynomial()
            sage: γ = A._fourth_branch_point33(A._theta_section33(K))
            sage: js = [A._glue33_complement_js(es, q)
            ....:       for P, Q, Sʼ in A._glue33_candidates(γ, True)[0]
            ....:       for _, es, _, q in A._glue33_quintic_models(P, Q, Sʼ)]
            sage: any(E.j_invariant() in j for j in js)
            True

        TESTS::

            sage: A._glue33_complement_js([F(1), F(2), F(3), F(4), F(5)],
            ....:                         polygen(F)^2 + 1)
            []
        """
        F, Fx, ξ = self._Fx
        idx = [k for k, e in enumerate(es) if q(e).is_zero()]
        if len(idx) != 2:
            return []
        h = _prod_linear([es[k] for k in range(5) if k not in idx], F)
        h0, h1, h2 = h[0], h[1], h[2]

        def hv(z):
            return ((z + h2) * z + h1) * z + h0

        discs = []
        for k in idx:
            ek = es[k]
            he, w = hv(ek), (ek - ξ) ** 2
            c3, c2, c1 = -w, he - w * h2, -2 * he * ξ - w * h1
            g1 = c2 + ek * c3
            g0 = c1 + ek * g1
            discs.append(g1 * g1 - 4 * c3 * g0)
        gg = discs[0].gcd(discs[1])
        for k in idx:
            while gg.degree() > 0 and gg(es[k]).is_zero():
                gg = gg // (ξ - es[k])
        pairs = []
        if gg.degree() >= 1:
            for x0 in _distinct_roots(gg):
                pairs.append([(es[k] - x0) ** 2 / hv(es[k]) for k in idx])
        c4 = F(4)

        def ξ_infinity_ok(ek):
            # with r = 1, h(x) - h(e_k) = (x - e_k)(x^2 + g1 x + g0) must
            # have a double root
            g1 = h2 + ek
            g0 = h1 + ek * g1
            return (g1 * g1 - c4 * g0).is_zero()

        if all(ξ_infinity_ok(es[k]) for k in idx):
            pairs.append([~hv(es[k]) for k in idx])
        js = []
        for a, b in pairs:
            den = a * a * b * b * (a - b) ** 2
            if not den.is_zero():
                js.append(256 * (a * a - a * b + b * b) ** 3 / den)
        return js

    def _glue33_try(self, gens: KernelGens, f: Polynomial, es: list,
                    p1: Polynomial, q: Polynomial,
                    twisted: bool = False) -> GluingIsogeny33 | None:
        r"""
        Return the `(3,3)`-gluing with kernel generated by ``gens`` if the
        candidate quintic model ``f`` is its codomain, and ``None``
        otherwise.

        The candidate is certified by its splitting: with `\psi_1` the cover
        `a_1 = p_1/q` onto `\mathcal{C}_1 \cong \mathcal{E}_1`, the dual of
        the gluing is the splitting with kernel `K' =
        \psi_1^*(\mathcal{E}_1[3])`, which
        :meth:`~HyperellipticJacobian_g2_generic.split33` computes and
        certifies. The gluing is then `(Q, R) \mapsto
        \psi_a^*(j_1(Q)) + \psi_b^*(j_2(R))` for isomorphisms `j_1, j_2` onto
        the factors of the splitting which map the kernel to zero. If
        `\mathcal{C}_1` is the quadratic twist of `\mathcal{E}_1`, the
        candidate is moved back by `x \mapsto \lambda x` with `\lambda` a
        non-square.

        This is used by :meth:`_glue33_by_candidates`.

        INPUT:

        - ``gens`` -- pair of points of ``self``

        - ``f``, ``es``, ``p1``, ``q`` -- an entry of
          :meth:`_glue33_quintic_models`

        - ``twisted`` -- boolean (default: ``False``); for internal use, set
          when the candidate has been twisted

        OUTPUT: a :class:`GluingIsogeny33` or ``None``

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: γ = A._fourth_branch_point33(A._theta_section33(K))
            sage: models = [m for P, Q, Sʼ in A._glue33_candidates(γ, True)[0]
            ....:           for m in A._glue33_quintic_models(P, Q, Sʼ)]
            sage: φs = [A._glue33_try(K, *m) for m in models]
            sage: φ = next(φ for φ in φs if φ is not None)
            sage: [φ(G) == φ.codomain()() for G in K]
            [True, True]

        TESTS::

            sage: sum(φ is not None for φ in φs) >= 1
            True
        """
        F, Fx, x = self._Fx
        idx = [k for k, e in enumerate(es) if q(e).is_zero()]
        if len(idx) != 2:
            return None
        d, e = idx
        rest = [es[k] for k in range(5) if k not in idx]
        Jac = HyperellipticJacobian_g2_generic
        α1, x1 = Jac._double_root_product33(p1.padded_list(4),
                                            q.padded_list(3), rest, F)
        if len(set(α1)) != 3:
            return None
        fl = f.padded_list(6)
        fac1 = (p1.padded_list(4), q.padded_list(3), _prod_linear(x1, F),
                fl[5], _prod_linear(α1, F), α1)
        J = Jac(f, roots=tuple(sorted(es)) + (None,))
        C1 = J._split33_curve(fac1)
        isos = self._ec_isomorphisms33(self.E1, C1)
        if not isos:
            # The gauge of _glue33_candidates fixes the twist class of the
            # candidate. If C1 is the quadratic twist of E1, x = λX with λ a
            # non-square twists it back: f(λX)/λ^5 is monic, and a_1
            # becomes a_1/λ, which twists C1 by λ.
            if twisted or C1.j_invariant() != self.E1.j_invariant():
                return None
            λ = F.gen()
            while λ.is_zero() or λ.is_square():
                λ += 1

            def scale(p, n):
                # p(λX)/λ^n
                return Fx([c * λ ** k for k, c in enumerate(p.list())]) \
                    / λ ** n
            return self._glue33_try(gens, scale(f, 5), [a / λ for a in es],
                                    scale(p1, 3), scale(q, 2), True)
        i1 = self._ec_map33(C1, *isos[0])
        zero = J()
        Kʼ = [J._split33_pullback_any(fac1, i1(Q)) for Q, _ in gens]
        if any(T == zero or 3 * T != zero for T in Kʼ):
            return None
        # the poles of a_1 are ∞, e_d and e_e: only this partition is tried
        φ = J.split33(Kʼ, _poles=(es[d], es[e]))
        A, B = φ.codomain().E1, φ.codomain().E2
        facs = φ._dual_ingredients['factors']
        # Every isomorphism E2 -> factor has to be tried: composing j2 with
        # an automorphism ε of E2 replaces the graph of α by that of
        # ε^(-1) α. Composing both j1 and j2 with -1 changes nothing.
        for CA, CB, ia, ib in ((A, B, 0, 1), (B, A, 1, 0)):
            isos1 = self._ec_isomorphisms33(self.E1, CA)
            isos2 = self._ec_isomorphisms33(self.E2, CB) if isos1 else []
            if not isos2:
                continue
            j1 = self._ec_map33(CA, *isos1[0])
            im1 = [J._split33_pullback_any(facs[ia], j1(Q)) for Q, _ in gens]
            for uj, rj in isos2:
                j2 = self._ec_map33(CB, uj, rj)
                if not all(a + J._split33_pullback_any(facs[ib], j2(R))
                           == zero for a, (_, R) in zip(im1, gens)):
                    continue
                fa, fb = facs[ia], facs[ib]

                def ψ(P: ProductPoint) -> JacobianPoint:
                    return (J._split33_pullback_any(fa, j1(P[0]))
                            + J._split33_pullback_any(fb, j2(P[1])))

                χ = GluingIsogeny33(self, J, tuple(gens), ψ)
                χ._dual_ingredients['splitting'] = (
                    φ, (*isos1[0], ia), (uj, rj, ib))
                return χ
        return None

    def _glue33_by_candidates(self, gens: KernelGens,
                              γ: FieldElt) -> GluingIsogeny33:
        r"""
        Return the `(3,3)`-gluing with kernel generated by ``gens``, from the
        fourth branch point `\gamma` of the `x`-coordinate of its first
        cover.

        The first cover comes from one quartic or one cube root (see
        :meth:`_glue33_candidates`). The candidates are ranked by the
        `j`-invariant of their second factor and certified by their
        splitting (see :meth:`_glue33_try`), which is also the dual of the
        gluing.

        This is used by :meth:`gluing33` when a step of
        :meth:`_glue33_theta` degenerates.

        INPUT:

        - ``gens`` -- pair of points generating a gluing kernel

        - ``γ`` -- the output of :meth:`_fourth_branch_point33`

        OUTPUT: a :class:`GluingIsogeny33`

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: γ = A._fourth_branch_point33(A._theta_section33(K))
            sage: φ = A._glue33_by_candidates(K, γ)
            sage: [φ(G) == φ.codomain()() for G in K]
            [True, True]
            sage: P = A.random_element(); φ.dual()(φ(P)) == 3 * P
            True

        TESTS::

            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'anti_isometry')
            sage: γ = A._fourth_branch_point33(A._theta_section33(K))
            sage: A._glue33_by_candidates(K, γ)
            Traceback (most recent call last):
            ...
            ValueError: no gluing passed the certificate
        """
        jE2 = self.E2.j_invariant()
        for all_perms in (False, True):
            candidates, triple = self._glue33_candidates(γ, all_perms)
            ranked = []
            for P, Q, Sʼ in candidates:
                models = self._glue33_quintic_models(P, Q, Sʼ)
                first = next(models, None)
                if first is None:
                    continue
                try:
                    js = self._glue33_complement_js(first[1], first[3])
                except ArithmeticError:
                    js = []
                # matches first, then undetermined, then mismatches
                rank = 0 if jE2 in js else (3 if js else 2)
                ranked.append((rank, len(ranked), first, models))
            ranked.sort(key=lambda t: t[:2])
            for _, _, first, models in ranked:
                for model in chain([first], models):
                    try:
                        χ = self._glue33_try(gens, *model)
                    except (ArithmeticError, ValueError):
                        continue
                    if χ is not None:
                        return χ
            if triple:
                break
        raise ValueError("no gluing passed the certificate")

    def gluing33(
        self,
        kernel_gens: KernelGens,
        _data: tuple | None = None
    ) -> GluingIsogeny33:
        r"""
        Return the `(3,3)`-isogeny with kernel generated by ``kernel_gens``,
        whose codomain is the Jacobian of a genus-2 curve `\mathcal{C}`.

        The gluing is `\Phi = \psi_1^* + \psi_2^*` for two covers `\psi_i:
        \mathcal{C} \to \mathcal{E}_i` of degree `3`. Everything is read off
        the pullback `s` of the theta divisor of `J(\mathcal{C})` (see
        :meth:`_theta_section33`), with no roots of polynomials:

        - the translates of `s` by the points of order `2` lie on a conic,
          whose parametrisation gives the Weierstraß points of `\mathcal{C}`
          (see :meth:`_theta_conic33`);
        - the covers are fixed by their values at the Weierstraß points
          (see :meth:`_glue33_covers`);
        - one kernel element fixes the twist of `\psi_2`, and a second one
          certifies the result (see :meth:`_glue33_theta`).

        The dual is `(\psi_{1,*}, \psi_{2,*})`. If a step degenerates, the
        first cover is found instead from the fourth branch point of its
        `x`-coordinate (see :meth:`_fourth_branch_point33` and
        :meth:`_glue33_by_candidates`).

        This needs the points of order `2` of `\mathcal{E}_1` and
        `\mathcal{E}_2` to be rational. Otherwise the isogeny is computed
        over the extension where they are.

        INPUT:

        - ``kernel_gens`` -- pair of points generating a maximal isotropic
          subgroup of the `3`-torsion which is the graph of an
          anti-isometry `\mathcal{E}_1[3] \to \mathcal{E}_2[3]` but not of a
          `2`-isogeny (see :meth:`_classify_kernel33`)

        - ``_data`` -- tuple or ``None`` (default: ``None``); the output of
          :meth:`_classify_kernel33`, if known

        OUTPUT: a :class:`GluingIsogeny33`, or a composite with a base change

        EXAMPLES::

            sage: F.<ω> = GF((47, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [1, 0])
            sage: A = EllipticProduct(E, E)
            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'gluing')
            sage: φ = A.gluing33(K); φ.codomain()
            Jacobian of Hyperelliptic Curve over Finite Field in ω of size
            47^2 defined by y^2 = ...
            sage: [φ(G) == φ.codomain()() for G in K]
            [True, True]
            sage: P, Q = A.random_element(), A.random_element()
            sage: φ(P + Q) == φ(P) + φ(Q)
            True

        The dual isogeny::

            sage: φ.dual()(φ(P)) == 3 * P
            True

        TESTS:

        Points of order `2`, whose fibres can lie at infinity::

            sage: E1, E2 = A.cartesian_factors()
            sage: Ts = [A(E1.lift_x(r), E2(0)) for r in A.roots()[0]]
            sage: Ts += [A(E1(0), E2.lift_x(r)) for r in A.roots()[1]]
            sage: all(φ(T + P) == φ(T) + φ(P) for T in Ts)
            True
            sage: all(φ.dual()(φ(T)) == T for T in Ts)
            True

        The classification can be passed on::

            sage: data = A._classify_kernel33(K)
            sage: A.gluing33(K, data).codomain() == φ.codomain()
            True

        ::

            sage: K = next(K for K in A.max_iso_33_subgroup_gens()
            ....:          if A._classify_kernel33(K)[0] == 'anti_isometry')
            sage: A.gluing33(K)
            Traceback (most recent call last):
            ...
            ValueError: the codomain is a product of elliptic curves
        """
        F = self.base_ring()
        L = self.splitting_field()
        if L is not F:
            return self._via_extension(L, kernel_gens, 'gluing33')
        if F.characteristic() <= 3:
            raise ValueError("the characteristic must be at least 5")
        φ = self._model33(kernel_gens, 'gluing33')
        if φ is not None:
            return φ
        gens = tuple(kernel_gens)
        s = _data[1] if _data is not None and _data[0] == 'gluing' else None
        if s is None:
            s = self._theta_section33(gens)
        try:
            return self._glue33_theta(gens, s)
        except ArithmeticError:
            pass
        return self._glue33_by_candidates(gens,
                                          self._fourth_branch_point33(s))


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
