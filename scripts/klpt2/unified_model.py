r"""
A unified matrix model for supersingular abelian surfaces with an
`\alpha_p`-level

Every supersingular abelian surface over `\overline{\GF{p}}` is a quotient
`A_t = \mathcal{E}_0^2/\alpha_{p,t}` of `\mathcal{A}_0 = \mathcal{E}_0^2`,
where `\alpha_{p,t} \subset \mathcal{A}_0[F]` is the copy of `\alpha_p`
with tangent line `t \in \mathbb{P}^1(\overline{\GF{p}})` [Oor1975]_. Let
`q = p^2` and `d = [\GF{q}(t) : \GF{q}]`. Principal polarisations of `A_t`
pull back to the set `\mathcal{H}_p` of positive definite Hermitian
matrices `H \in \mathrm{M}_2(\mathcal{O}_0)` with all entries in
`\mathfrak{P} = j\mathcal{O}_0` and `\det H = p` [IKO1986]_, [Ibu2020]_.
This module implements the matrix model :class:`UnifiedModel`:

- a vertex is a pair `(H, t)` with `H \in \mathcal{H}_p` and `t \in
  \mathbb{P}^1(\GF{q^d})`, modulo `(H, t) \sim (g^* H g,
  \rho(g)^{-1} \cdot t)` for `g \in \mathrm{GL}_2(\mathcal{O}_0)`, where
  `\rho: \mathcal{O}_0 \to \mathcal{O}_0/\mathfrak{P} = \GF{q}` is the
  residue map and `\cdot` is the Möbius action;

- an isogeny `(H_1, t_1) \to (H_2, t_2)` of reduced degree `\ell^e` is a
  matrix `\gamma \in \mathrm{M}_2(\mathcal{O}_0)` with `\gamma^* H_2 \gamma
  = \ell^e H_1` and `\rho(\gamma) \cdot t_1 = t_2`.

The graph of `(2,2)`-isogenies splits by `d` and by the stabiliser `S` of
`t` in `\mathrm{PGL}_2(\GF{q})`:

- `d = 1`: `A_t` is superspecial and `S` is a Borel subgroup. A vertex is a
  principal polarisation of `\mathcal{A}_0` with an isotropic line of its
  reduction (:meth:`UnifiedModel.to_superspecial`), a `(p+1)`-sheeted cover
  of the superspecial graph of [CDKLPT2025]_.

- `d = 2`: the components of LeGrow--Ti--Zobernig [LTZ2022]_; `S` is a
  non-split torus.

- `d \ge 3`: `S` is trivial and `\mathrm{End}(A_t) = R_1 = \{M \in
  \mathrm{M}_2(\mathcal{O}_0) : \rho(M) \text{ scalar}\}` [Ibu2020]_. Fixing
  `t_0` in the orbit, the level is a full level `x \in
  \mathrm{PGL}_2(\GF{q})` with `t = x \cdot t_0`, and the square class of
  `N(\det x)` (:meth:`UnifiedModel.chi`) is an isogeny invariant, so each
  orbit of `t` gives two components.

Levels are therefore either points of `\mathbb{P}^1` (field elements or
``Infinity``) or full levels (invertible `2 \times 2` matrices over
`\GF{q}`, up to scalars); the methods accept both. The `\mathrm{KLPT}^2`
algorithm for this model is in :mod:`klpt2.klpt2_unified`.

EXAMPLES::

    sage: from klpt2.unified_model import UnifiedModel
    sage: M = UnifiedModel(7)
    sage: H, t = M.random_vertex(3)
    sage: M.is_vertex_matrix(H), M.degree(t)
    (True, 3)
    sage: N = M.neighbours(H, t)
    sage: len(N), all(all(M.check(κ, 1, H, t, H2, t2)) for κ, H2, t2 in N)
    (15, True)

REFERENCES:

- [CDKLPT2025]_ W. Castryck, T. Decru, P. Kutas, A. Laval, C. Petit and Y. B.
  Ti, *KLPT*`^2`*: Algebraic pathfinding in dimension two and applications*.
  https://ia.cr/2025/372

- [IKO1986]_ T. Ibukiyama, T. Katsura and F. Oort, *Supersingular curves of
  genus two and class numbers*. Compositio Math. 57 (1986), 127--152.

- [Ibu2020]_ T. Ibukiyama, *Principal polarizations of supersingular abelian
  surfaces*. J. Math. Soc. Japan 72 (2020), 1161--1180.

- [LTZ2022]_ J. LeGrow, Y. B. Ti and L. Zobernig, *Supersingular
  non-superspecial abelian surfaces in cryptography*. https://ia.cr/2022/1279

- [Oor1975]_ F. Oort, *Which abelian surfaces are products of elliptic
  curves?* Math. Ann. 214 (1975), 35--47.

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

from itertools import chain
from typing import TypeAlias

from sage.algebras.quatalg.quaternion_algebra import (
    QuaternionAlgebra_ab, QuaternionOrder)
from sage.matrix.constructor import matrix
from sage.matrix.special import identity_matrix
from sage.misc.prandom import randint
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.infinity import Infinity, PlusInfinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.rational import Rational
from sage.rings.rational_field import QQ
from sage.structure.element import Matrix, Vector
from sage.structure.sage_object import SageObject

from abelian_surface.abelian_surface import FieldElt, Int, Mat

try:
    from .iko import IKO, MatrixEntry, Quaternion
except ImportError:
    from klpt2.iko import IKO, MatrixEntry, Quaternion

#: a point of `\mathbb{P}^1`: a finite field element or ``Infinity``
P1Point: TypeAlias = FieldElt | PlusInfinity
#: a matrix over a finite field, e.g. a full level in `\mathrm{GL}_2(\GF{q})`
FieldMatrix: TypeAlias = Matrix
#: a level: a point of `\mathbb{P}^1` or a full level
Level: TypeAlias = P1Point | FieldMatrix


class UnifiedModel(SageObject):
    r"""
    The unified matrix model of supersingular surfaces with an
    `\alpha_p`-level at a prime `p \equiv 3 \pmod 4`.

    See :mod:`klpt2.unified_model` for the model. The attributes are:

    - ``p``, ``q`` -- the primes `p` and `q = p^2`

    - ``iko`` -- the :class:`~klpt2.iko.IKO` data at `p`

    - ``Hp``, ``O0``, ``i``, ``j``, ``k`` -- `\mathbb{H}_p`,
      `\mathcal{O}_0` and the standard basis of `\mathbb{H}_p`

    - ``F2``, ``ω`` -- `\GF{q} = \GF{p}[\omega]/(\omega^2 + 1)` and `\omega`

    - ``F4`` -- the field `\GF{q^2}` of the LTZ levels (:meth:`field`)

    INPUT:

    - ``p`` -- a prime with `p \equiv 3 \pmod 4`

    EXAMPLES::

        sage: from klpt2.unified_model import UnifiedModel
        sage: M = UnifiedModel(7); M
        Unified α_p-level matrix model for p = 7
        sage: [M.degree(M.random_t(d)) for d in (1, 2, 3)]
        [1, 2, 3]

    TESTS::

        sage: UnifiedModel(13)
        Traceback (most recent call last):
        ...
        ValueError: p must be 3 modulo 4
    """

    p: Integer
    q: Integer
    iko: IKO
    Hp: QuaternionAlgebra_ab
    O0: QuaternionOrder
    i: Quaternion
    j: Quaternion
    k: Quaternion
    F2: FiniteField
    ω: FieldElt
    F4: FiniteField

    def __init__(self, p: Int):
        r"""
        Initialise ``self``.

        See :class:`UnifiedModel` for the input.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.F2 is M.iko.F, M.ω^2
            (True, 6)
        """
        p = ZZ(p)
        if p % 4 != 3:
            raise ValueError("p must be 3 modulo 4")
        self.p = p
        self.q = p ** 2
        self.iko = IKO(p)
        self.Hp = self.iko.Hp
        self.O0 = self.iko.O0
        self.i, self.j, self.k = self.Hp.gens()
        self.F2 = self.iko.F
        self.ω = self.iko.ω
        # fields F_{q^d}, built on demand by field(d)
        self._fields: dict[int, FiniteField] = {1: self.F2}
        self.F4 = self.field(2)

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: UnifiedModel(11)
            Unified α_p-level matrix model for p = 11
        """
        return f"Unified α_p-level matrix model for p = {self.p}"

    # ------------------------------------------------------------------
    # Quaternions, matrices and residues
    # ------------------------------------------------------------------

    def matrix(self, a: MatrixEntry, b: MatrixEntry, c: MatrixEntry,
               d: MatrixEntry) -> Mat:
        r"""
        Return the immutable matrix `\begin{pmatrix} a & b \\ c & d
        \end{pmatrix}` over `\mathbb{H}_p` (this is :meth:`IKO.matrix`).

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.matrix(1, M.i, 0, 1)
            [1 i]
            [0 1]
        """
        return self.iko.matrix(a, b, c, d)

    def rho(self, x: Quaternion) -> FieldElt:
        r"""
        Return the residue `\rho(x) \in \GF{q}` of `x \in \mathcal{O}_0`
        modulo `\mathfrak{P} = j\mathcal{O}_0`: the first digit of `x`.

        For `x = a + bi + cj + dk` this is `a + b\omega`; it is a ring
        homomorphism `\mathcal{O}_0 \to \GF{q}` since `j \in \mathfrak{P}`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: ζ = (M.i + M.j) / 2
            sage: M.rho(ζ), M.rho(ζ)^2 == M.rho(ζ^2)
            (4*ω, True)
        """
        a, b, _, _ = self.Hp(x).coefficient_tuple()
        return self.F2(a) + self.F2(b) * self.ω

    def rho_matrix(self, γ: Mat) -> FieldMatrix:
        r"""
        Return the entrywise residue `\rho(\gamma)` of `\gamma \in
        \mathrm{M}_2(\mathcal{O}_0)`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.rho_matrix(M.matrix(1, M.i, M.j, 3))
            [1 ω]
            [0 3]
        """
        return matrix(self.F2, 2, 2, [self.rho(e) for e in γ.list()])

    def lift(self, z: FieldElt) -> Quaternion:
        r"""
        Return the Gaussian integer `x + yi` with `0 \le x, y < p` and
        `\rho(x + yi) = z`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.lift(M.ω + 3), M.rho(M.lift(M.ω + 3))
            (3 + i, ω + 3)
        """
        x, y = z.polynomial().padded_list(2) if z != 0 else (0, 0)
        return self.Hp(ZZ(x)) + ZZ(y) * self.i

    def digit2(self, x: Quaternion) -> FieldElt:
        r"""
        Return the second `\mathfrak{P}`-adic digit of `x \in \mathcal{O}_0`:
        `\rho(j^{-1}(x - \tilde x))`, where `\tilde x` is the
        :meth:`lift` of `\rho(x)`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.digit2(2 + 3 * M.j), M.digit2(M.i)
            (3, 0)
        """
        x = self.Hp(x)
        return self.rho(~self.j * (x - self.lift(self.rho(x))))

    def in_order(self, γ: Mat) -> bool:
        r"""
        Return whether all entries of ``γ`` lie in `\mathcal{O}_0`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.in_order(M.matrix(1, (1 + M.k) / 2, 0, 1))
            True
            sage: M.in_order(M.matrix(1, M.k / 2, 0, 1))
            False
        """
        return all(e in self.O0 for e in γ.list())

    @staticmethod
    def scalar(x: Quaternion | Int | Rational) -> Rational:
        r"""
        Return the rational number ``x``, given as a quaternion with zero
        imaginary part or as a number.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: UnifiedModel.scalar(M.Hp(3/2)), UnifiedModel.scalar(5)
            (3/2, 5)
        """
        if not hasattr(x, 'coefficient_tuple'):
            return QQ(x)
        c = x.coefficient_tuple()
        if c[1:] != (0, 0, 0):
            raise ValueError("not a rational number")
        return QQ(c[0])

    def norm(self, z: FieldElt) -> FieldElt:
        r"""
        Return the norm `N(z) = z^{p+1} \in \GF{p}` of `z \in \GF{q}`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.norm(1 + 2 * M.ω)
            5
        """
        if z.parent() is self.F2:
            # GF(q) = GF(p)[ω]/(ω^2 + 1): N(x + yω) = x^2 + y^2
            x, y = z.polynomial().padded_list(2)
            return self.F2(x * x + y * y)
        return z ** (self.p + 1)

    @staticmethod
    def determinant(H: Mat) -> Rational:
        r"""
        Return the determinant `H_{11} H_{22} - n(H_{12})` of a Hermitian
        matrix ``H``.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: UnifiedModel.determinant(M.matrix(2, M.i, -M.i, 3))
            5
        """
        return (UnifiedModel.scalar(H[0, 0]) * UnifiedModel.scalar(H[1, 1])
                - H[0, 1].reduced_norm())

    # ------------------------------------------------------------------
    # The matrices H in 𝓗_p
    # ------------------------------------------------------------------

    def is_vertex_matrix(self, H: Mat) -> bool:
        r"""
        Return whether ``H`` lies in `\mathcal{H}_p`: Hermitian, with entries
        in `\mathfrak{P}`, positive and of determinant `p`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.is_vertex_matrix(M.random_hermitian())
            True
            sage: M.is_vertex_matrix(M.iko.I2)
            False
        """
        return (H == IKO.CT(H) and self.in_order(H)
                and all(self.rho(e) == 0 for e in H.list())
                and self.determinant(H) == self.p
                and self.scalar(H[0, 0]) > 0)

    def random_hermitian(self, bound: Int = 50) -> Mat:
        r"""
        Return a random `H = \begin{pmatrix} pa & jc \\ \overline{jc} & pb
        \end{pmatrix} \in \mathcal{H}_p`.

        Here `1 \le a, b \le` ``bound`` are random and `c \in \mathcal{O}_0`
        has reduced norm `pab - 1` (:meth:`IKO.represent_integer`), so that
        `\det H = p(p ab - n(c)) = p`.

        INPUT:

        - ``bound`` -- (default: 50) the bound on `a, b`

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(6143)
            sage: H = M.random_hermitian()
            sage: M.is_vertex_matrix(H), M.scalar(H[0, 0]) % 6143
            (True, 0)
        """
        p = self.p
        while True:
            a, b = randint(1, bound), randint(1, bound)
            c = self.iko.represent_integer(p * a * b - 1, tries=200)
            if c is not None:
                r = self.j * c
                return self.matrix(p * a, r, r.conjugate(), p * b)

    # ------------------------------------------------------------------
    # Points of P^1 and the Möbius action
    # ------------------------------------------------------------------

    def field(self, d: Int) -> FiniteField:
        r"""
        Return `\GF{q^d}` as an extension of :attr:`F2`.

        The fields are cached, so levels of the same degree share a parent.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.field(3).cardinality() == 7^6, M.field(2) is M.F4
            (True, True)
        """
        d = int(d)
        if d not in self._fields:
            self._fields[d] = self.F2.extension(d, 'b' if d == 2 else f'u{d}')
        return self._fields[d]

    def degree(self, t: P1Point) -> Integer:
        r"""
        Return `d = [\GF{q}(t) : \GF{q}]` (`1` for ``Infinity``).

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: M.degree(Infinity), M.degree(M.ω), M.degree(M.F4.gen())
            (1, 1, 2)
        """
        if t is Infinity:
            return ZZ(1)
        d, s = 1, t ** self.q
        while s != t:
            s, d = s ** self.q, d + 1
        return ZZ(d)

    def random_t(self, d: Int) -> FieldElt:
        r"""
        Return a random point of `\mathbb{P}^1` of degree ``d`` over `\GF{q}`
        (never ``Infinity``).

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: t = M.random_t(4)
            sage: t.parent() is M.field(4), M.degree(t)
            (True, 4)
        """
        F = self.field(d)
        while True:
            t = F.random_element()
            if self.degree(t) == d:
                return t

    def delta(self, t: FieldElt) -> FieldElt:
        r"""
        Return `\delta(t) = t - t^q`.

        For `d = 2`, `\delta(g \cdot t) = \det(g)\,\delta(t)/(N_{q^2/q}(ct
        + e))` for `g = \begin{pmatrix} a & b \\ c & e \end{pmatrix}`; this
        drives the level invariant of :mod:`klpt2.klpt2_unified`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: t = M.random_t(2)
            sage: M.delta(t) != 0, M.delta(t + 1) == M.delta(t)
            (True, True)
        """
        return t - t ** self.q

    def act(self, g: FieldMatrix, t: Level) -> Level:
        r"""
        Return `g \cdot t` for `g \in \mathrm{GL}_2(\GF{q})`: the Möbius
        image of a point `t \in \mathbb{P}^1`, or the product `g t` for a
        full level `t`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: g = matrix(M.F2, [[1, 2], [1, 0]])
            sage: M.act(g, Infinity), M.act(g, M.F2(0)), M.act(g, M.F2(1))
            (1, +Infinity, 3)
            sage: M.act(g, identity_matrix(M.F2, 2)) == g
            True
        """
        if isinstance(t, Matrix):
            return g * t
        a, b, c, e = g.list()
        if t is Infinity:
            return Infinity if c == 0 else a / c
        den = c * t + e
        return Infinity if den == 0 else (a * t + b) / den

    def act_matrix(self, γ: Mat, t: Level) -> Level:
        r"""
        Return `\rho(\gamma) \cdot t`, the level of the codomain of `\gamma`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: t = M.random_t(3)
            sage: M.act_matrix(M.matrix(M.i, 0, 0, 1), t) == M.ω * t
            True
        """
        return self.act(self.rho_matrix(γ), t)

    # ------------------------------------------------------------------
    # Full levels, orbits and components
    # ------------------------------------------------------------------

    def random_level(self, chi: Int | None = None) -> FieldMatrix:
        r"""
        Return a random full level `x \in \mathrm{GL}_2(\GF{q})`, with
        :meth:`chi` equal to ``chi`` if given.

        INPUT:

        - ``chi`` -- (default: ``None``) ``None``, `1` or `-1`

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: x = M.random_level(chi=-1)
            sage: x.is_invertible(), M.chi(x)
            (True, -1)
        """
        while True:
            x = matrix(self.F2, 2, 2,
                       [self.F2.random_element() for _ in range(4)])
            if x.is_invertible() and (chi is None or self.chi(x) == chi):
                return x

    def chi(self, x: FieldMatrix) -> Integer:
        r"""
        Return the component invariant of the full level ``x``: `1` if
        `N(\det x)` is a square in `\GF{p}`, else `-1`.

        It does not change under scaling ``x`` (`N(\lambda^2) =
        N(\lambda)^2`), under the action of `\mathrm{GL}_2(\mathcal{O}_0)`
        (units have reduced norm `1`) or along isogenies of degree prime to
        `p` (the reduced norm `\ell^{2e}` of `\gamma` is `N(\det
        \rho(\gamma))` modulo `p`). For `d \ge 3` it therefore separates the
        two components over an orbit of `t`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: x = M.random_level(chi=-1)
            sage: u = M.rho_matrix(M.matrix(1, 1, 1, 0))
            sage: M.chi(x), M.chi(M.ω * x), M.chi(u * x)
            (-1, -1, -1)
        """
        d = self.norm(x.det())
        return ZZ(1) if GF(self.p)(d).is_square() else ZZ(-1)

    def same_level(self, x: FieldMatrix, y: FieldMatrix) -> bool:
        r"""
        Return whether the full levels ``x`` and ``y`` are equal up to a
        scalar.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: x = M.random_level()
            sage: M.same_level(x, 3 * x), M.same_level(x, x + x.transpose())
            (True, False)
        """
        if not y.is_invertible():
            return False
        r = x * y.inverse()
        return r[0, 1] == 0 and r[1, 0] == 0 and r[0, 0] == r[1, 1]

    def normalise_level(self, x: FieldMatrix) -> FieldMatrix:
        r"""
        Return the scalar multiple of ``x`` whose first non-zero entry, in
        row order, is `1`, as an immutable matrix.

        This is a hashable representative of ``x`` modulo scalars.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: x = M.random_level()
            sage: M.normalise_level(3 * x) == M.normalise_level(x)
            True
        """
        e = next(c for c in x.list() if c != 0)
        y = x / e
        y.set_immutable()
        return y

    def moebius_to(self, t1: P1Point, t2: P1Point) -> FieldMatrix | None:
        r"""
        Return `g \in \mathrm{GL}_2(\GF{q})` with `g \cdot t_1 = t_2`, or
        ``None`` if there is none.

        For `d \ge 3` the solution is unique up to scalars (the stabiliser
        is trivial); for `d \le 2` any solution is returned. The equation
        `a t_1 + b - c t_1 t_2 - e t_2 = 0` is linear over `\GF{p}` in the
        coordinates of `a, b, c, e \in \GF{q}`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: t = M.random_t(3); g = M.random_level()
            sage: M.same_level(g, M.moebius_to(t, M.act(g, t)))
            True
            sage: g = M.moebius_to(Infinity, M.F2(2)); M.act(g, Infinity)
            2
            sage: M.moebius_to(t, M.random_t(2)) is None
            True
        """
        d = self.degree(t1)
        if self.degree(t2) != d:
            return None
        F2, ω = self.F2, self.ω
        if d == 1:
            # move t1 to ∞, then ∞ to t2
            def to_infinity(t):
                if t is Infinity:
                    return identity_matrix(F2, 2)
                return matrix(F2, [[0, 1], [1, -t]])
            return to_infinity(t2).inverse() * to_infinity(t1)
        F = self.field(d)
        t1, t2 = F(t1), F(t2)
        Fp = GF(self.p)
        _, _, to_vector = F.vector_space(Fp, map=True)
        columns = [to_vector(F(z) * base)
                   for base in (t1, F(1), -t1 * t2, -t2) for z in (F2(1), ω)]
        kernel = matrix(Fp, columns).transpose().right_kernel()

        def to_matrix(v):
            return matrix(F2, 2, 2, [v[2 * m] + v[2 * m + 1] * ω
                                     for m in range(4)])
        # try a basis first, then (lazily) all of the kernel: for d = 2 the
        # kernel is 2-dimensional over F_q and may contain singular g
        for v in chain(kernel.basis(), kernel):
            g = to_matrix(v)
            if g.is_invertible():
                return g
        return None

    def same_component(self, t1: Level, t2: Level) -> bool:
        r"""
        Return whether vertices with levels ``t1`` and ``t2`` can lie in one
        component.

        For points of `\mathbb{P}^1` this needs the same degree `d`, the same
        `\mathrm{PGL}_2(\GF{q})`-orbit and, for `d \ge 3`, `\chi(g) = 1` for
        the `g` with `g \cdot t_1 = t_2`. For `d \le 2` the group
        `\GF{p}^\times/(\GF{p}^{\times 2} N(\det \tilde S))` is trivial, so
        the orbit is enough. For full levels it is `\chi(t_1) = \chi(t_2)`.

        Then every pair of vertices with these levels is connected.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: t = M.random_t(3)
            sage: x = M.random_level(chi=1); y = M.random_level(chi=-1)
            sage: M.same_component(t, M.act(x, t))
            True
            sage: M.same_component(t, M.act(y, t))
            False
            sage: M.same_component(x, y)
            False
            sage: M.same_component(M.random_t(2), M.random_t(2))
            True
        """
        if isinstance(t1, Matrix):
            return self.chi(t1) == self.chi(t2)
        g = self.moebius_to(t1, t2)
        if g is None:
            return False
        return self.degree(t1) <= 2 or self.chi(g) == 1

    # ------------------------------------------------------------------
    # Vertices and isogenies
    # ------------------------------------------------------------------

    def random_vertex(self, d: Int) -> tuple[Mat, FieldElt]:
        r"""
        Return a random vertex `(H, t)` with `t` of degree ``d``.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: H, t = M.random_vertex(2)
            sage: M.is_vertex_matrix(H), M.degree(t)
            (True, 2)
        """
        return self.random_hermitian(), self.random_t(d)

    def neighbours(self, H: Mat, t: Level) -> list[tuple[Mat, Mat, Level]]:
        r"""
        Return the `15` `(2,2)`-neighbours of `(H, t)` as triples `(\kappa,
        H_2, \rho(\kappa) \cdot t)`, where `\kappa` is the matrix of the
        isogeny.

        The kernels are the `35` subgroups of type `(\ZZ/2)^2`
        (:attr:`IKO.matrices22`); the maximal isotropic ones are those whose
        codomain matrix lies in `\mathcal{H}_p`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: H, x = M.random_hermitian(), M.random_level()
            sage: N = M.neighbours(H, x)
            sage: len(N)
            15
            sage: all(all(M.check(κ, 1, H, x, H2, x2)) for κ, H2, x2 in N)
            True
        """
        out = []
        for κ in self.iko.matrices22:
            H2 = IKO.codomain(κ, H)
            if self.is_vertex_matrix(H2):
                out.append((κ, H2, self.act_matrix(κ, t)))
        return out

    def check(self, γ: Mat, e: Int, H1: Mat, t1: Level, H2: Mat, t2: Level,
              ell: Int = 2) -> tuple[bool, bool, bool]:
        r"""
        Return the three conditions for ``γ`` to be an isogeny `(H_1, t_1)
        \to (H_2, t_2)` of reduced degree `\ell^e`: `\gamma \in
        \mathrm{M}_2(\mathcal{O}_0)`, `\gamma^* H_2 \gamma = \ell^e H_1` and
        `\rho(\gamma) \cdot t_1 = t_2` (up to scalars for full levels).

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: H, t = M.random_vertex(2)
            sage: M.check(2 * M.iko.I2, 2, H, t, H, t)
            (True, True, True)
            sage: M.check(M.iko.I2, 1, H, t, H, t + 1)
            (True, False, False)
        """
        level = self.act_matrix(γ, t1)
        if isinstance(t1, Matrix):
            ok_level = self.same_level(level, t2)
        else:
            ok_level = level == t2
        return (self.in_order(γ), IKO.CT(γ) * H2 * γ == ell ** e * H1,
                ok_level)

    # ------------------------------------------------------------------
    # d = 1: comparison with the superspecial model
    # ------------------------------------------------------------------

    def to_superspecial(self, H: Mat, t: P1Point) -> tuple[Mat, Vector]:
        r"""
        Return `(\lambda, L)` for a vertex `(H, t)` with `d = 1`: a principal
        polarisation `\lambda` of `\mathcal{A}_0` and a line `L \subset
        \GF{q}^2`, isotropic for the Hermitian form `\rho(\lambda)`, that
        describe the same superspecial surface with its `\alpha_p`-datum.

        Move `t` to `\infty = (1 : 0)` by some `g \in
        \mathrm{GL}_2(\mathcal{O}_0)`. The quotient by `\alpha_{p,\infty} =
        \alpha_p \times 0` is `D = \mathrm{diag}(j, 1)`, so `\lambda = D^{-*}
        (g^* H g) D^{-1}`, and `L` is the image line `(0 : 1)` of `\rho(D)`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: H, t = M.random_vertex(1)
            sage: λ, L = M.to_superspecial(H, t)
            sage: M.iko.is_polarisation(λ), M.isotropic(λ, L)
            (True, True)
        """
        g = self._lift_to_infinity(t)
        Hg = IKO.CT(g) * H * g
        Di = self.matrix(~self.j, 0, 0, 1)
        λ = IKO.CT(Di) * Hg * Di
        return λ, vector(self.F2, [0, 1])

    def isotropic(self, λ: Mat, L: Vector) -> bool:
        r"""
        Return whether the line ``L`` is isotropic for the Hermitian form
        `\rho(\lambda)` (for the conjugation `x \mapsto x^p` of `\GF{q}`).

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: λ = M.matrix(1, 0, 0, 1)
            sage: M.isotropic(λ, vector(M.F2, [1, 0]))
            False
        """
        R = self.rho_matrix(λ)
        Lc = vector(self.F2, [c ** self.p for c in L])
        return Lc * R * L == 0

    def _lift_to_infinity(self, t: P1Point) -> Mat:
        r"""
        Return `g \in \mathrm{GL}_2(\mathcal{O}_0)` with `\rho(g)^{-1}
        \cdot t = \infty`, for `t \in \mathbb{P}^1(\GF{q})`.

        This is used by :meth:`to_superspecial`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: M = UnifiedModel(7)
            sage: g = M._lift_to_infinity(M.F2(3))
            sage: M.act_matrix(g, Infinity)
            3
        """
        if t is Infinity:
            return self.iko.I2
        # g = [[t~, -1], [1, 0]] with t~ a Gaussian lift has det 1
        g = self.matrix(self.lift(self.F2(t)), -1, 1, 0)
        assert self.act_matrix(g, Infinity) == t
        return g
