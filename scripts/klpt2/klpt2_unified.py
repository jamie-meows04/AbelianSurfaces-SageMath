r"""
`\mathrm{KLPT}^2` for supersingular abelian surfaces with an `\alpha_p`-level

Given two vertices `(H_1, t_1)` and `(H_2, t_2)` of the unified matrix model
(:class:`~klpt2.unified_model.UnifiedModel`) in one component,
:meth:`KLPT2Unified.connect` finds `\gamma \in \mathrm{M}_2(\mathcal{O}_0)`
with

.. MATH::

    \gamma^* H_2 \gamma = \ell^e H_1, \qquad \rho(\gamma) \cdot t_1 = t_2,

for any degree `d = [\GF{q}(t_i) : \GF{q}]`, `q = p^2`, of the levels, and
also for full levels `t_i \in \mathrm{GL}_2(\GF{q})` (then `\rho(\gamma)
t_1 = t_2` up to scalars).

.. RUBRIC:: The algorithm

As in [CDKLPT2025]_, each side `i` is first brought into a normal form `u_i^*
H_i u_i = g_i` with top left entry `p\ell^{e_{2,i}}`:

1. *Phase A*: a first column `(a, c)` with `K((a, c)) = (u^* H u)_{11} = ps`
   for a small `s`, completed to `u` with `\mathcal{N}(u) = \ell^{e_0}`
   (:meth:`KLPT2Unified.reduce_side`), or to `u \in
   \mathrm{GL}_2(\mathcal{O}_0)` at no cost
   (:meth:`KLPT2Unified.unimodular_sides`,
   :meth:`KLPT2Unified.gaussian_level_sides`);

2. *Phase B*: a second matrix with top left entry `p\ell^{e_2}`, from a
   point on a conic modulo `s` (:meth:`KLPT2Unified.top_left_step`).

Two such normal forms are glued by the upper triangular

.. MATH::

    \tau = \begin{pmatrix} \ell^{e_{2,1}} \alpha_0 & (\alpha_0 r_1 - r_2
    \delta_0)/p \\ 0 & \ell^{e_{2,2}} \delta_0 \end{pmatrix}, \qquad
    \tau^* g_2 \tau = \ell^{e_{2,1} + e_{2,2} + k_\alpha} g_1,

where `r_i = (g_i)_{12}` and `\alpha_0, \delta_0 \in \mathcal{O}_0` have
prescribed residues (:meth:`KLPT2Unified._glue`). Then `\gamma = u_2 \tau
\operatorname{adj}(u_1)`. The level condition reads `\rho(\tau) \cdot v_1 =
v_2` for the levels `v_i = \rho(u_i)^{-1} \cdot t_i` of the normal forms;
since `\rho(\tau)` is upper triangular, this asks for an affine map `v
\mapsto cv + b` with `cv_1 + b = v_2` and a norm `N(c)` fixed by the
exponents. The cases differ only by the stabiliser `S` of `t_1` in
`\mathrm{PGL}_2(\GF{q})`:

- `d = 1` (`S` Borel): `c` is any element of the right norm
  (:meth:`KLPT2Unified._connect_superspecial`);

- `d = 2` (`S` a non-split torus): `c = \delta(v_2)/\delta(v_1)` is forced,
  and its norm is matched by choosing side 2's first column in a level
  lattice on any line (:meth:`KLPT2Unified.first_column_iso`,
  :meth:`KLPT2Unified.gaussian_level_sides`); this is a `\mathrm{KLPT}^2`
  for the graph of LeGrow--Ti--Zobernig [LTZ2022]_;

- `d \ge 3` (`S` trivial): the same with an auxiliary `s \in \GF{q^2}
  \setminus \GF{q}` in place of `t_1`, and side 2's first column on the one
  line `g_0 \rho(u_1) (1, 0)^T` (:meth:`KLPT2Unified.first_column_on_line`),
  where `g_0 \cdot t_1 = t_2`; then `\rho(\gamma)` is a multiple of
  `g_0`.

EXAMPLES::

    sage: from klpt2.unified_model import UnifiedModel
    sage: from klpt2.klpt2_unified import KLPT2Unified
    sage: M = UnifiedModel(6143)
    sage: K = KLPT2Unified(M)
    sage: H1, t1 = M.random_vertex(2)
    sage: H2, t2 = M.random_vertex(2)
    sage: γ, e, stats = K.connect(H1, t1, H2, t2)
    sage: M.check(γ, e, H1, t1, H2, t2)
    (True, True, True)

REFERENCES:

- [CDKLPT2025]_ W. Castryck, T. Decru, P. Kutas, A. Laval, C. Petit and Y. B.
  Ti, *KLPT*`^2`*: Algebraic pathfinding in dimension two and applications*.
  https://ia.cr/2025/372

- [LTZ2022]_ J. LeGrow, Y. B. Ti and L. Zobernig, *Supersingular
  non-superspecial abelian surfaces in cryptography*. https://ia.cr/2022/1279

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

from collections.abc import Iterator
from typing import TypeAlias

from sage.algebras.quatalg.quaternion_algebra import (
    QuaternionAlgebra_ab, QuaternionOrder)
from sage.arith.misc import gcd
from sage.libs.pari import pari
from sage.matrix.constructor import matrix
from sage.matrix.matrix_integer_dense import Matrix_integer_dense
from sage.matrix.special import block_matrix, identity_matrix
from sage.misc.prandom import randint, shuffle
from sage.modules.free_module_element import vector
from sage.rings.finite_rings.finite_field_base import FiniteField
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.finite_rings.integer_mod_ring import Integers
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.polynomial.polynomial_ring_constructor import PolynomialRing
from sage.rings.rational_field import QQ
from sage.structure.element import Matrix
from sage.structure.sage_object import SageObject

from abelian_surface.abelian_surface import FieldElt, Int, Mat

try:
    from .cdklpt import KLPT2
    from .iko import IKO, Quaternion, _two_squares
    from .unified_model import FieldMatrix, Level, UnifiedModel
except ImportError:
    from klpt2.cdklpt import KLPT2
    from klpt2.iko import IKO, Quaternion, _two_squares
    from klpt2.unified_model import FieldMatrix, Level, UnifiedModel

#: a first column `(a, c, s)` with `K((a, c)) = ps`
Column: TypeAlias = tuple[Quaternion, Quaternion, Integer]
#: a Phase A result `(u, u^* H u, s)`
Side: TypeAlias = tuple[Mat, Mat, Integer]
#: a reduced side `(u, g, s, e_1, e_2)` with `\mathcal{N}(u) = \ell^{e_1}`
#: and `g_{11} = p\ell^{e_2}`
ReducedSide: TypeAlias = tuple[Mat, Mat, Integer, Integer, Integer]
#: the output `(\gamma, e, \text{stats})` of :meth:`KLPT2Unified.connect`
Connection: TypeAlias = tuple[Mat, Integer, dict]


class KLPT2Unified(SageObject):
    r"""
    `\mathrm{KLPT}^2` on the unified matrix model ``model`` for a prime
    `\ell`.

    See :mod:`klpt2.klpt2_unified` for the algorithm. The attributes are
    ``model``, ``p``, ``ell``, the underlying :class:`~klpt2.cdklpt.KLPT2`
    instance ``K2`` (for KLPT and the completion of first columns), the
    model's ``Hp``, ``O0``, ``i``, ``j``, ``k``, ``F2``, ``ω``, ``F4``, and
    the tuning parameters below.

    INPUT:

    - ``model`` -- a :class:`~klpt2.unified_model.UnifiedModel`

    - ``ell`` -- (default: `2`) a prime `\ell \ne p`

    - ``margin`` -- (default: `8`) extra bits for the elements with
      prescribed residues (:meth:`element_two_digits`)

    - ``candidates`` -- (default: `12`) the number of side-2 first columns
      compared in :meth:`connect`

    - ``conic_bits`` -- (default: `12`) `\log_2` of the number of conic
      points tried in :meth:`top_left_step`

    - ``e0_slack`` -- (default: `28`) extra bits in the exponent `e_0`
      of the completions: `\ell^{e_0} > p^3 2^{\text{e0\_slack}}`

    EXAMPLES::

        sage: from klpt2.unified_model import UnifiedModel
        sage: from klpt2.klpt2_unified import KLPT2Unified
        sage: K = KLPT2Unified(UnifiedModel(6143)); K
        Unified KLPT² for 𝓁 = 2 and p = 6143
        sage: K.e0
        66

    TESTS::

        sage: KLPT2Unified(UnifiedModel(6143), ell=6143)
        Traceback (most recent call last):
        ...
        ValueError: 𝓁 must be a prime different from p
    """

    model: UnifiedModel
    p: Integer
    ell: Integer
    K2: KLPT2
    Hp: QuaternionAlgebra_ab
    O0: QuaternionOrder
    i: Quaternion
    j: Quaternion
    k: Quaternion
    F2: FiniteField
    ω: FieldElt
    F4: FiniteField
    margin: int
    candidates: int
    conic_bits: int
    gauss_lattices: int
    e0: Integer
    _residues: Matrix

    def __init__(self, model: UnifiedModel, ell: Int = 2, margin: int = 8,
                 candidates: int = 12, conic_bits: int = 12,
                 e0_slack: int = 28):
        r"""
        Initialise ``self``.

        See :class:`KLPT2Unified` for the input.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: K = KLPT2Unified(UnifiedModel(6143), ell=3)
            sage: K.ell, K.p, K.model.p
            (3, 6143, 6143)
        """
        self.model = model
        self.p = model.p
        self.ell = ZZ(ell)
        self.K2 = KLPT2(model.iko, ell=ell)
        self.Hp, self.O0 = model.Hp, model.O0
        self.i, self.j, self.k = model.i, model.j, model.k
        self.F2, self.ω, self.F4 = model.F2, model.ω, model.F4
        self.margin = margin
        self.candidates = candidates
        self.conic_bits = conic_bits
        # at most this many lattices are searched by gaussian_level_sides
        self.gauss_lattices = 6
        # KLPT in complete_matrix needs about 𝓁^e > p^3 2^24 (two
        # approximation steps with 2^12 candidates each, N ~ sqrt p)
        self.e0 = ZZ(self.p ** 3 * 2 ** e0_slack).exact_log(self.ell) + 1
        # residues of the O0 basis: rows (ρ re, ρ im, digit2 re, digit2 im)
        Fp = GF(self.p)
        rows = [[Fp(c) for z in (model.rho(b), model.digit2(b))
                 for c in z.polynomial().padded_list(2)]
                for b in self.K2._O0_basis]
        self._residues = matrix(Fp, rows)
        assert self._residues.is_invertible()

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: KLPT2Unified(UnifiedModel(6143), ell=3)
            Unified KLPT² for 𝓁 = 3 and p = 6143
        """
        return f"Unified KLPT² for 𝓁 = {self.ell} and p = {self.p}"

    # ------------------------------------------------------------------
    # The main algorithm
    # ------------------------------------------------------------------

    def connect(self, H1: Mat, t1: Level, H2: Mat, t2: Level
                ) -> Connection:
        r"""
        Return `(\gamma, e, \text{stats})` with `\gamma^* H_2 \gamma = \ell^e
        H_1` and `\rho(\gamma) \cdot t_1 = t_2`.

        INPUT:

        - ``H1``, ``H2`` -- matrices in `\mathcal{H}_p`

        - ``t1``, ``t2`` -- levels in one component (see
          :meth:`~klpt2.unified_model.UnifiedModel.same_component`): points
          of `\mathbb{P}^1(\GF{q^d})` (field elements or ``Infinity``), or
          full levels in `\mathrm{GL}_2(\GF{q})`

        OUTPUT: a triple `(\gamma, e, \text{stats})`; the dictionary
        ``stats`` records the degree ``d`` of the levels, the exponents of
        the steps and the number of failed candidates

        ALGORITHM: see :mod:`klpt2.klpt2_unified`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143)
            sage: K = KLPT2Unified(M)
            sage: for d in (1, 3):
            ....:     H1, t1 = M.random_vertex(d)
            ....:     H2, t2 = M.random_vertex(d)
            ....:     while not M.same_component(t1, t2):
            ....:         H2, t2 = M.random_vertex(d)
            ....:     γ, e, stats = K.connect(H1, t1, H2, t2)
            ....:     print(d, stats['d'], M.check(γ, e, H1, t1, H2, t2))
            1 1 (True, True, True)
            3 3 (True, True, True)

        Full levels::

            sage: H1, H2 = M.random_hermitian(), M.random_hermitian()
            sage: x1, x2 = M.random_level(chi=-1), M.random_level(chi=-1)
            sage: γ, e, _ = K.connect(H1, x1, H2, x2)
            sage: M.check(γ, e, H1, x1, H2, x2)
            (True, True, True)

        TESTS::

            sage: K.connect(H1, M.random_level(chi=1), H2, x2)
            Traceback (most recent call last):
            ...
            ValueError: the vertices are in different components
        """
        M = self.model
        if not M.same_component(t1, t2):
            raise ValueError("the vertices are in different components")
        if isinstance(t1, Matrix):
            # full levels: ρ(γ) must be a multiple of g0 = t2 t1^-1
            d = None
            g0 = t2 * t1.inverse()
            γ, e, stats = self._connect_level(H1, H2, g0)
            assert M.same_level(M.act_matrix(γ, t1), t2), "full level"
        else:
            d = M.degree(t1)
            if d == 1:
                γ, e, stats = self._connect_superspecial(H1, t1, H2, t2)
            elif d == 2:
                γ, e, stats = self._connect_level(H1, H2, None, M.F4(t1),
                                                  M.F4(t2))
            else:
                g0 = M.moebius_to(t1, t2)
                γ, e, stats = self._connect_level(H1, H2, g0)
            assert M.act_matrix(γ, t1) == t2, "level"
        stats['d'] = d
        return γ, e, stats

    def check(self, γ: Mat, e: Int, H1: Mat, t1: Level, H2: Mat, t2: Level
              ) -> tuple[bool, bool, bool]:
        r"""
        Return :meth:`~klpt2.unified_model.UnifiedModel.check` for `\ell =`
        ``self.ell``.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M, ell=3)
            sage: H, t = M.random_vertex(2)
            sage: K.check(3 * M.iko.I2, 2, H, t, H, t)
            (True, True, True)
        """
        return self.model.check(γ, e, H1, t1, H2, t2, ell=self.ell)

    def _side1(self, H: Mat) -> Iterator[ReducedSide]:
        r"""
        Iterate over reduced sides `(u, g, s, e_1, e_2)` for ``H``, with
        `u^* H u = g`, `\mathcal{N}(u) = \ell^{e_1}` and `g_{11} =
        p\ell^{e_2}`: Phase A by :meth:`side1_candidates` and Phase B by
        :meth:`top_left_step` with ``small=True``.

        Side 1 has no level condition, so it uses the cheapest options.

        This is used by :meth:`_connect_level` and
        :meth:`_connect_superspecial`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: u, g, s, e1, e2 = next(K._side1(H))
            sage: IKO.CT(u) * H * u == g, g[0, 0] == 6143 * 2^e2
            (True, True)
            sage: KLPT2.reduced_norm(u) == 2^e1
            True
        """
        e0s = (self.e0, self.e0 + 8, self.e0 + 16)
        for U, h, s in self.side1_candidates(H):
            try:
                e2 = self.e2_needed(h, s, small=True)
                V, g = self.top_left_step(h, s, e2, small=True, e0=e0s)
            except RuntimeError:
                continue
            u = U * V
            e1 = ZZ(KLPT2.reduced_norm(u)).exact_log(self.ell)
            yield u, g, s, e1, e2

    def _connect_level(self, H1: Mat, H2: Mat, g0: FieldMatrix | None,
                       t1: FieldElt | None = None, t2: FieldElt | None = None
                       ) -> Connection:
        r"""
        Return `(\gamma, e, \text{stats})` with `\gamma^* H_2 \gamma = \ell^e
        H_1` and either `\rho(\gamma) \cdot t_1 = t_2` for `t_i \in \GF{q^2}
        \setminus \GF{q}` (if ``g0`` is ``None``) or `\rho(\gamma) \in
        \GF{q}^\times g_0` (if ``g0`` is given).

        For ``g0`` given, `t_1 = s` is a random auxiliary point of degree `2`
        and `t_2 = g_0 \cdot s`, and side 2's first column is taken on the
        line `g_0 \rho(u_1)(1, 0)^T`. Then the gluing matrix `\tau`, which is
        the unique affine map with `v_1 \mapsto v_2`, is congruent to
        `\rho(u_2)^{-1} g_0 \rho(u_1)` up to scalars, so that `\rho(\gamma)`
        is a multiple of `g_0`.

        This is used by :meth:`connect` (for `d \ge 2` and full levels).

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H1, H2 = M.random_hermitian(), M.random_hermitian()
            sage: g0 = M.random_level(chi=1)
            sage: γ, e, _ = K._connect_level(H1, H2, g0)
            sage: M.same_level(M.rho_matrix(γ), g0)
            True
        """
        M, p, ell = self.model, self.p, self.ell
        if g0 is not None:
            t1 = M.random_t(2)
            t2 = M.act(g0, t1)
        stats = {'side1': 0, 'sides2': 0}
        for u1, g1, s1, e11, e21 in self._side1(H1):
            σ1, v1 = self.level_data(u1, g1, t1)
            # side 2's predicted level factor times 𝓁^(e12 − 2 e22) is
            # δ(v2)^(p+1), with e12 = log N(u2); the gluing needs N(c) =
            # 𝓁^(e12 − e11 − 2m), m = e22 − e21, for c = δ(v2)/δ(v1)
            target = M.delta(v1) ** (p + 1) * self.F4(ell) ** (2 * e21 - e11)
            if g0 is None:
                # free line: first Gaussian columns (no completion, e12 =
                # e0), then the isotropic level lattice (e12 = 2 e0)
                options = [
                    (self.e0, self.gaussian_level_sides(H2, t2, target)),
                    (2 * self.e0, (self.reduce_side(H2, cols=[col],
                                                    e0=self.e0)
                                   for col in self.first_column_iso(
                                       H2, t2, target)))]
            else:
                X0 = g0 * M.rho_matrix(u1).column(0)
                options = [
                    (2 * self.e0, (self.reduce_side(H2, cols=[col],
                                                    e0=self.e0)
                                   for col in self.first_column_on_line(
                                       H2, t2, target, X0)))]
            sides2 = []
            for e12, sides in options:
                try:
                    for side in sides:
                        sides2.append(side)
                        if len(sides2) >= self.candidates:
                            break
                except RuntimeError:
                    pass
                if sides2:
                    break
            if not sides2:
                stats['side1'] += 1
                continue
            stats['sides2'] += len(sides2)
            # the side needing the smallest Phase B exponent first
            sides2.sort(key=lambda side: self.e2_needed(side[1], side[2]))
            for U2, h2, s2 in sides2:
                e22 = self.e2_needed(h2, s2)
                try:
                    V2, g2 = self.top_left_step(h2, s2, e22)
                except RuntimeError:
                    stats['phaseB2'] = stats.get('phaseB2', 0) + 1
                    continue
                u2 = U2 * V2
                σ2, v2 = self.level_data(u2, g2, t2)
                c = M.delta(v2) / M.delta(v1)
                assert c ** M.q == c, "c not in F_q"
                result = self._glue(u1, g1, σ1, v1, e11, e21,
                                    u2, g2, σ2, v2, e12, e22, self.F2(c),
                                    stats)
                if result is not None:
                    γ, e = result
                    stats.update(e=e, s1=s1, s2=s2)
                    return γ, e, stats
        raise RuntimeError(f"connect failed: {stats}")

    def _connect_superspecial(self, H1: Mat, t1: Level, H2: Mat, t2: Level,
                              tries: int = 60) -> Connection:
        r"""
        Return :meth:`connect` for `t_1, t_2 \in \mathbb{P}^1(\GF{q})`.

        Both sides are reduced independently by :meth:`_side1`, since the
        level imposes no condition on side 2's first column. The gluing
        matrix needs `cv_1 + b = v_2` with `v_i \in \GF{q}` and `N(c)` fixed
        by the exponents, so `c` is a random element of that norm and `b =
        v_2 - cv_1`; normal forms with `v_i = \infty` are skipped.

        INPUT:

        - ``tries`` -- (default: `60`) side-2 candidates per side-1
          candidate

        This is used by :meth:`connect`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H1, H2 = M.random_hermitian(), M.random_hermitian()
            sage: γ, e, _ = K._connect_superspecial(H1, Infinity, H2, M.F2(1))
            sage: M.check(γ, e, H1, Infinity, H2, M.F2(1))
            (True, True, True)
        """
        p, ell = self.p, self.ell
        Fp = GF(p)
        stats = {}
        sides2 = self._side1(H2)
        for u1, g1, s1, e11, e21 in self._side1(H1):
            σ1, v1 = self.level_data(u1, g1, t1)
            if v1 is Infinity:
                continue
            for _ in range(tries):
                try:
                    u2, g2, s2, e12, e22 = next(sides2)
                except StopIteration:
                    sides2 = self._side1(H2)
                    break
                σ2, v2 = self.level_data(u2, g2, t2)
                if v2 is Infinity:
                    continue
                Nc = Fp(ell) ** (e12 - e11 - 2 * (e22 - e21))
                c = self._element_of_norm(Nc)
                result = self._glue(u1, g1, σ1, v1, e11, e21,
                                    u2, g2, σ2, v2, e12, e22, c, stats)
                if result is not None:
                    γ, e = result
                    stats.update(e=e, s1=s1, s2=s2)
                    return γ, e, stats
        raise RuntimeError(f"connect (d = 1) failed: {stats}")

    def _element_of_norm(self, n: FieldElt) -> FieldElt:
        r"""
        Return a random `c \in \GF{q}` with `N(c) = n \ne 0`.

        This is used by :meth:`_connect_superspecial`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: M.norm(K._element_of_norm(GF(6143)(5)))
            5
        """
        Fp = GF(self.p)
        while True:
            z = self.F2.random_element()
            if z == 0:
                continue
            r2 = Fp(n) / Fp(self.model.norm(z))
            if r2.is_square():
                return z * self.F2(r2.sqrt())

    def _glue(self, u1: Mat, g1: Mat, σ1: FieldElt, v1: FieldElt, e11: Int,
              e21: Int, u2: Mat, g2: Mat, σ2: FieldElt, v2: FieldElt,
              e12: Int, e22: Int, c: FieldElt, stats: dict
              ) -> tuple[Mat, Integer] | None:
        r"""
        Return `(\gamma, e)` from the reduced sides `(u_i, g_i)` with levels
        `(\sigma_i, v_i)` (see :meth:`level_data`) and the linear part `c` of
        the affine map `v_1 \mapsto v_2`, or ``None`` if this pair fails.

        With `m = e_{2,2} - e_{2,1}`, `\theta = \sigma_2/(\sigma_1 \ell^m
        c^p)` must have norm `1` and `\theta \ne -1`; then `\Delta =
        \lambda/(1 + \theta)` and `A = \ell^m c \Delta` (with `\lambda \in
        \GF{p}` fixing the norms) are the residues of `\delta_0` and
        `\alpha_0`, the second digit of `\delta_0` is fixed by `b = v_2 -
        cv_1`, and `\tau` is the gluing matrix of :mod:`klpt2.klpt2_unified`.
        ``stats`` counts the failures.

        This is used by :meth:`_connect_level` and
        :meth:`_connect_superspecial`.

        TESTS::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: u, g, s, e1, e2 = next(K._side1(H))
            sage: t = M.random_t(2)
            sage: σ, v = K.level_data(u, g, t)
            sage: γ, e = K._glue(u, g, σ, v, e1, e2, u, g, σ, v, e1, e2,
            ....:                M.F2(1), {})
            sage: M.check(γ, e, H, t, H, t)
            (True, True, True)
        """
        M, p, ell, F2 = self.model, self.p, self.ell, self.F2
        Fp = GF(p)
        lm = Fp(ell) ** (e22 - e21)
        assert M.norm(c) == lm ** -2 * Fp(ell) ** (e12 - e11), \
            "level invariant"
        θ = σ2 / (σ1 * lm * c ** p)
        if M.norm(θ) != 1 or θ == -1:
            stats['theta'] = stats.get('theta', 0) + 1
            return None
        D0 = 1 / (1 + θ)                 # D0^(p−1) = θ
        # k with N(Δ) = 𝓁^k for Δ = λ D0, λ ∈ F_p: one of two parities
        kk = self.k_min()
        for k in (kk, kk + 1):
            λ2 = Fp(ell) ** k / Fp(M.norm(D0))
            if λ2.is_square():
                break
        else:
            stats['parity'] = stats.get('parity', 0) + 1
            return None
        kα = k + e12 - e11
        Δ = D0 * F2(λ2.sqrt())
        A = F2(lm) * c * Δ
        assert A ** p * σ1 == σ2 * Δ
        if Fp(M.norm(A)) != Fp(ell) ** kα:
            stats['norm'] = stats.get('norm', 0) + 1
            return None
        b = F2(v2 - v1.parent()(c) * v1)
        r1, r2 = g1[0, 1], g2[0, 1]
        α0 = self.element_first_digit(A, kα)
        β0 = (α0 * r1 - r2 * M.lift(Δ)) / p
        assert β0 in self.O0
        # second digit of δ0 that makes ρ(τ) send v1 to v2
        ρd = (F2(ell ** e22) * Δ * b - M.rho(β0)) / σ2 ** p
        try:
            δ0 = self.element_two_digits(Δ, ρd, k)
        except RuntimeError:
            stats['two_digits'] = stats.get('two_digits', 0) + 1
            return None
        β = (α0 * r1 - r2 * δ0) / p
        τ = M.matrix(ell ** e21 * α0, β, 0, ell ** e22 * δ0)
        assert M.in_order(τ)
        assert IKO.CT(τ) * g2 * τ == ell ** (e21 + e22 + kα) * g1
        assert M.act_matrix(τ, v1) == v2
        γ = u2 * τ * KLPT2.adjugate(u1)
        assert KLPT2.reduced_norm(u2) == ell ** e12
        e = e21 + e22 + kα + 2 * e11
        γ, es = self.strip(γ, e)
        stats.update(e_unstripped=e, e21=e21, e22=e22, k=k, kα=kα,
                     e11=e11, e12=e12)
        return γ, es

    def strip(self, γ: Mat, e: Int) -> tuple[Mat, Integer]:
        r"""
        Return `(\gamma/\ell^n, e - 2n)` for the largest `n` with
        `\gamma/\ell^n \in \mathrm{M}_2(\mathcal{O}_0)`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: K.strip(4 * M.matrix(1, M.i, 0, 1), 10)
            (
            [1 i]
            [0 1], 6
            )
        """
        inverse = self.Hp(QQ(1) / self.ell)
        e = ZZ(e)
        while e >= 2 and self.model.in_order(γ * inverse):
            γ, e = γ * inverse, e - 2
        return γ, e

    # ------------------------------------------------------------------
    # Phase A: first columns
    # ------------------------------------------------------------------

    def first_columns(self, H: Mat, bound: Int | None = None,
                      count: int = 20000) -> list[Column]:
        r"""
        Return short first columns `(a, c, s)` with `K((a, c)) = ps`, `s`
        prime, `s \ne 2, \ell` and `\gcd(n(a), n(c)) = 1`.

        INPUT:

        - ``H`` -- a matrix in `\mathcal{H}_p`

        - ``bound`` -- (default: `400p`) the bound on `K((a, c))`

        - ``count`` -- (default: 20000) the number of vectors enumerated

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: a, c, s = K.first_columns(H)[0]
            sage: KLPT2.top_left(a, c, H) == 6143 * s, s.is_prime()
            (True, True)
        """
        p, ell = self.p, self.ell
        if bound is None:
            bound = 400 * p
        out = []
        U, Qr = self.K2._reduced_form(H)
        # s is tested before (a, c) is built: most s are not prime
        for sp, y in self.K2._short_coordinates(Qr, bound, count):
            assert sp % p == 0
            s = sp // p
            if not s.is_prime() or s in (2, ell, p):
                continue
            a, c = self.K2._column(U, y)
            if a == 0 or c == 0:
                continue
            if gcd(ZZ(a.reduced_norm()), ZZ(c.reduced_norm())) != 1:
                continue
            out.append((a, c, s))
        return out

    def size_reduce(self, h: Mat) -> tuple[Mat, Mat]:
        r"""
        Return `(U, U^* h U)` with `U = \begin{pmatrix} 1 & \alpha \\ 0 & 1
        \end{pmatrix}` reducing `h_{12}` modulo `h_{11}\mathcal{O}_0`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: U, h = K.size_reduce(H)
            sage: IKO.CT(U) * H * U == h, U[1, 0], U[0, 0]
            (True, 0, 1)
        """
        D = self.model.scalar(h[0, 0])
        co = self.K2.coordinates(h[0, 1])
        α = self.K2.from_coordinates([-(x / D).round() for x in co])
        U = self.model.matrix(1, α, 0, 1)
        return U, IKO.CT(U) * h * U

    def _tweak(self, H: Mat, u0: Mat, s: Integer, unimodular: bool
               ) -> Side | None:
        r"""
        Return `(u, u^* H u, s)` for `u = u_0 U \begin{pmatrix} 1 & z \\ 0 &
        1 \end{pmatrix}` with `U` from :meth:`size_reduce` and a small random
        `z \in \mathcal{O}_0`, such that Phase B (:meth:`top_left_step`) can
        succeed; or ``None`` after 50 tries.

        Phase B solves `\ell^{e_2} = s\,n(a') + Q\,n(z')` with `Q = h_{22}
        n(h_{12})`. For `\ell = 2` and `n(z')` odd, `n(a')` is then a sum of
        two squares only if `Q \equiv -s \pmod 4`. For ``unimodular`` sides
        (Phase B with ``small=True``) `Q` is replaced by its odd part
        `Q/p^2` and `n(j^{-1} h_{12})` must be prime to `\ell`; otherwise
        `s \nmid Q` and `\ell \nmid Q/p^2` are needed.

        This is used by :meth:`reduce_side`, :meth:`unimodular_sides` and
        :meth:`gaussian_level_sides`.
        """
        p, ell, M = self.p, self.ell, self.model
        U0, _ = self.size_reduce(IKO.CT(u0) * H * u0)
        for _ in range(50):
            z = self.K2.from_coordinates([randint(-1, 1) for _ in range(4)])
            u = u0 * U0 * M.matrix(1, z, 0, 1)
            h = IKO.CT(u) * H * u
            t, r = M.scalar(h[1, 1]), h[0, 1]
            Q = ZZ(t * ZZ(r.reduced_norm()))
            if unimodular:
                q = (Q // p ** 2).prime_to_m_part(ell)
                ok = (gcd(Q // p ** 2, s) == 1
                      and ZZ((~self.j * r).reduced_norm()) % ell != 0
                      and (ell != 2 or (q + s) % 4 == 0))
            else:
                ok = (Q % s != 0 and (Q // p ** 2) % ell != 0
                      and (ell != 2 or (Q + s) % 4 == 0))
            if ok:
                return u, h, s
        return None

    def reduce_side(self, H: Mat, cols: list[Column] | None = None,
                    e0: Int | None = None) -> Side:
        r"""
        Return a Phase A result `(u, u^* H u, s)`: a first column `(a, c, s)`
        completed to `u` with `\mathcal{N}(u) = \ell^{e_0}`
        (:meth:`KLPT2.complete_matrix`), then size-reduced.

        INPUT:

        - ``H`` -- a matrix in `\mathcal{H}_p`

        - ``cols`` -- (default: :meth:`first_columns` in random order) the
          first columns to try

        - ``e0`` -- (default: :attr:`KLPT2.e_klpt`) the exponent of the
          completion

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: u, h, s = K.reduce_side(H, e0=K.e0)
            sage: h[0, 0] == 6143 * s, KLPT2.reduced_norm(u) == 2^K.e0
            (True, True)
        """
        e0 = self.K2.e_klpt if e0 is None else e0
        if cols is None:
            cols = self.first_columns(H)
            shuffle(cols)
        for a, c, s in cols:
            try:
                u = self.K2.complete_matrix(a, c, e0)
            except (RuntimeError, ValueError):
                continue
            assert (IKO.CT(u) * H * u)[0, 0] == self.p * s
            side = self._tweak(H, u, s, unimodular=False)
            if side is not None:
                return side
        raise RuntimeError("no suitable first column")

    def gauss_reduce(self, H: Mat) -> tuple[Mat, Mat]:
        r"""
        Return `(u, u^* H u)` with `u \in \mathrm{GL}_2(\mathcal{O}_0)`
        a product of size reductions and swaps, so that `u^* H u` is
        Gauss-reduced: `|h_{12}|` is small and `h_{11} \le h_{22}`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: u, h = K.gauss_reduce(H)
            sage: KLPT2.reduced_norm(u), IKO.CT(u) * H * u == h
            (1, True)
            sage: M.scalar(h[0, 0]) <= M.scalar(h[1, 1])
            True
        """
        M = self.model
        u = M.iko.I2
        W = M.matrix(0, 1, 1, 0)
        for _ in range(100):
            U, H2 = self.size_reduce(H)
            u, H = u * U, H2
            if M.scalar(H[1, 1]) < M.scalar(H[0, 0]):
                u, H = u * W, IKO.CT(W) * H * W
            elif U == M.iko.I2:
                break
        return u, H

    def unimodular_sides(self, H: Mat, count: int = 200) -> Iterator[Side]:
        r"""
        Iterate over Phase A results `(u, h, s)` with `u \in
        \mathrm{GL}_2(\mathcal{O}_0)`, i.e. `\mathcal{N}(u) = 1`.

        The first columns are `(1, x)` and `(x, 1)` for small Gaussian `x`
        in the basis of a Gauss-reduced form (:meth:`gauss_reduce`), so that
        `s = K((1, x))/p` stays small; `s` need not be prime, since Phase B
        only inverts `Q` modulo `s`. Phase B for these sides uses
        ``small=True`` (see :meth:`_tweak`).

        INPUT:

        - ``count`` -- (default: 200) the maximal number of results

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: from itertools import islice
            sage: sides = list(islice(K.unimodular_sides(H), 3))
            sage: all(KLPT2.reduced_norm(u) == 1 and h[0, 0] == 6143 * s
            ....:     for u, h, s in sides)
            True
        """
        p, ell, M = self.p, self.ell, self.model
        g, _ = self.gauss_reduce(H)
        xs = sorted(((x1, x2) for x1 in range(-6, 7) for x2 in range(-6, 7)),
                    key=lambda v: v[0] ** 2 + v[1] ** 2)
        swaps = (M.iko.I2, M.matrix(0, 1, 1, 0))
        n = 0
        for (x1, x2), w in ((x, w) for x in xs for w in swaps):
            x = self.Hp(x1) + x2 * self.i
            u0 = g * w * M.matrix(1, 0, x, 1)
            s = ZZ(M.scalar((IKO.CT(u0) * H * u0)[0, 0]) / p)
            if s % ell == 0 or s % p == 0 or s == 1:
                continue
            side = self._tweak(H, u0, s, unimodular=True)
            if side is not None:
                yield side
                n += 1
                if n >= count:
                    return

    def side1_candidates(self, H: Mat) -> Iterator[Side]:
        r"""
        Iterate over Phase A results for side 1: first
        :meth:`unimodular_sides` (no completion), then :meth:`reduce_side`
        with a completion of norm `\ell^{e_0}`.

        Some `H` have a Gaussian sub-form `K|_{\ZZ[i]^2}` whose values all
        share a factor with `Q` or are all even; then only the second kind
        works.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: u, h, s = next(K.side1_candidates(H))
            sage: IKO.CT(u) * H * u == h
            True
        """
        yield from self.unimodular_sides(H)
        cols = self.first_columns(H)
        shuffle(cols)
        for col in cols:
            try:
                yield self.reduce_side(H, cols=[col], e0=self.e0)
            except RuntimeError:
                continue

    # ------------------------------------------------------------------
    # Phase B
    # ------------------------------------------------------------------

    def _Q(self, h: Mat, small: bool) -> Integer:
        r"""
        Return `Q = h_{22} n(h_{12})`, or `Q/p^2` for the ``small`` variant
        of :meth:`top_left_step`.

        This is used by :meth:`e2_needed` and :meth:`top_left_step`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: K._Q(H, False) == 6143^2 * K._Q(H, True)
            True
        """
        t, r = self.model.scalar(h[1, 1]), h[0, 1]
        Q = ZZ(t * ZZ(r.reduced_norm()))
        return Q // self.p ** 2 if small else Q

    def e2_needed(self, h: Mat, s: Int, small: bool = False) -> Integer:
        r"""
        Return the exponent `e_2` used by :meth:`top_left_step`: the least
        with `\ell^{e_2} > |Q| s 2^{\text{conic\_bits} + 4}`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: u, h, s = K.reduce_side(M.random_hermitian(), e0=K.e0)
            sage: K.e2_needed(h, s) > K.e2_needed(h, s, small=True)
            True
        """
        Q = abs(self._Q(h, small))
        return ZZ(Q * s * 2 ** (self.conic_bits + 4)).exact_log(self.ell) + 1

    def top_left_step(self, h: Mat, s: Int, e2: Int,
                      e0: Int | tuple | list | None = None,
                      small: bool = False) -> tuple[Mat, Mat]:
        r"""
        Return Phase B `(u', u'^* h u')` with top left entry `p\ell^{e_2}`
        and `\mathcal{N}(u') = \ell^{e_0}`.

        With `h = \begin{pmatrix} ps & r \\ \bar r & t \end{pmatrix}`, the
        first column `(a', c') = (a', \bar r j z)` has `K((a', c')) = p(s
        n(a') + Q n(z))`, so `\ell^{e_2} = s\,n(a') + Q\,n(z)` is needed
        (Theorem 3.12 of [CDKLPT2025]_, adapted). We take `n(z) = R_0 + sm`
        for small `m`, where `R_0 \equiv \ell^{e_2}/Q \pmod s`, and write
        `n(z)` and `n(a')` as sums of two squares.

        With ``small=True``, `c' = \overline{r'} z` where `r = jr'`; then `Q`
        drops to `Q/p^2`, but `\rho(c') \ne 0`, so the level of the result
        is not predicted by :meth:`predicted_level_factor`. This is used on
        side 1, whose level is computed rather than matched.

        INPUT:

        - ``h``, ``s`` -- a Phase A result

        - ``e2`` -- the exponent, see :meth:`e2_needed`

        - ``e0`` -- (default: :attr:`e0`) the exponent of the completion,
          or a sequence of exponents to try in turn

        - ``small`` -- (default: ``False``) see above

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: u, h, s = K.reduce_side(M.random_hermitian(), e0=K.e0)
            sage: e2 = K.e2_needed(h, s)
            sage: V, g = K.top_left_step(h, s, e2)
            sage: g[0, 0] == 6143 * 2^e2, KLPT2.reduced_norm(V) == 2^K.e0
            (True, True)
        """
        if e0 is None:
            e0s = [self.e0]
        elif isinstance(e0, (tuple, list)):
            e0s = list(e0)
        else:
            e0s = [e0]
        p, ell = self.p, self.ell
        r = h[0, 1]
        Q = self._Q(h, small)
        R0 = ZZ(Integers(s)(ell ** e2) / Integers(s)(Q))
        target = ell ** e2
        cz = (~self.j * r).conjugate() if small else r.conjugate() * self.j
        for m in range(2 ** self.conic_bits):
            nz = R0 + s * m
            if nz % 2 == 0 or Q * nz >= target:
                continue
            zz = _two_squares(nz)
            if zz is None:
                continue
            rest = target - Q * nz
            assert rest % s == 0
            xy = _two_squares(rest // s)
            if xy is None:
                continue
            a2 = self.Hp(xy[0]) + xy[1] * self.i
            c2 = cz * (self.Hp(zz[0]) + zz[1] * self.i)
            if gcd(ZZ(a2.reduced_norm()), ZZ(c2.reduced_norm())) != 1:
                continue
            for e in e0s:
                try:
                    u2 = self.K2.complete_matrix(a2, c2, e)
                except (RuntimeError, ValueError):
                    continue
                h2 = IKO.CT(u2) * h * u2
                assert h2[0, 0] == p * target
                return u2, h2
        raise RuntimeError("top-left step failed")

    # ------------------------------------------------------------------
    # Levels of normal forms
    # ------------------------------------------------------------------

    def level_data(self, u: Mat, h: Mat, t: Level) -> tuple[FieldElt, Level]:
        r"""
        Return `(\sigma, v)` for a normal form `h = u^* H u` of a vertex `(H,
        t)`: `\sigma = \rho(j^{-1} h_{12})` and the level `v = \rho(u)^{-1}
        \cdot t` of `(h, v)`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H, t = M.random_vertex(2)
            sage: u, h, s = K.reduce_side(H, e0=K.e0)
            sage: σ, v = K.level_data(u, h, t)
            sage: M.act_matrix(u, v) == t
            True
        """
        M = self.model
        v = M.act(M.rho_matrix(u).inverse(), t)
        return M.rho(~self.j * h[0, 1]), v

    def predicted_level_factor(self, a: Quaternion, c: Quaternion, s: Int,
                               t: FieldElt) -> FieldElt:
        r"""
        Return `s^2 \delta(t)^{p+1}/N_{q^2/p}(\rho(a) - \rho(c) t)`.

        For a side whose Phase A first column is `(a, c)` with `K((a, c)) =
        ps` and whose Phase B uses ``small=False``, `\delta(v)^{p+1}` is
        this factor times `\ell^{e_1 - 2e_2}` (the level invariant), where
        `v` is the level of :meth:`level_data`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H, t = M.random_vertex(2)
            sage: a, c, s = K.first_columns(H)[0]
            sage: u, h, s = K.reduce_side(H, cols=[(a, c, s)], e0=K.e0)
            sage: e2 = K.e2_needed(h, s)
            sage: V, g = K.top_left_step(h, s, e2)
            sage: σ, v = K.level_data(u * V, g, t)
            sage: e1 = 2 * K.e0
            sage: T = K.predicted_level_factor(a, c, s, t)
            sage: M.delta(v)^6144 == T * M.F4(2)^(e1 - 2 * e2)
            True
        """
        M, p, F4 = self.model, self.p, self.F4
        L = F4(M.rho(a)) - F4(M.rho(c)) * t
        N41 = L ** ((p ** 4 - 1) // (p - 1))
        return F4(s) ** 2 / N41 * M.delta(t) ** (p + 1)

    # ------------------------------------------------------------------
    # Side 2: first columns with a prescribed level
    # ------------------------------------------------------------------

    def _residue_matrix(self) -> Matrix:
        r"""
        Return the `8 \times 8` matrix over `\GF{p}` sending the coordinates
        of `(a, c) \in \mathcal{O}_0^2` modulo `p` to the `\GF{p}`-coordinates
        of `(\rho(a), \mathrm{digit}_2(a), \rho(c), \mathrm{digit}_2(c))`.

        This is used by :meth:`level_lattice`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: K = KLPT2Unified(UnifiedModel(6143))
            sage: K._residue_matrix().is_invertible()
            True
        """
        R = self._residues
        Z = matrix(GF(self.p), 4, 4)
        return block_matrix([[R, Z], [Z, R]], subdivide=False)

    def level_lattice(self, H: Mat, X0: tuple | Matrix, κ: FieldElt
                      ) -> tuple[Matrix_integer_dense, Matrix_integer_dense]:
        r"""
        Return a basis `B` (as columns) of a lattice `\Lambda \subset
        \mathcal{O}_0^2` of index `p^4` and the Gram matrix `G` of
        :meth:`KLPT2._gram_matrix` for ``H``, such that every `(a, c) \in
        \Lambda` with `p \nmid s` has first digit `(\rho(a), \rho(c)) =
        \lambda X_0` on the line of `X_0` and `s \equiv \kappa N(\lambda)
        \pmod p`, where `K((a, c)) = ps`.

        On first digits `\lambda X_0`, the condition `s \equiv \kappa
        N(\lambda)` is a quadratic form in the residues modulo
        `\mathfrak{P}^2`; it has a `4`-dimensional totally isotropic
        subspace, whose lift is `\Lambda`. Its short vectors give `s \approx
        p`.

        This is used by :meth:`first_column_on_line`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: B, G = K.level_lattice(H, (M.F2(1), M.ω), GF(6143)(3))
            sage: B.det().abs() == 6143^4
            True
            sage: x = B * vector(ZZ, [1, 2, 0, 0, 1, 0, 0, 3])
            sage: a = K.K2.from_coordinates(x[:4])
            sage: c = K.K2.from_coordinates(x[4:])
            sage: M.rho(c) == M.ω * M.rho(a)
            True
        """
        p = self.p
        Fp = GF(p)
        G = self.K2._gram_matrix(H)                       # x G x / 2 = K
        Qp = (G / (2 * p)).change_ring(QQ)
        assert all((2 * x) in ZZ for x in Qp.list())
        Qf = matrix(Fp, 8, 8, [Fp(x) for x in Qp.list()])  # K/p mod p
        Ri = self._residue_matrix().transpose().inverse()  # residues→coords
        X1, X2 = X0

        def residue_vector(λ, d2a, d2c):
            # residues (ρ(a), digit2(a), ρ(c), digit2(c)) with ρ = λ X0
            v = []
            for z in (λ * X1, d2a, λ * X2, d2c):
                v += list(z.polynomial().padded_list(2)) if z != 0 else [0, 0]
            return vector(Fp, v)

        def polar(x, y):                                  # 2 × polar form
            return x * Qf * y + y * Qf * x
        F2, zero = self.F2, self.F2(0)
        # first digits X0 (λ = 1) and ω X0 (λ = ω), second digits free
        x1 = Ri * residue_vector(F2(1), zero, zero)
        x2 = Ri * residue_vector(self.ω, zero, zero)
        us = [Ri * residue_vector(zero, d2a, d2c)
              for d2a, d2c in ((F2(1), zero), (self.ω, zero),
                               (zero, F2(1)), (zero, self.ω))]
        # f = q − κ N(λ) in the basis (x1, x2, u1, ..., u4): f(u, u') = 0
        Bs = [x1, x2]
        Gq = matrix(Fp, 2, 2, [polar(Bs[r], Bs[s]) / 2
                               for r in range(2) for s in range(2)])
        Gq -= κ * identity_matrix(Fp, 2)                 # N(a + bω) = a²+b²
        assert all(polar(u, w) == 0 for u in us for w in us)
        Bmat = matrix(Fp, 2, 4, [polar(Bs[r], us[m])
                                 for r in range(2) for m in range(4)])
        # [a b] Bmat C [a b]^T = −[a b] Gq [a b]^T makes f vanish
        C = Bmat.solve_right(-Gq)
        V = [Bs[n] + sum((C[m, n] * us[m] for m in range(4)),
                         vector(Fp, 8)) for n in range(2)]
        V += [sum((w[m] * us[m] for m in range(4)), vector(Fp, 8))
              for w in Bmat.right_kernel().basis()]
        assert len(V) == 4
        # the lattice: lifts of V plus p Z^8
        gens = [vector(ZZ, [ZZ(c) for c in v]) for v in V]
        gens += [p * vector(ZZ, [int(m == n) for n in range(8)])
                 for m in range(8)]
        Bz = matrix(ZZ, gens).hermite_form()[:8]
        assert abs(Bz.det()) == p ** 4
        return Bz.transpose(), G

    def first_column_on_line(self, H: Mat, t: FieldElt, target: FieldElt,
                             X0: tuple | Matrix, per_lattice: int = 400
                             ) -> Iterator[Column]:
        r"""
        Iterate over first columns `(a, c, s)` with `(\rho(a), \rho(c))` on
        the line of `X_0`, `K((a, c)) = ps`, `s` prime, `\gcd(n(a), n(c)) =
        1` and :meth:`predicted_level_factor` equal to ``target``.

        The level condition fixes `\kappa^2` for `s \equiv \kappa N(\lambda)
        \pmod p`; nothing is produced if `\kappa^2` is not a square. The
        columns are short vectors of the :meth:`level_lattice` for both
        square roots `\kappa`.

        INPUT:

        - ``H``, ``t`` -- the vertex of side 2

        - ``target`` -- the required :meth:`predicted_level_factor`

        - ``X0`` -- a nonzero vector in `\GF{q}^2`

        - ``per_lattice`` -- (default: 400) vectors enumerated per lattice

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H, t = M.random_vertex(2)
            sage: a0, c0, s0 = K.first_columns(H)[0]
            sage: T = K.predicted_level_factor(a0, c0, s0, t)
            sage: X0 = (M.rho(a0), M.rho(c0))
            sage: a, c, s = next(K.first_column_on_line(H, t, T, X0))
            sage: M.rho(a) * X0[1] == M.rho(c) * X0[0]
            True
            sage: K.predicted_level_factor(a, c, s, t) == T
            True
        """
        M, p, F4 = self.model, self.p, self.F4
        Fp = GF(p)
        L0 = F4(X0[0]) - F4(X0[1]) * t
        if L0 == 0:
            return
        N41 = L0 ** ((p ** 4 - 1) // (p - 1))
        κ2 = Fp(self.F2(target * N41 / M.delta(t) ** (p + 1)))
        if not κ2.is_square():
            return
        for κ in (κ2.sqrt(), -κ2.sqrt()):
            B, G = self.level_lattice(H, X0, κ)
            GL = B.transpose() * G * B
            U = GL.LLL_gram()
            Qr = U.transpose() * GL * U
            bound = 3 * min(Qr[m, m] for m in range(8))
            _, _, vecs = pari(Qr).qfminim(bound, per_lattice, 2)
            for y in matrix(ZZ, vecs).columns():
                # K((a, c)) = y Qr y / 2 = ps: s is tested before (a, c)
                # is built, since most s are not prime
                s = ZZ(y * Qr * y / (2 * p))
                if s % p == 0 or not s.is_prime() or s in (2, self.ell):
                    continue
                x = B * (U * y)
                a = self.K2.from_coordinates(x[:4])
                c = self.K2.from_coordinates(x[4:])
                if a == 0 or c == 0:
                    continue
                if gcd(ZZ(a.reduced_norm()), ZZ(c.reduced_norm())) != 1:
                    continue
                assert self.predicted_level_factor(a, c, s, t) == target
                yield (a, c, s)

    def first_column_iso(self, H: Mat, t: FieldElt, target: FieldElt,
                         tries: int = 40, per_lattice: int = 400
                         ) -> Iterator[Column]:
        r"""
        Iterate over first columns as :meth:`first_column_on_line` does, on
        random lines `X_0` (``tries`` of them).

        This is used by :meth:`_connect_level` for `d = 2`, where the line is
        free.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H, t = M.random_vertex(2)
            sage: T = K.predicted_level_factor(*K.first_columns(H)[0], t)
            sage: a, c, s = next(K.first_column_iso(H, t, T))
            sage: K.predicted_level_factor(a, c, s, t) == T
            True
        """
        for _ in range(tries):
            X0 = (self.F2.random_element(), self.F2.random_element())
            yield from self.first_column_on_line(H, t, target, X0,
                                                 per_lattice)

    def _gauss_xgcd(self, α: tuple, γ: tuple
                    ) -> tuple[Quaternion, Quaternion] | None:
        r"""
        Return Gaussian `(\beta, \delta)` with `\alpha\delta - \gamma\beta =
        1`, or ``None`` if `(\alpha, \gamma)` is not primitive in
        `\ZZ[i]^2`; `\alpha`, `\gamma` are given as pairs of integers.

        This is used by :meth:`gaussian_level_sides`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: β, δ = K._gauss_xgcd((3, 1), (2, 5))
            sage: (3 + M.i) * δ - (2 + 5 * M.i) * β
            1
            sage: K._gauss_xgcd((2, 0), (1, 1)) is None
            True
        """
        x = QQ['I'].gen()
        G = QQ['I'].quotient(x ** 2 + 1, 'I')

        def coefficients(z):
            return z.lift().padded_list(2)

        def nearest(z):
            a, b = coefficients(z)
            return G([QQ(a).round(), QQ(b).round()])
        # extended Euclid in Z[i]: r0 = s0 α + t0 γ throughout
        r0, r1 = G(list(α)), G(list(γ))
        s0, s1 = G(1), G(0)
        t0, t1 = G(0), G(1)
        while r1 != 0:
            q = nearest(r0 / r1)
            r0, r1 = r1, r0 - q * r1
            s0, s1 = s1, s0 - q * s1
            t0, t1 = t1, t0 - q * t1
        a, b = coefficients(r0)
        if a ** 2 + b ** 2 != 1:
            return None
        # r0 is a unit: α δ − γ β = (s0 α + t0 γ)/r0 = 1
        δ, β = s0 / r0, -t0 / r0

        def to_Hp(z):
            a, b = coefficients(z)
            return self.Hp(ZZ(a)) + ZZ(b) * self.i
        return to_Hp(β), to_Hp(δ)

    def gaussian_level_sides(self, H: Mat, t: FieldElt, target: FieldElt,
                             count: int | None = None, tries: int = 60
                             ) -> Iterator[Side]:
        r"""
        Iterate over Phase A results `(u, h, s)` for side 2 with `u \in
        \mathrm{GL}_2(\mathcal{O}_0)` whose first column matches the level
        ``target`` (:meth:`predicted_level_factor`).

        With `g^* H g` Gauss-reduced and Gaussian columns `(\alpha, \gamma)`,
        `s = f(\alpha, \gamma)` for the binary Hermitian form `f = K/p` on
        `\ZZ[i]^2`. For `\gamma \equiv \mu \alpha \pmod p` the level
        condition does not depend on `\alpha`: it is one quartic equation in
        `\mu \in \GF{q}`, solved by fixing the real part of `\mu`. The
        columns are short vectors of the index-`p^2` lattice `\{\gamma
        \equiv \mu \alpha\}` of `\ZZ[i]^2`, completed in
        `\mathrm{SL}_2(\ZZ[i])` (:meth:`_gauss_xgcd`).

        INPUT:

        - ``H``, ``t`` -- the vertex of side 2

        - ``target`` -- the required level factor

        - ``count`` -- (default: :attr:`candidates`) the maximal number of
          results

        - ``tries`` -- (default: 60) the number of real parts of `\mu`

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: H, t = M.random_vertex(2)
            sage: T = K.predicted_level_factor(*K.first_columns(H)[0], t)
            sage: sides = list(K.gaussian_level_sides(H, t, T, count=2))
            sage: all(KLPT2.reduced_norm(u) == 1 for u, h, s in sides)
            True
        """
        count = self.candidates if count is None else count
        M, p, ell, F2, F4 = self.model, self.p, self.ell, self.F2, self.F4
        Fp = GF(p)
        ω = self.ω
        g, Hr = self.gauss_reduce(H)
        ρg = M.rho_matrix(g)
        a0 = ZZ(M.scalar(Hr[0, 0]) / p)
        b0 = ZZ(M.scalar(Hr[1, 1]) / p)
        hc = Hr[0, 1].coefficient_tuple()
        # Gaussian part h1 + h2 i of H12/p (half-integral in general)
        h1, h2 = QQ(hc[0] / p), QQ(hc[1] / p)
        dt = M.delta(t) ** (p + 1)
        R = PolynomialRing(Fp, 'v')
        RF2 = PolynomialRing(F2, 'v')
        RF4 = PolynomialRing(F4, 'v')
        V = RF2.gen()

        def frobenius(P, k):
            return P.map_coefficients(lambda c: c ** (p ** k))

        def f(v):
            # f(α, γ) = a0 n(α) + 2 Re(ᾱ h γ) + b0 n(γ), h = h1 + h2 i
            hγ = (h1 * v[2] - h2 * v[3], h1 * v[3] + h2 * v[2])
            return (a0 * (v[0] ** 2 + v[1] ** 2) + 2 * (v[0] * hγ[0]
                                                        + v[1] * hγ[1])
                    + b0 * (v[2] ** 2 + v[3] ** 2))
        found = []
        lattices = 0
        for _ in range(tries):
            if lattices >= self.gauss_lattices:
                break
            # μ = uu + v ω with uu fixed: f(1, μ) and N41(L(μ)) in v
            uu = Fp.random_element()
            μ, μc = RF2(uu) + V * ω, RF2(uu) - V * ω
            hF, hFc = F2(h1) + F2(h2) * ω, F2(h1) - F2(h2) * ω
            fpol = a0 + hF * μ + hFc * μc + b0 * μ * μc
            # the column through g is ρ(g)(1, μ)
            x = RF4(ρg[0, 0]) + RF4(ρg[0, 1]) * RF4(μ)
            y = RF4(ρg[1, 0]) + RF4(ρg[1, 1]) * RF4(μ)
            Lp = x - y * t
            N41 = Lp * frobenius(Lp, 1) * frobenius(Lp, 2) * frobenius(Lp, 3)
            F = RF4(fpol) ** 2 - (target / dt) * N41
            try:
                Fq = R([Fp(F2(c)) for c in F.list()])
            except (TypeError, ValueError):
                raise ValueError("level equation not over F_p")
            for vv, _ in Fq.roots():
                μ0 = F2(uu) + F2(vv) * ω
                m1, m2 = [ZZ(c) for c in μ0.polynomial().padded_list(2)]
                # {(α, γ) : γ ≡ μ0 α mod p} in coordinates (α1, α2, γ1, γ2)
                Bm = matrix(ZZ, [[1, 0, m1, m2], [0, 1, -m2, m1],
                                 [0, 0, p, 0], [0, 0, 0, p]])
                E = [vector(ZZ, r) for r in Bm.rows()]
                G = matrix(ZZ, 4, 4)
                for r in range(4):
                    G[r, r] = 2 * f(E[r])
                    for c in range(r):
                        G[r, c] = G[c, r] = f(E[r] + E[c]) - f(E[r]) - f(E[c])
                U = G.LLL_gram()
                Gr = U.transpose() * G * U
                bound = 6 * min(Gr[m, m] for m in range(4))
                _, _, vecs = pari(Gr).qfminim(bound, 300, 2)
                lattices += 1
                for yv in matrix(ZZ, vecs).columns():
                    xv = (U * yv) * Bm
                    s = ZZ(f(xv))
                    if s % ell == 0 or s % p == 0 or s <= 1:
                        continue
                    found.append((s, xv))
        found.sort(key=lambda c: c[0])
        n = 0
        for s, xv in found:
            βδ = self._gauss_xgcd((xv[0], xv[1]), (xv[2], xv[3]))
            if βδ is None:
                continue
            α = self.Hp(xv[0]) + xv[1] * self.i
            γ = self.Hp(xv[2]) + xv[3] * self.i
            u0 = g * M.matrix(α, βδ[0], γ, βδ[1])
            assert KLPT2.reduced_norm(u0) == 1
            assert self.predicted_level_factor(u0[0, 0], u0[1, 0], s,
                                               t) == target
            side = self._tweak(H, u0, s, unimodular=True)
            if side is not None:
                yield side
                n += 1
                if n >= count:
                    return

    # ------------------------------------------------------------------
    # Elements of O0 with prescribed residues
    # ------------------------------------------------------------------

    def _random_in_class(self, x: Int, y: Int, mod: Int, bound2: Int
                         ) -> tuple[Integer, Integer]:
        r"""
        Return a random `(x', y') \equiv (x, y) \pmod{\text{mod}}` with
        `x'^2 + y'^2 <` ``bound2``.

        This is used by :meth:`element_first_digit`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: K = KLPT2Unified(UnifiedModel(6143))
            sage: x, y = K._random_in_class(3, 4, 7, 10^6)
            sage: (x - 3) % 7, (y - 4) % 7, x^2 + y^2 < 10^6
            (0, 0, True)
        """
        r = ZZ(bound2).isqrt() // (2 * mod)
        while True:
            xx = x % mod + mod * randint(-r, r)
            yy = y % mod + mod * randint(-r, r)
            if xx * xx + yy * yy < bound2:
                return ZZ(xx), ZZ(yy)

    def element_first_digit(self, X: FieldElt, k: Int, tries: int = 5000
                            ) -> Quaternion:
        r"""
        Return `g \in \mathcal{O}_0` with `\rho(g) = X` and `n(g) = \ell^k`
        (the second digit is arbitrary).

        This needs `N(X) \equiv \ell^k \pmod p` and `\ell^k \gtrsim p^2`:
        `g = x + yi + (z + wi)j` with `(x, y) \equiv X \pmod p` random and
        `(\ell^k - x^2 - y^2)/p = z^2 + w^2`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: X = M.ω * M.F2(GF(6143)(2^41).sqrt())
            sage: g = K.element_first_digit(X, 41)
            sage: M.rho(g) == X, g.reduced_norm() == 2^41
            (True, True)
        """
        p, ell, i, j = self.p, self.ell, self.i, self.j
        N = ell ** k
        x0, y0 = [ZZ(c) for c in X.polynomial().padded_list(2)]
        assert (x0 ** 2 + y0 ** 2 - N) % p == 0
        for _ in range(tries):
            xx, yy = self._random_in_class(x0, y0, p, N)
            m = N - xx * xx - yy * yy
            if m <= 0:
                continue
            zw = _two_squares(m // p)
            if zw is None:
                continue
            g = self.Hp(xx) + yy * i + (self.Hp(zw[0]) + zw[1] * i) * j
            assert g.reduced_norm() == N and self.model.rho(g) == X
            return g
        raise RuntimeError("element_first_digit failed")

    def _small_mod_p2(self, X: FieldElt, N: Int
                      ) -> tuple[Integer, Integer, Matrix_integer_dense]:
        r"""
        Return `(x, y, L)` with `x + y\omega \equiv X \pmod p`, `x^2 + y^2
        \equiv N \pmod{p^2}` and `|x|, |y| \approx p^{1.5}` (a
        `2`-dimensional CVP), and the reduced basis `L` of the lattice of
        `(u, v)` with `x u + y v \equiv 0 \pmod p`.

        This is used by :meth:`element_zero_digit`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: X = M.F2(GF(6143)(2^60).sqrt())
            sage: x, y, L = K._small_mod_p2(X, 2^60)
            sage: (x^2 + y^2 - 2^60) % 6143^2, M.F2(x) + M.F2(y) * M.ω == X
            (0, True)
        """
        p = self.p
        Fp = GF(p)
        x0, y0 = [ZZ(c) for c in X.polynomial().padded_list(2)]
        # x = x0 + p u, y = y0 + p v: 2(x0 u + y0 v) ≡ (N − x0² − y0²)/p
        rhs = Fp((N - x0 * x0 - y0 * y0) // p) / 2
        if Fp(x0) != 0:
            u0, v0 = ZZ(rhs / Fp(x0)), ZZ(0)
            sol = (ZZ(-Fp(y0) / Fp(x0)), 1)
        else:
            u0, v0 = ZZ(0), ZZ(rhs / Fp(y0))
            sol = (1, ZZ(-Fp(x0) / Fp(y0)))
        L = matrix(ZZ, [[sol[0], sol[1]], [p, 0], [0, p]]).LLL()
        L = matrix(ZZ, [r for r in L.rows() if r != 0][:2])
        # CVP: (u, v) close to −(x0, y0)/p
        target = vector(QQ, [-QQ(x0) / p - u0, -QQ(y0) / p - v0])
        co = L.transpose().solve_right(target)
        w = vector(ZZ, [c.round() for c in co]) * L
        u, v = u0 + w[0], v0 + w[1]
        x, y = x0 + p * u, y0 + p * v
        assert (x * x + y * y - N) % (p * p) == 0
        return x, y, L

    def element_zero_digit(self, X: FieldElt, k: Int, tries: int = 4000
                           ) -> Quaternion:
        r"""
        Return `g \in \mathcal{O}_0` with `\rho(g) = X`,
        `\mathrm{digit}_2(g) = 0` and `n(g) = \ell^k`, for `\ell^k \gtrsim
        p^5` (see :meth:`zero_digit_exponent`).

        Write `g = a + p(z + wi)j` with `a \equiv X \pmod p`, `N(a) \equiv
        \ell^k \pmod{p^3}` and `(\ell^k - N(a))/p^3 = z^2 + w^2`. The
        conditions modulo `p^2` are linear on a short `2`-dimensional
        lattice (:meth:`_small_mod_p2`); the last one is a conic modulo `p`
        in coordinates of that lattice. The search fails for `X \in \GF{p}`
        (then the lattice degenerates); the callers retry with other
        residues.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: k = K.zero_digit_exponent()
            sage: X = M.F2(1 + M.ω)
            sage: X *= M.F2((GF(6143)(2)^k / M.norm(X)).sqrt())
            sage: g = K.element_zero_digit(X, k)
            sage: M.rho(g) == X, M.digit2(g), g.reduced_norm() == 2^k
            (True, 0, True)
        """
        p, ell, i, j = self.p, self.ell, self.i, self.j
        Fp = GF(p)
        N = ell ** k
        x1, y1, L = self._small_mod_p2(X, N)
        G1, G2 = [vector(ZZ, g) for g in L.rows()]   # directions ~ √p
        # a = (x1, y1) + p (s G1 + r G2): N(a) ≡ N mod p³ is
        # 2<a1, d>/p + N(d) ≡ (N − N(a1))/p² (mod p), d = s G1 + r G2
        a1 = vector(ZZ, [x1, y1])
        assert all((a1 * g) % p == 0 for g in (G1, G2))
        l1, l2 = [ZZ(a1 * g) // p for g in (G1, G2)]
        m2 = Fp((N - a1 * a1) // p ** 2)
        A_, B_, C_ = Fp(G1 * G1), Fp(G1 * G2), Fp(G2 * G2)
        # The candidates for a given s are always the same, so an s which
        # failed once is skipped (the random draws stay the same).
        failed = set()
        for _ in range(tries):
            s = ZZ(randint(-3, 3))
            if s in failed:
                continue
            failed.add(s)
            # C r² + 2(B s + l2) r + (A s² + 2 l1 s − m2) = 0 mod p
            qa, qb, qc = C_, 2 * (B_ * s + l2), A_ * s * s + 2 * l1 * s - m2
            if qa == 0:
                continue
            disc = qb * qb - 4 * qa * qc
            if not disc.is_square():
                continue
            r0 = ZZ((-qb + disc.sqrt()) / (2 * qa))
            for r in (r0 - p, r0):
                a = a1 + p * (s * G1 + r * G2)
                m = N - a * a
                if m <= 0 or m % p ** 3:
                    continue
                uv = _two_squares(m // p ** 3)
                if uv is None:
                    continue
                g = (self.Hp(a[0]) + a[1] * i
                     + p * (self.Hp(uv[0]) + uv[1] * i) * j)
                assert g.reduced_norm() == N and self.model.rho(g) == X
                assert self.model.digit2(g) == 0
                return g
        raise RuntimeError("element_zero_digit failed")

    def zero_digit_exponent(self) -> Integer:
        r"""
        Return an exponent `k` with `\ell^k` comfortably above the norms
        `\approx p^5` needed by :meth:`element_zero_digit`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: KLPT2Unified(UnifiedModel(6143)).zero_digit_exponent()
            85
        """
        return ZZ(self.p ** 5 * 2 ** (2 * self.margin + 6)).exact_log(
            self.ell) + 1

    def mid_exponent(self) -> Integer:
        r"""
        Return the exponent of the middle factor `g_1` of
        :meth:`element_two_digits` (`\ell^k \gtrsim p^3`).

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: KLPT2Unified(UnifiedModel(6143)).mid_exponent()
            54
        """
        return ZZ(self.p ** 3 * 2 ** (2 * self.margin)).exact_log(
            self.ell) + 1

    def k_min(self) -> Integer:
        r"""
        Return the least exponent accepted by :meth:`element_two_digits`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: K = KLPT2Unified(UnifiedModel(6143))
            sage: K.k_min() - K.mid_exponent() - 2 * K.zero_digit_exponent()
            2
        """
        return self.mid_exponent() + 2 * (self.zero_digit_exponent() + 1)

    def element_two_digits(self, X: FieldElt, Y: FieldElt, k: Int,
                           tries: int = 200) -> Quaternion:
        r"""
        Return `q \in \mathcal{O}_0` with `\rho(q) = X`, `\mathrm{digit}_2(q)
        = Y` and `n(q) = \ell^k`, for `X \ne 0`, `N(X) \equiv \ell^k \pmod
        p` and `k \ge` :meth:`k_min`.

        The element is a product `q = g_3 g_1 g_2`. The middle factor `g_1 =
        a + (z + wi)j` has `n(g_1) = \ell^{k_1}` and `N(\mathrm{digit}_2(g_1))
        = z^2 + w^2 \equiv R \pmod p`, where `R` is chosen so that the outer
        factors `g_2, g_3` from :meth:`element_zero_digit` (second digit
        `0`) can fix both digits of the product: with `x_i = \rho(g_i)` and
        `y_1 = \mathrm{digit}_2(g_1)`, `\mathrm{digit}_2(q) = x_3 y_1
        x_2^p`, so `x_3^{p-1} = \theta_3 = Y x_1/(y_1 X)` up to the norm.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: M = UnifiedModel(6143); K = KLPT2Unified(M)
            sage: k = K.k_min() + 1
            sage: X = M.F2(1 + M.ω)
            sage: X *= M.F2((GF(6143)(2)^k / M.norm(X)).sqrt())
            sage: set_random_seed(1)
            sage: q = K.element_two_digits(X, M.F2(5), k)
            sage: M.rho(q) == X, M.digit2(q), q.reduced_norm() == 2^k
            (True, 5, True)
        """
        p, ell, i, j, F2 = self.p, self.ell, self.i, self.j, self.F2
        M = self.model
        Fp = GF(p)
        k1 = self.mid_exponent()
        k3b = self.zero_digit_exponent()
        N1 = ell ** k1
        for _ in range(tries):
            # g1 with N(y1) = z² + w² ≡ R, R = N(Y) N(x1)/N(X), N(x1) ≡ 𝓁^k1
            R = Fp(M.norm(Y)) * Fp(ell) ** k1 / Fp(M.norm(X))
            z = Fp.random_element()
            if not (R - z * z).is_square():
                continue
            z, w = ZZ(z), ZZ((R - z * z).sqrt())
            m = N1 - p * (z * z + w * w)
            if m <= 0:
                continue
            xy = _two_squares(m)
            if xy is None:
                continue
            g1 = self.Hp(xy[0]) + xy[1] * i + (self.Hp(z) + w * i) * j
            assert g1.reduced_norm() == N1
            x1, y1 = M.rho(g1), M.digit2(g1)
            if x1 == 0:
                continue
            θ3 = Y * x1 / (y1 * X)
            if θ3 == -1 or M.norm(θ3) != 1:
                continue
            x30 = 1 / (1 + θ3)               # x30^(p−1) = θ3
            for k3 in (k3b, k3b + 1):
                λ2 = Fp(ell) ** k3 / Fp(M.norm(x30))
                if λ2.is_square():
                    break
            else:
                continue
            x3 = x30 * F2(λ2.sqrt())
            x2 = X / (x3 * x1)
            k2 = k - k1 - k3
            if k2 < k3b:
                raise ValueError("k too small")
            if Fp(M.norm(x2)) != Fp(ell) ** k2:
                continue
            try:
                g3 = self.element_zero_digit(x3, k3)
                g2 = self.element_zero_digit(x2, k2)
            except RuntimeError:
                continue
            q = g3 * g1 * g2
            assert q.reduced_norm() == ell ** k
            assert M.rho(q) == X and M.digit2(q) == Y
            return q
        raise RuntimeError("element_two_digits failed")
