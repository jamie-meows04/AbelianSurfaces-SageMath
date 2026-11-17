r"""
Collisions in the supersingular `(2,2)`-graphs with an `\alpha_p`-level

This is the matrix-level analogue of [CDKLPT2025]_, Algorithm 7, for the
unified matrix model (:class:`~klpt2.unified_model.UnifiedModel`), and in
particular for the graph of LeGrow--Ti--Zobernig [LTZ2022]_ from its start
vertex `y^2 = x^5 - 1`:

1. `\gamma = \mathrm{KLPT}^2((H_0, t_0), (H_0, t_0))`
   (:meth:`~klpt2.klpt2_unified.KLPT2Unified.connect`), an endomorphism of
   the start vertex, with `2`-adic kernel shape `\ZZ/2^{B+C} \times \ZZ/2^B
   \times \ZZ/2^C`;

2. a greedy factorisation `\gamma = \gamma' \gamma_1` with `\gamma_1` a good
   chain of `C` `(2,2)`-steps and `\gamma'` with kernel `(\ZZ/2^B)^2`; then
   `\gamma_1` and the dual of `\gamma'` are two good chains `V_0 \to W`.

Only linear algebra modulo `2` is used: the kernels of `(2,2)`-steps come
from the `35` matrices of :attr:`~klpt2.iko.IKO.matrices22`, "good" means
`\dim \ker(\Gamma \bmod 2) = 2` for the composite `\Gamma`, and a step is
polarised iff its codomain matrix lies in `\mathcal{H}_p`. Levels are moved
by `\rho(\kappa) \cdot t`, so the same code works for levels of any degree.

Usage from the command line::

    sage g2cgl/ltz_collision.py p [seed] [d]

- ``p``: a prime `p \equiv 3 \pmod 4`, with `p \equiv 2, 3 \pmod 5` for
  `d = 2`; e.g. 23, 2147483867 or 2305843009213693967

- ``seed``: the random seed (default: 1)

- ``d``: the degree of the level (default: 2, the LTZ start vertex; for
  `d = 1` the start vertex is `(H_0, \infty)` and for `d \ge 3` it is `(H_0,
  t_0)` with a random `t_0` of degree `d`)

EXAMPLES::

    sage: from klpt2.unified_model import UnifiedModel
    sage: from klpt2.klpt2_unified import KLPT2Unified
    sage: from g2cgl.ltz_collision import LTZCollision
    sage: col = LTZCollision(KLPT2Unified(UnifiedModel(23)))
    sage: H0, t0 = col.start_vertex(2)
    sage: attempt, e, c1, c2, (C, B) = col.find_collision(H0, t0)
    sage: end1, end2 = col.check_chain(c1, H0, t0), col.check_chain(c2, H0, t0)
    sage: end1 is not None and end1 == end2, len(c1) + len(c2) == e
    (True, True)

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

import sys
import time
from collections.abc import Callable
from typing import TypeAlias

import sage.all  # noqa: F401 -- initialises Sage when run as a script
from sage.matrix.constructor import matrix
from sage.matrix.special import identity_matrix
from sage.misc.randstate import set_random_seed
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.structure.element import Matrix

from abelian_surface.abelian_surface import Int, Mat
from klpt2.iko import IKO
from klpt2.klpt2_unified import KLPT2Unified
from klpt2.shape import shape, two_adic_rep
from klpt2.start_vertex import fixed_point, ltz_start_vertex
from klpt2.unified_model import Level, UnifiedModel

#: a vertex `(H, t)` of the unified model
Vertex: TypeAlias = tuple[Mat, Level]
#: the output `(\text{attempt}, e, \text{chain}_1, \text{chain}_2, (C, B))`
#: of :meth:`LTZCollision.find_collision`
Collision: TypeAlias = tuple[int, Integer, list[Mat], list[Mat],
                             tuple[Integer, Integer]]


class LTZCollision:
    r"""
    Collisions from an endomorphism given by `\mathrm{KLPT}^2`.

    INPUT:

    - ``K`` -- a :class:`~klpt2.klpt2_unified.KLPT2Unified` for `\ell = 2`

    EXAMPLES::

        sage: from klpt2.unified_model import UnifiedModel
        sage: from klpt2.klpt2_unified import KLPT2Unified
        sage: from g2cgl.ltz_collision import LTZCollision
        sage: col = LTZCollision(KLPT2Unified(UnifiedModel(23)))
        sage: col.kerdim(col.mod2(2 * col.iko.I2))
        4
    """

    K: KLPT2Unified
    model: UnifiedModel
    iko: IKO
    kernel_bases: list[tuple[Mat, Mat]]

    def __init__(self, K: KLPT2Unified):
        r"""
        Initialise ``self``.

        See :class:`LTZCollision` for the input.

        TESTS::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: from g2cgl.ltz_collision import LTZCollision
            sage: LTZCollision(KLPT2Unified(UnifiedModel(23), ell=3))
            Traceback (most recent call last):
            ...
            ValueError: 𝓁 must be 2
        """
        if K.ell != 2:
            raise ValueError("𝓁 must be 2")
        self.K = K
        self.model = K.model
        self.iko = K.model.iko
        self.kernel_bases = self.iko._kernel_bases22
        # the domain of the last step, checked in advance()
        self._H_prev: Mat | None = None

    def mod2(self, γ: Mat) -> Matrix:
        r"""
        Return the action of ``γ`` on `\mathcal{A}_0[2]` as a `4 \times 4`
        matrix over `\GF{2}`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: from g2cgl.ltz_collision import LTZCollision
            sage: col = LTZCollision(KLPT2Unified(UnifiedModel(23)))
            sage: col.mod2(col.iko.I2) == 1
            True
        """
        return self.iko._action_matrix(γ).change_ring(GF(2))

    @staticmethod
    def kerdim(M2: Matrix) -> int:
        r"""
        Return the dimension of the kernel of the `4 \times 4` matrix ``M2``.

        EXAMPLES::

            sage: from g2cgl.ltz_collision import LTZCollision
            sage: LTZCollision.kerdim(matrix(GF(2), 4, 4, 1))
            0
        """
        return 4 - M2.rank()

    def steps_from(self, γ: Mat, H: Mat, MΓ: Matrix
                   ) -> list[tuple[Mat, Mat, Matrix]]:
        r"""
        Return the valid `(2,2)`-steps `\kappa` dividing ``γ`` from a vertex
        with matrix ``H``, as triples `(\kappa, H_2, M\Gamma_2)`.

        A step is valid if it is polarised (its codomain `H_2` lies in
        `\mathcal{H}_p`) and keeps the composite good; ``MΓ`` is the action
        modulo `2` of the composite so far, and `M\Gamma_2` the new one.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: from g2cgl.ltz_collision import LTZCollision
            sage: col = LTZCollision(KLPT2Unified(UnifiedModel(23)))
            sage: H = col.model.random_hermitian()
            sage: I4 = matrix(GF(2), 4, 4, 1)
            sage: len(col.steps_from(2 * col.iko.I2, H, I4))
            15
        """
        M = self.mod2(γ)
        out = []
        for Bk, κ in self.kernel_bases:
            if M * Bk:
                continue
            H2 = IKO.codomain(κ, H)
            if not self.model.is_vertex_matrix(H2):
                continue
            MΓ2 = self.mod2(κ) * MΓ
            if self.kerdim(MΓ2) != 2:
                continue
            out.append((κ, H2, MΓ2))
        return out

    def advance(self, κ: Mat, H2: Mat, t: Level) -> tuple[Mat, Mat, Level]:
        r"""
        Return `(\kappa', H', t')` with `\kappa' = u^{-1}\kappa` for the
        Gauss reduction `H' = u^* H_2 u` of the codomain and `t' =
        \rho(\kappa') \cdot t`.

        This is used by :meth:`greedy`.
        """
        u, Hr = self.K.gauss_reduce(H2)
        κr = IKO.inverse(u) * κ
        tr = self.model.act_matrix(κr, t)
        assert self._H_prev is None or IKO.codomain(κr, self._H_prev) == Hr
        return κr, Hr, tr

    def greedy(self, γ: Mat, H: Mat, t: Level, m: Int,
               first_choice: int = 0
               ) -> tuple[list[Mat], list[Vertex], Mat] | None:
        r"""
        Return `(\text{chain}, \text{vertices}, \gamma')`: ``m`` good
        `(2,2)`-steps peeled off ``γ`` from `(H, t)` and the remaining
        factor, or ``None`` if the greedy choice gets stuck.

        INPUT:

        - ``first_choice`` -- (default: 0) the index of the first step among
          the candidates of :meth:`steps_from`; later steps take the first

        This is used by :meth:`collide`.
        """
        chain, vertices = [], [(H, t)]
        MΓ = identity_matrix(GF(2), 4)
        for n in range(m):
            candidates = self.steps_from(γ, H, MΓ)
            idx = first_choice if n == 0 else 0
            if idx >= len(candidates):
                return None
            κ, H2, _ = candidates[idx]
            self._H_prev = H
            κ, H, t = self.advance(κ, H2, t)
            MΓ = self.mod2(κ) * MΓ
            chain.append(κ)
            vertices.append((H, t))
            γ = γ * IKO.inverse(κ)
        return chain, vertices, γ

    def collide(self, H0: Mat, t0: Level, γ: Mat, e: Int,
                repM: Callable[[Mat], Matrix]
                ) -> tuple[list[Mat], list[Vertex], list[Mat], list[Vertex],
                           tuple[Integer, Integer]]:
        r"""
        Return two good chains from `(H_0, t_0)` with the same endpoint,
        their vertices and `(C, B)`, from an endomorphism ``γ`` of reduced
        degree `2^e`.

        ``repM`` is a `2`-adic representation of
        `\mathrm{M}_2(\mathcal{O}_0)` (:func:`~klpt2.shape.two_adic_rep`).
        Raises ``RuntimeError`` if no greedy split is found.

        This is used by :meth:`find_collision`.
        """
        sh = sorted(shape(γ, repM, e + 10))
        C, B = sh[1], sh[2]
        assert sh[0] == 0 and sh[3] == e and B + C == e, sh
        n0 = len(self.steps_from(γ, H0, identity_matrix(GF(2), 4)))
        for fc in range(n0):
            result = self.greedy(γ, H0, t0, C, first_choice=fc)
            if result is None:
                continue
            chain1, vertices1, γc = result
            if self.kerdim(self.mod2(γc)) == 2:      # the cofactor is good
                break
        else:
            raise RuntimeError("no good split")
        # second chain: the dual of the cofactor, V0 -> W
        δ = matrix(self.model.Hp, 2, 2,
                   [2 ** B * x for x in IKO.inverse(γc).list()])
        result = self.greedy(δ, H0, t0, B)
        if result is None:
            raise RuntimeError("no good second chain")
        chain2, vertices2, rest = result
        # rest is a unit u with δ = rest · (product of chain2); absorb it
        chain2[-1] = rest * chain2[-1]
        return chain1, vertices1, chain2, vertices2, (C, B)

    def check_chain(self, chain: list[Mat], H0: Mat, t0: Level
                    ) -> Vertex | None:
        r"""
        Return the endpoint `(H, t)` of ``chain`` from `(H_0, t_0)` if every
        step is a polarised isogeny of reduced degree `2` and the composite
        stays good, else ``None``.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: from g2cgl.ltz_collision import LTZCollision
            sage: col = LTZCollision(KLPT2Unified(UnifiedModel(23)))
            sage: H, t = col.model.random_vertex(2)
            sage: κ, H2, t2 = col.model.neighbours(H, t)[0]
            sage: col.check_chain([κ], H, t) == (H2, t2)
            True
        """
        H, t = H0, t0
        MΓ = identity_matrix(GF(2), 4)
        for κ in chain:
            if IKO.degrd(κ) != 2:
                return None
            H = IKO.codomain(κ, H)
            if not self.model.is_vertex_matrix(H):
                return None
            t = self.model.act_matrix(κ, t)
            MΓ = self.mod2(κ) * MΓ
            if self.kerdim(MΓ) != 2:
                return None
        return H, t

    def start_vertex(self, d: Int = 2) -> Vertex:
        r"""
        Return a start vertex `(H_0, t_0)` with a level of degree ``d``.

        For `d = 2` this is the LTZ start vertex `y^2 = x^5 - 1` (it needs
        `p \equiv 2, 3 \pmod 5`); for `d = 1` it is `(H_0, \infty)`, and for
        `d \ge 3` it is `(H_0, t_0)` with a random `t_0`, where `H_0` is
        random.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.klpt2_unified import KLPT2Unified
            sage: from g2cgl.ltz_collision import LTZCollision
            sage: col = LTZCollision(KLPT2Unified(UnifiedModel(23)))
            sage: H0, t0 = col.start_vertex(2)
            sage: col.model.is_vertex_matrix(H0), col.model.degree(t0)
            (True, 2)
        """
        M = self.model
        if d == 2:
            O0 = [M.Hp(1), M.i, (M.i + M.j) / 2, (1 + M.k) / 2]
            H0, Z = ltz_start_vertex(M.Hp, O0)
            t0 = fixed_point(M.rho_matrix(Z), M.F4, M.p)
            return M.matrix(*H0.list()), t0
        H0 = M.random_hermitian()
        return (H0, Infinity) if d == 1 else (H0, M.random_t(d))

    def find_collision(self, H0: Mat, t0: Level, attempts: int = 10
                       ) -> Collision:
        r"""
        Return a collision from `(H_0, t_0)`: two good chains with the same
        endpoint whose first steps differ.

        Each attempt computes a new endomorphism with
        :meth:`~klpt2.klpt2_unified.KLPT2Unified.connect`, divides it by
        the largest power of `2`, and splits it with :meth:`collide`.

        OUTPUT: ``(attempt, e, chain1, chain2, (C, B))``

        See the module documentation for an example.
        """
        K = self.K
        for attempt in range(1, attempts + 1):
            γ, e, _ = K.connect(H0, t0, H0, t0)
            γ, e = K.strip(γ, e)
            _, repM = two_adic_rep(K, e + 10)
            try:
                c1, _, c2, _, (C, B) = self.collide(H0, t0, γ, e, repM)
            except RuntimeError:
                continue
            # if both chains start with the same step, the collision only
            # starts at the second vertex: retry
            if (self.mod2(c1[0]).right_kernel()
                    != self.mod2(c2[0]).right_kernel()):
                return attempt, e, c1, c2, (C, B)
        raise RuntimeError(f"no collision in {attempts} attempts")


def main(argv: list[str]) -> None:
    r"""
    Run :meth:`LTZCollision.find_collision` with the arguments ``p [seed]
    [d]`` (see the module documentation) and print a summary line.
    """
    p = ZZ(argv[1])
    seed = int(argv[2]) if len(argv) > 2 else 1
    d = int(argv[3]) if len(argv) > 3 else 2
    col = LTZCollision(KLPT2Unified(UnifiedModel(p)))
    set_random_seed(seed)
    T = time.time()
    H0, t0 = col.start_vertex(d)
    attempt, e, c1, c2, (C, B) = col.find_collision(H0, t0)
    end1 = col.check_chain(c1, H0, t0)
    end2 = col.check_chain(c2, H0, t0)
    same = end1 is not None and end1 == end2
    print("p =", p, "d =", d, "attempts", attempt, "e =", e,
          "lengths", len(c1), len(c2), "(C, B) =", (C, B),
          "chains good+polarised:", end1 is not None, end2 is not None,
          "same endpoint (H, t):", same, "first steps differ: True",
          "time %.1fs" % (time.time() - T), flush=True)


if __name__ == '__main__':
    main(sys.argv)
