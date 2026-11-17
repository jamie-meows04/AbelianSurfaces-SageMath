r"""
Attacks on genus-2 Charles--Goren--Lauter hash functions

This module implements three collision attacks:

- :class:`FlynnTiAttack`, the attack of Flynn and Ti [FT2019]_ on Takashima's
  hash function :class:`~cgl2_hash.G2CGLHash`;
- :class:`OhashiOnukiAttack`, the attack of Ohashi and Onuki [OO2025]_ on
  :class:`~cgl2_hash.CDSHash`: a Kani isogeny from `E_0 \times E_0` that
  starts with the padding of the hash and ends at a product of elliptic
  curves, when its `2`-power torsion is rational;
- :class:`KLPT2Collision`, the `\mathrm{KLPT}^2` attack of [CDKLPT2025]_,
  Section 5.4, on hash functions with good extensions such as
  :class:`~cgl2_hash.CDSHash`, when a matrix of the starting surface is
  known. It is implemented in the matrix world only: it returns two good
  chains of `(2,2)`-matrices from the start with the same codomain.

.. RUBRIC:: Why the KLPT² collision stays in the matrix world

The endomorphism found by `\mathrm{KLPT}^2` has reduced degree `2^e` with
`e` far above the exponent `a` of `2^a \| p + 1`: e.g. `e \approx 550` for
`p = 6143` (`a = 11`), and `e \approx 6500` for `p = 5 \cdot 2^{248} - 1`
(`a = 248`). Following its factors on the actual surfaces needs their kernels
in `\mathcal{A}_1[2^n]` for `n` up to `e`, which are not rational. The
conversion of [CDKLPT2025]_ (Algorithm 5, steps 7--13) refreshes the
connection with odd powersmooth matrices and needs odd-degree
`(\ell, \ell)`-isogenies, which this library does not have, so the chains
are not turned into digits of the hash.

.. RUBRIC:: The attack

Let `\varphi_1: \mathcal{A} \to \mathcal{A}_1` be a `(2,2)`-isogeny and let
`\varphi_2: \mathcal{A}_1 \to \mathcal{A}_2` be a *bad* step: its kernel `H`
meets the kernel `D_1 = \varphi_1(\mathcal{A}[2])` of the dual of `\varphi_1`
in a single non-zero point `h = \varphi_1(t)`. Then the kernel `K` of
`\varphi_2 \circ \varphi_1` is isomorphic to `\ZZ/4 \times \ZZ/2 \times
\ZZ/2`, and

.. MATH::

    K[2] = \ker \varphi_1 + \langle t \rangle

has order `8`. It contains `2K`, of order `2`, and exactly three
`(2,2)`-subgroups `K_1 = \ker\varphi_1, K_1', K_1''`, those containing `2K`.
Each of them gives a factorisation `\varphi_2' \circ \varphi_1'` of the same
`(4,2,2)`-isogeny, so the three paths end at the same surface
`\mathcal{A}_2` ([FT2019]_, Section 5). In
:class:`~cgl2_hash.G2CGLHash`, which only forbids the dual step, all three
paths are allowed (unless `K_1'` or `K_1''` is the forbidden first step), and
their digits collide.

Only `2`-torsion is needed. The kernel of `\varphi_1'` is found among the
`15` kernels of `\mathcal{A}` contained in `K[2]`. The kernel of
`\varphi_2'` contains `\varphi_1'(K[2])`, of order `2`, which lies in the
kernel of the dual of `\varphi_1'`; this leaves two candidates, and the right
one is the one whose codomain is isomorphic to `\mathcal{A}_2`.

This works from any vertex, in polynomial time, and does not need any
knowledge of endomorphism rings. It does not apply to
:class:`~cgl2_hash.CDSHash`, which forbids bad steps.

EXAMPLES::

    sage: H = G2CGLHash.takashima(419)
    sage: attack = FlynnTiAttack(H)
    sage: attack.collision()
    [(0, 1), (7, 0), (12, 1)]
    sage: ms = attack.collision()
    sage: len(ms) >= 2, len(set(ms)) == len(ms)
    (True, True)
    sage: len({H(m) for m in ms})
    1

REFERENCES:

- [OO2025]_ R. Ohashi and H. Onuki, *Collision attack on the
  Castryck--Decru--Smith hash function*. In PQCrypto 2025.
  https://ia.cr/2024/1776
- [KLPT2014]_ D. Kohel, K. Lauter, C. Petit and J.-P. Tignol, *On the
  quaternion* `\ell`*-isogeny path problem*. LMS J. Comput. Math. 17A
  (2014), 418--432.
- [CDKLPT2025]_ W. Castryck, T. Decru, P. Kutas, A. Laval, C. Petit and Y. B.
  Ti, *KLPT*`^2`*: Algebraic pathfinding in dimension two and applications*.
  https://ia.cr/2025/372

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

from collections.abc import Callable, Iterable, Iterator
from itertools import product

from sage.arith.misc import primes
from sage.matrix.constructor import matrix
from sage.misc.cachefunc import cached_method
from sage.modules.free_module import FreeModule_generic
from sage.quadratic_forms.binary_qf import BinaryQF
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.schemes.elliptic_curves.constructor import EllipticCurve
from sage.schemes.elliptic_curves.ell_finite_field import (
    EllipticCurve_finite_field)
from sage.schemes.elliptic_curves.weierstrass_morphism import (
    WeierstrassIsomorphism)
from sage.structure.element import Matrix
from sage.structure.sage_object import SageObject

from abelian_surface.abelian_surface import (
    AbelianSurface, AbelianSurfaceHom, EllipticCurvePoint, EllipticProduct,
    FieldElt, Int, KernelGens, Mat)
from klpt2.cdklpt import KLPT2
from klpt2.iko import IKO

try:
    from .cgl2_hash import CDSHash, G2CGLHash, Subgroup22
except ImportError:
    from g2cgl.cgl2_hash import CDSHash, G2CGLHash, Subgroup22

#: a sequence of digits of a message, or of coordinates of a quaternion
Digits = tuple[Integer, ...]
#: a subspace of `\GF{2}^4`, e.g. a kernel modulo `2`
Subspace = FreeModule_generic


class FlynnTiAttack(SageObject):
    r"""
    The collision attack of Flynn and Ti [FT2019]_ on
    :class:`~cgl2_hash.G2CGLHash`.

    INPUT:

    - ``H`` -- a :class:`~cgl2_hash.G2CGLHash`

    EXAMPLES::

        sage: attack = FlynnTiAttack(G2CGLHash.takashima(419)); attack
        Flynn--Ti attack on G2CGL hash over Finite Field in ω of size 419^2

    TESTS::

        sage: FlynnTiAttack(CDSHash.castryck_decru_smith(419))
        Traceback (most recent call last):
        ...
        TypeError: the Flynn--Ti attack needs a G2CGLHash
    """

    def __init__(self, H: G2CGLHash):
        r"""
        Initialise ``self``.

        See :class:`FlynnTiAttack` for the input.

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: FlynnTiAttack(H).hash() is H
            True
        """
        if not isinstance(H, G2CGLHash):
            raise TypeError("the Flynn--Ti attack needs a G2CGLHash")
        self._H: G2CGLHash = H

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: FlynnTiAttack(G2CGLHash.takashima(419))
            Flynn--Ti attack on G2CGL hash over Finite Field in ω of size 419^2
        """
        return f"Flynn--Ti attack on {self._H}"

    def hash(self) -> G2CGLHash:
        r"""
        Return the hash function attacked by ``self``.

        EXAMPLES::

            sage: FlynnTiAttack(G2CGLHash.takashima(419)).hash()
            G2CGL hash over Finite Field in ω of size 419^2
        """
        return self._H

    def bad_steps(self, φ1: AbelianSurfaceHom, D1: Subgroup22
                  ) -> list[tuple[Integer, KernelGens]]:
        r"""
        Return the bad steps after ``φ1``, with their digits.

        INPUT:

        - ``φ1`` -- a `(2,2)`-isogeny

        - ``D1`` -- the kernel of the dual of ``φ1``

        OUTPUT: a list of the `6` pairs ``(digit, K)`` of a kernel `K` of the
        codomain meeting ``D1`` in one point, and its digit

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: φ1, D1 = H.step(H.start(), H.start_dual_kernel(), 0)
            sage: bad = FlynnTiAttack(H).bad_steps(φ1, D1)
            sage: [digit for digit, _ in bad]
            [1, 5, 6, 7, 10, 12]
        """
        H = self._H
        return [(Integer(i), K)
                for i, K in enumerate(H.allowed(φ1.codomain(), D1))
                if H.intersection_order(H.subgroup(K), D1) == 1]

    def diamond(self, A: AbelianSurface, D: Subgroup22, d1: Int, d2: Int
                ) -> list[Digits]:
        r"""
        Return the digit pairs of the paths from ``A`` with the same endpoint
        as the path ``(d1, d2)``, which must have a bad second step.

        INPUT:

        - ``A`` -- a :class:`AbelianSurface`

        - ``D`` -- the kernel of the dual of the step leading to ``A``

        - ``d1``, ``d2`` -- digits of a path of length `2` from ``A`` whose
          second step is bad

        OUTPUT: a list of two or three pairs of digits, starting with ``(d1,
        d2)``: all factorisations of the `(4,2,2)`-isogeny that are allowed
        walks

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: attack = FlynnTiAttack(H)
            sage: A, D = H.start(), H.start_dual_kernel()
            sage: paths = attack.diamond(A, D, 0, 1); paths
            [(0, 1), (7, 0), (12, 1)]
            sage: len({H(list(m)) for m in paths})
            1

        TESTS::

            sage: attack.diamond(A, D, 0, 0)
            Traceback (most recent call last):
            ...
            ValueError: the second step is not bad
        """
        H = self._H
        d1, d2 = Integer(d1), Integer(d2)
        φ1, D1 = H.step(A, D, d1)
        A1 = φ1.codomain()
        K2 = H.allowed(A1, D1)[d2]
        common = [P for P in H.subgroup(K2) if P in D1]
        if len(common) != 1:
            raise ValueError("the second step is not bad")
        φ2 = A1.isogeny22(K2)
        target = H.digest(φ2.codomain())
        # K[2] = ker φ1 + <t>, where φ1(t) is the common point
        K1 = H.subgroup(φ1.kernel_gens())
        t = next(T for T in A.points_of_order_2()
                 if T not in K1 and φ1(T) == common[0])
        K_2 = set(K1) | {t + P for P in K1} | {t}
        paths = [(d1, d2)]
        for e1, Kʼ in enumerate(H.allowed(A, D)):
            Sʼ = H.subgroup(Kʼ)
            if e1 == d1 or not all(P in K_2 for P in Sʼ):
                continue
            φʼ = A.isogeny22(Kʼ)
            if isinstance(φʼ.codomain(), EllipticProduct):
                continue
            Dʼ = H.dual_kernel(φʼ)
            # the image of K[2] under φʼ: a point of the dual kernel
            hʼ = φʼ(next(P for P in K_2 if P not in Sʼ))
            for e2, K2ʼ in enumerate(H.allowed(φʼ.codomain(), Dʼ)):
                if hʼ not in H.subgroup(K2ʼ):
                    continue
                ψ = φʼ.codomain().isogeny22(K2ʼ)
                if H.digest(ψ.codomain()) == target:
                    paths.append((Integer(e1), Integer(e2)))
                    break
        return paths

    def diamonds(self, A: AbelianSurface | None = None,
                 D: Subgroup22 | None = None
                 ) -> Iterator[list[Digits]]:
        r"""
        Iterate over the diamonds from ``A``, i.e. the colliding paths of
        length `2` given by :meth:`diamond`.

        INPUT:

        - ``A``, ``D`` -- (default: the start of the hash and its dual
          kernel) the surface to start from and the kernel of the dual of the
          step leading to it

        OUTPUT: an iterator of lists of at least two pairs of digits; each
        `(4,2,2)`-isogeny is listed once

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: it = FlynnTiAttack(H).diamonds()
            sage: next(it)
            [(0, 1), (7, 0), (12, 1)]

        Here the third factorisation starts with the forbidden step::

            sage: next(it)
            [(0, 5), (1, 3)]
        """
        H = self._H
        if A is None:
            A, D = H.start(), H.start_dual_kernel()
        seen = set()
        for d1 in range(H.radix()):
            try:
                φ1, D1 = H.step(A, D, d1)
            except ValueError:
                continue
            for d2, _ in self.bad_steps(φ1, D1):
                if (d1, d2) in seen:
                    continue
                try:
                    paths = self.diamond(A, D, d1, d2)
                except ValueError:
                    continue
                seen.update(paths)
                if len(paths) > 1:
                    yield paths

    def collision(self, prefix: Iterable[Int] = ()) -> list[Digits]:
        r"""
        Return colliding messages of the hash.

        The messages are ``prefix`` followed by the two digits of a path in a
        diamond (see :meth:`diamonds`) at the end of the walk of ``prefix``.

        INPUT:

        - ``prefix`` -- (default: ``()``) a sequence of digits

        OUTPUT: a list of at least two distinct digit tuples with the same
        hash

        EXAMPLES::

            sage: H = G2CGLHash.takashima(419)
            sage: attack = FlynnTiAttack(H)
            sage: attack.collision()
            [(0, 1), (7, 0), (12, 1)]
            sage: ms = attack.collision(H.digits(2026))
            sage: ms[0][:3]
            (10, 4, 10)
            sage: len({H(list(m)) for m in ms})
            1
        """
        H = self._H
        prefix = tuple(Integer(d) for d in prefix)
        A, D = H.start(), H.start_dual_kernel()
        for digit in prefix:
            φ, D = H.step(A, D, digit)
            A = φ.codomain()
        paths = next(self.diamonds(A, D))
        return [prefix + path for path in paths]


class KLPT2Collision(SageObject):
    r"""
    The `\mathrm{KLPT}^2` collision attack on CGL hash functions with good
    extensions, such as :class:`~cgl2_hash.CDSHash`, in the matrix world
    ([CDKLPT2025]_, Section 5.4, Algorithm 7, steps 1--18).

    The start of the hash is `(\mathcal{A}_0, \lambda_1)` under the IKO
    correspondence, for a known principal polarisation `\lambda_1` (an
    untrusted set-up). :meth:`KLPT2.connecting_matrix` gives a polarised
    endomorphism `\gamma` of `(\mathcal{A}_0, \lambda_1)` of reduced degree
    `2^e`, whose kernel generically has three generators, so it is not a
    good chain. It factors as `\gamma = \gamma_2 \gamma_1`, where both
    `\gamma_1: \lambda_1 \to \lambda` and `\gamma_2: \lambda \to \lambda_1`
    are good chains; then `\gamma_1` and the dual `\tilde\gamma_2 = 2^{n_2}
    \gamma_2^{-1}` are two different good chains from `\lambda_1` with the
    same codomain `\lambda`: the algebraic version of a collision.

    `\gamma_1` is built greedily, one `(2,2)`-step at a time (Lemma 5.6),
    from the `35` matrices of :attr:`IKO.matrices22`: each step must divide
    the rest of `\gamma`, be polarised from the current polarisation, and
    meet the kernel of the dual of the previous step trivially. The first
    step is chosen among the (at most `3`) candidates in `(\ker\gamma)[2]`;
    the greedy walk stops at the first length at which the rest of `\gamma`
    is a good chain, i.e. its kernel modulo `2` has rank `2`.

    Everything is linear algebra on `\mathcal{A}_0[2]` and does not depend on
    the size of `e`. Turning the two chains into the digits of the hash
    would need their kernels on the actual surfaces, in
    `\mathcal{A}_1[2^{n}]` with `n` far above the rational `2`-power
    torsion (see the module documentation); this is not done here.

    INPUT:

    - ``iko`` -- an :class:`IKO`

    - ``λ1`` -- a principal polarisation, the start of the hash

    - ``D0`` -- (default: ``None``) a matrix whose kernel modulo `2` is the
      kernel of the dual of the step leading to the start (e.g. the last
      step of the set-up); the first step of both chains must meet it
      trivially

    EXAMPLES::

        sage: set_random_seed(0)
        sage: iko = IKO(6143)
        sage: P1, P2, Q1, Q2 = iko.A0.symplectic_torsion_basis(2^11)
        sage: γ0 = iko.isogeny_to_matrix((P1 + Q2, P2 + Q1 + 3 * Q2))
        sage: attack = KLPT2Collision.from_setup(iko, γ0); attack
        KLPT² collision attack on (A₀, λ₁) over p = 6143
        sage: c1, c2 = attack.collision()
        sage: attack.is_good_chain(c1, attack.dual_kernel())
        True
        sage: attack.is_good_chain(c2, attack.dual_kernel())
        True
        sage: attack.codomain(c1) == attack.codomain(c2)
        True
        sage: len(c1) != len(c2) or c1 != c2
        True
    """

    def __init__(self, iko: IKO, λ1: Mat, D0: Mat | None = None):
        r"""
        Initialise ``self``.

        See :class:`KLPT2Collision` for the input.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: KLPT2Collision(iko, iko.I2).polarisation() == iko.I2
            True
        """
        if not iko.is_polarisation(λ1):
            raise ValueError("λ1 must be a principal polarisation")
        self._iko: IKO = iko
        self._λ1: Mat = λ1
        self._D0: Subspace | None = (None if D0 is None
                                     else self.kernel_mod2(D0))
        self._klpt: KLPT2 = KLPT2(iko)

    @classmethod
    def from_setup(cls, iko: IKO, γ0: Mat) -> KLPT2Collision:
        r"""
        Return the attack on the hash whose start is the codomain of the
        set-up chain ``γ0`` from `(\mathcal{A}_0, I_2)`.

        The set-up is factored with :meth:`IKO.factor_matrix22`, and the dual
        of its last step gives the kernel that the first step of a walk must
        avoid, as for :class:`~cgl2_hash.CDSHash`.

        INPUT:

        - ``iko`` -- an :class:`IKO`

        - ``γ0`` -- a good chain from `I_2`, e.g. an output of
          :meth:`IKO.isogeny_to_matrix`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: P1, P2, Q1, Q2 = iko.A0.symplectic_torsion_basis(2^11)
            sage: γ0 = iko.isogeny_to_matrix((P1 + Q2, P2 + Q1 + 3 * Q2))
            sage: attack = KLPT2Collision.from_setup(iko, γ0)
            sage: attack.polarisation() == IKO.codomain(γ0, iko.I2)
            True
        """
        steps = iko.factor_matrix22(γ0)
        λ1 = IKO.codomain(γ0, iko.I2)
        return cls(iko, λ1, 2 * IKO.inverse(steps[-1]))

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: KLPT2Collision(IKO(6143), IKO(6143).I2)
            KLPT² collision attack on (A₀, λ₁) over p = 6143
        """
        return f"KLPT² collision attack on (A₀, λ₁) over p = {self._iko.p}"

    def polarisation(self) -> Mat:
        r"""
        Return the polarisation `\lambda_1` of the start.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: KLPT2Collision(iko, iko.I2).polarisation()
            [1 0]
            [0 1]
        """
        return self._λ1

    def dual_kernel(self) -> Subspace | None:
        r"""
        Return the kernel modulo `2` that the first step must avoid, or
        ``None``.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: KLPT2Collision(iko, iko.I2).dual_kernel() is None
            True
        """
        return self._D0

    def kernel_mod2(self, φ: Mat) -> Subspace:
        r"""
        Return the kernel of ``φ`` on `\mathcal{A}_0[2]`, as a subspace of
        `\GF{2}^4` in the coordinates of :meth:`IKO._coordinates`.

        INPUT:

        - ``φ`` -- matrix in `\mathrm{M}_2(\mathcal{O}_0)`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: attack.kernel_mod2(iko.matrices22[0]).dimension()
            2
            sage: attack.kernel_mod2(2 * iko.I2).dimension()
            4
        """
        M = self._iko._action_matrix(φ).change_ring(GF(2))
        return M.right_kernel()

    def codomain(self, steps: list[Mat]) -> Mat:
        r"""
        Return the codomain polarisation of the chain ``steps`` from
        `\lambda_1`.

        INPUT:

        - ``steps`` -- a list of matrices, in the order applied

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: attack.codomain([iko.matrices22[2]])
            [1 0]
            [0 1]
        """
        λ = self._λ1
        for κ in steps:
            λ = IKO.codomain(κ, λ)
        return λ

    def is_good_chain(self, steps: list[Mat], D0: Subspace | None = None
                      ) -> bool:
        r"""
        Return whether ``steps`` is a good chain: each step meets the kernel
        of the dual of the previous step (or ``D0``, for the first step)
        trivially on `\mathcal{A}_0[2]`.

        INPUT:

        - ``steps`` -- a list of matrices of reduced degree `2`, with
          entries in `\mathcal{O}_0`

        - ``D0`` -- a subspace of `\GF{2}^4` or ``None`` (default)

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: φ = iko.matrices22[2]
            sage: attack.is_good_chain([φ, φ])
            False
            sage: P1, P2, Q1, Q2 = iko.A0.symplectic_torsion_basis(2^11)
            sage: γ0 = iko.isogeny_to_matrix((P1 + Q2, P2 + Q1 + 3 * Q2))
            sage: attack.is_good_chain(iko.factor_matrix22(γ0))
            True
        """
        D = D0
        for κ in steps:
            K = self.kernel_mod2(κ)
            if D is not None and K.intersection(D).dimension():
                return False
            D = self.kernel_mod2(2 * IKO.inverse(κ))
        return True

    def endomorphism(self) -> tuple[Mat, Integer]:
        r"""
        Return a polarised endomorphism `\gamma` of `(\mathcal{A}_0,
        \lambda_1)` of reduced degree `2^e`, and `e`.

        This is :meth:`KLPT2.connecting_matrix` from `\lambda_1` to itself
        (Algorithm 7, step 1), divided by `2` as long as it factors through
        `[2]`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: set_random_seed(0)
            sage: γ, e = attack.endomorphism()
            sage: IKO.CT(γ) * γ == 2^e * iko.I2
            True
            sage: attack.kernel_mod2(γ).dimension() < 4
            True
        """
        γ, N = self._klpt.connecting_matrix(self._λ1, self._λ1)
        # remove factors of [2], which are backtracking
        while self.kernel_mod2(γ).dimension() == 4:
            γ = self._iko.matrix(*[t / 2 for t in γ.list()])
        return γ, ZZ(IKO.degrd(γ)).valuation(2)

    def split(self, γ: Mat) -> tuple[list[Mat], Mat] | None:
        r"""
        Return a factorisation `\gamma = \gamma_2 \gamma_1` into two good
        chains, as the steps of `\gamma_1` and the matrix `\gamma_2`, or
        ``None`` if there is none (see :class:`KLPT2Collision`).

        INPUT:

        - ``γ`` -- a polarised endomorphism of `(\mathcal{A}_0, \lambda_1)`
          of reduced degree a power of `2`

        OUTPUT: a pair ``(steps, γ2)``, with ``γ2 * prod(reversed(steps)) ==
        γ``

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: set_random_seed(0)
            sage: γ, e = attack.endomorphism()
            sage: steps, γ2 = attack.split(γ)
            sage: γ2 * prod(reversed(steps)) == γ
            True
            sage: len(steps) + ZZ(IKO.degrd(γ2)).valuation(2) == e
            True
            sage: attack.kernel_mod2(γ2).dimension()
            2
        """
        iko = self._iko
        M = iko._action_matrix(γ).change_ring(GF(2))
        for B, κ1 in iko._kernel_bases22:
            if not (M * B).is_zero():
                continue
            result = self._greedy(γ, κ1)
            if result is not None:
                return result
        return None

    def _greedy(self, γ: Mat, κ1: Mat) -> tuple[list[Mat], Mat] | None:
        r"""
        Return a good factorisation of ``γ`` whose first step is ``κ1``, or
        ``None``.

        This is used by :meth:`split`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: attack._greedy(iko.I2, iko.matrices22[0]) is None
            True
        """
        iko = self._iko
        λ, D, ρ, steps = self._λ1, self._D0, γ, []
        κ = κ1
        while True:
            M = iko._action_matrix(ρ).change_ring(GF(2))
            if κ is None:
                if steps and M.right_kernel().dimension() == 2:
                    return steps, ρ
                κ = self._next_step(M, λ, D)
                if κ is None:
                    return None
            else:
                B = self.kernel_mod2(κ).basis_matrix().transpose()
                if not (M * B).is_zero():
                    return None
                if not self._is_step(κ, λ, D):
                    return None
            λ, u = iko.reduce_polarisation(IKO.codomain(κ, λ))
            κ = IKO.inverse(u) * κ
            κ.set_immutable()
            steps.append(κ)
            ρ = ρ * IKO.inverse(κ)
            D = self.kernel_mod2(2 * IKO.inverse(κ))
            κ = None

    def _is_step(self, κ: Mat, λ: Mat, D: Subspace | None) -> bool:
        r"""
        Return whether ``κ`` is polarised from ``λ`` and meets ``D``
        trivially.

        This is used by :meth:`split`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: attack._is_step(iko.matrices22[0], iko.I2, None)
            False
            sage: attack._is_step(iko.matrices22[2], iko.I2, None)
            True
        """
        if not self._iko.is_polarisation(IKO.codomain(κ, λ)):
            return False
        return D is None or not self.kernel_mod2(κ).intersection(
            D).dimension()

    def _next_step(self, M: Mat, λ: Mat, D: Subspace | None) -> Mat | None:
        r"""
        Return the first matrix of :attr:`IKO.matrices22` whose kernel lies in
        the kernel of ``M``, which is polarised from ``λ`` and meets ``D``
        trivially, or ``None``.

        This is used by :meth:`split`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: M = iko._action_matrix(2 * iko.I2).change_ring(GF(2))
            sage: attack._next_step(M, iko.I2, None) is not None
            True
        """
        for B, κ in self._iko._kernel_bases22:
            if (M * B).is_zero() and self._is_step(κ, λ, D):
                return κ
        return None

    def collision(self, tries: Int = 10) -> tuple[list[Mat], list[Mat]]:
        r"""
        Return two different good chains from `\lambda_1` with the same
        codomain polarisation (Algorithm 7, steps 1--18).

        The chains are `\gamma_1` and `\tilde\gamma_2`, factored into
        `(2,2)`-steps. Both first steps meet :meth:`dual_kernel` trivially,
        so both are walks of the hash. A new endomorphism is tried if this
        fails, up to ``tries`` times.

        INPUT:

        - ``tries`` -- integer (default: ``10``)

        OUTPUT: a pair of lists of matrices of reduced degree `2`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: attack = KLPT2Collision(iko, iko.I2)
            sage: set_random_seed(1)
            sage: c1, c2 = attack.collision()
            sage: attack.codomain(c1) == attack.codomain(c2)
            True
            sage: all(attack.is_good_chain(c) for c in (c1, c2))
            True
        """
        iko = self._iko
        for _ in range(tries):
            γ, e = self.endomorphism()
            result = self.split(γ)
            if result is None:
                continue
            steps1, γ2 = result
            n2 = ZZ(IKO.degrd(γ2)).valuation(2)
            γ̃2 = 2 ** n2 * IKO.inverse(γ2)
            steps2 = iko.factor_matrix22(γ̃2, self._λ1) if n2 else []
            different = (len(steps1) != len(steps2)
                         or self.kernel_mod2(steps1[0])
                         != self.kernel_mod2(steps2[0]))
            if (different and self.is_good_chain(steps1, self._D0)
                    and self.is_good_chain(steps2, self._D0)):
                return steps1, steps2
        raise RuntimeError(f"no collision found in {tries} tries")


class OhashiOnukiAttack(SageObject):
    r"""
    The collision attack of Ohashi and Onuki [OO2025]_ on
    :class:`~cgl2_hash.CDSHash`, when the `2^e`-torsion used is rational.

    The start `\mathcal{C}_0` of the hash is glued from `E_0 \times E_0`,
    where `E_0: v^2 = u^3 + 1` has `j = 0` and known endomorphism ring
    `\mathcal{O}_0 \supset \ZZ\langle i, j \rangle` with `i = 2\zeta + 1`
    (`\zeta(u, v) = (\rho u, v)`), `j = \pi_p` and `i^2 = -3`, `j^2 = -p`.
    The ``d`` padding digits of the hash fix the first `d + 1` steps of every
    walk: the gluing `\psi: E_0^2 \to \mathcal{C}_0` (the dual of the
    splitting of :meth:`~cgl2_hash.GenusTwoCGLHash.start_dual_kernel`) and
    `d` steps with digit `0`. Their composite has kernel the graph
    `\{(P, M P)\}` of a matrix `M` on `E_0[2^{d+1}]`, see
    :meth:`chain_matrix`.

    Let `N_1 = 2^{e-1} + 1` and `N_2 = 2^{e-1} - 1`. By Kani's lemma, for
    `\alpha \in \mathrm{End}(E_0)` of degree `N_1 N_2`, the
    `(2^e, 2^e)`-isogeny with kernel `\{(N_1 P, \alpha P) : P \in
    E_0[2^e]\}` ends at a product `E_1 \times E_2`. The attack samples such
    `\alpha` (:meth:`represent_integer`) until, up to the automorphisms of
    `E_0^2`, the kernel modulo `2^{d+1}` is the one of the padding
    (:meth:`find_endomorphism`). Of the `6 \cdot 8^d` kernels of this
    shape, only the `36` images of the padding kernel under
    `\mathrm{Aut}(E_0^2)` pass through the padding vertices, even up to
    isomorphism (checked for `d \leq 6`). In practice, about `8^d / 3`
    samples are needed, within the bound `5 \cdot 2^{3d-1}` of [OO2025]_,
    Section 5. Then the Kani isogeny is a walk of the hash: its steps after
    the padding are good extensions, and their digits are read off one at a
    time (:meth:`kani_walk`).

    The last Jacobian `\mathcal{B}` of the walk, before the product, has an
    elliptic involution `\sigma`. If `\mathcal{C} \to \mathcal{B}` is the
    step before, with dual kernel `G`, then `\sigma(G) \neq G` is a good
    extension and `\mathcal{B}/\sigma(G) \cong \mathcal{C}`
    ([OO2025]_, Corollary 2.1). So the walk to `\mathcal{C}` and the walk
    that continues `\mathcal{C} \to \mathcal{B} \to \mathcal{B}/\sigma(G)`
    collide (:meth:`collision`).

    Only the case where `E_0[2^e]` is rational over `\GF{p^2}`, i.e. `2^e
    \mid p + 1`, is implemented. This needs `N_1 N_2 > p`, and enough
    endomorphisms of degree `N_1 N_2`: roughly `2^{2e} \gtrsim 2^{3d} p`
    ([OO2025]_, Section 5). The general attack works over `\GF{p^{r}}` and
    finishes with a meet-in-the-middle search; this is not done here.

    INPUT:

    - ``H`` -- a :class:`~cgl2_hash.CDSHash` with the start of
      :meth:`~cgl2_hash.CDSHash.castryck_decru_smith`

    - ``e`` -- integer (default: the `2`-adic valuation of `p + 1`); the
      length of the Kani isogeny

    EXAMPLES::

        sage: p = 786431
        sage: H = CDSHash.castryck_decru_smith(p, padding=2)
        sage: attack = OhashiOnukiAttack(H); attack
        Ohashi--Onuki attack on ... with e = 18
        sage: set_random_seed(0)
        sage: m1, m2 = attack.collision()
        sage: m1 == m2[:len(m1)], len(m2) - len(m1)
        (True, 2)
        sage: H(m1) == H(m2)
        True

    TESTS::

        sage: OhashiOnukiAttack(G2CGLHash.takashima(419))
        Traceback (most recent call last):
        ...
        TypeError: the Ohashi--Onuki attack needs a CDSHash
        sage: OhashiOnukiAttack(CDSHash.castryck_decru_smith(419))
        Traceback (most recent call last):
        ...
        ValueError: N1 * N2 = 3 must be larger than p = 419
    """

    def __init__(self, H: CDSHash, e: Int | None = None):
        r"""
        Initialise ``self``.

        See :class:`OhashiOnukiAttack` for the input.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: OhashiOnukiAttack(H, 13).degrees()
            (4097, 4095)

        TESTS::

            sage: OhashiOnukiAttack(H, 19)
            Traceback (most recent call last):
            ...
            ValueError: 2^19 does not divide p + 1
        """
        if not isinstance(H, CDSHash):
            raise TypeError("the Ohashi--Onuki attack needs a CDSHash")
        F = H.base_ring()
        p = F.characteristic()
        e = (p + 1).valuation(2) if e is None else Integer(e)
        if (p + 1) % 2 ** e:
            raise ValueError(f"2^{e} does not divide p + 1")
        N1, N2 = 2 ** (e - 1) + 1, 2 ** (e - 1) - 1
        if N1 * N2 <= p:
            raise ValueError(f"N1 * N2 = {N1 * N2} must be larger than "
                             f"p = {p}")
        self._H: CDSHash = H
        self._p: Integer = p
        self._e: Integer = e
        self._N: tuple[Integer, Integer] = (N1, N2)
        self._d: int = len(H.digits(0))
        # the number of samples of the last find_endomorphism()
        self._samples: int | None = None
        if self._d + 1 >= e:
            raise ValueError("the padding must be shorter than e - 1")
        # E0 and its endomorphisms ζ, π on a basis of E0[2^e].
        E0 = EllipticCurve(F, [0, 1])
        self._E0: EllipticCurve_finite_field = E0
        self._ρ: FieldElt = F(1).nth_root(3, all=True)[1]
        P0, Q0 = E0.torsion_basis(2 ** e)
        self._P0: EllipticCurvePoint = P0
        self._Q0: EllipticCurvePoint = Q0
        R = Zmod(2 ** e)
        w = self._P0.weil_pairing(self._Q0, 2 ** e)

        def coordinates(X):
            a = X.weil_pairing(self._Q0, 2 ** e).log(w) if X else 0
            b = self._P0.weil_pairing(X, 2 ** e).log(w) if X else 0
            return (a, b)

        def matrix_of(f):
            a, c = coordinates(f(self._P0))
            b, d = coordinates(f(self._Q0))
            return matrix(R, [[a, b], [c, d]])

        Mζ = matrix_of(self._zeta)
        Mi = 2 * Mζ + 1
        Mj = matrix_of(self._frobenius)
        #: matrices of 1, i, j, k = ij on (P0, Q0), columns are images
        self._basis_matrices: tuple[Matrix, ...] = (
            matrix.identity(R, 2), Mi, Mj, Mi * Mj)
        #: the 6 automorphisms (-ζ)^k of E0
        self._units: list[Matrix] = [(-Mζ) ** k for k in range(6)]
        # The splitting of the start and the gluing ψ: Ea × Eb → C0.
        A = H.start()
        σ0 = A.isogeny22(H.start_dual_kernel()[:2])
        B = σ0.codomain()
        if not isinstance(B, EllipticProduct):
            raise ValueError("the start dual kernel must be a splitting")
        Ea, Eb = B.cartesian_factors()
        if Ea.j_invariant() or Eb.j_invariant():
            raise ValueError("the start must be glued from E0 × E0")
        self._ψ: AbelianSurfaceHom = σ0.dual()
        self._ι: tuple[WeierstrassIsomorphism, WeierstrassIsomorphism] = (
            E0.isomorphism_to(Ea), E0.isomorphism_to(Eb))
        self._B: EllipticProduct = B

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: OhashiOnukiAttack(CDSHash.castryck_decru_smith(
            ....:     786431, padding=2))
            Ohashi--Onuki attack on CDS hash ... with e = 18
        """
        return f"Ohashi--Onuki attack on {self._H} with e = {self._e}"

    def hash(self) -> CDSHash:
        r"""
        Return the hash function attacked by ``self``.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: OhashiOnukiAttack(H).hash() is H
            True
        """
        return self._H

    def degrees(self) -> tuple[Integer, Integer]:
        r"""
        Return `(N_1, N_2) = (2^{e-1} + 1, 2^{e-1} - 1)`.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: OhashiOnukiAttack(H).degrees()
            (131073, 131071)
        """
        return self._N

    def _zeta(self, P: EllipticCurvePoint) -> EllipticCurvePoint:
        r"""
        Return `\zeta(P)` for the automorphism `\zeta(u, v) = (\rho u, v)`
        of order `3` of `E_0`.

        This is used by :meth:`endomorphism` and :meth:`kani_kernel`.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: attack = OhashiOnukiAttack(H)
            sage: P = attack._E0.random_point()
            sage: attack._zeta(attack._zeta(attack._zeta(P))) == P
            True
        """
        return self._E0(self._ρ * P[0], P[1], P[2])

    def _frobenius(self, P: EllipticCurvePoint) -> EllipticCurvePoint:
        r"""
        Return `\pi_p(P)`, where `\pi_p^2 = -p` on `E_0`.

        This is used by :meth:`endomorphism`.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: attack = OhashiOnukiAttack(H)
            sage: P = attack._E0.random_point()
            sage: π = attack._frobenius
            sage: π(π(P)) == -786431 * P
            True
        """
        p = self._p
        return self._E0(P[0] ** p, P[1] ** p, P[2] ** p)

    def endomorphism(self, α: tuple[Int, Int, Int, Int]) -> Callable:
        r"""
        Return the endomorphism `\alpha = x + yi + zj + wk` of `E_0` as a
        function on points.

        INPUT:

        - ``α`` -- a tuple `(x, y, z, w)` of integers

        OUTPUT: a function from `E_0` to `E_0`

        EXAMPLES:

        `i^2 = -3`, `j^2 = -p` and `ij = -ji`::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: attack = OhashiOnukiAttack(H)
            sage: i = attack.endomorphism((0, 1, 0, 0))
            sage: j = attack.endomorphism((0, 0, 1, 0))
            sage: P = attack._E0.random_point()
            sage: i(i(P)) == -3 * P, j(j(P)) == -786431 * P
            (True, True)
            sage: i(j(P)) == -j(i(P)) == attack.endomorphism((0, 0, 0, 1))(P)
            True
        """
        x, y, z, w = α

        def i(P):
            return 2 * self._zeta(P) + P

        def f(P):
            jP = self._frobenius(P)
            return x * P + y * i(P) + z * jP + w * i(jP)
        return f

    def represent_integer(self, N: Int) -> tuple[Integer, ...]:
        r"""
        Return a random `(x, y, z, w)` with `x^2 + 3y^2 + p(z^2 + 3w^2) = N`,
        i.e. an endomorphism `x + yi + zj + wk` of degree ``N``.

        As in [KLPT2014]_ and [OO2025]_, Algorithm 1: `z, w` are random and
        `x^2 + 3y^2 = m` is only solved when `m` is a prime times a
        `100`-smooth number.

        INPUT:

        - ``N`` -- integer larger than `p`

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: attack = OhashiOnukiAttack(H)
            sage: x, y, z, w = attack.represent_integer(8193 * 8191)
            sage: x^2 + 3*y^2 + 786431*(z^2 + 3*w^2)
            67108863
        """
        p, N = self._p, Integer(N)
        Q = BinaryQF([1, 0, 3])
        W = (N // (3 * p)).isqrt()
        while True:
            w = ZZ.random_element(-W, W + 1)
            Z = ((N // p) - 3 * w ** 2).isqrt()
            z = ZZ.random_element(-Z, Z + 1)
            m = N - p * (z ** 2 + 3 * w ** 2)
            if m <= 0:
                continue
            c = m
            for ℓ in primes(100):
                while not c % ℓ:
                    c //= ℓ
            if c != 1 and not c.is_pseudoprime():
                continue
            xy = Q.solve_integer(m)
            if xy is not None:
                x, y = xy
                return (Integer(x), Integer(y), z, w)

    def chain_matrix(self) -> Mat:
        r"""
        Return the matrix `M` over `\ZZ/2^{d+1}` whose graph `\{(\iota_a(P),
        \iota_b(M P)) : P \in E_0[2^{d+1}]\}` is the kernel of the fixed
        first `d + 1` steps of the hash: the gluing `\psi` and the ``d``
        padding steps.

        Here `\iota_a, \iota_b` are isomorphisms from `E_0` to the factors
        of the domain of `\psi`, and `M` is written on the basis `2^{e-d-1}
        (P_0, Q_0)` of `E_0[2^{d+1}]`. It is found one step at a time: if
        the graph of `M` is the kernel of the first `n` steps `\chi`, then
        the graph of `M + 2^n \Delta` is the kernel of the first `n + 1`
        steps for the unique `\Delta` modulo `2` such that `\chi` maps it
        into the kernel of the next step.

        OUTPUT: a `2 \times 2` matrix over `\ZZ/2^{d+1}`

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: M = OhashiOnukiAttack(H).chain_matrix(); M.base_ring()
            Ring of integers modulo 8
            sage: M.is_invertible()
            True
        """
        return self._chain()[0]

    @cached_method
    def _chain(self) -> tuple[Mat, list[AbelianSurfaceHom]]:
        r"""
        Return :meth:`chain_matrix` and the `d + 1` fixed steps.

        This is used by :meth:`chain_matrix` and :meth:`kani_walk`.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: M, χs = OhashiOnukiAttack(H)._chain(); len(χs)
            3
        """
        H, e, d = self._H, self._e, self._d
        B, ψ = self._B, self._ψ
        ιa, ιb = self._ι
        P0, Q0 = self._P0, self._Q0

        def point(X, Y):
            return B(ιa(X), ιb(Y))

        def χ(steps, X):
            for φ in steps:
                X = φ(X)
            return X

        # The first step: the kernel of ψ in B[2] is a graph modulo 2.
        T = [2 ** (e - 1) * P0, 2 ** (e - 1) * Q0]
        M = None
        for a, b, c, f in product(range(2), repeat=4):
            cols = [a * T[0] + c * T[1], b * T[0] + f * T[1]]
            if all(ψ(point(T[k], cols[k])) == ψ.codomain()()
                   for k in range(2)) and (a * f - b * c) % 2:
                M = matrix(ZZ, [[a, b], [c, f]])
                break
        steps = [ψ]
        A, D = H.start(), H.start_dual_kernel()
        for n in range(1, d + 1):
            K = set(H.subgroup(H.allowed(A, D)[0])) | {A()}
            G = [2 ** (e - n - 1) * P0, 2 ** (e - n - 1) * Q0]
            t = [χ(steps, point(P0.curve()(0), S)) for S in T]
            Δ = matrix(ZZ, 2, 2)
            for k in range(2):
                a, c = M.column(k)
                X = χ(steps, point(G[k], a * G[0] + c * G[1]))
                Δ[0, k], Δ[1, k] = next(
                    (r, s) for r, s in product(range(2), repeat=2)
                    if X + r * t[0] + s * t[1] in K)
            M = M + 2 ** n * Δ
            φ, D = H.step(A, D, 0)
            steps.append(φ)
            A = φ.codomain()
        return matrix(Zmod(2 ** (d + 1)), M), steps

    @cached_method
    def _targets(self) -> dict:
        r"""
        Return the matrices `u_2^{-1} M^{\pm 1} u_1` modulo `2^{d+1}`, for
        the automorphisms `u_1, u_2` of `E_0` and `M` = :meth:`chain_matrix`,
        each with its `(s, u_1, u_2)`, `s = \pm 1`.

        A kernel `\{(N_1 P, \alpha P)\}` whose matrix `N_1^{-1} M_\alpha` is
        one of them is mapped to the padding kernel by the automorphism
        `(u_1, u_2)` of `E_0^2`, followed by the swap if `s = -1`.

        This is used by :meth:`find_endomorphism`.

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: L = OhashiOnukiAttack(H)._targets(); 0 < len(L) <= 72
            True
        """
        R = Zmod(2 ** (self._d + 1))
        M = self.chain_matrix()
        us = [u.change_ring(R) for u in self._units]
        L = {}
        for s, Ms in ((1, M), (-1, ~M)):
            for k1, k2 in product(range(6), repeat=2):
                T = us[-k2 % 6] * Ms * us[k1]
                T.set_immutable()
                L.setdefault(T, (s, k1, k2))
        return L

    def find_endomorphism(self, tries: Int | None = None
                          ) -> tuple[Digits, tuple[Integer, ...]]:
        r"""
        Return an endomorphism `\alpha` of degree `N_1 N_2` whose Kani
        kernel starts with the padding of the hash, up to an automorphism of
        `E_0^2` ([OO2025]_, Algorithm 2).

        INPUT:

        - ``tries`` -- integer or ``None`` (default); the maximal number of
          samples, or no limit

        OUTPUT: a pair ``(α, (s, k1, k2))``, see :meth:`_targets` and
        :meth:`kani_kernel`

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: attack = OhashiOnukiAttack(H)
            sage: set_random_seed(0)
            sage: α, σ = attack.find_endomorphism()
            sage: x, y, z, w = α; x^2 + 3*y^2 + 786431*(z^2 + 3*w^2)
            17179869183
        """
        N1, N2 = self._N
        R = Zmod(2 ** (self._d + 1))
        Ms = [M.change_ring(R) for M in self._basis_matrices]
        c = ~R(N1)
        L = self._targets()
        n = 0
        while tries is None or n < tries:
            n += 1
            α = self.represent_integer(N1 * N2)
            T = c * sum(a * M for a, M in zip(α, Ms))
            T.set_immutable()
            σ = L.get(T)
            if σ is not None:
                self._samples = n
                return α, σ
        raise RuntimeError(f"no endomorphism found in {tries} samples")

    def kani_kernel(self, α: Digits, σ: tuple[Integer, ...]) -> KernelGens:
        r"""
        Return generators of the image of the Kani kernel `\{(N_1 P, \alpha
        P) : P \in E_0[2^e]\}` under the automorphism ``σ`` of `E_0^2`, on
        the domain of the gluing `\psi`.

        INPUT:

        - ``α``, ``σ`` -- as returned by :meth:`find_endomorphism`

        OUTPUT: two points of order `2^e`

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: attack = OhashiOnukiAttack(H)
            sage: set_random_seed(0)
            sage: K = attack.kani_kernel(*attack.find_endomorphism())
            sage: attack._B.isogeny(K).codomain()
            The Cartesian product of (...)
        """
        s, k1, k2 = σ
        N1 = self._N[0]
        a = self.endomorphism(α)
        ιa, ιb = self._ι

        def unit(k, P):
            for _ in range(k):
                P = -self._zeta(P)
            return P

        gens = []
        for P in (self._P0, self._Q0):
            X, Y = unit(k1, N1 * P), unit(k2, a(P))
            if s == -1:
                X, Y = Y, X
            gens.append(self._B(ιa(X), ιb(Y)))
        return tuple(gens)

    def kani_walk(self, K: KernelGens) -> tuple[list[Integer],
                                                 list[AbelianSurfaceHom]]:
        r"""
        Return the digits and the steps of the walk of the hash along the
        isogeny with kernel ``K``, up to its last Jacobian.

        The first ``d`` digits are the padding. The last step of the isogeny,
        a splitting to a product, is not a step of the hash and is left out.

        INPUT:

        - ``K`` -- the output of :meth:`kani_kernel`

        OUTPUT: a pair of a list of digits and the list of the steps of the
        hash

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: attack = OhashiOnukiAttack(H)
            sage: set_random_seed(0)
            sage: K = attack.kani_kernel(*attack.find_endomorphism())
            sage: digits, φs = attack.kani_walk(K)
            sage: len(digits), digits[:2]
            (16, [0, 0])
            sage: H.walk(digits)[-1].codomain() == φs[-1].codomain()
            True
        """
        H, e = self._H, self._e
        G = [self._ψ(P) for P in K]
        A, D = H.start(), H.start_dual_kernel()
        digits, φs = [], []
        for n in range(e - 2, 0, -1):
            S = set(H.subgroup(tuple(2 ** n * P for P in G)))
            allowed = H.allowed(A, D)
            digit = next((k for k, Ks in enumerate(allowed)
                          if set(H.subgroup(Ks)) == S), None)
            if digit is None:
                raise ValueError("the isogeny is not a walk of the hash")
            φ, D = H.step(A, D, digit)
            digits.append(Integer(digit))
            φs.append(φ)
            A = φ.codomain()
            G = [φ(P) for P in G]
        return digits, φs

    def collision(self, tries: Int = 10) -> tuple[Digits, Digits]:
        r"""
        Return two colliding messages, as digit sequences including the
        padding ([OO2025]_, Algorithm 3).

        The first message walks to the Jacobian `\mathcal{C}` two steps
        before the product at the end of a Kani isogeny; the second one
        continues to the last Jacobian `\mathcal{B}` and back to a surface
        isomorphic to `\mathcal{C}` (see :class:`OhashiOnukiAttack`). The
        attack is restarted with a new endomorphism, up to ``tries`` times,
        if the Kani isogeny meets a product too early or the step back is
        not found.

        INPUT:

        - ``tries`` -- integer (default: ``10``)

        OUTPUT: a pair of digit tuples; the first is a prefix of the second

        EXAMPLES::

            sage: H = CDSHash.castryck_decru_smith(786431, padding=2)
            sage: attack = OhashiOnukiAttack(H)
            sage: set_random_seed(1)
            sage: m1, m2 = attack.collision()
            sage: H(m1) == H(m2), m1[:2]
            (True, (0, 0))
        """
        H = self._H
        for _ in range(tries):
            K = self.kani_kernel(*self.find_endomorphism())
            try:
                digits, φs = self.kani_walk(K)
            except ValueError:
                continue
            C = φs[-2].codomain()
            Bv, D = φs[-1].codomain(), H.dual_kernel(φs[-1])
            target = H.digest(C)
            for k, Ks in enumerate(H.allowed(Bv, D)):
                if H.digest(Bv.isogeny22(Ks).codomain()) == target:
                    m1 = tuple(digits[:-1])
                    return m1, m1 + (digits[-1], Integer(k))
        raise RuntimeError(f"no collision found in {tries} tries")
