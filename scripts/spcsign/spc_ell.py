r"""
Short polarised connections built from `(\ell,\ell)`-walks, for any prime
`\ell`

:class:`SPC` builds instances from walks of `(2,2)`-steps, so a secret key
is a connection of degree `2^n`. :class:`SPCEll` does the same with
`(\ell,\ell)`-steps for a small prime `\ell \ne p`: the secret is a matrix
`\varphi \in \mathrm{M}_2(\mathcal{O}_0)` with

.. MATH::

    \varphi^* \mu \varphi = \ell^k \mu_0 .

The statement proved by a signature has the same shape for every `\ell`
(six integer quadratic equations in the sixteen coordinates of
`\varphi`), so the zero-knowledge proof needs only the new target
`\ell^k \mu_0` and the bound on the witness that comes with it; see
:class:`StatementEll` and :func:`public_bound_ell`.

The `(\ell,\ell)`-steps from `\mathcal{A}_0` are found without curves. For
odd `\ell` the algebra `\mathcal{O}_0 / \ell \mathcal{O}_0` is
`\mathrm{M}_2(\mathbb{F}_\ell)`, so a matrix `\gamma \in
\mathrm{M}_2(\mathcal{O}_0)` acts on `\mathcal{A}_0[\ell] \cong
\mathbb{F}_\ell^4` by a `4 \times 4` matrix. For each of the
`(\ell^2 + 1)(\ell^2 + \ell + 1)` planes `K \subset \mathbb{F}_\ell^4`,
the matrices killing `K` form a lattice of index `\ell^8` in
`\mathrm{M}_2(\mathcal{O}_0)`, and its elements of reduced degree `\ell`
are the isogenies with kernel `K`. For `\ell = 2` the steps are
:attr:`IKO.matrices22`.

The default walk length is the largest `k` with `\ell^k \le p / 8`, the
same degree budget as the `(2,2)` version of SPC-Sign. The expected number of connections of degree `N` between two
vertices is about `c (N / p)^3` for every `\ell`, so this keeps the secret
essentially unique.

EXAMPLES::

    sage: set_random_seed(1)
    sage: iko = IKO(1019)
    sage: spc = SPCEll(iko, 3, base=iko.I2); spc
    SPC instance over A₀, p = 1019, ℓ = 3, k = 4
    sage: μ, φ = spc.keygen()
    sage: IKO.degrd(φ), spc.is_connection(φ, μ)
    (81, True)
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

from functools import cached_property

from sage.arith.misc import is_prime
from sage.matrix.constructor import block_matrix, identity_matrix, matrix
from sage.misc.prandom import shuffle
from sage.rings.finite_rings.finite_field_constructor import GF
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ

from abelian_surface.abelian_surface import Int, Mat
from klpt2.iko import IKO
from spcsign.spc_sign import SPC, Statement


class SPCEll(SPC):
    r"""
    Instances of the short polarised connection problem with secret
    `(\ell,\ell)`-walks.

    INPUT:

    - ``iko`` -- an :class:`IKO` instance (`p \equiv 3 \pmod 4`)

    - ``ell`` -- a prime `\ell \ne p`

    - ``k`` -- (default: ``None``) positive integer; secret walks have `k`
      `(\ell,\ell)`-steps; if ``None``, :meth:`default_steps`

    - ``base`` -- (default: ``None``) principal polarisation `\mu_0`; if
      ``None``, the end of a public random walk of ``base_steps`` steps
      from `I_2`

    - ``base_steps`` -- (default: ``None``) length of that walk; if
      ``None``, twice the number of base-`\ell` digits of `p`

    The attribute ``n`` is `k`, so that the methods of :class:`SPC` keep
    working; :attr:`degree` is `\ell^k`.

    EXAMPLES::

        sage: iko = IKO(1019)
        sage: spc = SPCEll(iko, 5, base=iko.I2)
        sage: spc.k, spc.degree, spc.degree <= 1019 / 8
        (3, 125, True)
        sage: SPCEll(iko, 2, base=iko.I2).degree
        64

    TESTS::

        sage: SPCEll(iko, 4)
        Traceback (most recent call last):
        ...
        ValueError: ell must be a prime different from p
        sage: SPCEll(IKO(43), 7)
        Traceback (most recent call last):
        ...
        ValueError: n must be positive
    """

    def __init__(self, iko: IKO, ell: Int, k: Int | None = None,
                 base: Mat | None = None, base_steps: Int | None = None):
        r"""
        Initialise ``self``.

        See :class:`SPCEll` for the input.

        TESTS::

            sage: SPCEll(IKO(1019), 3, 2, base=IKO(1019).I2).degree
            9
        """
        ell = ZZ(ell)
        if not is_prime(ell) or ell == iko.p:
            raise ValueError("ell must be a prime different from p")
        self.ell = ell
        if k is None:
            k = self.default_steps(iko.p, ell)
        if base is None and base_steps is None:
            base_steps = 2 * len(ZZ(iko.p).digits(ell))
        # SPC.__init__ calls self.random_walk, which needs self.iko
        self.iko = iko
        super().__init__(iko, k, base, base_steps)
        self.k = self.n

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: SPCEll(IKO(1019), 7, base=IKO(1019).I2)
            SPC instance over A₀, p = 1019, ℓ = 7, k = 2
        """
        return (f"SPC instance over A₀, p = {self.iko.p}, ℓ = {self.ell}, "
                f"k = {self.k}")

    @staticmethod
    def default_steps(p: Int, ell: Int) -> Integer:
        r"""
        Return the largest `k` with `\ell^k \le \lfloor p / 8 \rfloor`.

        For `\ell = 2` this is the walk length used for SPC-Sign.

        INPUT:

        - ``p`` -- the characteristic

        - ``ell`` -- a prime

        OUTPUT: a non-negative integer

        EXAMPLES::

            sage: p = 2 ** 127 - 1
            sage: [SPCEll.default_steps(p, ell) for ell in (2, 3, 5, 7)]
            [123, 78, 53, 44]
            sage: SPCEll.default_steps(1019, 7)
            2
        """
        p, ell = ZZ(p), ZZ(ell)
        k = 0
        while ell ** (k + 1) <= p // 8:
            k += 1
        return k

    @property
    def degree(self) -> Integer:
        r"""
        The degree `\ell^k` of the secret connections.

        EXAMPLES::

            sage: SPCEll(IKO(1019), 3, base=IKO(1019).I2).degree
            81
        """
        return self.ell ** self.k

    @cached_property
    def _splitting(self) -> tuple:
        r"""
        Return the images of `1, i, j, k` under an isomorphism
        `\mathbb{H}_p \otimes \mathbb{F}_\ell \to
        \mathrm{M}_2(\mathbb{F}_\ell)`, for odd `\ell`.

        The image of `i` is `\begin{pmatrix} 0 & -1 \\ 1 & 0
        \end{pmatrix}` and that of `j` is `\begin{pmatrix} a & b \\ b & -a
        \end{pmatrix}` with `a^2 + b^2 = -p`.

        This is used by :meth:`steps`.

        EXAMPLES::

            sage: one, I, J, K = SPCEll(IKO(1019), 3, base=IKO(1019).I2
            ....:                       )._splitting
            sage: I^2 == -one, J^2 == -1019 * one, I * J == -J * I
            (True, True, True)
        """
        F = GF(self.ell)
        mp = F(-self.iko.p)
        for a in F:
            b2 = mp - a ** 2
            if b2.is_square():
                b = b2.sqrt()
                break
        one = identity_matrix(F, 2)
        I = matrix(F, 2, 2, [0, -1, 1, 0])
        J = matrix(F, 2, 2, [a, b, b, -a])
        return one, I, J, I * J

    def _action(self, γ: Mat) -> Mat:
        r"""
        Return the `4 \times 4` matrix over `\mathbb{F}_\ell` by which
        ``γ`` acts on `\mathcal{A}_0[\ell]`, up to a fixed change of basis.

        This is used by :meth:`steps`.

        EXAMPLES::

            sage: spc = SPCEll(IKO(1019), 3, base=IKO(1019).I2)
            sage: spc._action(3 * spc.iko.I2) == 0
            True
        """
        S = self._splitting
        F = S[0].base_ring()
        blocks = [sum(F(c) * M for c, M in zip(x.coefficient_tuple(), S))
                  for x in γ.list()]
        return block_matrix(F, 2, 2, blocks)

    @cached_property
    def steps(self) -> tuple[Mat, ...]:
        r"""
        Matrices in `\mathrm{M}_2(\mathcal{O}_0)` of reduced degree `\ell`,
        one for each subgroup of `\mathcal{A}_0[\ell]` isomorphic to
        `(\ZZ/\ell\ZZ)^2`.

        For `\ell = 2` these are :attr:`IKO.matrices22`. For odd `\ell`,
        start from `\beta_0 = \mathrm{diag}(\ell, 1)`, whose kernel is
        `\mathcal{E}_0[\ell] \times 0`, and search breadth first over
        `\beta_0 u` with `u` a product of elementary matrices
        `\begin{pmatrix} 1 & a \\ 0 & 1 \end{pmatrix}`,
        `\begin{pmatrix} 1 & 0 \\ a & 1 \end{pmatrix}` (`a = \pm 1, \pm
        i, \pm \zeta, \pm \xi`). The kernel of `\beta_0 u` is
        `u^{-1}(\mathcal{E}_0[\ell] \times 0)`, read off as the kernel of
        the action on `\mathcal{A}_0[\ell] \cong \mathbb{F}_\ell^4`. These
        elementary matrices act on `\mathbb{F}_\ell^4` as generators of
        `\mathrm{SL}_4(\mathbb{F}_\ell)`, which is transitive on planes, so
        every kernel is reached.

        Of the `(\ell^2 + 1)(\ell^2 + \ell + 1)` kernels, the
        `(\ell^2 + 1)(\ell + 1)` that are maximal isotropic for a principal
        polarisation give a principally polarised codomain.

        EXAMPLES::

            sage: spc = SPCEll(IKO(1019), 3, base=IKO(1019).I2)
            sage: M = spc.steps; len(M)
            130
            sage: all(IKO.degrd(β) == 3 for β in M)
            True
            sage: sum(spc.iko.is_polarisation(IKO.codomain(β, spc.iko.I2))
            ....:     for β in M)
            40

        TESTS:

        The kernels are distinct::

            sage: len({spc._action(β).right_kernel() for β in M})
            130
        """
        iko, ell = self.iko, self.ell
        if ell == 2:
            return iko.matrices22
        q = ell
        total = (q ** 2 + 1) * (q ** 2 + q + 1)
        _, i, ζ, ξ = iko.O0.gens()
        gens = []
        for a in (1, i, ζ, ξ):
            for s in (1, -1):
                gens += [iko.matrix(1, s * a, 0, 1), iko.matrix(1, 0, s * a, 1)]
        β0 = iko.matrix(ell, 0, 0, 1)
        seen = {self._kernel_key(β0): β0}
        frontier = [β0]
        while frontier and len(seen) < total:
            nxt = []
            for β in frontier:
                for e in gens:
                    γ = β * e
                    key = self._kernel_key(γ)
                    if key not in seen:
                        seen[key] = γ
                        nxt.append(γ)
            frontier = nxt
        if len(seen) != total:
            raise RuntimeError("not all kernels reached")
        out = []
        for β in seen.values():
            β.set_immutable()
            out.append(β)
        return tuple(out)

    def _kernel_key(self, β: Mat) -> tuple:
        r"""
        Return a hashable key of the kernel of ``β`` on
        `\mathcal{A}_0[\ell]`, a plane of `\mathbb{F}_\ell^4`.

        This is used by :attr:`steps`.

        EXAMPLES::

            sage: spc = SPCEll(IKO(1019), 3, base=IKO(1019).I2)
            sage: spc._kernel_key(spc.iko.matrix(3, 0, 0, 1))
            ((1, 0, 0, 0), (0, 1, 0, 0))
        """
        K = self._action(β).right_kernel().echelonized_basis()
        return tuple(tuple(int(x) for x in v) for v in K)

    def random_walk(self, λ: Mat, steps: Int) -> tuple[Mat, Mat]:
        r"""
        Return a random non-backtracking walk of ``steps``
        `(\ell,\ell)`-steps from ``λ``.

        Each step is one of :attr:`steps` whose codomain is principally
        polarised; it is rejected if the composite becomes divisible by
        `\ell` (a backtrack). The codomain is reduced with :meth:`reduce`
        after every step.

        INPUT:

        - ``λ`` -- principal polarisation

        - ``steps`` -- non-negative integer

        OUTPUT: a pair `(\varphi, \mu)` with
        `\varphi^* \mu \varphi = \ell^{\mathrm{steps}} \lambda`

        EXAMPLES::

            sage: set_random_seed(2)
            sage: spc = SPCEll(IKO(1019), 3, base=IKO(1019).I2)
            sage: φ, μ = spc.random_walk(spc.base, 3)
            sage: IKO.CT(φ) * μ * φ == 27 * spc.base
            True
        """
        iko, ell = self.iko, self.ell
        M = self.steps
        φ, μ = iko.I2, λ
        for _ in range(steps):
            order = list(range(len(M)))
            shuffle(order)
            for idx in order:
                β = M[idx]
                ψ = β * φ
                if all(x / ell in iko.O0 for x in ψ.list()):
                    continue
                μ1 = IKO.codomain(β, μ)
                if iko.is_polarisation(μ1):
                    break
            else:
                raise RuntimeError("no forward step found")
            μ, u = self.reduce(μ1)
            φ = IKO.inverse(u) * ψ
        return φ, μ

    def is_connection(self, γ: Mat, μ: Mat, bound: Int | None = None
                      ) -> bool:
        r"""
        Return whether ``γ`` is a connection from :attr:`base` to ``μ`` of
        degree a power of `\ell` at most ``bound``.

        INPUT:

        - ``γ`` -- matrix in `\mathrm{M}_2(\mathcal{O}_0)`

        - ``μ`` -- principal polarisation

        - ``bound`` -- (default: :attr:`degree`) positive integer

        OUTPUT: boolean

        EXAMPLES::

            sage: set_random_seed(4)
            sage: spc = SPCEll(IKO(1019), 3, base=IKO(1019).I2)
            sage: μ, φ = spc.keygen()
            sage: spc.is_connection(φ, μ), spc.is_connection(3 * φ, μ)
            (True, False)
            sage: spc.is_connection(3 * φ, μ, bound=3 ** 6)
            True
        """
        bound = self.degree if bound is None else bound
        iko = self.iko
        if not all(x in iko.O0 for x in γ.list()):
            return False
        N = IKO.degrd(γ)
        if N not in ZZ or N <= 0 or N > bound:
            return False
        if N != 1 and not ZZ(N).is_power_of(self.ell):
            return False
        return IKO.CT(γ) * μ * γ == N * self.base


class StatementEll(Statement):
    r"""
    The integer quadratic system `\varphi^* \mu \varphi = \ell^k \mu_0` for
    a public key ``μ`` of an :class:`SPCEll` instance.

    This is :class:`Statement` with the target `\ell^k \mu_0` in place of
    `2^n \mu_0`; the quadratic forms do not depend on the degree.

    EXAMPLES::

        sage: set_random_seed(0)
        sage: spc = SPCEll(IKO(1019), 3, base=IKO(1019).I2)
        sage: μ, φ = spc.keygen()
        sage: st = StatementEll(spc, μ)
        sage: st.check_integer(st.x_of(φ))
        True
    """

    def __init__(self, spc: SPCEll, μ: Mat):
        r"""
        Initialise ``self``.

        See :class:`StatementEll` for the input.

        TESTS::

            sage: spc = SPCEll(IKO(1019), 3, base=IKO(1019).I2)
            sage: StatementEll(spc, spc.base).target[:2]
            [81, 81]
        """
        super().__init__(spc, μ)
        self.target = self.coords(spc.degree * spc.base)


def public_bound_ell(st: StatementEll) -> Integer:
    r"""
    Return a public bound on the witness coordinates of any connection of
    degree `\ell^k`.

    As in the `(2,2)` case: `Q(\varphi) = \mathrm{trd}\,\mathrm{tr}(\varphi^*
    \mu \varphi) = \ell^k\, \mathrm{trd}\,\mathrm{tr}(\mu_0)` is fixed, so
    `|w_i| \le \sqrt{Q(\varphi) (G^{-1})_{ii}}` for the Gram matrix `G` of
    the reduced basis.

    INPUT:

    - ``st`` -- a :class:`StatementEll`

    OUTPUT: a positive integer

    EXAMPLES::

        sage: set_random_seed(0)
        sage: spc = SPCEll(IKO(1019), 3, base=IKO(1019).I2)
        sage: μ, φ = spc.keygen(); st = StatementEll(spc, μ)
        sage: max(abs(c) for c in st.x_of(φ)) <= public_bound_ell(st)
        True
    """
    μ = st.μ
    G = matrix(ZZ, 16, 16, [(IKO.CT(X) * μ * Y).trace().reduced_trace()
                            for X in st.E for Y in st.E])
    Q = ZZ((st.spc.degree * st.spc.base).trace().reduced_trace())
    Gi = G.inverse()
    return max((Q * Gi[r, r]).floor().isqrt() + 1 for r in range(16))
