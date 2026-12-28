r"""
Short polarised connections (SPC) between superspecial abelian surfaces

Vertices of the superspecial `(2,2)`-isogeny graph are principal
polarisations `\mu` on `\mathcal{A}_0 = \mathcal{E}_0^2`, i.e., positive
definite Hermitian matrices of determinant `1` with entries in
`\mathcal{O}_0` (see :class:`IKO`). A *connection* of degree `N` from `\mu_0`
to `\mu` is a matrix `\gamma \in \mathrm{M}_2(\mathcal{O}_0)` with

.. MATH::

    \gamma^* \mu \gamma = N \mu_0 .

`\mathrm{KLPT}^2` finds connections between any two vertices, but of degree
far above `p`. A walk of `n` `(2,2)`-steps from `\mu_0` gives a connection of
degree `2^n`, and for `2^n` around `p` no polynomial-time algorithm is known
that finds one from `\mu_0` and `\mu` alone. This is the *short polarised
connection problem* SPC; :class:`SPC` builds instances (a public base vertex,
key pairs) and checks solutions, and :meth:`SPC.connections` is the
exhaustive search for all solutions of a given degree, i.e., the generic
attack.

SPC-Sign is a signature scheme on SPC: the public key is `\mu`, the secret
key a connection `\varphi` of degree `2^n`, and a signature is a
non-interactive zero-knowledge proof of knowledge of `\varphi` bound to the
message. :class:`Statement` writes `\varphi^* \mu \varphi = 2^n \mu_0` as
`6` integer quadratic equations in `16` small integer unknowns, and
:class:`SPCSign` gives key generation, signing and verification, with the
proof (VOLE-in-the-head over `\ZZ`) from ``spcsign.zk_int.IntSign``.

Write `\gamma = (v_1 \mid v_2)` with columns `v_i \in \mathcal{O}_0^2`, a
`\ZZ`-lattice of rank `8`, and `Q_\mu(v) = v^* \mu v`. Then `\gamma` is a
connection of degree `N` if and only if `Q_\mu(v_1) = N s_0`, `Q_\mu(v_2) =
N t_0` and `v_1^* \mu v_2 = N r_0`, where `\mu_0 = \begin{pmatrix} s_0 & r_0
\\ \bar r_0 & t_0 \end{pmatrix}`.

EXAMPLES::

    sage: set_random_seed(1)
    sage: iko = IKO(103)
    sage: spc = SPC(iko, 4, base=iko.I2); spc
    SPC instance over A₀, p = 103, n = 4
    sage: μ, φ = spc.keygen()
    sage: spc.is_connection(φ, μ)
    True
    sage: any(spc.is_connection(γ, μ) for γ in spc.connections(μ, 2 ** 4))
    True

Sign and verify::

    sage: S = SPCSign(spc, N=16)
    sage: μ, φ = S.keygen()
    sage: σ = S.sign(b'hello', μ, φ)
    sage: S.verify(b'hello', μ, σ), S.verify(b'bye', μ, σ)
    (True, False)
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

from sage.matrix.constructor import matrix
from sage.misc.prandom import shuffle
from sage.modules.free_module_element import vector
from sage.rings.integer_ring import ZZ
from sage.misc.mrange import cartesian_product_iterator
from sage.structure.sage_object import SageObject
from sage.libs.pari import pari

from abelian_surface.abelian_surface import Int, Mat
from klpt2.iko import IKO


class SPC(SageObject):
    r"""
    Instances of the short polarised connection problem.

    INPUT:

    - ``iko`` -- an :class:`IKO` instance (`p \equiv 3 \pmod 4`)

    - ``n`` -- positive integer; secret walks have `n` `(2,2)`-steps

    - ``base`` -- (default: ``None``) principal polarisation `\mu_0`; if
      ``None``, the end of a public random walk of ``base_steps`` steps from
      `I_2`

    - ``base_steps`` -- (default: ``None``) length of that walk; if ``None``,
      twice the bit length of `p`

    EXAMPLES::

        sage: set_random_seed(0)
        sage: spc = SPC(IKO(103), 4)
        sage: spc.iko.is_polarisation(spc.base)
        True
        sage: SPC(IKO(103), 4, base=IKO(103).I2).base
        [1 0]
        [0 1]
    """

    def __init__(self, iko: IKO, n: Int, base: Mat | None = None,
                 base_steps: Int | None = None):
        r"""
        Initialise ``self``.

        See :class:`SPC` for the input.

        TESTS::

            sage: SPC(IKO(103), 0)
            Traceback (most recent call last):
            ...
            ValueError: n must be positive
        """
        if n <= 0:
            raise ValueError("n must be positive")
        self.iko = iko
        self.n = ZZ(n)
        if base is None:
            if base_steps is None:
                base_steps = 2 * ZZ(iko.p).nbits()
            _, base = self.random_walk(iko.I2, base_steps)
        self.base = base

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: SPC(IKO(103), 4, base=IKO(103).I2)
            SPC instance over A₀, p = 103, n = 4
        """
        return f"SPC instance over A₀, p = {self.iko.p}, n = {self.n}"

    def random_walk(self, λ: Mat, steps: Int) -> tuple[Mat, Mat]:
        r"""
        Return a random non-backtracking walk of ``steps`` `(2,2)`-steps from
        ``λ``.

        Each step is one of the :attr:`IKO.matrices22` whose codomain is
        principally polarised; it is rejected if the composite becomes
        divisible by `2` (a backtrack). The codomain is reduced with
        :meth:`IKO.reduce_polarisation` after every step.

        INPUT:

        - ``λ`` -- principal polarisation

        - ``steps`` -- non-negative integer

        OUTPUT: a pair `(\varphi, \mu)` with `\mu` reduced and
        `\varphi^* \mu \varphi = 2^{\mathrm{steps}} \lambda`

        EXAMPLES::

            sage: set_random_seed(2)
            sage: spc = SPC(IKO(103), 3, base=IKO(103).I2)
            sage: φ, μ = spc.random_walk(spc.base, 5)
            sage: IKO.CT(φ) * μ * φ == 32 * spc.base
            True
        """
        iko = self.iko
        M = iko.matrices22
        φ, μ = iko.I2, λ
        for _ in range(steps):
            order = list(range(len(M)))
            shuffle(order)
            for idx in order:
                β = M[idx]
                ψ = β * φ
                if all(x / 2 in iko.O0 for x in ψ.list()):
                    continue
                μ1 = IKO.codomain(β, μ)
                if iko.is_polarisation(μ1):
                    break
            else:
                raise RuntimeError("no forward (2,2)-step found")
            μ, u = self.reduce(μ1)
            φ = IKO.inverse(u) * ψ
        return φ, μ

    def reduce(self, μ: Mat, max_steps: Int = 10000) -> tuple[Mat, Mat]:
        r"""
        Return `(\mu', u)` with `u \in \mathrm{GL}_2(\mathcal{O}_0)`,
        `\mu' = u^* \mu u` and `\mu'` reduced.

        Write `\mu = \begin{pmatrix} s & r \\ \bar r & t
        \end{pmatrix}`. This is Gauss reduction with exact rounding: swap
        the basis vectors while `t < s`, and replace the second one by `e_2
        + \alpha e_1`, where `\alpha \in \mathcal{O}_0` is a closest
        element to `-r/s` for the norm form (Babai rounding in an
        LLL-reduced basis of `\mathcal{O}_0`, then the `3^4` neighbours).
        Each step lowers `\mathrm{n}(r)`, so this terminates. Since
        `\mathcal{O}_0` is not norm-Euclidean, the result need not have the
        smallest possible `s` (its first column need not be a shortest
        vector of `Q_\mu`), and `s` can grow along a walk.

        INPUT:

        - ``μ`` -- principal polarisation

        - ``max_steps`` -- (default: 10000) bound on the number of steps

        OUTPUT: a pair of matrices

        EXAMPLES::

            sage: iko = IKO(103)
            sage: spc = SPC(iko, 2, base=iko.I2)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: u = iko.matrix(1, 5 * i + 7 * ζ, 0, 1)
            sage: u = u * iko.matrix(1, 0, 3 * ξ + i, 1)
            sage: μ, v = spc.reduce(IKO.CT(u) * u); μ
            [1 0]
            [0 1]
            sage: IKO.CT(v) * IKO.CT(u) * u * v == μ, IKO.deg(v)
            (True, 1)
        """
        iko = self.iko
        swap = iko.matrix(0, 1, 1, 0)
        u = iko.I2
        for _ in range(max_steps):
            s, r, _, t = μ.list()
            if t < s:
                u, μ = u * swap, swap * μ * swap
                continue
            α = self._closest(-r / s)
            if not α or (r + s * α).reduced_norm() >= r.reduced_norm():
                break
            φ = iko.matrix(1, α, 0, 1)
            u, μ = u * φ, IKO.CT(φ) * μ * φ
        else:
            raise RuntimeError("reduction did not terminate")
        μ.set_immutable()
        u.set_immutable()
        return μ, u

    def _closest(self, x):
        r"""
        Return an element of `\mathcal{O}_0` closest to the quaternion
        ``x`` for the reduced norm.

        This is used by :meth:`reduce`.

        EXAMPLES::

            sage: iko = IKO(103)
            sage: spc = SPC(iko, 2, base=iko.I2)
            sage: _, i, ζ, ξ = iko.O0.gens()
            sage: spc._closest(ζ + i / 3)
            1/2*i + 1/2*j
        """
        T, Tinv, B = self._order_lll
        y = vector(self.iko.change_basis(x)) * Tinv
        y0 = vector(ZZ, [c.round() for c in y])
        best, best_n = None, None
        for d in cartesian_product_iterator([(-1, 0, 1)] * 4):
            c = (y0 + vector(ZZ, d)) * T
            α = sum(ZZ(ci) * b for ci, b in zip(c, B))
            nα = (x - α).reduced_norm()
            if best is None or nα < best_n:
                best, best_n = α, nα
        return best

    @cached_property
    def _order_lll(self) -> tuple:
        r"""
        Return `(T, T^{-1}, B)`: rows of `T` are the coordinates of an
        LLL-reduced basis of `\mathcal{O}_0` (norm form) in the basis
        `B = (1, i, \zeta, \xi)`.

        This is used by :meth:`_closest`.

        EXAMPLES::

            sage: spc = SPC(IKO(103), 2, base=IKO(103).I2)
            sage: abs(spc._order_lll[0].det())
            1
        """
        B = self.iko.O0.basis()
        G = matrix(ZZ, 4, 4, [(x.conjugate() * y).reduced_trace()
                              for x in B for y in B])
        T = G.LLL_gram().T
        return T, T.inverse(), B

    def keygen(self) -> tuple[Mat, Mat]:
        r"""
        Return a key pair `(\mu, \varphi)`: a public vertex and a secret
        connection of degree `2^n` from :attr:`base` to it.

        EXAMPLES::

            sage: set_random_seed(3)
            sage: spc = SPC(IKO(103), 4)
            sage: μ, φ = spc.keygen()
            sage: IKO.degrd(φ), spc.is_connection(φ, μ)
            (16, True)
        """
        φ, μ = self.random_walk(self.base, self.n)
        return μ, φ

    def is_connection(self, γ: Mat, μ: Mat, bound: Int | None = None
                      ) -> bool:
        r"""
        Return whether ``γ`` is a connection from :attr:`base` to ``μ`` of
        degree a power of `2` at most ``bound``.

        INPUT:

        - ``γ`` -- matrix in `\mathrm{M}_2(\mathcal{O}_0)`

        - ``μ`` -- principal polarisation

        - ``bound`` -- (default: `2^n`) positive integer

        OUTPUT: boolean

        EXAMPLES::

            sage: set_random_seed(4)
            sage: spc = SPC(IKO(103), 4)
            sage: μ, φ = spc.keygen()
            sage: spc.is_connection(φ, μ), spc.is_connection(2 * φ, μ)
            (True, False)
            sage: spc.is_connection(2 * φ, μ, bound=2 ** 6)
            True
        """
        bound = 2 ** self.n if bound is None else bound
        iko = self.iko
        if not all(x in iko.O0 for x in γ.list()):
            return False
        N = IKO.degrd(γ)
        if N not in ZZ or N <= 0 or N > bound or N & (N - 1):
            return False
        return IKO.CT(γ) * μ * γ == N * self.base

    def gram(self, μ: Mat) -> Mat:
        r"""
        Return the Gram matrix of `2 Q_\mu` on `\mathcal{O}_0^2`.

        Coordinates of `v = (x, y) \in \mathcal{O}_0^2` are those of `x` and
        `y` in the basis `(1, i, \zeta, \xi)` of `\mathcal{O}_0`. The entry
        `(a, b)` is `\mathrm{trd}(e_a^* \mu e_b)`.

        INPUT:

        - ``μ`` -- Hermitian matrix

        OUTPUT: an `8 \times 8` integer matrix

        EXAMPLES::

            sage: spc = SPC(IKO(103), 2, base=IKO(103).I2)
            sage: G = spc.gram(spc.base); G.det().factor()
            103^4
        """
        E = self._unit_vectors()
        return matrix(ZZ, 8, 8, [self._herm(u, μ, v).reduced_trace()
                                 for u in E for v in E])

    def _unit_vectors(self) -> list:
        r"""
        Return the `\ZZ`-basis of `\mathcal{O}_0^2` used for coordinates.

        This is used by :meth:`gram`, :meth:`connections` and
        :meth:`element`.

        EXAMPLES::

            sage: len(SPC(IKO(103), 2, base=IKO(103).I2)._unit_vectors())
            8
        """
        B = self.iko.O0.basis()
        Z = self.iko.Hp(0)
        return [(b, Z) for b in B] + [(Z, b) for b in B]

    @staticmethod
    def _herm(u: tuple, μ: Mat, v: tuple):
        r"""
        Return `u^* \mu v` for `u, v \in \mathcal{O}_0^2` given as pairs.

        This is used by :meth:`gram` and :meth:`connections`.

        EXAMPLES::

            sage: iko = IKO(103); i = iko.O0.gen(1)
            sage: SPC._herm((i, 0), iko.I2, (i, 1))
            1
        """
        a = μ[0, 0] * v[0] + μ[0, 1] * v[1]
        b = μ[1, 0] * v[0] + μ[1, 1] * v[1]
        return u[0].conjugate() * a + u[1].conjugate() * b

    def element(self, c: vector) -> tuple:
        r"""
        Return the vector of `\mathcal{O}_0^2` with integer coordinates
        ``c``.

        INPUT:

        - ``c`` -- integer vector of length `8`

        OUTPUT: a pair of elements of `\mathcal{O}_0`

        EXAMPLES::

            sage: spc = SPC(IKO(103), 2, base=IKO(103).I2)
            sage: spc.element(vector(ZZ, [1, 0, 0, 0, 0, 1, 0, 0]))
            (1, i)
        """
        B = self.iko.O0.basis()
        return (sum(ZZ(x) * b for x, b in zip(c[:4], B)),
                sum(ZZ(x) * b for x, b in zip(c[4:], B)))

    def connections(self, μ: Mat, N: Int, first: bool = False,
                    stats: dict | None = None) -> list[Mat]:
        r"""
        Return all connections of degree ``N`` from :attr:`base` to ``μ``.

        This is the exhaustive search: list every `v_1` with `Q_\mu(v_1) =
        N s_0` by Fincke--Pohst enumeration in the rank-`8` lattice
        `\mathcal{O}_0^2`; for each, solve the `\ZZ`-linear system `v_1^*
        \mu v_2 = N r_0` and enumerate its solutions with `Q_\mu(v_2) = N
        t_0` in a lattice of rank at most `5`. The cost is dominated by the number of
        lattice vectors with `Q_\mu \le N s_0`, about `N^4 s_0^4 / p^2`.

        INPUT:

        - ``μ`` -- principal polarisation

        - ``N`` -- positive integer

        - ``first`` -- boolean (default: ``False``); stop at the first
          connection, trying the `v_1` in random order

        - ``stats`` -- (default: ``None``) dictionary; if given, it receives
          ``'ball'`` (vectors enumerated), ``'shell'`` (vectors `v_1` with
          `Q_\mu(v_1) = N s_0`) and ``'tried'`` (shell vectors processed)

        OUTPUT: a list of matrices (each `\gamma` and `-\gamma` and the
        compositions with automorphisms of :attr:`base` appear)

        EXAMPLES::

            sage: set_random_seed(5)
            sage: spc = SPC(IKO(103), 4, base=IKO(103).I2)
            sage: μ, φ = spc.keygen()
            sage: st = {}
            sage: sols = spc.connections(μ, 16, stats=st)
            sage: all(spc.is_connection(γ, μ) for γ in sols)
            True
            sage: st['shell'] <= st['ball']
            True
        """
        s0, r0, _, t0 = self.base.list()
        s0, t0 = ZZ(s0), ZZ(t0)
        target = vector(ZZ, [N * c for c in self.iko.change_basis(r0)])
        G = self.gram(μ)
        U = G.LLL_gram()
        Gr = U.T * G * U
        count, _, vecs = pari(Gr).qfminim(2 * N * s0, 0, 2)
        count = ZZ(count)
        if count == 0:
            vecs = []
        else:
            _, _, vecs = pari(Gr).qfminim(2 * N * s0, count, 2)
            V = matrix(ZZ, vecs)
            norms = (V.elementwise_product(Gr * V)).T * vector(ZZ, [1] * 8)
            keep = [k for k, x in enumerate(norms) if x == 2 * N * s0]
            vecs = (U * V.matrix_from_columns(keep)).columns()
        shell = vecs
        shell = shell + [-v for v in shell]
        if stats is not None:
            stats['ball'] = 2 * count
            stats['shell'] = len(shell)
        if first:
            shuffle(shell)
        E = self._unit_vectors()
        out = []
        tried = 0
        for v1 in shell:
            tried += 1
            x1 = self.element(v1)
            M = matrix(ZZ, [self.iko.change_basis(self._herm(x1, μ, e))
                            for e in E]).T
            sol = pari.matsolvemod(M, 0, pari(target).Col(), 1)
            if sol == 0:
                continue
            v20 = vector(ZZ, list(sol[0]))
            K = matrix(ZZ, sol[1]).T
            K = K.LLL()
            K = K.matrix_from_rows([i for i in range(K.nrows()) if K[i]])
            L5 = K.stack(v20).LLL()
            L5 = L5.matrix_from_rows([i for i in range(L5.nrows())
                                      if L5[i]])
            G5 = L5 * G * L5.T
            U5 = G5.LLL_gram()
            L5 = U5.T * L5
            G5 = L5 * G * L5.T
            c5, _, w = pari(G5).qfminim(2 * N * t0, 0, 2)
            if c5 == 0:
                continue
            _, _, w = pari(G5).qfminim(2 * N * t0, c5, 2)
            for c in matrix(ZZ, w).columns():
                for v2 in (c * L5, -c * L5):
                    if v2 * G * v2 == 2 * N * t0 and M * v2 == target:
                        x2 = self.element(v2)
                        out.append(self.iko.matrix(x1[0], x2[0],
                                                   x1[1], x2[1]))
            if first and out:
                break
        if stats is not None:
            stats['tried'] = tried
        return out


class Statement(SageObject):
    r"""
    The integer quadratic system of an SPC public key.

    Let `E_1, \ldots, E_{16}` be a basis of `\mathrm{M}_2(\mathcal{O}_0)`
    over `\ZZ` that is LLL-reduced for the quadratic form `Q(X) =
    \mathrm{trd}\,\mathrm{tr}(X^* \mu X)`. Every connection of degree `2^n`
    has `Q(\varphi) = 2^n\, \mathrm{trd}\,\mathrm{tr}(\mu_0)`, so its
    coordinates `w` in this basis are small (about `2^{n/2} / p^{1/4}`). The
    `6` integer coordinates of `\varphi^* \mu \varphi - 2^n \mu_0` (two
    diagonal entries and the `4` coordinates of the off-diagonal entry) are
    quadratic forms in `w`:

    .. MATH::

        f_j(w) = \sum_{i \le l} C_{j,(i,l)}\, w_i w_l = t_j,
        \qquad j = 1, \ldots, 6 .

    Any integer solution `w` is a connection of degree exactly `2^n`.

    INPUT:

    - ``spc`` -- an :class:`SPC` instance

    - ``μ`` -- principal polarisation (the public key)

    ATTRIBUTES:

    - ``E`` -- the reduced basis, a list of `16` matrices

    - ``T``, ``Tinv`` -- the change of basis from the standard basis
      (entry by entry, in the basis of `\mathcal{O}_0`) to ``E`` and its
      inverse

    - ``target`` -- the list `(t_1, \ldots, t_6)`, coordinates of
      `2^n \mu_0`

    - ``pairs`` -- the index pairs `(i, l)` with `i \le l`

    - ``C`` -- list of `6` dictionaries ``{(i, l): C_{j,(i,l)}}`` (non-zero
      coefficients only)

    EXAMPLES::

        sage: set_random_seed(1)
        sage: iko = IKO(103)
        sage: spc = SPC(iko, 4, base=iko.I2)
        sage: μ, φ = spc.keygen()
        sage: st = Statement(spc, μ); st
        SPC-Sign statement with 16 unknowns and 6 equations, p = 103, n = 4
        sage: w = st.x_of(φ)
        sage: st.check_integer(w)
        True
        sage: st.target
        [16, 16, 0, 0, 0, 0]
    """

    def __init__(self, spc: SPC, μ: Mat):
        r"""
        Initialise ``self``.

        See :class:`Statement` for the input.

        TESTS::

            sage: set_random_seed(2)
            sage: spc = SPC(IKO(103), 4)
            sage: μ, φ = spc.keygen()
            sage: st = Statement(spc, μ)
            sage: len(st.E), len(st.C), len(st.pairs)
            (16, 6, 136)
            sage: sum(st.E[k] * c for k, c in enumerate(st.x_of(φ))) == φ
            True
        """
        iko = spc.iko
        self.iko, self.spc, self.μ = iko, spc, μ
        Z = iko.Hp(0)
        E = []
        for pos in range(4):
            for b in iko.O0.basis():
                ent = [Z] * 4
                ent[pos] = b
                E.append(iko.matrix(*ent))
        G16 = matrix(ZZ, 16, 16, [(IKO.CT(X) * μ * Y).trace().reduced_trace()
                                  for X in E for Y in E])
        self.T = G16.LLL_gram().T
        self.Tinv = self.T.inverse()
        self.E = [sum(int(self.T[r, c]) * E[c] for c in range(16))
                  for r in range(16)]
        self.target = self.coords(2 ** spc.n * spc.base)
        f = [self.coords(IKO.CT(X) * μ * X) for X in self.E]
        self.pairs = [(i, l) for i in range(16) for l in range(i, 16)]
        self.C = [dict() for _ in range(6)]
        for (i, l) in self.pairs:
            if i == l:
                v = f[i]
            else:
                X, Y = self.E[i], self.E[l]
                v = [a - b - c for a, b, c in
                     zip(self.coords(IKO.CT(X + Y) * μ * (X + Y)),
                         f[i], f[l])]
            for j in range(6):
                if v[j]:
                    self.C[j][(i, l)] = int(v[j])

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: iko = IKO(103)
            sage: Statement(SPC(iko, 4, base=iko.I2), iko.I2)
            SPC-Sign statement with 16 unknowns and 6 equations, p = 103, n = 4
        """
        return (f"SPC-Sign statement with 16 unknowns and 6 equations, "
                f"p = {self.iko.p}, n = {self.spc.n}")

    def coords(self, M: Mat) -> list[int]:
        r"""
        Return the `6` integer coordinates of a Hermitian matrix ``M`` in
        `\mathrm{M}_2(\mathcal{O}_0)`.

        These are the two diagonal entries, then the coordinates of the
        top-right entry in the basis of `\mathcal{O}_0`.

        EXAMPLES::

            sage: iko = IKO(103)
            sage: st = Statement(SPC(iko, 4, base=iko.I2), iko.I2)
            sage: st.coords(3 * iko.I2)
            [3, 3, 0, 0, 0, 0]
        """
        c = self.iko.change_basis(M[0, 1])
        return [int(M[0, 0]), int(M[1, 1])] + [int(x) for x in c]

    def x_of(self, φ: Mat) -> list[int]:
        r"""
        Return the coordinates of ``φ`` in the reduced basis :attr:`E`.

        INPUT:

        - ``φ`` -- matrix in `\mathrm{M}_2(\mathcal{O}_0)`

        OUTPUT: list of `16` integers

        EXAMPLES::

            sage: iko = IKO(103)
            sage: st = Statement(SPC(iko, 4, base=iko.I2), iko.I2)
            sage: w = st.x_of(iko.I2)
            sage: sum(st.E[k] * c for k, c in enumerate(w)) == iko.I2
            True

        TESTS::

            sage: Z = iko.Hp(0)
            sage: st.x_of(iko.matrix(iko.Hp(1) / 3, Z, Z, iko.Hp(1)))
            Traceback (most recent call last):
            ...
            ValueError: φ is not in M2(O0)
        """
        if not all(x in self.iko.O0 for x in φ.list()):
            raise ValueError("φ is not in M2(O0)")
        v = vector(ZZ, [c for x in φ.list()
                        for c in self.iko.change_basis(x)])
        return [int(c) for c in v * self.Tinv]

    def check_integer(self, w: list) -> bool:
        r"""
        Return whether `f_j(w) = t_j` over `\ZZ` for `j = 1, \ldots, 6`.

        INPUT:

        - ``w`` -- list of `16` integers

        OUTPUT: boolean

        EXAMPLES::

            sage: set_random_seed(1)
            sage: iko = IKO(103)
            sage: spc = SPC(iko, 4, base=iko.I2)
            sage: μ, φ = spc.keygen()
            sage: st = Statement(spc, μ)
            sage: w = st.x_of(φ)
            sage: st.check_integer(w)
            True
            sage: st.check_integer([w[0] + 1] + w[1:])
            False
        """
        y = {(i, l): w[i] * w[l] for (i, l) in self.pairs}
        return all(sum(c * y[k] for k, c in self.C[j].items())
                   == self.target[j] for j in range(6))


class SPCSign(SageObject):
    r"""
    The SPC-Sign signature scheme.

    The public key is a vertex `\mu`, the secret key a connection `\varphi`
    of degree `2^n` from the base `\mu_0` to `\mu`. A signature is a
    Fiat--Shamir proof (VOLE-in-the-head over `\ZZ`, with grinding) that the
    signer knows an integer solution of the :class:`Statement` of `\mu`.

    INPUT:

    - ``spc`` -- an :class:`SPC` instance (the public parameters)

    - ``N`` -- (default: ``256``) parties per repetition, a power of `2`

    - ``tau`` -- (default: ``None``) repetitions; if ``None``,
      `\lceil (128 - \mathrm{grind}) / \log_2 N \rceil`

    - ``grind`` -- (default: ``16``) grinding bits

    EXAMPLES::

        sage: set_random_seed(5)
        sage: iko = IKO(103)
        sage: S = SPCSign(SPC(iko, 4, base=iko.I2), N=16); S
        SPC-Sign over A₀, p = 103, n = 4, N = 16, grind = 16
        sage: μ, φ = S.keygen()
        sage: σ = S.sign(b'msg', μ, φ)
        sage: S.verify(b'msg', μ, σ)
        True
        sage: S.verify(b'msg', iko.I2, σ)
        False
    """

    def __init__(self, spc: SPC, N: Int = 256, tau: Int | None = None,
                 grind: Int = 16):
        r"""
        Initialise ``self``.

        See :class:`SPCSign` for the input.

        TESTS::

            sage: iko = IKO(103)
            sage: S = SPCSign(SPC(iko, 4, base=iko.I2), N=16)
            sage: S.N, S.tau, S.grind
            (16, None, 16)
        """
        self.spc, self.N, self.tau, self.grind = spc, int(N), tau, int(grind)
        self._provers = {}

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: iko = IKO(103)
            sage: SPCSign(SPC(iko, 4, base=iko.I2))
            SPC-Sign over A₀, p = 103, n = 4, N = 256, grind = 16
        """
        return (f"SPC-Sign over A₀, p = {self.spc.iko.p}, n = {self.spc.n}, "
                f"N = {self.N}, grind = {self.grind}")

    def proof_system(self, μ: Mat):
        r"""
        Return the proof system (an ``IntSign`` instance) for the public
        key ``μ``.

        It is built once per key (the reduced basis and the check prime
        depend on `\mu`) and cached.

        EXAMPLES::

            sage: iko = IKO(103)
            sage: S = SPCSign(SPC(iko, 4, base=iko.I2), N=16)
            sage: P = S.proof_system(iko.I2)
            sage: P.st
            SPC-Sign statement with 16 unknowns and 6 equations, p = 103, n = 4
            sage: S.proof_system(iko.I2) is P
            True
        """
        from spcsign.zk_int import IntSign
        key = tuple(str(x) for x in μ.list())
        if key not in self._provers:
            self._provers[key] = IntSign(Statement(self.spc, μ), None,
                                         self.N, self.tau, self.grind)
        return self._provers[key]

    def keygen(self) -> tuple[Mat, Mat]:
        r"""
        Return a key pair `(\mu, \varphi)`: the public key and the secret
        connection.

        This is :meth:`SPC.keygen`.

        EXAMPLES::

            sage: set_random_seed(6)
            sage: iko = IKO(103)
            sage: S = SPCSign(SPC(iko, 4, base=iko.I2))
            sage: μ, φ = S.keygen()
            sage: S.spc.is_connection(φ, μ)
            True
        """
        return self.spc.keygen()

    def sign(self, msg: bytes, μ: Mat, φ: Mat) -> dict:
        r"""
        Return a signature of ``msg`` under the key pair ``(μ, φ)``.

        INPUT:

        - ``msg`` -- bytes

        - ``μ`` -- the public key

        - ``φ`` -- the secret key, a connection of degree `2^n` to ``μ``

        OUTPUT: dictionary (see ``IntSign.sign``)

        EXAMPLES::

            sage: set_random_seed(7)
            sage: iko = IKO(103)
            sage: S = SPCSign(SPC(iko, 4, base=iko.I2), N=16)
            sage: μ, φ = S.keygen()
            sage: σ = S.sign(b'msg', μ, φ)
            sage: S.verify(b'msg', μ, σ)
            True

        TESTS::

            sage: S.sign(b'msg', μ, 2 * φ)
            Traceback (most recent call last):
            ...
            ValueError: φ is not a connection of degree 2^n to μ
        """
        P = self.proof_system(μ)
        w = P.st.x_of(φ)
        if not P.st.check_integer(w):
            raise ValueError("φ is not a connection of degree 2^n to μ")
        return P.sign(msg, w)

    def verify(self, msg: bytes, μ: Mat, sig: dict) -> bool:
        r"""
        Return whether ``sig`` is a valid signature of ``msg`` for the
        public key ``μ``.

        EXAMPLES::

            sage: set_random_seed(8)
            sage: iko = IKO(103)
            sage: S = SPCSign(SPC(iko, 4, base=iko.I2), N=16)
            sage: μ, φ = S.keygen()
            sage: σ = S.sign(b'msg', μ, φ)
            sage: S.verify(b'msg', μ, σ), S.verify(b'other', μ, σ)
            (True, False)
        """
        return self.proof_system(μ).verify(msg, sig)

    def size_bits(self, μ: Mat, N: Int | None = None) -> Int:
        r"""
        Return the signature size in bits for the public key ``μ``, with a
        seed tree for the opened seeds.

        INPUT:

        - ``μ`` -- the public key

        - ``N`` -- (default: :attr:`N`) parties per repetition

        EXAMPLES::

            sage: set_random_seed(9)
            sage: iko = IKO(103)
            sage: S = SPCSign(SPC(iko, 4, base=iko.I2))
            sage: μ, φ = S.keygen()
            sage: S.size_bits(μ) > S.size_bits(μ, 2 ** 12) > 0
            True
        """
        return self.proof_system(μ).size_bits(N)
