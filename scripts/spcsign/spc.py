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
"""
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
