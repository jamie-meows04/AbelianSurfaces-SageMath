r"""
The genus-2 SQIsign identification protocol, without a response

This module has every step of the identification protocol of the genus-2
SQIsign design over `\mathcal{A}_0 = \mathcal{E}_0 \times \mathcal{E}_0` with
`\ell = 2` except the response: key generation, commitment, challenge and
verification. A secure response, an isogeny from the public key to the
challenge surface which reveals nothing about the secret key, is not known
yet (a `\mathrm{KLPT}^2` response is far too long, and the short direct
response of :mod:`sqisign2_toy` reveals the secret key). Any response can be
checked with :meth:`SQIsign2.verify`, which is built on
:meth:`SQIsign2.verify_isogeny`.

Isogenies are encoded by matrices `\varphi \in \mathrm{M}_2(\mathcal{O}_0)`
and polarisations by Hermitian matrices `\lambda` (see :class:`IKO`). Kernels
of `(2^e, 2^e)`-isogenies from `\mathcal{A}_0` are drawn in *graph form*

.. MATH::

    \langle 2^{a-e}(P_1 + s_{11} Q_1 + s_{12} Q_2),\
    2^{a-e}(P_2 + s_{12} Q_1 + s_{22} Q_2) \rangle

for a symmetric matrix `S = (s_{ij})` modulo `2^e`, in the symplectic basis
`P_1 = (P, 0), P_2 = (0, P), Q_1 = (Q, 0), Q_2 = (0, Q)` of
`\mathcal{A}_0[2^a]`, where `2^a \| p + 1` and `(P, Q)` is the basis of
:meth:`IKO._torsion_basis`. Such kernels are maximal isotropic and cyclic of
type `(2^e, 2^e)`.

EXAMPLES::

    sage: set_random_seed(0)
    sage: Σ = SQIsign2(IKO(6143), 3, 4, 4); Σ
    Genus-2 SQIsign without response over A₀, p = 6143,
    (e_sk, e_com, e_chl) = (3, 4, 4)
    sage: pk, sk = Σ.keygen()
    sage: φ_com, com_secret = Σ.commit(sk)
    sage: φ_chl, λ_chl, A_chl = Σ.challenge(φ_com)
    sage: IKO.degrd(φ_chl), Σ.iko.is_polarisation(λ_chl)
    (16, True)

A response is a list of kernels from ``pk``; the trivial one is rejected::

    sage: Σ.verify(pk, A_chl, [()])
    False
"""

# ****************************************************************************
#       Distributed under the terms of the GNU General Public License (GPL)
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from __future__ import annotations

from collections.abc import Iterable

from sage.matrix.constructor import matrix
from sage.rings.finite_rings.integer_mod_ring import Zmod
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.structure.sage_object import SageObject

try:
    from .abelian_surfaces import (AbelianSurface, AbelianSurfaceHom,
                                   EllipticProduct, Int, KernelGens,
                                   SurfacePoint)
    from .klpt2 import IKO, Mat
except ImportError:
    from abelian_surfaces import (AbelianSurface, AbelianSurfaceHom,
                                  EllipticProduct, Int, KernelGens,
                                  SurfacePoint)
    from klpt2 import IKO, Mat


class SQIsign2(SageObject):
    r"""
    The genus-2 SQIsign identification protocol without a response, for
    `\ell = 2`.

    INPUT:

    - ``iko`` -- an :class:`IKO` for a prime `p \equiv 7 \pmod 8`

    - ``e_sk``, ``e_com``, ``e_chl`` -- positive integers, the exponents of
      the reduced degrees of the secret, commitment and challenge isogenies;
      `e_\mathrm{sk}` and `e_\mathrm{com} + e_\mathrm{chl}` must be at most
      `a`, where `2^a \| p + 1`

    EXAMPLES::

        sage: Σ = SQIsign2(IKO(6143), 3, 4, 4)
        sage: Σ.a
        11

    TESTS::

        sage: SQIsign2(IKO(6143), 3, 6, 6)
        Traceback (most recent call last):
        ...
        ValueError: e_com + e_chl = 12 exceeds a = 11
        sage: SQIsign2(IKO(6143), 0, 4, 4)
        Traceback (most recent call last):
        ...
        ValueError: the exponents must be positive
    """

    def __init__(self, iko: IKO, e_sk: Integer, e_com: Integer,
                 e_chl: Integer):
        r"""
        Initialise ``self``.

        See :class:`SQIsign2` for the input.

        EXAMPLES::

            sage: Σ = SQIsign2(IKO(6143), 3, 4, 4)
            sage: Σ.e_sk, Σ.e_com, Σ.e_chl
            (3, 4, 4)
        """
        a, P, Q, _ = iko._torsion_basis()
        self.e_sk, self.e_com, self.e_chl = ZZ(e_sk), ZZ(e_com), ZZ(e_chl)
        if min(self.e_sk, self.e_com, self.e_chl) < 1:
            raise ValueError("the exponents must be positive")
        if self.e_sk > a:
            raise ValueError(f"e_sk = {self.e_sk} exceeds a = {a}")
        if self.e_com + self.e_chl > a:
            raise ValueError(f"e_com + e_chl = {self.e_com + self.e_chl} "
                             f"exceeds a = {a}")
        self.iko = iko
        self.a = a
        A0, Z = iko.A0, 0 * P
        self._basis = (A0(P, Z), A0(Z, P), A0(Q, Z), A0(Z, Q))

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: SQIsign2(IKO(6143), 3, 4, 4)
            Genus-2 SQIsign without response over A₀, p = 6143,
            (e_sk, e_com, e_chl) = (3, 4, 4)
        """
        return (f"Genus-2 SQIsign without response over A₀, "
                f"p = {self.iko.p},\n(e_sk, e_com, e_chl) = "
                f"({self.e_sk}, {self.e_com}, {self.e_chl})")

    # ------------------------------------------------------------------
    # Kernels in graph form
    # ------------------------------------------------------------------

    @staticmethod
    def _random_graph(e: Integer) -> tuple[Integer, Integer, Integer]:
        r"""
        Return a random symmetric matrix `(s_{11}, s_{12}, s_{22})` modulo
        `2^e`.

        This is used by :meth:`keygen`, :meth:`commit` and :meth:`challenge`.

        EXAMPLES::

            sage: S = SQIsign2._random_graph(5)
            sage: len(S), all(0 <= s < 32 for s in S)
            (3, True)
        """
        return tuple(ZZ.random_element(2 ** e) for _ in range(3))

    def _graph_kernel(self, S: tuple, e: Integer) -> tuple:
        r"""
        Return the generators of order `2^e` of the kernel in graph form
        with matrix ``S`` (see the module documentation).

        This is used by :meth:`keygen`, :meth:`commit`, :meth:`challenge`
        and :meth:`DirectResponseSQIsign2.respond`.

        EXAMPLES::

            sage: Σ = SQIsign2(IKO(6143), 3, 4, 4)
            sage: G = Σ._graph_kernel((1, 2, 3), 5)
            sage: [Σ.iko.A0._order_of(R) for R in G]
            [32, 32]
        """
        s11, s12, s22 = S
        c = 2 ** (self.a - e)
        P1, P2, Q1, Q2 = self._basis
        return (c * (P1 + s11 * Q1 + s12 * Q2), c * (P2 + s12 * Q1 + s22 * Q2))

    def _graph_of_matrix(self, φ: Mat, e: Integer) -> tuple:
        r"""
        Return the graph matrix `S` modulo `2^e` of the kernel of the
        isogeny `\mathcal{A}_0 \to \mathcal{A}_0` encoded by ``φ``.

        The kernel must be in graph form of level `2^e`, as for matrices
        built from :meth:`_graph_kernel`.

        This is used by :meth:`challenge` and
        :meth:`DirectResponseSQIsign2.respond`.

        EXAMPLES::

            sage: Σ = SQIsign2(IKO(6143), 3, 4, 4)
            sage: φ = Σ.iko.isogeny_to_matrix(Σ._graph_kernel((1, 2, 3), 5))
            sage: Σ._graph_of_matrix(φ, 5)
            (1, 2, 3)
        """
        G = self.iko._kernel_coordinates(φ, 2)
        basis = IKO._subgroup_basis(G)
        if len(basis) != 2:
            raise ValueError("the kernel is not of type (2^e, 2^e)")
        R = Zmod(2 ** e)
        c = 2 ** (self.a - e)
        vs = [[ZZ(t) // c for t in v] for v in basis]
        X = matrix(R, [[v[0] for v in vs], [v[2] for v in vs]])
        Y = matrix(R, [[v[1] for v in vs], [v[3] for v in vs]])
        if not X.is_invertible():
            raise ValueError("the kernel is not in graph form")
        S = Y * ~X
        return (ZZ(S[0, 0]), ZZ(S[0, 1]), ZZ(S[1, 1]))

    @staticmethod
    def _meets_trivially(S: tuple, T: tuple) -> bool:
        r"""
        Return whether the `2`-torsion of the graph kernels of ``S`` and
        ``T`` meet trivially, i.e., whether `\det(S - T)` is odd.

        Then the composite of the dual of one isogeny with the other does
        not backtrack at `\mathcal{A}_0`.

        This is used by :meth:`commit`.

        EXAMPLES::

            sage: f = SQIsign2._meets_trivially
            sage: f((1, 0, 1), (0, 0, 0)), f((1, 0, 0), (0, 0, 0))
            (True, False)
        """
        d = ((S[0] - T[0]) * (S[2] - T[2]) - (S[1] - T[1]) ** 2)
        return d % 2 == 1

    # ------------------------------------------------------------------
    # The protocol
    # ------------------------------------------------------------------

    def keygen(self) -> tuple[AbelianSurface, tuple]:
        r"""
        Return a key pair ``(A_pk, (φ_sk, λ_sk, S_sk, φ_sk_isogeny))``.

        The secret isogeny `\varphi_\mathrm{sk}: (\mathcal{A}_0, \lambda_0)
        \to (\mathcal{A}_\mathrm{pk}, \lambda_0)` has a random kernel in
        graph form of level `2^{e_\mathrm{sk}}`; `\lambda_\mathrm{sk}` is
        the polarisation of its codomain in the IKO model.

        EXAMPLES::

            sage: Σ = SQIsign2(IKO(6143), 3, 4, 4)
            sage: pk, (φ_sk, λ_sk, S_sk, ψ) = Σ.keygen()
            sage: IKO.degrd(φ_sk), Σ.iko.is_polarisation(λ_sk)
            (8, True)
            sage: ψ.codomain() is pk
            True
        """
        iko = self.iko
        S = self._random_graph(self.e_sk)
        K = self._graph_kernel(S, self.e_sk)
        φ_sk = iko.isogeny_to_matrix(K)
        ψ = iko.A0.isogeny(K)
        λ_sk = IKO.codomain(φ_sk, iko.I2)
        return ψ.codomain(), (φ_sk, λ_sk, S, ψ)

    def commit(self, sk: tuple) -> tuple[Mat, tuple]:
        r"""
        Return the commitment matrix `\varphi_\mathrm{com}` and the
        prover's commitment secret (its graph matrix).

        The kernel is a random graph kernel of level `2^{e_\mathrm{com}}`
        whose `2`-torsion meets that of `\ker \varphi_\mathrm{sk}`
        trivially, so that the response does not backtrack at
        `\mathcal{A}_0`.

        EXAMPLES::

            sage: Σ = SQIsign2(IKO(6143), 3, 4, 4)
            sage: pk, sk = Σ.keygen()
            sage: φ_com, S_com = Σ.commit(sk)
            sage: IKO.degrd(φ_com)
            16
        """
        S_sk = sk[2]
        while True:
            S = self._random_graph(self.e_com)
            if self._meets_trivially(S, S_sk):
                break
        φ_com = self.iko.isogeny_to_matrix(self._graph_kernel(S, self.e_com))
        return φ_com, S

    def challenge(self, φ_com: Mat) -> tuple[Mat, Mat, AbelianSurface]:
        r"""
        Return a challenge ``(φ_chl, λ_chl, A_chl)`` for the commitment
        matrix ``φ_com``.

        This is the verifier's side: `\ker(\varphi_\mathrm{chl} \circ
        \varphi_\mathrm{com})` is a random lift of the graph kernel of
        `\varphi_\mathrm{com}` to level `2^{e_\mathrm{com} + e_\mathrm{chl}}`,
        so `\varphi_\mathrm{chl}` does not backtrack. ``A_chl`` is the
        codomain of the geometric challenge isogeny, computed from
        `\mathcal{A}_\mathrm{com}` with :meth:`IKO.matrix_to_isogeny`.

        EXAMPLES::

            sage: Σ = SQIsign2(IKO(6143), 3, 4, 4)
            sage: pk, sk = Σ.keygen()
            sage: φ_com, _ = Σ.commit(sk)
            sage: φ_chl, λ_chl, A_chl = Σ.challenge(φ_com)
            sage: IKO.degrd(φ_chl), Σ.iko.is_polarisation(λ_chl)
            (16, True)
        """
        iko = self.iko
        S_com = self._graph_of_matrix(φ_com, self.e_com)
        lift = self._random_graph(self.e_chl)
        S = tuple(s + 2 ** self.e_com * t for s, t in zip(S_com, lift))
        φ_cc = iko.isogeny_to_matrix(
            self._graph_kernel(S, self.e_com + self.e_chl))
        φ_chl = φ_cc * IKO.inverse(φ_com)
        φ_chl.set_immutable()
        λ_com = IKO.codomain(φ_com, iko.I2)
        λ_chl = IKO.codomain(φ_chl, λ_com)
        com_isogeny = iko.matrix_to_isogeny(φ_com)
        A_chl = iko.matrix_to_isogeny(φ_chl, φ_com, com_isogeny).codomain()
        return φ_chl, λ_chl, A_chl

    def verify(self, pk: AbelianSurface, A_chl: AbelianSurface,
               kernels: Iterable[KernelGens], degree: Int | None = None,
               method: str = 'standard') -> bool:
        r"""
        Return whether the response with kernels ``kernels`` is accepted.

        This is :meth:`verify_isogeny` from ``pk`` to ``A_chl``: every block
        must be a polarised isogeny, the composite must not factor through
        `[2]`, have reduced degree ``degree`` if given, and end at a surface
        isomorphic to ``A_chl``; with ``method='no_products'``, it must also
        avoid products of elliptic curves.

        INPUT:

        - ``pk`` -- the public key surface

        - ``A_chl`` -- the challenge surface

        - ``kernels`` -- list of kernel generators, as in
          :meth:`isogeny_from_kernels`

        - ``degree`` -- integer or ``None`` (default); the expected reduced
          degree of the response

        - ``method`` -- string (default: ``'standard'``); see
          :meth:`verify_isogeny`

        OUTPUT: boolean

        EXAMPLES:

        Any isogeny can be checked this way, e.g., the commitment isogeny
        from `\mathcal{A}_0`::

            sage: set_random_seed(0)
            sage: Σ = SQIsign2(IKO(6143), 3, 4, 4)
            sage: pk, sk = Σ.keygen()
            sage: φ_com, S_com = Σ.commit(sk)
            sage: K = Σ._graph_kernel(S_com, Σ.e_com)
            sage: A_com = Σ.iko.A0.isogeny(K).codomain()
            sage: Σ.verify(Σ.iko.A0, A_com, [K], degree=2^4)
            True
            sage: Σ.verify(Σ.iko.A0, A_com, [K], degree=2^3)
            False
        """
        return SQIsign2.verify_isogeny(pk, A_chl, kernels, degree=degree,
                                       method=method)

    # ------------------------------------------------------------------
    # Verification of isogenies
    # ------------------------------------------------------------------

    @staticmethod
    def _transport_point(C: AbelianSurface, P: SurfacePoint) -> SurfacePoint:
        r"""
        Return the point ``P`` as a point of ``C``.

        ``P`` lies on a surface equal to ``C`` (the same curve equation, or
        the same pair of elliptic curves) but possibly a different Python
        object, e.g., the codomain of the same chain computed by the prover.
        Only coordinates are used, as in a transmitted response.

        This is used by :meth:`isogeny_from_kernels`.

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: P = iko.A0.random_element()
            sage: A = EllipticProduct(*iko.A0.cartesian_factors())
            sage: SQIsign2._transport_point(A, P) == A(*(list(Q) for Q in P))
            True
        """
        if isinstance(C, EllipticProduct):
            return C(*(list(Q) for Q in P))
        return C.base_change_point(P)

    @staticmethod
    def isogeny_from_kernels(A: AbelianSurface,
                             kernels: Iterable[KernelGens],
                             check: bool = True) -> AbelianSurfaceHom:
        r"""
        Return the composite of the isogenies with kernels ``kernels``,
        starting from ``A``.

        The first kernel is a tuple of points of ``A``, and the `k`-th one
        consists of points of the codomain of the first `k - 1` isogenies, in
        the form accepted by :meth:`AbelianSurface.isogeny`. This is how a
        `(2^N, 2^N)`-isogeny with `2^N > p + 1` can be sent: in blocks of
        reduced degree at most `2^a`, where `\mathcal{A}[2^a]` is rational.
        Points of later kernels may be given on another copy of the
        intermediate surface; they are read off by their coordinates.

        INPUT:

        - ``A`` -- the domain

        - ``kernels`` -- a nonempty list of kernel generators

        - ``check`` -- boolean (default: ``True``); passed to
          :meth:`AbelianSurface.isogeny`, which then checks that each kernel
          is maximal isotropic

        OUTPUT: an :class:`AbelianSurfaceHom`

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: A0 = iko.A0
            sage: P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(2^4)
            sage: f = A0.isogeny((P1 + Q2, P2 + Q1 + 3 * Q2))
            sage: R1, R2, S1, S2 = f.codomain().symplectic_torsion_basis(2^4)
            sage: K2 = (R1 + S1 + S2, R2 + S1 + 5 * S2)
            sage: K1 = (P1 + Q2, P2 + Q1 + 3 * Q2)
            sage: ψ = SQIsign2.isogeny_from_kernels(A0, [K1, K2])
            sage: ψ.reduced_degree()
            256
            sage: ψ.codomain() == f.codomain().isogeny(K2).codomain()
            True
        """
        kernels = list(kernels)
        if not kernels:
            raise ValueError("at least one kernel is needed")
        ψ = None
        C = A
        for gens in kernels:
            gens = tuple(SQIsign2._transport_point(C, P) for P in gens)
            step = C.isogeny(gens, check=check)
            ψ = step if ψ is None else step * ψ
            C = step.codomain()
        return ψ

    @staticmethod
    def is_primitive(ψ: AbelianSurfaceHom, strict: bool = False) -> bool:
        r"""
        Return whether the isogeny ``ψ`` does not factor through
        multiplication by `2`.

        This is the dimension-2 analogue of a non-backtracking chain. If two
        consecutive `(2,2)`-steps of a chain backtrack, i.e., the second is
        the dual of the first, then the chain contains `[2]`, so `\psi = \psi'
        \circ [2]` and `\psi` kills `\mathcal{A}[2]`. Conversely, `\psi`
        factors through `[2]` exactly when `\mathcal{A}[2] \subseteq \ker
        \psi`. The test evaluates ``ψ`` on the `15` points of order `2`,
        which come from the Weierstraß points (or the `2`-torsion of the
        elliptic curves), so no points are counted.

        Unlike in dimension 1, a primitive chain need not have kernel
        `(\ZZ/2^N\ZZ)^2`: a step whose kernel meets the kernel of the dual
        of the previous step in a group of order `2` gives a kernel of type
        `(2^N, 2^{N-f}, 2^f)`, as in :meth:`IKO.matrix_to_isogeny`. Of the `15`
        steps out of a surface, one backtracks, `6` do this and `8` keep the
        kernel of type `(2^N, 2^N)`. With ``strict``, only the last kind is
        accepted, as needed for the hash function of Castryck--Decru--Smith,
        where the other kinds give trivial collisions. For a polarised
        `(2^N, 2^N)`-isogeny the kernel is `(\ZZ/2^N\ZZ)^2` exactly when
        `\psi(\mathcal{A}[2])` has order `4`.

        This is used by :meth:`verify_isogeny`.

        INPUT:

        - ``ψ`` -- an :class:`AbelianSurfaceHom`

        - ``strict`` -- boolean (default: ``False``); whether to require
          kernel `(\ZZ/2^N\ZZ)^2` for a polarised `(2^N, 2^N)`-isogeny

        OUTPUT: boolean

        EXAMPLES::

            sage: iko = IKO(6143)
            sage: A0 = iko.A0
            sage: P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(2^4)
            sage: f = A0.isogeny((P1 + Q2, P2 + Q1 + 3 * Q2))
            sage: SQIsign2.is_primitive(f)
            True

        Going on with the kernel of the dual isogeny backtracks::

            sage: g = f.codomain().isogeny(tuple(f(T) for T in (P1, P2)))
            sage: SQIsign2.is_primitive(g * f)
            False

        A kernel of type `(4, 2, 2)`, whose two steps share one point with the
        kernel of the dual::

            sage: P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(4)
            sage: h = A0.isogeny((P1, 2 * P2, 2 * Q2))
            sage: f = SQIsign2.is_primitive
            sage: f(h), f(h, strict=True)
            (True, False)
        """
        images = [ψ(T) for T in ψ.domain().points_of_order_2()]
        if not strict:
            return any(images)
        span = {ψ.codomain().zero()}
        for R in images:
            span |= {S + R for S in span}
        return len(span) == 4

    @staticmethod
    def verify_isogeny(A: AbelianSurface, B: AbelianSurface,
                       kernels: Iterable[KernelGens],
                       degree: Int | None = None,
                       method: str = 'standard',
                       primitive: bool = True) -> bool:
        r"""
        Return whether ``kernels`` describe a valid polarised isogeny from
        ``A`` to a surface isomorphic to ``B``.

        This is the verification of a response in a SQIsign-like protocol,
        with ``A`` the public key surface and ``B`` the challenge surface. The
        response is a list of kernels as in :meth:`isogeny_from_kernels`, so
        that responses longer than the rational torsion can be sent in
        blocks. The checks are:

        1. each kernel is a maximal isotropic subgroup of the stated shape,
           so that every block is a polarised isogeny between principally
           polarised surfaces (this is checked by
           :meth:`AbelianSurface.isogeny`);
        2. if ``degree`` is given, the reduced degree is ``degree``;
        3. if ``primitive``, the composite does not factor through `[2]`
           (:meth:`is_primitive`); in particular no two consecutive steps,
           e.g., at the junction of two blocks, backtrack;
        4. the final codomain is isomorphic to ``B``, as a principally
           polarised surface (:meth:`AbelianSurface.is_isomorphic`, which
           compares Igusa--Clebsch invariants of Jacobians and
           `j`-invariants of products);
        5. for ``method='no_products'``, no intermediate surface of the
           chain of `(2,2)`-isogenies is a product of elliptic curves. A
           response that walks through products can leak the endomorphism
           rings of their factors across several signatures. The endpoints
           ``A`` and ``B`` are not tested.

        Invalid kernels make the function return ``False`` rather than raise.

        INPUT:

        - ``A``, ``B`` -- principally polarised abelian surfaces

        - ``kernels`` -- list of kernel generators

        - ``degree`` -- integer or ``None`` (default); the expected reduced
          degree

        - ``method`` -- string (default: ``'standard'``); ``'standard'`` or
          ``'no_products'``

        - ``primitive`` -- boolean (default: ``True``); whether to reject
          isogenies that factor through `[2]`

        OUTPUT: boolean

        EXAMPLES:

        A response in two blocks from a product of elliptic curves::

            sage: set_random_seed(0)
            sage: iko = IKO(6143)
            sage: A0 = iko.A0
            sage: P1, P2, Q1, Q2 = A0.symplectic_torsion_basis(2^4)
            sage: K1 = (P1 + Q2, P2 + Q1 + 3 * Q2)
            sage: f = A0.isogeny(K1)
            sage: R1, R2, S1, S2 = f.codomain().symplectic_torsion_basis(2^4)
            sage: K2 = (R1 + S1 + S2, R2 + S1 + 5 * S2)
            sage: B = f.codomain().isogeny(K2).codomain()
            sage: SQIsign2.verify_isogeny(A0, B, [K1, K2], degree=2^8)
            True
            sage: SQIsign2.verify_isogeny(A0, B, [K1, K2],
            ....:                         method='no_products')
            True

        Wrong degree, wrong codomain, invalid kernel, backtracking::

            sage: SQIsign2.verify_isogeny(A0, B, [K1, K2], degree=2^7)
            False
            sage: SQIsign2.verify_isogeny(A0, f.codomain(), [K1, K2])
            False
            sage: SQIsign2.verify_isogeny(A0, B, [(P1, P2 + Q1)])
            False
            sage: back = tuple(f(T) for T in (P1, P2))
            sage: C = f.codomain().isogeny(back).codomain()
            sage: SQIsign2.verify_isogeny(A0, C, [K1, back])
            False
            sage: SQIsign2.verify_isogeny(A0, C, [K1, back], primitive=False)
            True

        A chain through a product of elliptic curves. By Kani's lemma, the
        kernel `\{(\sigma(P), \gamma(P))\}` of a `3`-isogeny `\sigma` and the
        endomorphism `\gamma = 5 + 2i` of degree `29 = 2^5 - 3` gives a
        `(2^5, 2^5)`-isogeny which ends at a product; a second block goes on
        from it::

            sage: R.<x> = GF(6143)[]
            sage: F.<ω> = GF((6143, 2), modulus=x^2 + 1)
            sage: E = EllipticCurve(F, [-1, 0])
            sage: T = [T for T in E(0).division_points(3) if T][0]
            sage: σ = E.isogeny(T)
            sage: P, Q = E.torsion_basis(2^5)
            sage: def γ(R):
            ....:     return 5 * R + 2 * (E(-R[0], ω * R[1]) if R else R)
            sage: X = EllipticProduct(σ.codomain(), E)
            sage: L1 = (X(σ(P), γ(P)), X(σ(Q), γ(Q)))
            sage: g = X.isogeny(L1)
            sage: Y = g.codomain(); isinstance(Y, EllipticProduct)
            True
            sage: U1, U2, V1, V2 = Y.symplectic_torsion_basis(2^3)
            sage: L2 = (U1 + V1 + V2, U2 + V1 + 3 * V2)
            sage: Z = Y.isogeny(L2).codomain()
            sage: SQIsign2.verify_isogeny(X, Z, [L1, L2])
            True
            sage: SQIsign2.verify_isogeny(X, Z, [L1, L2], method='no_products')
            False

        TESTS::

            sage: SQIsign2.verify_isogeny(A0, B, [K1, K2], method='fast')
            Traceback (most recent call last):
            ...
            ValueError: unknown method 'fast'
        """
        if method not in ('standard', 'no_products'):
            raise ValueError(f"unknown method {method!r}")
        try:
            ψ = SQIsign2.isogeny_from_kernels(A, kernels, check=True)
        except (ValueError, TypeError, ArithmeticError, ZeroDivisionError):
            return False
        if degree is not None and ψ.reduced_degree() != degree:
            return False
        if primitive and not SQIsign2.is_primitive(ψ):
            return False
        if not ψ.codomain().is_isomorphic(B):
            return False
        if method == 'no_products':
            steps = ψ.factors()
            if any(isinstance(φ.codomain(), EllipticProduct)
                   for φ in steps[:-1]):
                return False
        return True
