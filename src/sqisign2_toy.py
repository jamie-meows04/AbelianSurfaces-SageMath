r"""
A toy genus-2 SQIsign identification protocol with the direct response

This module runs the identification protocol of the genus-2 SQIsign design
over `\mathcal{A}_0 = \mathcal{E}_0 \times \mathcal{E}_0` with `\ell = 2`, but
with the *direct* response

.. MATH::

    \varphi_\mathrm{rsp} = \varphi_\mathrm{chl} \circ \varphi_\mathrm{com}
    \circ \hat\varphi_\mathrm{sk}

instead of a KLPT`^2` response. Its reduced degree is `2^{e_\mathrm{sk} +
e_\mathrm{com} + e_\mathrm{chl}}`, which fits in the rational torsion
`\mathcal{A}_0[2^a]`, `2^a \| p + 1`, when `e_\mathrm{sk} + e_\mathrm{com} +
e_\mathrm{chl} \le a`. So every step can be computed, but the protocol is
**insecure**: one transcript reveals `\varphi_\mathrm{sk}`
(:meth:`DirectResponseSQIsign2.recover_secret_key`). It is meant for testing
the rest of the pipeline (key generation, commitment, challenge and
verification). Everything except the
response is inherited from :class:`SQIsign2` in :mod:`sqisign2_no_response`.

Isogenies are encoded by matrices `\varphi \in \mathrm{M}_2(\mathcal{O}_0)`
and polarisations by Hermitian matrices `\lambda` (see :class:`IKO`). Kernels
of `(2^e, 2^e)`-isogenies from `\mathcal{A}_0` are drawn in *graph form*

.. MATH::

    \langle 2^{a-e}(P_1 + s_{11} Q_1 + s_{12} Q_2),\
    2^{a-e}(P_2 + s_{12} Q_1 + s_{22} Q_2) \rangle

for a symmetric matrix `S = (s_{ij})` modulo `2^e`, in the symplectic basis
`P_1 = (P, 0), P_2 = (0, P), Q_1 = (Q, 0), Q_2 = (0, Q)` of
`\mathcal{A}_0[2^a]`, where `(P, Q)` is the basis of
:meth:`IKO._torsion_basis`. Such kernels are maximal isotropic and cyclic of
type `(2^e, 2^e)`.

EXAMPLES::

    sage: set_random_seed(0)
    sage: Σ = DirectResponseSQIsign2(IKO(6143), 3, 4, 4); Σ
    Toy genus-2 SQIsign with direct response over A₀, p = 6143,
    (e_sk, e_com, e_chl) = (3, 4, 4)
    sage: pk, sk = Σ.keygen()
    sage: φ_com, com_secret = Σ.commit(sk)
    sage: φ_chl, λ_chl, A_chl = Σ.challenge(φ_com)
    sage: φ_rsp, gens, A_rsp = Σ.respond(sk, com_secret, φ_chl)
    sage: Σ.verify(pk, A_chl, gens)
    True

The response reveals the secret key::

    sage: φ_sk = Σ.recover_secret_key(φ_com, φ_chl, φ_rsp)
    sage: υ = φ_sk * IKO.inverse(sk[0])
    sage: IKO.degrd(υ), all(x in Σ.iko.O0 for x in υ.list())
    (1, True)
"""

# ****************************************************************************
#       Distributed under the terms of the GNU General Public License (GPL)
#                  https://www.gnu.org/licenses/
# ****************************************************************************

from __future__ import annotations

from sage.rings.integer import Integer

try:
    from .abelian_surfaces import AbelianSurface
    from .klpt2 import IKO, Mat
    from .sqisign2_no_response import SQIsign2
except ImportError:
    from abelian_surfaces import AbelianSurface
    from klpt2 import IKO, Mat
    from sqisign2_no_response import SQIsign2


class DirectResponseSQIsign2(SQIsign2):
    r"""
    The genus-2 SQIsign identification protocol with the insecure direct
    response, for `\ell = 2`.

    This is :class:`SQIsign2` with :meth:`respond`, and a :meth:`verify`
    for its responses.

    INPUT:

    - ``iko`` -- an :class:`IKO` for a prime `p \equiv 7 \pmod 8`

    - ``e_sk``, ``e_com``, ``e_chl`` -- positive integers, the exponents of
      the reduced degrees of the secret, commitment and challenge isogenies;
      their sum must be at most `a`, where `2^a \| p + 1`

    EXAMPLES::

        sage: Σ = DirectResponseSQIsign2(IKO(6143), 3, 4, 4)
        sage: Σ.e_rsp
        11

    TESTS::

        sage: DirectResponseSQIsign2(IKO(6143), 4, 4, 4)
        Traceback (most recent call last):
        ...
        ValueError: e_sk + e_com + e_chl = 12 exceeds a = 11
    """

    def __init__(self, iko: IKO, e_sk: Integer, e_com: Integer,
                 e_chl: Integer):
        r"""
        Initialise ``self``.

        See :class:`DirectResponseSQIsign2` for the input.

        EXAMPLES::

            sage: Σ = DirectResponseSQIsign2(IKO(6143), 3, 4, 4)
            sage: Σ.a
            11
        """
        super().__init__(iko, e_sk, e_com, e_chl)
        self.e_rsp = self.e_sk + self.e_com + self.e_chl
        if self.e_rsp > self.a:
            raise ValueError(f"e_sk + e_com + e_chl = {self.e_rsp} exceeds "
                             f"a = {self.a}")

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: DirectResponseSQIsign2(IKO(6143), 3, 4, 4)
            Toy genus-2 SQIsign with direct response over A₀, p = 6143,
            (e_sk, e_com, e_chl) = (3, 4, 4)
        """
        return (f"Toy genus-2 SQIsign with direct response over A₀, "
                f"p = {self.iko.p},\n(e_sk, e_com, e_chl) = "
                f"({self.e_sk}, {self.e_com}, {self.e_chl})")

    # ------------------------------------------------------------------
    # The insecure response
    # ------------------------------------------------------------------

    def respond(self, sk: tuple, com_secret: tuple, φ_chl: Mat
                ) -> tuple[Mat, tuple, AbelianSurface]:
        r"""
        Return the direct response ``(φ_rsp, kernel_gens, A_rsp)``.

        .. WARNING::

            This response is **insecure**: it is `\varphi_\mathrm{chl}
            \circ \varphi_\mathrm{com} \circ \hat\varphi_\mathrm{sk}`, so
            anyone who sees one transcript recovers the secret isogeny
            `\varphi_\mathrm{sk}` (see :meth:`recover_secret_key`). It is
            only meant for testing the rest of the protocol. Never use it to
            sign or identify.

        The matrix is `\varphi_\mathrm{rsp} = \varphi_\mathrm{chl}
        \varphi_\mathrm{com} \varphi_\mathrm{sk}^* \lambda_\mathrm{sk}`,
        where `\varphi_\mathrm{sk}^* \lambda_\mathrm{sk}` encodes the dual
        `\hat\varphi_\mathrm{sk}`, so `\varphi_\mathrm{rsp}^*
        \lambda_\mathrm{chl} \varphi_\mathrm{rsp} = 2^{e_\mathrm{rsp}}
        \lambda_\mathrm{sk}`. Its kernel on `\mathcal{A}_\mathrm{pk}` is
        `\varphi_\mathrm{sk}(\{R : 2^{e_\mathrm{sk}} R \in
        \ker(\varphi_\mathrm{chl} \varphi_\mathrm{com})\})`, generated by the
        images of the graph kernel of level `2^{e_\mathrm{rsp}}` that lifts
        `\ker(\varphi_\mathrm{chl} \varphi_\mathrm{com})`.

        INPUT:

        - ``sk`` -- the secret key from :meth:`keygen`

        - ``com_secret`` -- the second output of :meth:`commit`

        - ``φ_chl`` -- the challenge matrix

        EXAMPLES::

            sage: Σ = DirectResponseSQIsign2(IKO(6143), 3, 4, 4)
            sage: pk, sk = Σ.keygen()
            sage: φ_com, S_com = Σ.commit(sk)
            sage: φ_chl, λ_chl, A_chl = Σ.challenge(φ_com)
            sage: φ_rsp, gens, A_rsp = Σ.respond(sk, S_com, φ_chl)
            sage: λ_sk = sk[1]
            sage: IKO.CT(φ_rsp) * λ_chl * φ_rsp == 2^11 * λ_sk
            True
            sage: A_rsp.is_isomorphic(A_chl)
            True
        """
        φ_sk, λ_sk, _, ψ_sk = sk
        φ_com = self.iko.isogeny_to_matrix(
            self._graph_kernel(com_secret, self.e_com))
        φ_cc = φ_chl * φ_com
        φ_rsp = φ_cc * IKO.CT(φ_sk) * λ_sk
        φ_rsp.set_immutable()
        S = self._graph_of_matrix(φ_cc, self.e_com + self.e_chl)
        gens = tuple(ψ_sk(R) for R in self._graph_kernel(S, self.e_rsp))
        A_rsp = ψ_sk.codomain().isogeny(gens).codomain()
        return φ_rsp, gens, A_rsp

    def verify(self, pk: AbelianSurface, A_chl: AbelianSurface,
               kernel_gens: tuple) -> bool:
        r"""
        Return whether the direct response with kernel generators
        ``kernel_gens`` is accepted.

        This is :meth:`SQIsign2.verify` for the one-block response
        ``[kernel_gens]`` of reduced degree `2^{e_\mathrm{rsp}}`: the
        isogeny from ``pk`` must be polarised, of that reduced degree, not
        factor through `[2]`, and end at a surface isomorphic to ``A_chl``.

        EXAMPLES::

            sage: Σ = DirectResponseSQIsign2(IKO(6143), 3, 4, 4)
            sage: pk, sk = Σ.keygen()
            sage: φ_com, S_com = Σ.commit(sk)
            sage: φ_chl, _, A_chl = Σ.challenge(φ_com)
            sage: _, gens, _ = Σ.respond(sk, S_com, φ_chl)
            sage: Σ.verify(pk, A_chl, gens)
            True

        A wrong response is rejected::

            sage: Σ.verify(pk, A_chl, tuple(2 * R for R in gens))
            False
        """
        return super().verify(pk, A_chl, [tuple(kernel_gens)],
                              degree=2 ** self.e_rsp)

    def recover_secret_key(self, φ_com: Mat, φ_chl: Mat, φ_rsp: Mat) -> Mat:
        r"""
        Return a matrix encoding `\varphi_\mathrm{sk}`, recovered from one
        transcript.

        Since `\varphi_\mathrm{rsp} = \varphi_\mathrm{chl}
        \varphi_\mathrm{com} \hat\varphi_\mathrm{sk}` and the verifier knows
        `\varphi_\mathrm{com}` and `\varphi_\mathrm{chl}`, it gets
        `\hat\varphi_\mathrm{sk} = (\varphi_\mathrm{chl}
        \varphi_\mathrm{com})^{-1} \varphi_\mathrm{rsp}`, and then
        `\varphi_\mathrm{sk} = 2^{e_\mathrm{sk}} \hat\varphi_\mathrm{sk}^{-1}`.
        This shows why the direct response is insecure. The result agrees
        with the secret matrix up to left multiplication by
        `\mathrm{GL}_2(\mathcal{O}_0)`, so it has the same kernel.

        EXAMPLES::

            sage: Σ = DirectResponseSQIsign2(IKO(6143), 3, 4, 4)
            sage: pk, sk = Σ.keygen()
            sage: φ_com, S_com = Σ.commit(sk)
            sage: φ_chl, _, _ = Σ.challenge(φ_com)
            sage: φ_rsp, _, _ = Σ.respond(sk, S_com, φ_chl)
            sage: φ = Σ.recover_secret_key(φ_com, φ_chl, φ_rsp)
            sage: Σ.iko.matrix_to_isogeny(φ).codomain().is_isomorphic(pk)
            True
        """
        dual = IKO.inverse(φ_chl * φ_com) * φ_rsp
        φ = 2 ** self.e_sk * IKO.inverse(dual)
        φ.set_immutable()
        return φ
