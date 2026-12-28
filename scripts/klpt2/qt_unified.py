r"""
`\mathrm{qt}\text{-}\mathrm{KLPT}^2` on the unified `\alpha_p`-level model

For vertices `(H_1, t_1)`, `(H_2, t_2)` of the unified model
(:class:`~klpt2.unified_model.UnifiedModel`) with superspecial levels `t_i
\in \mathbb{P}^1(\GF{q})`, :meth:`QtKLPT2Unified.connect` finds `\gamma \in
\mathrm{M}_2(\mathcal{O}_0)` with

.. MATH::

    \gamma^* H_2 \gamma = \ell^e H_1, \qquad \rho(\gamma) \cdot t_1 = t_2,
    \qquad \ell^e = \widetilde{O}(p^6),

from a `\mathrm{qt}\text{-}\mathrm{KLPT}^2` connection [IKV2026]_
(:class:`~klpt2.qt_klpt2.QtKLPT2`) and a level correction. For levels of
degree `d \ge 2` it calls :class:`~klpt2.klpt2_unified.KLPT2Unified`.

.. RUBRIC:: The algorithm

Let `g_i \in \mathrm{GL}_2(\mathcal{O}_0)` move `t_i` to `\infty` and `D =
\mathrm{diag}(j, 1)`. Then `\lambda_i = D^{-*} (g_i^* H_i g_i) D^{-1}` is a
principal polarisation (:meth:`~klpt2.unified_model.UnifiedModel.to_superspecial`),
and the isogenies `(H_1, t_1) \to (H_2, t_2)` are the matrices

.. MATH::

    \gamma = g_2 D^{-1} \Lambda D g_1^{-1}, \qquad \Lambda^* \lambda_2
    \Lambda = \ell^e \lambda_1, \qquad \Lambda_{12} \in \mathfrak{P} =
    j\mathcal{O}_0,

so the level is the single condition `\rho(\Lambda_{12}) = 0`: `\Lambda`
must map the line `(0 : 1)`, which is isotropic for `\rho(\lambda_1)`, to
the same line for `\rho(\lambda_2)`. A `\mathrm{qt}\text{-}\mathrm{KLPT}^2`
connection `\Lambda = \Gamma^*` passes through the product `\mathcal{O}_0
\oplus R` of the splitting of `\lambda_1`; composing there with the
self-similitude `\mathrm{diag}(\theta, m)`, `m = \ell^{f/2}`,
`\operatorname{nrd}\theta = m^2`, multiplies the action on the `p + 1`
isotropic lines by `\rho(\theta)/m`. The condition fixes `\rho(\theta)` up
to sign, and `\theta = x + yi + zj + wk` with `x + y\omega \equiv
\pm\rho(\theta) \pmod p` and `x^2 + y^2 + p(z^2 + w^2) = \ell^f` exists for
`\ell^f \approx p^2` (:meth:`QtKLPT2Unified.element_with_residue`).

EXAMPLES::

    sage: from klpt2.unified_model import UnifiedModel
    sage: from klpt2.qt_unified import QtKLPT2Unified
    sage: M = UnifiedModel(6143)
    sage: K = QtKLPT2Unified(M)
    sage: set_random_seed(1)
    sage: H1, t1 = M.random_vertex(1)
    sage: H2, t2 = M.random_vertex(1)
    sage: γ, e, stats = K.connect(H1, t1, H2, t2)
    sage: M.check(γ, e, H1, t1, H2, t2), stats['method']
    ((True, True, True), 'qt')

REFERENCES:

- [IKV2026]_ R. Invernizzi, J. Komada Eriksen and F. Vercauteren,
  *qt-KLPT*`^2`*: Shorter isogeny chains in dimension two from
  Qlapoti-type norm equations*, 2026. Reference implementation:
  https://github.com/KULeuven-COSIC/qt-KLPT2 (MIT licence).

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

from sage.misc.prandom import randint
from sage.rings.infinity import Infinity
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.structure.element import Matrix
from sage.structure.sage_object import SageObject

from abelian_surface.abelian_surface import FieldElt, Int, Mat

try:
    from .iko import IKO, Quaternion
    from .klpt2_unified import KLPT2Unified
    from .qt_klpt2 import QtKLPT2
    from .unified_model import Level, P1Point, UnifiedModel
except ImportError:
    from klpt2.iko import IKO, Quaternion
    from klpt2.klpt2_unified import KLPT2Unified
    from klpt2.qt_klpt2 import QtKLPT2
    from klpt2.unified_model import Level, P1Point, UnifiedModel


class QtKLPT2Unified(SageObject):
    r"""
    `\mathrm{qt}\text{-}\mathrm{KLPT}^2` on the unified model ``model`` for
    a prime `\ell`.

    See :mod:`klpt2.qt_unified` for the algorithm. The attributes are
    ``model``, ``p``, ``ell``, the :class:`~klpt2.qt_klpt2.QtKLPT2` instance
    ``qt`` and ``tries``.

    INPUT:

    - ``model`` -- a :class:`~klpt2.unified_model.UnifiedModel`

    - ``ell`` -- (default: `2`) a prime `\ell \ne p`

    - ``tries`` -- (default: `4`) the number of `\mathrm{qt}`-connections
      tried before giving up on the level correction

    EXAMPLES::

        sage: from klpt2.unified_model import UnifiedModel
        sage: from klpt2.qt_unified import QtKLPT2Unified
        sage: QtKLPT2Unified(UnifiedModel(6143))
        Unified qt-KLPT² for 𝓁 = 2 and p = 6143
    """

    def __init__(self, model: UnifiedModel, ell: Int = 2, tries: int = 4):
        r"""
        Initialise ``self``.

        See :class:`QtKLPT2Unified` for the input.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: K = QtKLPT2Unified(UnifiedModel(6143), ell=3)
            sage: K.qt
            qt-KLPT² for 𝓁 = 3 and p = 6143
        """
        self.model = model
        self.p = model.p
        self.ell = ZZ(ell)
        self.qt = QtKLPT2(model.iko, ell=ell)
        self.tries = tries
        self._fallback = None

    def _repr_(self) -> str:
        r"""
        Return a string representation of ``self``.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: QtKLPT2Unified(UnifiedModel(6143), ell=3)
            Unified qt-KLPT² for 𝓁 = 3 and p = 6143
        """
        return f"Unified qt-KLPT² for 𝓁 = {self.ell} and p = {self.p}"

    @property
    def fallback(self) -> KLPT2Unified:
        r"""
        The :class:`~klpt2.klpt2_unified.KLPT2Unified` instance used for
        levels of degree `d \ge 2`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: QtKLPT2Unified(UnifiedModel(6143)).fallback
            Unified KLPT² for 𝓁 = 2 and p = 6143
        """
        if self._fallback is None:
            self._fallback = KLPT2Unified(self.model, ell=self.ell)
        return self._fallback

    def connect(self, H1: Mat, t1: Level, H2: Mat, t2: Level
                ) -> tuple[Mat, Integer, dict]:
        r"""
        Return `(\gamma, e, \text{stats})` with `\gamma^* H_2 \gamma = \ell^e
        H_1` and `\rho(\gamma) \cdot t_1 = t_2`.

        For levels in `\mathbb{P}^1(\GF{q})` this is
        :meth:`connect_superspecial`; otherwise it is
        :meth:`~klpt2.klpt2_unified.KLPT2Unified.connect`. The key
        ``'method'`` of ``stats`` is ``'qt'`` or ``'klpt2_unified'``.

        INPUT:

        - ``H1``, ``H2`` -- matrices in `\mathcal{H}_p`

        - ``t1``, ``t2`` -- levels in one component

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: M = UnifiedModel(6143); K = QtKLPT2Unified(M)
            sage: set_random_seed(2)
            sage: H1, t1 = M.random_vertex(2)
            sage: H2, t2 = M.random_vertex(2)
            sage: γ, e, stats = K.connect(H1, t1, H2, t2)
            sage: M.check(γ, e, H1, t1, H2, t2), stats['method']
            ((True, True, True), 'klpt2_unified')
            sage: γ, e, _ = K.connect(H1, Infinity, H2, M.F2(3))
            sage: M.check(γ, e, H1, Infinity, H2, M.F2(3))
            (True, True, True)
        """
        M = self.model
        if (not isinstance(t1, Matrix) and not isinstance(t2, Matrix)
                and M.degree(t1) == 1 and M.degree(t2) == 1):
            γ, e, stats = self.connect_superspecial(H1, t1, H2, t2)
            stats['method'] = 'qt'
            return γ, e, stats
        γ, e, stats = self.fallback.connect(H1, t1, H2, t2)
        stats['method'] = 'klpt2_unified'
        return γ, e, stats

    def lift_to_infinity(self, t: P1Point) -> Mat:
        r"""
        Return `g \in \mathrm{GL}_2(\mathcal{O}_0)` with `\rho(g) \cdot
        \infty = t`, for `t \in \mathbb{P}^1(\GF{q})`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: M = UnifiedModel(6143); K = QtKLPT2Unified(M)
            sage: M.act_matrix(K.lift_to_infinity(M.ω + 2), Infinity)
            ω + 2
        """
        M = self.model
        if t is Infinity:
            return M.iko.I2
        return M.matrix(M.lift(M.F2(t)), -1, 1, 0)

    def polarisation(self, H: Mat, g: Mat) -> Mat:
        r"""
        Return `\lambda = D^{-*} (g^* H g) D^{-1}`, `D = \mathrm{diag}(j,
        1)`, a principal polarisation of `\mathcal{A}_0` when `\rho(g)
        \cdot \infty` is a level of degree `1`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: M = UnifiedModel(6143); K = QtKLPT2Unified(M)
            sage: H = M.random_hermitian()
            sage: λ = K.polarisation(H, K.lift_to_infinity(M.F2(5)))
            sage: M.iko.is_polarisation(λ)
            True
            sage: λ == M.to_superspecial(H, M.F2(5))[0]
            True
        """
        M = self.model
        Di = M.matrix(~M.j, 0, 0, 1)
        return M.matrix(*(IKO.CT(Di) * IKO.CT(g) * H * g * Di).list())

    def element_with_residue(self, c: FieldElt, f0: Int | None = None,
                             tries: int = 2000) -> tuple[Quaternion, Integer]:
        r"""
        Return `(\theta, f)` with `f` even, `\operatorname{nrd}\theta =
        \ell^f` and `\rho(\theta) = \pm \ell^{f/2} c`, for `c \in \GF{q}`
        with `N(c) = 1`.

        With `\theta = x + yi + zj + wk`, the residue fixes `x, y` modulo `p`
        and `z^2 + w^2 = (\ell^f - x^2 - y^2)/p` is a sum of two squares, so
        `\ell^f \approx p^2`.

        INPUT:

        - ``c`` -- an element of norm `1`

        - ``f0`` -- (default: about `2 \log_\ell p`) the first exponent

        - ``tries`` -- (default: `2000`) random `x, y` per exponent

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: M = UnifiedModel(6143); K = QtKLPT2Unified(M)
            sage: c = M.F2.random_element()^(6143 - 1)
            sage: θ, f = K.element_with_residue(c)
            sage: θ.reduced_norm() == 2^f, M.rho(θ) in (2^(f//2) * c,
            ....:                                       -2^(f//2) * c)
            (True, True)
        """
        M, p, ell = self.model, self.p, self.ell
        if M.norm(c) != 1:
            raise ValueError("c must have norm 1")
        if f0 is None:
            f0 = 2 * ((p ** 2).exact_log(ell) // 2)
        f = ZZ(f0) + ZZ(f0) % 2
        while True:
            T = ell ** f
            m = ell ** (f // 2)
            R = T.isqrt() // p + 1
            for _ in range(tries):
                z = (m if randint(0, 1) else -m) * c
                x0, y0 = M.lift(z)[0], M.lift(z)[1]
                x = x0 + p * randint(-R, R)
                y = y0 + p * randint(-R, R)
                r = T - x * x - y * y
                if r < 0:
                    continue
                assert r % p == 0
                zw = self.qt.two_squares(r // p)
                if zw is None:
                    continue
                θ = M.Hp([x, y, zw[0], zw[1]])
                assert θ.reduced_norm() == T
                return θ, f
            f += 2

    def level_correction(self, λ1: Mat, P: dict) -> tuple | None:
        r"""
        Return `(\theta, m, f)` such that the matrix `\Lambda = \Gamma^*`, for
        `\Gamma` the composition :meth:`~klpt2.qt_klpt2.QtKLPT2.compose` of
        the pieces ``P`` with the correction `\mathrm{diag}(\theta, m)`, has
        `\rho(\Lambda_{12}) = 0`; or ``None`` if no correction of this kind
        works.

        Write `\Gamma = X \mathrm{diag}(\theta, m) Y` with `X = \lambda_1
        W_2^*` and `Y = \tilde\Phi W_1`. Then `\rho(\Gamma)_{21} = X_{21}
        \rho(\theta) Y_{11} + X_{22} m Y_{21}`.

        INPUT:

        - ``λ1`` -- the polarisation of the side of ``v2``

        - ``P`` -- the output of :meth:`~klpt2.qt_klpt2.QtKLPT2.parts`

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: M = UnifiedModel(6143); K = QtKLPT2Unified(M)
            sage: set_random_seed(3)
            sage: H1, H2 = M.random_hermitian(), M.random_hermitian()
            sage: λ1 = K.polarisation(H1, K.lift_to_infinity(Infinity))
            sage: λ2 = K.polarisation(H2, K.lift_to_infinity(M.F2(2)))
            sage: P = K.qt.parts(λ1, λ2)
            sage: θ, m, f = K.level_correction(λ1, P)
            sage: Γ = K.qt.compose(λ1, P['v1'], P['v2'], P['ws'], P['ABCD'],
            ....:                  θ, m)
            sage: M.rho(Γ[1, 0])
            0
        """
        M, iko = self.model, self.model.iko
        (w1, N1, w2, N2), (A, B, C, D) = P['ws'], P['ABCD']
        v1, v2 = P['v1'], P['v2']
        if any(x % self.p == 0 for x in (N1, N2)):
            return None
        W1 = iko.matrix(v1[0], v1[1], w1[0], w1[1])
        W2 = iko.matrix(v2[0], v2[1], w2[0], w2[1])
        Φ = iko.matrix(A, B / N1, C, D / N1)
        try:
            X = M.rho_matrix(λ1 * IKO.CT(W2))
            Y = M.rho_matrix(Φ * W1)
        except ZeroDivisionError:
            return None
        a, b = X[1, 0] * Y[0, 0], X[1, 1] * Y[1, 0]
        if b == 0:
            return iko.Hp(1), ZZ(1), ZZ(0)
        if a == 0:
            return None
        c = -b / a
        if M.norm(c) != 1:
            return None
        if c == 1:
            return iko.Hp(1), ZZ(1), ZZ(0)
        θ, f = self.element_with_residue(c)
        m = self.ell ** (f // 2)
        if M.rho(θ) != m * c:
            m = -m
        return θ, m, f

    def strip(self, γ: Mat, e: Int) -> tuple[Mat, Integer]:
        r"""
        Return :meth:`~klpt2.qt_klpt2.QtKLPT2.strip` of `\gamma`.

        Removing a factor `\ell` does not change the level `\rho(\gamma)
        \cdot t_1`.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: M = UnifiedModel(6143); K = QtKLPT2Unified(M)
            sage: K.strip(2 * M.iko.I2, 3)[1]
            1
        """
        return self.qt.strip(γ, e)

    def connect_superspecial(self, H1: Mat, t1: P1Point, H2: Mat,
                             t2: P1Point) -> tuple[Mat, Integer, dict]:
        r"""
        Return :meth:`connect` for levels `t_1, t_2 \in
        \mathbb{P}^1(\GF{q})`.

        The dictionary ``stats`` has the exponents ``e1``, ``e2``, ``e3`` of
        :meth:`~klpt2.qt_klpt2.QtKLPT2.connect`, the exponent ``f`` of the
        level correction and the number ``stripped`` of factors `\ell`
        removed.

        EXAMPLES::

            sage: from klpt2.unified_model import UnifiedModel
            sage: from klpt2.qt_unified import QtKLPT2Unified
            sage: M = UnifiedModel(6143); K = QtKLPT2Unified(M, ell=3)
            sage: set_random_seed(4)
            sage: H1, H2 = M.random_hermitian(), M.random_hermitian()
            sage: γ, e, s = K.connect_superspecial(H1, M.F2(1), H2, Infinity)
            sage: K.model.check(γ, e, H1, M.F2(1), H2, Infinity, ell=3)
            (True, True, True)
        """
        M, iko, ell = self.model, self.model.iko, self.ell
        g1, g2 = self.lift_to_infinity(t1), self.lift_to_infinity(t2)
        λ1, λ2 = self.polarisation(H1, g1), self.polarisation(H2, g2)
        if λ1 == iko.I2:
            # parts() splits the side of λ1, which needs λ1 != I2; an
            # isometric copy will do
            u = iko.matrix(1, 1, 0, 1)
            γ, e, stats = self.connect_superspecial(
                IKO.CT(u) * H1 * u, M.act_matrix(IKO.inverse(u), t1), H2, t2)
            return M.matrix(*(γ * IKO.inverse(u)).list()), e, stats
        D = M.matrix(M.j, 0, 0, 1)
        Di = M.matrix(~M.j, 0, 0, 1)
        g1i = IKO.inverse(g1)
        for _ in range(self.tries):
            P = self.qt.parts(λ1, λ2)
            corr = self.level_correction(λ1, P)
            if corr is None:
                continue
            θ, m, f = corr
            Γ = self.qt.compose(λ1, P['v1'], P['v2'], P['ws'], P['ABCD'],
                                θ, m)
            e = P['e'] + f
            Λ = IKO.CT(Γ)
            assert IKO.CT(Λ) * λ2 * Λ == ell ** e * λ1
            assert M.rho(Λ[0, 1]) == 0
            γ = g2 * Di * Λ * D * g1i
            γ, e2 = self.strip(γ, e)
            stats = dict(e1=P['e1'], e2=P['e2'], e3=P['e3'], f=f,
                         stripped=(e - e2) // 2)
            return γ, e2, stats
        raise RuntimeError("level correction failed")
