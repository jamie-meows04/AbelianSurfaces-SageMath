r"""
Kernel shapes of endomorphisms of `\mathcal{A}_0 = \mathcal{E}_0^2` at `2`

The `2`-adic kernel shape of `\gamma \in \mathrm{M}_2(\mathcal{O}_0)` is the
list of `2`-adic valuations of the elementary divisors of its image under a
ring homomorphism `\mathrm{M}_2(\mathcal{O}_0) \to \mathrm{M}_4(\ZZ/2^N)`
(:func:`two_adic_rep`). It is used by :mod:`g2cgl.ltz_collision` to split
endomorphisms into two chains.

EXAMPLES::

    sage: from klpt2.unified_model import UnifiedModel
    sage: from klpt2.shape import shape, two_adic_rep
    sage: M = UnifiedModel(23)
    sage: rep, repM = two_adic_rep(M, 20)
    sage: shape(M.matrix(2, 0, 0, 4 * M.i), repM, 20)
    [1, 1, 2, 2]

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

from collections.abc import Callable
from typing import Any

from sage.matrix.constructor import matrix
from sage.matrix.matrix_integer_dense import Matrix_integer_dense
from sage.matrix.special import block_matrix
from sage.rings.integer import Integer
from sage.rings.integer_ring import ZZ
from sage.rings.padics.factory import Zp

from abelian_surface.abelian_surface import Int, Mat

try:
    from .iko import Quaternion
except ImportError:
    from klpt2.iko import Quaternion


def two_adic_rep(K: Any, N: Int
                 ) -> tuple[Callable[[Quaternion], Matrix_integer_dense],
                            Callable[[Mat], Matrix_integer_dense]]:
    r"""
    Return ring homomorphisms `\mathcal{O}_0 \to \mathrm{M}_2(\ZZ/2^N)` and
    `\mathrm{M}_2(\mathcal{O}_0) \to \mathrm{M}_4(\ZZ/2^N)`, with values
    given as integer matrices.

    They send `i \mapsto M_i = \begin{pmatrix} 0 & -1 \\ 1 & 0
    \end{pmatrix}` and `j \mapsto M_j = \begin{pmatrix} a & b \\ b & -a
    \end{pmatrix}` with `a = 0` if `p \equiv 7 \pmod 8`, `a = 2` if `p
    \equiv 3 \pmod 8`, and `b` odd with `a^2 + b^2 \equiv -p \pmod{2^N}`, so
    that `M_j^2 = -p` and `M_i M_j = -M_j M_i`.

    INPUT:

    - ``K`` -- an object with attributes ``p`` (a prime `p \equiv 3 \pmod
      4`) and ``Hp`` (`\mathbb{H}_p`), e.g. a
      :class:`~klpt2.unified_model.UnifiedModel` or
      :class:`~klpt2.klpt2_unified.KLPT2Unified`

    - ``N`` -- the precision

    OUTPUT: the pair of maps ``(rep, repM)``

    EXAMPLES::

        sage: from klpt2.unified_model import UnifiedModel
        sage: from klpt2.shape import two_adic_rep
        sage: M = UnifiedModel(19)
        sage: rep, repM = two_adic_rep(M, 30)
        sage: ((rep(M.j)^2 + 19) % 2^30).is_zero()
        True
        sage: ζ = (M.i + M.j) / 2
        sage: ((rep(ζ) * rep(M.i) - rep(ζ * M.i)) % 2^30).is_zero()
        True
    """
    p = K.p
    a = 0 if p % 8 == 7 else 2
    t = ZZ(-p - a * a)          # b^2 = t mod 2^N with b odd, t = 1 mod 8
    b = ZZ(Zp(2, N + 5)(t).sqrt().lift()) % 2 ** (N + 2)
    assert (b * b - t) % 2 ** N == 0 and b % 2 == 1
    Mi = matrix(ZZ, 2, 2, [0, -1, 1, 0])
    Mj = matrix(ZZ, 2, 2, [a, b, b, -a])
    MiMj = Mi * Mj

    def rep(x: Quaternion) -> Matrix_integer_dense:
        c = K.Hp(x).coefficient_tuple()
        M = c[0] + c[1] * Mi + c[2] * Mj + c[3] * MiMj
        # elements of O0 have half-integral coordinates, but M is integral
        # since 1 + Mi Mj and Mi + Mj are 0 modulo 2
        assert all(v in ZZ for v in M.list())
        return M.change_ring(ZZ)

    def repM(γ: Mat) -> Matrix_integer_dense:
        return block_matrix(ZZ, 2, 2, [rep(x) for x in γ.list()],
                            subdivide=False)
    return rep, repM


def shape(γ: Mat, repM: Callable[[Mat], Matrix_integer_dense], N: Int
          ) -> list[Integer]:
    r"""
    Return the `2`-adic valuations of the elementary divisors of
    `\mathrm{repM}(\gamma)`, capped at ``N``.

    For an isogeny of reduced degree `2^e`, ``N`` must exceed `e` for the
    result to be the kernel shape of ``γ``.

    EXAMPLES::

        sage: from klpt2.unified_model import UnifiedModel
        sage: from klpt2.shape import shape, two_adic_rep
        sage: M = UnifiedModel(23)
        sage: rep, repM = two_adic_rep(M, 20)
        sage: shape(M.iko.I2, repM, 20), shape(M.matrix(0, 0, 0, 1), repM, 20)
        ([0, 0, 0, 0], [0, 0, 20, 20])
    """
    d = repM(γ).elementary_divisors()
    return [min(ZZ(x).valuation(2), N) if x else ZZ(N) for x in d]
