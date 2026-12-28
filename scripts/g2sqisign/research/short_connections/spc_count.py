"""Short polarised connections to the end of a secret (2,2)-walk.

For a random non-backtracking walk of ``n`` (2,2)-steps from
`(\\mathcal{A}_0, I_2)` with endpoint polarisation `\\mu`, list every
`\\gamma \\in \\mathrm{M}_2(\\mathcal{O}_0)` with
`\\gamma^* \\mu \\gamma = N I_2` and `N \\le 2^n`, and report how many have
2-power degree and how many are the secret walk up to automorphisms.

This measures how unique the secret is among short connections (the
"short polarised connection" problem SPC).

Usage::

    python spc_count.py p n [trials]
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

import sys
import time
from collections import Counter
import numpy as np
from sage.all import ZZ, matrix, pari, set_random_seed, randrange
from klpt2.iko import IKO
from short2 import Arith, reduce_pol, search, to_matrix


def random_walk(iko, n):
    """Return (φ, μ): product of ``n`` matrices22 with principal codomains."""
    M = iko.matrices22
    while True:
        φ = iko.I2
        ok = True
        for _ in range(n):
            for _ in range(200):
                β = M[randrange(len(M))]
                ψ = β * φ
                if all(x / 2 in iko.O0 for x in ψ.list()):
                    continue                      # backtrack: ψ = 2 ψ'
                g = IKO.codomain(ψ, iko.I2)
                if iko.is_polarisation(g):
                    φ = ψ
                    break
            else:
                ok = False
                break
        if ok and IKO.degrd(φ) == 2 ** n:
            return φ, IKO.codomain(φ, iko.I2)


def connections(A, μ, N):
    """All (v1, v2) with γ = [v1 | v2], γ* μ γ = N I2 (columns in O0^2)."""
    B = A.herm_tensor(μ)
    G = matrix(ZZ, A.gram(B).tolist())             # v G v = 2 Q_μ(v)
    U0 = G.LLL_gram()
    Gr = U0.T * G * U0
    cnt, _, vecs = pari(Gr).qfminim(2 * N, 10 ** 7, 2)
    if cnt == 0:
        return []
    V = (U0 * matrix(ZZ, vecs)).T.rows()
    V = [v for v in V if v * G * v == 2 * N]
    V = V + [-v for v in V]
    out = []
    for v1 in V:
        M = matrix(ZZ, np.einsum('x,xyc->yc', np.array(v1, dtype=np.int64), B).tolist())
        K = M.left_kernel().basis_matrix()          # v1^⊥ in Z^8
        GK = K * G * K.T
        UK = GK.LLL_gram()
        KK = UK.T * K
        GK = KK * G * KK.T
        cnt, _, kv = pari(GK).qfminim(2 * N, 10 ** 5, 2)
        if cnt == 0:
            continue
        for c in matrix(ZZ, kv).columns():
            v2 = c * KK
            if v2 * G * v2 == 2 * N:
                out += [(v1, v2), (v1, -v2)]
    return out


if __name__ == '__main__':
    p = int(sys.argv[1])
    n = int(sys.argv[2])
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    iko = IKO(ZZ(p))
    A = Arith(iko)
    for tr in range(trials):
        set_random_seed(100 + tr)
        φ, μ = random_walk(iko, n)
        t0 = time.time()
        row = []
        for k in range(1, n + 1):
            sols = connections(A, μ, 2 ** k)
            sec = 0
            if k == n:
                invφ = IKO.inverse(φ)
                for v1, v2 in sols:
                    γ = to_matrix(A, v1, v2)
                    assert IKO.CT(γ) * μ * γ == 2 ** n * iko.I2
                    u = invφ * γ                     # γ = φ u, u ∈ Aut(I2)
                    sec += all(x in iko.O0 for x in u.list())
            row.append(len(sols))
        print(f"p={p} n={n} tr={tr}: #γ with γ*μγ = 2^k I2 for k=1..{n}: "
              f"{row}; of degree 2^n equal to secret·Aut: {sec}; "
              f"{time.time()-t0:.1f}s", flush=True)
