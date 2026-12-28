"""Stage 1: brute-force shortest polarised γ with γ* μ γ = N λ at small p.

Usage::

    sage g2sqisign/research/short_connections/short1.py p X [trials]

- ``p``: small prime for ``IKO``.
- ``X``: bound on N.
- ``trials``: number of random pairs (default 3).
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
import numpy as np
from sage.all import ZZ, QQ, matrix, pari, set_random_seed, vector
from klpt2.cdklpt import KLPT2
from klpt2.iko import IKO


def setup(p):
    iko = IKO(ZZ(p))
    K = KLPT2(iko)
    return iko, K


def qcoeffs(x):
    # coefficients in 1, i, j, k, times 2 (to stay integral on O0)
    return [ZZ(2 * c) for c in x.coefficient_tuple()]


def qmul(a, b, p):
    # a, b: arrays (..., 4) of coefficients in 1,i,j,k (i^2=-1, j^2=-p, k=ij)
    a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    c0 = a0 * b0 - a1 * b1 - p * a2 * b2 - p * a3 * b3
    c1 = a0 * b1 + a1 * b0 + p * a2 * b3 - p * a3 * b2
    c2 = a0 * b2 + a2 * b0 - a1 * b3 + a3 * b1
    c3 = a0 * b3 + a3 * b0 + a1 * b2 - a2 * b1
    return np.stack([c0, c1, c2, c3], axis=-1)


def qconj(a):
    return a * np.array([1, -1, -1, -1])


def gram(iko, K, λ, μ):
    """Gram matrix G of 2Q, Q(γ) = Trd(λ^-1 γ* μ γ), in the basis E_kl b_m."""
    basis = []
    for kk in range(2):
        for ll in range(2):
            for b in K._O0_basis:
                M = [[0, 0], [0, 0]]
                M[kk][ll] = b
                basis.append(iko.matrix(*[M[0][0], M[0][1], M[1][0], M[1][1]]))
    adj = iko.matrix(λ[1, 1], -λ[0, 1], -λ[1, 0], λ[0, 0])

    def Q(γ):
        M = adj * IKO.CT(γ) * μ * γ
        return ZZ(M[0, 0].reduced_trace() + M[1, 1].reduced_trace())
    n = len(basis)
    q = [Q(b) for b in basis]
    G = matrix(ZZ, n, n)
    for a in range(n):
        G[a, a] = 2 * q[a]
        for b in range(a):
            G[a, b] = G[b, a] = Q(basis[a] + basis[b]) - q[a] - q[b]
    return G, basis


def search(iko, K, λ, μ, X, count=10 ** 7):
    """All polarised γ: λ -> μ with N <= X (up to sign)."""
    p = int(iko.p)
    G, basis = gram(iko, K, λ, μ)
    U = G.LLL_gram()
    Gr = U.transpose() * G * U
    t = time.time()
    n_found, _, vecs = pari(Gr).qfminim(2 * 4 * X, count, 2)
    V = (U * matrix(ZZ, vecs)).transpose()          # rows: coords
    nv = V.nrows()
    # coefficient arrays of the basis matrices: (16, 2, 2, 4), doubled
    B = np.array([[[qcoeffs(b[r, c]) for c in range(2)] for r in range(2)]
                  for b in basis], dtype=object)
    Vn = np.array([[int(x) for x in row] for row in V], dtype=object)
    Γ = np.tensordot(Vn, B, axes=(1, 0))            # (nv, 2, 2, 4) doubled
    μa = np.array([[qcoeffs(μ[r, c]) for c in range(2)] for r in range(2)],
                  dtype=object)
    λa = np.array([[qcoeffs(λ[r, c]) for c in range(2)] for r in range(2)],
                  dtype=object)

    def herm(c1, c2):     # c1* μ c2 for columns (nv, 2, 4), scaled by 8
        out = 0
        for r in range(2):
            for c in range(2):
                out = out + qmul(qmul(qconj(c1[:, r]), μa[r, c][None, :], p),
                                 c2[:, c], p)
        return out
    col1, col2 = Γ[:, :, 0], Γ[:, :, 1]
    H11, H22, H12 = herm(col1, col1), herm(col2, col2), herm(col1, col2)
    # γ*μγ = N λ: H (scaled by 8) = 8 N λ, λ entries doubled -> 4 N λa
    # N from H11: H11[0] = 8 N s * ... λa[0,0][0] = 2 s
    s2 = λa[0, 0][0]
    Nnum = H11[:, 0]                   # = 8 N s
    ok = []
    for idx in range(nv):
        num = Nnum[idx]
        if num % (4 * s2):
            continue
        N = num // (4 * s2)
        if N <= 0:
            continue
        if (list(H11[idx]) == list(4 * N * λa[0, 0])
                and list(H22[idx]) == list(4 * N * λa[1, 1])
                and list(H12[idx]) == list(4 * N * λa[0, 1])):
            ok.append((int(N), idx))
    sols = []
    for N, idx in ok:
        γ = sum((ZZ(V[idx, m]) * basis[m] for m in range(16)),
                0 * basis[0])
        sols.append((N, γ))
    return sols, nv, time.time() - t


if __name__ == '__main__':
    p = int(sys.argv[1])
    X = int(sys.argv[2])
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    iko, K = setup(p)
    for tr in range(trials):
        set_random_seed(tr)
        λ = iko.reduce_polarisation(K.random_polarisation())[0]
        μ = iko.reduce_polarisation(K.random_polarisation())[0]
        sols, nv, dt = search(iko, K, λ, μ, X)
        for N, γ in sols[:3]:
            assert IKO.CT(γ) * μ * γ == N * λ
        Ns = sorted(set(N for N, _ in sols))
        two = [N for N in Ns if N & (N - 1) == 0]
        odd = [N for N in Ns if N % 2]
        print(f"p={p} trial {tr}: {nv} vectors, {dt:.1f}s; min N = "
              f"{Ns[:6]}; min odd {odd[:3]}; 2-powers {two[:3]}; "
              f"p^(3/4) = {p ** 0.75:.0f}")
