"""Stage 1 (column search): all γ ∈ M2(O0) with γ* μ γ = N λ, N ≤ X.

Usage::

    sage g2sqisign/research/short_connections/short2.py p X [trials]

- ``p``: prime for ``IKO``.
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
from collections import defaultdict
import numpy as np
from sage.all import ZZ, matrix, pari, set_random_seed, vector
from klpt2.cdklpt import KLPT2
from klpt2.iko import IKO

pari.allocatemem(4 * 10 ** 9, silent=True)


class Arith:
    def __init__(self, iko):
        self.iko = iko
        self.bs = list(iko.O0.basis())
        cb = iko.change_basis
        self.MT = np.array([[[int(c) for c in cb(x * y)] for y in self.bs]
                            for x in self.bs], dtype=np.int64)
        self.CJ = np.array([[int(c) for c in cb(x.conjugate())]
                            for x in self.bs], dtype=np.int64)  # row = conj(b_a)
        self.TRD = np.array([int(x.reduced_trace()) for x in self.bs])

    def q(self, x):
        return np.array([int(c) for c in self.iko.change_basis(x)], dtype=np.int64)

    def el(self, c):
        return sum(int(ci) * b for ci, b in zip(c, self.bs))

    def mul(self, x, y):           # (..., 4) x (..., 4)
        return np.einsum('...a,...b,abc->...c', x, y, self.MT)

    def conj(self, x):
        return x @ self.CJ

    def herm_tensor(self, μ):
        """B[x, y, c]: coords of e_x* μ e_y, e_x the 8 Z-basis vectors of O0^2."""
        μa = [[self.q(μ[r, c]) for c in range(2)] for r in range(2)]
        B = np.zeros((8, 8, 4), dtype=np.int64)
        for r in range(2):
            for c in range(2):
                for a in range(4):
                    for b in range(4):
                        ca = self.CJ[a]
                        B[4 * r + a, 4 * c + b] = self.mul(self.mul(ca, μa[r][c]),
                                                           np.eye(4, dtype=np.int64)[b])
        return B

    def gram(self, B):
        return np.einsum('xyc,c->xy', B, self.TRD)   # 2K


def degrd(iko, W):
    return IKO.degrd(W)


def reduce_pol(iko, A, λ, tries=3000):
    """Return (λ', U) with U ∈ GL2(O0), λ' = U* λ U and λ'_{11} minimal-ish."""
    B = A.herm_tensor(λ)
    G = matrix(ZZ, A.gram(B).tolist())
    U0 = G.LLL_gram()
    Gr = U0.T * G * U0
    m = min(Gr[i, i] for i in range(8))
    for bound in (2 * m, 8 * m, 32 * m, 128 * m):
        _, _, vecs = pari(Gr).qfminim(bound, tries, 2)
        V = (U0 * matrix(ZZ, vecs)).T
        rows = sorted(V.rows(), key=lambda v: v * G * v)
        for v in rows:
            a, b = A.el(v[:4]), A.el(v[4:])
            L = matrix(ZZ, [A.q(x * a).tolist() for x in A.bs]
                       + [A.q(x * b).tolist() for x in A.bs])   # (c,d) -> ca+db
            sol = pari.matsolvemod(pari(L.T), 0, pari('[1,0,0,0]~'), 1)
            if sol == 0:
                continue
            x0 = vector(ZZ, list(sol[0]))
            Kmat = L.left_kernel().basis_matrix()
            GI = matrix(ZZ, A.gram(A.herm_tensor(iko.I2)).tolist())
            Kr = Kmat
            c, d = A.el(x0[:4]), A.el(x0[4:])
            GK = Kr * GI * Kr.T
            UK = GK.LLL_gram()
            Kr = UK.T * Kr
            GK = Kr * GI * Kr.T
            _, _, kv = pari(GK).qfminim(GK[0, 0], 50, 2)
            for k in (Kr.T * matrix(ZZ, kv)).columns():
                e, f = A.el(k[:4]), A.el(k[4:])
                W = iko.matrix(c, d, e, f)
                if IKO.deg(W) == 1:
                    U = IKO.inverse(W)
                    λ2 = IKO.CT(U) * λ * U
                    λ3, u = iko.reduce_polarisation(λ2)
                    return λ3, U * u
    raise RuntimeError("no completion found")


def search(A, λ, μ, X):
    iko = A.iko
    s = int(λ[0, 0])
    r = A.q(λ[0, 1])
    B = A.herm_tensor(μ)
    G = matrix(ZZ, A.gram(B).tolist())
    U0 = G.LLL_gram()
    Gr = U0.T * G * U0
    t0 = time.time()
    n0 = int(pari(Gr).qfminim(2 * X * s, 0, 2)[0])
    print('  s =', s, 'vectors:', n0, flush=True)
    _, _, vecs = pari(Gr).qfminim(2 * X * s, n0, 2)
    V = np.array((U0 * matrix(ZZ, vecs)).T.rows(), dtype=np.int64)
    Gn = A.gram(B)
    Kv = np.einsum('nx,xy,ny->n', V, Gn, V) // 2
    keep = (Kv % s == 0) & (Kv > 0)
    V, Kv = V[keep], Kv[keep]
    Vall = np.concatenate([V, -V])
    Kall = np.concatenate([Kv, Kv])
    t1 = time.time()
    sols = []
    byN = defaultdict(list)
    for idx in range(len(Kall)):
        byN[int(Kall[idx] // s)].append(idx)
    for N, idxs in sorted(byN.items()):
        W = Vall[idxs]
        res = defaultdict(list)
        for j, w in enumerate(W % s):
            res[w.tobytes()].append(j)
        # v1 r componentwise
        V1 = W[: len(W) // 2] if False else W
        Vr = np.concatenate([A.mul(W[:, :4], r[None, :]), A.mul(W[:, 4:], r[None, :])], axis=1)
        tgt = (-Vr) % s
        for j in range(len(W)):
            cands = res.get(tgt[j].tobytes())
            if not cands:
                continue
            Uc = W[cands]
            cross = np.einsum('x,xyc,ny->nc', W[j], B, Uc)
            for k in np.nonzero(~cross.any(axis=1))[0]:
                v2 = (Uc[k] + Vr[j])
                assert not (v2 % s).any()
                sols.append((N, W[j].copy(), v2 // s))
    return sols, len(V), t1 - t0, time.time() - t1


def to_matrix(A, v1, v2):
    return A.iko.matrix(A.el(v1[:4]), A.el(v2[:4]), A.el(v1[4:]), A.el(v2[4:]))


if __name__ == '__main__':
    p = int(sys.argv[1])
    X = int(sys.argv[2])
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    iko = IKO(ZZ(p))
    K = KLPT2(iko)
    A = Arith(iko)
    for tr in range(trials):
        set_random_seed(tr)
        λ, _ = reduce_pol(iko, A, K.random_polarisation())
        μ, _ = reduce_pol(iko, A, K.random_polarisation())
        if μ[0, 0] < λ[0, 0]:
            λ, μ = μ, λ          # search the dual direction (same N)
        sols, nv, t1, t2 = search(A, λ, μ, X)
        for N, v1, v2 in sols[:5]:
            γ = to_matrix(A, v1, v2)
            assert IKO.CT(γ) * μ * γ == N * λ, N
        Ns = sorted(N for N, _, _ in sols)
        cnt = defaultdict(int)
        for N in Ns:
            cnt[N] += 1
        two = [N for N in cnt if N & (N - 1) == 0]
        odd = [N for N in cnt if N % 2]
        print(f"p={p} tr={tr} s={λ[0,0]},t={λ[1,1]} μ=({μ[0,0]},{μ[1,1]}) "
              f"vecs={nv} ({t1:.1f}s+{t2:.1f}s) sols={len(sols)}; "
              f"N:count {dict(sorted(cnt.items())[:8])}; odd {sorted(odd)[:3]}; "
              f"2^k {sorted(two)[:3]}; p^.75={p**.75:.1f}", flush=True)
