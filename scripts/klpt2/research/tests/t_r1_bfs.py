r"""
Breadth-first search of the full-level (R₁) matrix model at a small prime.

Every reachable ``H`` is mapped to one fixed ``H0`` by a ``g`` in GL_2(O0)
(found with short vectors, cached by Gauss-reduced form), and the level is
reduced modulo ``ρ(Aut H0)``. The script prints the number of vertices of
the component of a random vertex with each value of ``chi``, the
out-degrees, the loops, the asymmetric pairs, and the prediction
``|PGL_2(F_{p^2})| · Σ_H 1/|Aut H| = p²(p⁴−1)(p²−1)/5760`` per value of
``chi``. The search assumes that 𝓗_p has one class (true for p = 7 and
11).

Usage::

    sage klpt2/research/tests/t_r1_bfs.py p [seed]

- ``p``: a small prime p ≡ 3 mod 4 whose 𝓗_p has one class, e.g. 7.
- ``seed``: random seed (default 1).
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
from collections import Counter, deque
from sage.all import ZZ, QQ, matrix, pari, set_random_seed
from klpt2.iko import IKO
from klpt2.cdklpt import KLPT2
from klpt2.unified_model import UnifiedModel
from klpt2.klpt2_unified import KLPT2Unified


class R1BFS:
    """BFS on full levels of the model ``M`` (a :class:`UnifiedModel`)
    with one class of H."""

    def __init__(self, M):
        self.M = M
        self.L = KLPT2Unified(M)
        self.ltz = M
        g, self.H0 = self.L.gauss_reduce(M.random_hermitian())
        self.aut = self.isometries(self.H0, self.H0)
        self.raut = [self.ltz.rho_matrix(a) for a in self.aut]
        self.cache = {}

    def isometries(self, H, H0, first=False):
        """All g (or the first) with g^† H g = H0."""
        ltz, K2 = self.ltz, self.L.K2
        G = K2._gram_matrix(H)
        a0, b0 = ltz.scalar(H0[0, 0]), ltz.scalar(H0[1, 1])
        bound = 2 * max(a0, b0)
        _, _, vecs = pari(G).qfminim(bound, 10 ** 6, 2)
        cols = []
        for y in matrix(ZZ, vecs).columns():
            for sgn in (1, -1):
                y2 = sgn * y
                col = (K2.from_coordinates(y2[:4]),
                       K2.from_coordinates(y2[4:]))
                cols.append((KLPT2.top_left(*col, H), col))
        c1 = [c for v, c in cols if v == a0]
        c2 = [c for v, c in cols if v == b0]
        out = []
        for x in c1:
            for y in c2:
                g = ltz.matrix(x[0], y[0], x[1], y[1])
                if IKO.CT(g) * H * g == H0:
                    if first:
                        return g
                    out.append(g)
        return out

    def key(self, H, x):
        """Canonical key of the vertex (H, x)."""
        u, Hr = self.L.gauss_reduce(H)
        kH = tuple(Hr.list())
        if kH not in self.cache:
            self.cache[kH] = self.isometries(Hr, self.H0, first=True)
        g = u * self.cache[kH]
        assert IKO.CT(g) * H * g == self.H0
        x0 = self.ltz.rho_matrix(g).inverse() * x
        best = None
        for ra in self.raut:
            y = self.M.normalise_level(ra * x0)
            k = tuple(tuple(c.polynomial().padded_list(2)) for c in y.list())
            if best is None or k < best:
                best = k
        return best

    def bfs(self, H, x):
        start = self.key(H, x)
        rep = {start: (H, x)}
        adj = {}
        queue = deque([start])
        while queue:
            v = queue.popleft()
            Hv, xv = rep[v]
            c = Counter()
            for κ, H2, x2 in self.M.neighbours(Hv, xv):
                w = self.key(H2, x2)
                c[w] += 1
                if w not in rep:
                    rep[w] = (H2, x2)
                    queue.append(w)
            adj[v] = c
        return adj, rep


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    set_random_seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
    M = UnifiedModel(p)
    S = R1BFS(M)
    n_aut = len(S.aut)
    pgl = p ** 2 * (p ** 4 - 1)
    print("|Aut H0| =", n_aut, "  predicted vertices per chi:",
          QQ(pgl) / n_aut, "=", QQ(pgl * (p ** 2 - 1)) / 5760)
    for chi in (1, -1):
        t0 = time.time()
        H, x = M.random_hermitian(), M.random_level(chi=chi)
        adj, rep = S.bfs(H, x)
        V = list(adj)
        print("chi = %2d: vertices %d, out-degrees %s, loops %d, "
              "asymmetric %d, chi values %s (%.0f s)" % (
                  chi, len(V), dict(Counter(sum(adj[v].values())
                                            for v in V)),
                  sum(1 for v in V if adj[v][v]),
                  sum(1 for v in V for w in adj[v]
                      if adj[w][v] != adj[v][w]),
                  dict(Counter(M.chi(rep[v][1]) for v in V)),
                  time.time() - t0))
