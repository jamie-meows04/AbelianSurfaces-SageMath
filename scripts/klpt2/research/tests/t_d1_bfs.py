r"""
Breadth-first search of the unified model at d = 1: vertices (H, t) with
t ∈ P¹(F_{p²}), modulo GL_2(O0), and (2,2)-steps t ↦ ρ(κ)·t.

The model predicts a (p+1)-sheeted cover of the superspecial (2,2)-graph
(principal λ together with a λ-isotropic line), of mass
Σ 1/|Aut| = (p⁴ − 1)/5760 = (p + 1) · (superspecial mass). The script
prints the number of vertices reached, the classes of 𝓗_p met, the mass
of the reached vertices against (p⁴ − 1)/5760 (equal exactly when the
BFS reached every vertex, i.e. the graph is connected), and the
out-degrees, loops and asymmetric pairs. Products are included.

Usage::

    sage klpt2/research/tests/t_d1_bfs.py p

- ``p``: a small prime p ≡ 3 mod 4, e.g. 7, 11, 23 or 31.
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
from collections import Counter, deque
from sage.all import ZZ, QQ, matrix, vector, identity_matrix
from klpt2.iko import IKO
from klpt2.unified_model import UnifiedModel
from klpt2.research.tests.t_r1_bfs import R1BFS


class D1BFS(R1BFS):
    """:class:`R1BFS` with levels t ∈ P¹(F_{p²}) (column vectors) and
    several classes of H."""

    def __init__(self, M):
        R1BFS.__init__(self, M)
        self.reps = [(self.H0, self.aut, self.raut)]

    def _to_rep(self, Hr):
        """(index, g) with g^† Hr g = the index-th class representative;
        new classes are added."""
        for n, (H0, _, _) in enumerate(self.reps):
            g = self.isometries(Hr, H0, first=True)
            if g:
                return n, g
        aut = self.isometries(Hr, Hr)
        self.reps.append((Hr, aut, [self.ltz.rho_matrix(a) for a in aut]))
        return len(self.reps) - 1, identity_matrix(self.ltz.Hp, 2)

    def point_key(self, v):
        v = v / (v[0] if v[0] != 0 else v[1])
        return tuple(tuple(c.polynomial().padded_list(2)) for c in v)

    def key(self, H, t):
        u, Hr = self.L.gauss_reduce(H)
        kH = tuple(Hr.list())
        if kH not in self.cache:
            self.cache[kH] = self._to_rep(Hr)
        n, g = self.cache[kH]
        g = u * g
        assert IKO.CT(g) * H * g == self.reps[n][0]
        t0 = self.ltz.rho_matrix(g).inverse() * t
        return (n, min(self.point_key(ra * t0) for ra in self.reps[n][2]))

    def stabiliser_order(self, k):
        """|{a ∈ Aut H_n : ρ(a) t ∝ t}| for the key k = (n, t)."""
        n, tk = k
        t = vector(self.M.F2, [self.M.F2(list(c)) for c in tk])
        return sum(1 for ra in self.reps[n][2]
                   if self.point_key(ra * t) == tk)

    def neighbours(self, H, t):
        return [(κ, H2, self.ltz.rho_matrix(κ) * t)
                for κ, H2, _ in self.M.neighbours(H, matrix.identity(
                    self.M.F2, 2))]

    def bfs(self, H, t):
        start = self.key(H, t)
        rep, adj = {start: (H, t)}, {}
        queue = deque([start])
        while queue:
            v = queue.popleft()
            c = Counter()
            for κ, H2, t2 in self.neighbours(*rep[v]):
                w = self.key(H2, t2)
                c[w] += 1
                if w not in rep:
                    rep[w] = (H2, t2)
                    queue.append(w)
            adj[v] = c
        return adj


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    S = D1BFS(UnifiedModel(p))
    F2 = S.M.F2
    adj = S.bfs(S.H0, vector(F2, [1, 0]))
    V = list(adj)
    mass = sum(QQ(1) / S.stabiliser_order(v) for v in V)
    print("p = %s: vertices reached %d, classes of H met %d (|Aut| %s)"
          % (p, len(V), len(S.reps), [len(r[1]) for r in S.reps]))
    print("mass reached %s, predicted (p^4-1)/5760 = %s"
          % (mass, QQ(p ** 4 - 1) / 5760))
    print("out-degrees", dict(Counter(sum(adj[v].values()) for v in V)),
          " loops", sum(1 for v in V if adj[v][v]),
          " asymmetric", sum(1 for v in V for w in adj[v]
                             if adj[w][v] != adj[v][w]))
