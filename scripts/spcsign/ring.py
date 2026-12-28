"""SPC-LRS: a linkable ring signature from short polarised connections.

Setup. A public base μ0 = [[s, r], [r̄, t]] with small entries: s, t ≈ p
random and r ∈ O0 of norm st - 1 (so μ0 is a principal polarisation with
trivial automorphisms in general). A prime q (32 bits here) and six public
symmetric 16 x 16 integer matrices A_1, ..., A_6 with small entries.

Keys. A user walks n (2,2)-steps from μ0: public vertex μ (any
representative), secret φ with φ* μ φ = 2^n μ0. In the metric
trd tr(X* μ X) every such φ has the same small size 2^(n+1) (s + t), so its
16 coordinates in an LLL-reduced basis E^(μ) of M2(O0) for that metric are
small; the basis depends only on the public μ.

Ring relation. For a ring μ_1, ..., μ_r the signer proves knowledge of
integers (y, b_1, ..., b_r, k_1, ..., k_6) with

    sum_i b_i Q_i(y) = 2^n μ0,        b_i^2 = b_i,   sum_i b_i = 1,
    y^T A_j y = tag_j + q k_j     (j = 1, ..., 6),

where Q_i(y) = φ* μ_i φ for φ = sum_k y_k E^(μ_i)_k (6 integer
coordinates). Degree 3, one QuickSilver check.

Key image. tag = (y^T A_j y mod q)_j, where y are the coordinates of φ in
the basis fixed by the signer's own public key: the same for ±φ, so all
signatures by one key share a tag, whatever the ring. It is deliberately
not an algebraic image φ* ν φ of the connection: one exact such image gives
φ away (centraliser attack, ``centralizer_attack.py``), and generic
quadratics mod q have no such structure. The tag must be global (one set of
A_j for the whole system): tags for many different A_j would let an
attacker linearise (``ring_attacks.py``).

The proof is VOLE-in-the-head over Z as in ``zk_int.py`` (integer VOLE,
check modulo a 192-bit prime chosen after the commitment, FAEST-style
consistency hash, Fiat--Shamir with aborts), generalised to any system of
integer polynomial equations with a bit bound per unknown.

Usage::

    python spcsign/ring.py p [r] [qbits]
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

import hashlib
import sys
import time
from sage.all import ZZ, matrix, next_prime, randint, set_random_seed, vector
from klpt2.iko import IKO
from spcsign.spc_sign import SPC
from spcsign.zk_int import H, expand_ints, λ_BITS, ELL_BITS, κ
from spcsign.centralizer_attack import basis16


# --- polynomial systems over Z and their VOLE-in-the-head proof ----------

class PolySystem:
    """Integer equations sum_m c_m prod_{v in m} x_v = 0 (m a tuple)."""

    def __init__(self, nvars):
        self.nvars = nvars
        self.eqs = []                       # lists of (coefficient, tuple)

    def add(self, terms):
        self.eqs.append([(int(c), tuple(m)) for c, m in terms if c])

    @property
    def degree(self):
        return max(len(m) for eq in self.eqs for _, m in eq)

    def holds(self, w):
        def val(m):
            out = 1
            for v in m:
                out *= w[v]
            return out
        return all(sum(c * val(m) for c, m in eq) == 0 for eq in self.eqs)


def _pmul(a, b, ell):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] = (out[i + j] + x * y) % ell
    return out


class VoleZ:
    """VOLE-in-the-head over Z with one QuickSilver check of degree d.

    ``bits[k]`` bounds |w_k| < 2^bits[k]; d - 1 VOLE masks hide the
    coefficients of the check polynomial.
    """

    def __init__(self, system, bits, N=256, tau=None):
        self.S, self.N = system, N
        self.d = system.degree
        self.logN = N.bit_length() - 1
        self.tau = tau or -(-λ_BITS // self.logN)
        self.m = system.nvars
        self.bits = bits
        self.sizes = ([b + κ for b in bits]
                      + [ELL_BITS + λ_BITS] * self.d)  # d-1 masks + hash
        self.L = len(self.sizes)
        self.cbits = [s + self.logN + 1 for s in self.sizes]

    def prime(self, h1):
        h = int.from_bytes(hashlib.shake_256(h1 + b'ell').digest(24), 'big')
        return int(next_prime(2 ** (ELL_BITS - 1) + h % 2 ** (ELL_BITS - 1)))

    def _ints(self, h1, label, k, ell):
        d = hashlib.shake_256(h1 + label).digest(32 * k)
        return [int.from_bytes(d[32 * j:32 * j + 32], 'big') % ell
                for j in range(k)]

    def deltas(self, h2):
        d = hashlib.shake_256(h2 + b'delta').digest(4 * self.tau)
        return [int.from_bytes(d[4 * t:4 * t + 4], 'big') % self.N
                for t in range(self.tau)]

    def _check_poly(self, X, σ, ell):
        """sum_j σ_j f_j, homogenised to degree d in Δ, with x_v = X[v]
        polynomials in Δ (coefficient lists)."""
        d = self.d
        tot = [0] * (d + 1)
        for s, eq in zip(σ, self.S.eqs):
            for c, mono in eq:
                poly = [s * c % ell]
                for v in mono:
                    poly = _pmul(poly, X[v], ell)
                shift = d - len(mono)
                for e, a in enumerate(poly):
                    if e + shift <= d:
                        tot[e + shift] = (tot[e + shift] + a) % ell
        return tot

    def sign(self, msg, w, salt=b'', zk=True):
        N, τ, L, m, d = self.N, self.tau, self.L, self.m, self.d
        for attempt in range(1000):
            root = hashlib.shake_256(salt + attempt.to_bytes(4, 'big') +
                                     repr(w).encode() + msg).digest(32)
            seeds = [[hashlib.shake_256(root + bytes([t]) +
                                        i.to_bytes(4, 'big')).digest(16)
                      for i in range(N)] for t in range(τ)]
            r = [[expand_ints(s, self.sizes) for s in row] for row in seeds]
            u = [[sum(r[t][i][k] for i in range(N)) for k in range(L)]
                 for t in range(τ)]
            v = [[sum(i * r[t][i][k] for i in range(N)) for k in range(L)]
                 for t in range(τ)]
            c0 = [w[k] - u[0][k] for k in range(m)]
            ct = [[u[0][k] - u[t][k] for k in range(L)] for t in range(1, τ)]
            coms = [[H(s) for s in row] for row in seeds]
            h1 = H(msg, coms, c0, ct)
            ell = self.prime(h1)
            σ = self._ints(h1, b'sigma', len(self.S.eqs), ell)
            V = [sum(N ** t * v[t][k] for t in range(τ)) for k in range(L)]
            # the verifier's key K_k = Δ w_k - V_k, as a polynomial in Δ
            X = [[-V[k] % ell, w[k] % ell] for k in range(m)]
            tot = self._check_poly(X, σ, ell)
            for e in range(d - 1):              # masks Δ^e (Δ u - V)
                tot[e] = (tot[e] - V[m + e]) % ell
                tot[e + 1] = (tot[e + 1] + u[0][m + e]) % ell
            Bmsg = tuple(tot[:d])
            hv = self._ints(h1, b'hash', L - 1, ell) + [1]
            ũ = sum(a * b for a, b in zip(hv, u[0])) % ell
            ṽ = [sum(a * b for a, b in zip(hv, v[t])) % ell
                 for t in range(τ)]
            h2 = H(h1, Bmsg, ũ, ṽ)
            Δt = self.deltas(h2)
            ok = all(-(2 ** (self.bits[k] + κ)) + 2 ** (self.bits[k] - 1)
                     <= w[k] - r[t][Δt[t]][k] <= -(2 ** (self.bits[k] - 1))
                     for t in range(τ) for k in range(m))
            if zk and not ok:
                continue
            return {'c0': c0, 'ct': ct, 'B': Bmsg, 'h2': h2, 'ũ': ũ, 'ṽ': ṽ,
                    'open': [{i: seeds[t][i] for i in range(N)
                              if i != Δt[t]} for t in range(τ)],
                    'com_hidden': [coms[t][Δt[t]] for t in range(τ)],
                    'attempts': attempt + 1}
        raise RuntimeError("too many aborts")

    def verify(self, msg, sig):
        N, τ, L, m, d = self.N, self.tau, self.L, self.m, self.d
        if any(abs(c).bit_length() > self.cbits[k]
               for k, c in enumerate(sig['c0'])):
            return False
        if any(abs(c).bit_length() > self.cbits[k]
               for row in sig['ct'] for k, c in enumerate(row)):
            return False
        Δt = self.deltas(sig['h2'])
        coms, K, Kp = [], [0] * L, []
        for t in range(τ):
            row = [None] * N
            Kt = [0] * L
            for i, s in sig['open'][t].items():
                row[i] = H(s)
                ri = expand_ints(s, self.sizes)
                for k in range(L):
                    Kt[k] += (Δt[t] - i) * ri[k]
            row[Δt[t]] = sig['com_hidden'][t]
            coms.append(row)
            if t:
                Kt = [Kt[k] + Δt[t] * sig['ct'][t - 1][k] for k in range(L)]
            Kp.append(Kt)
            K = [K[k] + N ** t * Kt[k] for k in range(L)]
        Δ = sum(N ** t * Δt[t] for t in range(τ))
        h1 = H(msg, coms, sig['c0'], sig['ct'])
        ell = self.prime(h1)
        σ = self._ints(h1, b'sigma', len(self.S.eqs), ell)
        # constants Δ^(d - deg) are folded in by evaluating at Δ directly
        Δp = [pow(Δ, e, ell) for e in range(d + 1)]
        tot = 0
        for s, eq in zip(σ, self.S.eqs):
            for c, mono in eq:
                term = s * c * Δp[d - len(mono)]
                for v_ in mono:
                    term = term * (K[v_] + Δ * sig['c0'][v_]) % ell
                tot += term
        lhs = (tot + sum(Δp[e] * K[m + e] for e in range(d - 1))) % ell
        rhs = sum(b * Δp[e] for e, b in enumerate(sig['B'])) % ell
        if lhs != rhs:
            return False
        hv = self._ints(h1, b'hash', L - 1, ell) + [1]
        for t in range(τ):
            hk = sum(a * b for a, b in zip(hv, Kp[t])) % ell
            if hk != (Δt[t] * sig['ũ'] - sig['ṽ'][t]) % ell:
                return False
        return H(h1, sig['B'], sig['ũ'], sig['ṽ']) == sig['h2']

    def size_bits(self, N=None):
        """Signature size in bits with a seed tree (as ``zk_int``)."""
        logN = (N or self.N).bit_length() - 1
        τ = -(-λ_BITS // logN)
        cb = [s + logN + 1 for s in self.sizes]
        return (sum(cb[:self.m]) + (τ - 1) * sum(cb)
                + τ * (λ_BITS * logN + 2 * λ_BITS + ELL_BITS)
                + (self.d + 1) * ELL_BITS + 2 * λ_BITS)


# --- the ring signature ---------------------------------------------------

def small_form(iko, lo=None, hi=None):
    """A principal polarisation [[s, r], [r̄, t]] with s, t in [lo, hi]
    (default [p, 2p]) and n(r) = st - 1."""
    p = iko.p
    lo, hi = lo or p, hi or 2 * p
    while True:
        s, t = randint(lo, hi), randint(lo, hi)
        a = iko.represent_integer(s * t - 1)
        if a is not None:
            μ = iko.matrix(s, a, a.conjugate(), t)
            if iko.is_polarisation(μ):
                return μ


class SPCRing:
    """Keys, rings and key images for SPC-LRS."""

    def __init__(self, iko, n, qbits=32, seed=0, base=None):
        self.iko, self.n, self.N = iko, ZZ(n), ZZ(2) ** n
        set_random_seed(10 ** 6 + seed)
        self.μ0 = small_form(iko) if base is None else base
        from sage.all import random_matrix
        self.A = []
        for _ in range(6):
            X = random_matrix(ZZ, 16, 16, x=-2 ** 7, y=2 ** 7)
            self.A.append(X + X.T)
        self.spc = SPC(iko, n, base=self.μ0)
        self.q = next_prime(ZZ(2) ** qbits)
        self.E16 = basis16(iko)
        self._cache = {}

    def coords(self, M):
        """6 integer coordinates of a Hermitian matrix over O0."""
        c = self.iko.change_basis(M[0, 1])
        return [int(M[0, 0]), int(M[1, 1])] + [int(x) for x in c]

    def member(self, μ):
        """Reduced basis for μ and the coefficients of Q (μ)."""
        key = repr(μ)
        if key not in self._cache:
            E = self.E16
            G = matrix(ZZ, 16, 16, [(IKO.CT(X) * μ * Y).trace()
                                    .reduced_trace() for X in E for Y in E])
            T = G.LLL_gram().T
            Eμ = [sum(int(T[a, c]) * E[c] for c in range(16))
                  for a in range(16)]
            self._cache[key] = (T, Eμ, self._quadratic(Eμ, μ))
        return self._cache[key]

    def _quadratic(self, E, λ):
        """C[j][(a, b)]: coefficient of y_a y_b in coordinate j of X* λ X."""
        f = [self.coords(IKO.CT(X) * λ * X) for X in E]
        C = [dict() for _ in range(6)]
        for a in range(16):
            for b in range(a, 16):
                if a == b:
                    v = f[a]
                else:
                    v = [x - y - z for x, y, z in
                         zip(self.coords(IKO.CT(E[a] + E[b]) * λ
                                         * (E[a] + E[b])), f[a], f[b])]
                for j in range(6):
                    if v[j]:
                        C[j][(a, b)] = int(v[j])
        return C

    def keygen(self):
        """Return (μ, φ) with φ* μ φ = 2^n μ0."""
        return self.spc.keygen()

    def y_of(self, φ, μ):
        T = self.member(μ)[0]
        v = vector(ZZ, [c for x in φ.list()
                        for c in self.iko.change_basis(x)])
        y = v * T.inverse()
        assert all(c in ZZ for c in y)
        return [int(c) for c in y]

    def _tag_full(self, y):
        y = vector(ZZ, y)
        return [int(y * A * y) for A in self.A]

    def tag(self, φ, μ):
        return tuple(c % int(self.q) for c in self._tag_full(self.y_of(φ, μ)))

    def system(self, ring, tag):
        """Equations in (y_0..y_15, b_1..b_r, k_1..k_6)."""
        r = len(ring)
        S = PolySystem(16 + r + 6)
        mem = [self.member(μ) for μ in ring]
        c0 = self.coords(self.N * self.μ0)
        for j in range(6):
            S.add([(c, (16 + i, a, b)) for i, M in enumerate(mem)
                   for (a, b), c in M[2][j].items()] + [(-c0[j], ())])
        for i in range(r):
            S.add([(1, (16 + i, 16 + i)), (-1, (16 + i,))])
        S.add([(1, (16 + i,)) for i in range(r)] + [(-1, ())])
        for j, A in enumerate(self.A):
            S.add([(A[a, b] * (1 if a == b else 2), (a, b))
                   for a in range(16) for b in range(a, 16)]
                  + [(-int(self.q), (16 + r + j,)), (-tag[j], ())])
        return S

    def witness(self, φ, ring, idx):
        y = self.y_of(φ, ring[idx])
        full = self._tag_full(y)
        ks = [(a - b) // int(self.q) for a, b in zip(full, self.tag(φ, ring[idx]))]
        return y + [int(i == idx) for i in range(len(ring))] + ks

    def bits(self, ring):
        """Public bounds: y coordinates, selector bits, tag quotients."""
        # |φ|^2 = 2^(n+1) (s0 + t0) in the metric of the selected member
        norm2 = 2 * self.N * (self.μ0[0, 0] + self.μ0[1, 1])
        # an LLL basis vector has length at least about p^(1/4)
        by = ZZ(norm2).nbits() // 2 - ZZ(self.iko.p).nbits() // 4 + 6
        bk = 2 * by + 16 - int(self.q.nbits()) + 2       # |A| < 2^8
        return [by] * 16 + [1] * len(ring) + [max(bk, 1)] * 6

    def prover(self, ring, tag, N=256):
        return VoleZ(self.system(ring, tag), self.bits(ring), N)

    def sign(self, msg, φ, ring, idx, N=256, zk=True):
        t = self.tag(φ, ring[idx])
        P = self.prover(ring, t, N)
        w = self.witness(φ, ring, idx)
        assert not zk or P.S.holds(w)
        return t, P.sign(H(msg, ring, t), w, zk=zk)

    def verify(self, msg, ring, t, sig, N=256):
        return self.prover(ring, t, N).verify(H(msg, ring, t), sig)


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    r = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    qbits = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    R = SPCRing(iko, n, qbits)
    keys = [R.keygen() for _ in range(r)]
    ring = [μ for μ, _ in keys]
    me = 1 % r
    w = R.witness(keys[me][1], ring, me)
    print(f"p = {p} ({p.nbits()} bits), n = {n}, ring size {r}, q "
          f"{R.q.nbits()} bits; witness bits "
          f"{[abs(c).bit_length() for c in w]}; bounds {R.bits(ring)}",
          flush=True)
    t0 = time.time()
    tag, sig = R.sign(b'hello', keys[me][1], ring, me)
    t1 = time.time()
    ok = R.verify(b'hello', ring, tag, sig)
    print(f"sign {t1 - t0:.1f}s ({sig['attempts']} attempt(s)), verify "
          f"{time.time() - t1:.1f}s; valid {ok}; other message "
          f"{R.verify(b'bye', ring, tag, sig)}", flush=True)
    tag2, sig2 = R.sign(b'again', keys[me][1], ring[::-1], r - 1 - me)
    print(f"same signer, reordered ring: valid "
          f"{R.verify(b'again', ring[::-1], tag2, sig2)}, same tag "
          f"{tag2 == tag}; -φ same tag {R.tag(-keys[me][1], ring[me]) == tag}; "
          f"tags of the {r} keys distinct: "
          f"{len({R.tag(φ, μ) for μ, φ in keys}) == r}", flush=True)
    other = R.tag(keys[(me + 1) % r][1], ring[(me + 1) % r])
    print(f"signature presented with another key's tag: "
          f"{R.verify(b'hello', ring, other, sig)}", flush=True)
    μx, φx = R.keygen()
    tx = R.tag(φx, μx)
    P = R.prover(ring, tx)
    wx = R.witness(φx, [μx] + ring[1:], 0)   # φx is valid for μx only
    fake = P.sign(H(b'hello', ring, tx), wx, zk=False)
    print(f"non-member key claiming slot 0: "
          f"{R.verify(b'hello', ring, tx, fake)}", flush=True)
    sizes = ", ".join(f"N=2^{e}: {P.size_bits(2 ** e) / 8 / 1024:.2f} KiB"
                      for e in (8, 12, 16))
    print(f"size without the {6 * R.q.nbits()}-bit tag: {sizes}", flush=True)
