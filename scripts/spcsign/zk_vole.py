"""Smaller SPC-Sign proofs: radix-2^k digits and one QuickSilver check.

Same statement as ``spcsign.spc_sign.Statement`` (16 integer coordinates x
of a secret connection φ, with φ* μ φ = 2^n μ0 written as 6 integer
quadratic equations f_j(x) = t_j), proved with a VOLE-based proof in the style of QuickSilver /
VOLE-in-the-head instead of a Baum--Nof MPC-in-the-head proof.

Changes that shrink the proof:

- No product wires: the 6 quadratic equations are folded with random σ_j
  into one quadratic polynomial in the committed values, checked directly
  (QuickSilver checks a polynomial constraint of degree d for d field
  elements, whatever the number of terms).
- No bits: each x_i is written in radix 2^k, x_i = -2^(kD-1) + sum_a 2^(ka)
  d_ia, and each digit is range-checked by the degree-2^k polynomial
  prod_{v < 2^k} (d - v). All range checks and the quadratic check are
  folded into one polynomial of degree d = 2^k with random coefficients.

So the committed witness is 16 D digits (D = ceil(B / k)) plus d - 1 mask
values, instead of 16 B bits plus 136 products, and the only message of the
check is d field elements. As before q must exceed twice the largest value
the equations can take on the allowed range, so that they hold over Z.

The VOLE correlation is simulated by an ideal functionality (the verifier's
keys K = M + w Δ are computed directly); VOLE-in-the-head replaces it by
seeds and τ repetitions, at a cost of about (#committed values) log2 q bits
per repetition (see ``size_bits``). The script checks completeness, rejects
a wrong witness, and reports sizes.

Usage::

    python spcsign/zk_vole.py p [k] [base]

- ``p``: prime congruent to 3 mod 4.
- ``k``: digits in radix 2^k (default: the size-optimal k).
- ``base``: ``I2`` (default) or ``random``.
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

import random
import sys
import time
from sage.all import ZZ, next_prime, set_random_seed
from klpt2.iko import IKO
from spcsign.spc_sign import SPC, Statement

λ_BITS = 128


def poly_mul(a, b, q):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] = (out[i + j] + x * y) % q
    return out


def poly_add(a, b, q):
    if len(a) < len(b):
        a, b = b, a
    return [(x + (b[i] if i < len(b) else 0)) % q for i, x in enumerate(a)]


class DigitProof:
    """Radix-2^k QuickSilver proof for a Statement."""

    def __init__(self, st, B, k):
        self.st, self.k = st, k
        self.D = -(-B // k)                      # digits per coordinate
        self.Bk = self.D * k                     # |x_i| < 2^(Bk - 1)
        self.d = max(2 ** k, 2)                  # degree of the check
        maxC = max(abs(c) for Cj in st.C for c in Cj.values())
        bound = 2 * len(st.pairs) * maxC * 2 ** (2 * self.Bk) + \
            2 * max(abs(t) for t in st.target)
        self.q = int(next_prime(2 ** (bound.bit_length() + 1)))
        self.nw = 16 * self.D                    # committed digits
        self.nmask = self.d - 1                  # committed mask values

    # --- witness --------------------------------------------------------
    def digits(self, x):
        k, D = self.k, self.D
        out = []
        for xi in x:
            v = xi + 2 ** (self.Bk - 1)
            assert 0 <= v < 2 ** self.Bk, "witness out of range"
            out += [(v >> (k * a)) & (2 ** k - 1) for a in range(D)]
        return out

    # --- the folded constraint, on linear polynomials in Δ -------------
    def constraint(self, lin, χ, σ):
        """Σ χ_c R(d_c) Δ^0 + χ_0 (Σ σ_j (f_j(x) - t_j Δ^2)) Δ^(d-2).

        ``lin`` lists, for each digit, the polynomial in Δ that represents
        it: [M, w] for the prover (M + w Δ), [K] for the verifier (with Δ
        then a number, see ``verify``). Each homogeneous part of degree h
        is multiplied by Δ^(d-h) so that the whole has degree d.
        """
        q, k, D, d = self.q, self.k, self.D, self.d
        st = self.st
        Δ = [0, 1]
        tot = [0]
        for c, L in enumerate(lin):              # range checks, degree d
            P = [1]
            for v in range(2 ** k):
                P = poly_mul(P, poly_add(L, [0, (-v) % q], q), q)
            if 2 ** k < d:                       # k = 0 does not occur
                P = poly_mul(P, Δ, q)
            tot = poly_add(tot, [χ[c] * a % q for a in P], q)
        # x_i as linear polynomials (the constant -2^(Bk-1) is homogenised)
        X = []
        for i in range(16):
            acc = [0, (-2 ** (self.Bk - 1)) % q]
            for a in range(D):
                acc = poly_add(acc, [2 ** (k * a) * t % q
                                     for t in lin[D * i + a]], q)
            X.append(acc)
        Q = [0]
        for j in range(6):
            for (i, l), c in st.C[j].items():
                Q = poly_add(Q, [σ[j] * c * t % q
                                 for t in poly_mul(X[i], X[l], q)], q)
            Q = poly_add(Q, [0, 0, (-σ[j] * st.target[j]) % q], q)
        for _ in range(d - 2):
            Q = poly_mul(Q, Δ, q)
        return poly_add(tot, [χ[-1] * a % q for a in Q], q)

    # --- protocol with an ideal VOLE -----------------------------------
    def run(self, x, cheat=False):
        """Prove knowledge of x; return (accepted, transcript size bits)."""
        q, d = self.q, self.d
        R = random.Random(1)
        w = self.digits(x)
        if cheat == 'range':                      # a digit out of range
            w[0] = (w[0] + 2 ** self.k) % q
        elif cheat:                               # x off by one, in range
            w[0] ^= 1
        # VOLE: prover gets (w, M), verifier gets Δ and K = M + w Δ
        Δ = R.randrange(q)
        M = [R.randrange(q) for _ in w]
        K = [(m + wi * Δ) % q for m, wi in zip(M, w)]
        r = [R.randrange(q) for _ in range(self.nmask)]
        Mr = [R.randrange(q) for _ in r]
        Kr = [(m + ri * Δ) % q for m, ri in zip(Mr, r)]
        # challenge
        χ = [R.randrange(q) for _ in range(len(w) + 1)]
        σ = [R.randrange(q) for _ in range(6)]
        # prover: coefficients of the constraint in Δ, masked
        P = self.constraint([[m, wi] for m, wi in zip(M, w)], χ, σ)
        P += [0] * (d + 1 - len(P))
        mask = [0] * d                       # Σ_e (Mr_e + r_e Δ) Δ^e
        for e in range(d - 1):
            mask[e] = (mask[e] + Mr[e]) % q
            mask[e + 1] = (mask[e + 1] + r[e]) % q
        sent = [(a + b) % q for a, b in zip(P[:d], mask)]
        # verifier: P(K) homogenised at Δ, plus its mask
        Pv = self.constraint([[Ki] for Ki in K], χ, σ)
        lhs = sum(c * pow(Δ, e, q) for e, c in enumerate(Pv)) % q
        lhs = (lhs + sum(Kr[e] * pow(Δ, e, q)
                         for e in range(d - 1))) % q
        rhs = sum(c * pow(Δ, e, q) for e, c in enumerate(sent)) % q
        return lhs == rhs

    # --- sizes ----------------------------------------------------------
    def size_bits(self, logN):
        """VOLE-in-the-head signature size, 128-bit security.

        τ = ceil(128 / logN) repetitions; per repetition: corrections for
        all committed values (log2 q each) and a seed-tree path and hidden
        commitment; once: the d check coefficients and two hashes.
        Simplified model (no grinding, no VOLE combination savings).
        """
        lq = self.q.bit_length()
        τ = -(-λ_BITS // logN)
        per_rep = (self.nw + self.nmask) * lq + λ_BITS * logN + 2 * λ_BITS
        return τ * per_rep + self.d * lq + 2 * 2 * λ_BITS


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    kk = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != '-' \
        else None
    which = sys.argv[3] if len(sys.argv) > 3 else 'I2'
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    set_random_seed(0)
    spc = SPC(iko, n, base=iko.I2 if which == 'I2' else None)
    μ, φ = spc.keygen()
    st = Statement(spc, μ)
    x = st.x_of(φ)
    assert st.check_integer(x)
    B = max(abs(c) for c in x).bit_length() + 2
    print(f"p = {p} ({p.nbits()} bits), n = {n}, base = {which}, B = {B}",
          flush=True)
    for k in ([kk] if kk else range(1, 8)):
        S = DigitProof(st, B, k)
        t0 = time.time()
        ok = S.run(x)
        bad = S.run(x, cheat='range')
        bad2 = S.run(x, cheat='x')
        sizes = ", ".join(f"N=2^{lN}: {S.size_bits(lN) / 8 / 1024:.1f} KiB"
                          for lN in (8, 12, 16))
        print(f"k = {k}: {S.nw} digits + {S.nmask} masks, degree {S.d}, "
              f"q {S.q.bit_length()} bits; valid {ok}, out-of-range digit "
              f"{bad}, wrong x {bad2}; {time.time() - t0:.1f}s; {sizes}", flush=True)
