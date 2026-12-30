"""SPC-Sign over the integers: VOLE-in-the-head with no range proof.

Same statement as ``spcsign.spc_sign.Statement``: the signer knows the 16
integer coordinates w of a connection φ (in a basis of M2(O0) reduced for
trd tr(X* μ X)) with f_j(w) = t_j for the 6 integer quadratic equations of
φ* μ φ = 2^n μ0.

The earlier proofs worked in a field F_q and needed q > 2^n plus a range
proof, so that the equations mod q held over Z. Every committed digit then
cost log2 q bits. Here the witness commitment itself is over Z:

- VOLE-in-the-head [VOLEitH2023]_ over Z. In repetition t each of N parties
  has a seed giving integers r_ti in [0, R); u_t = sum_i r_ti and
  v_t = sum_i i r_ti.
  For the hidden party Δ_t the verifier computes, from the other seeds,
  K_t = sum_{i != Δ_t} (Δ_t - i) r_ti = Δ_t u_t - v_t, an identity over Z.
  The corrections c_0 = w - u_1 and c_t = u_1 - u_t (t >= 2) are sent in
  clear. They are integers of about log2 R + log2 N bits, not log2 q.
  With Δ = sum_t Δ_t N^(t-1) and V = sum_t N^(t-1) v_t this gives one
  integer VOLE K_w = Δ w - V with Δ uniform in [0, N^τ).
- Check modulo a fixed public prime ℓ. The verifier rejects corrections
  longer than a public bound, so any witness w = c_0 + u_1 that a prover
  can be committed to is bounded, |w_k| < W. Then |f_j(w) - t_j| < D for a
  bound D computed from the public forms, and ℓ is the first prime above
  max(2D, 2^128, N^τ): an equation that holds mod ℓ holds over Z. The
  prover proves sum_j σ_j (f_j(w) - t_j) = 0 mod ℓ with one degree-2
  QuickSilver check [QS2021]_ (two elements of F_ℓ), with σ_j uniform in F_ℓ,
  derived after the commitments.

No range proof is needed: any integer w with f_j(w) = t_j over Z is a
connection of degree exactly 2^n, i.e. an SPC solution. Zero knowledge for
the corrections uses Fiat--Shamir with aborts: once Δ_t is known, the signer
restarts with fresh seeds unless w_k - r_{t,Δ_t,k} lies in the window
[-R + 2^(B-1), -2^(B-1)] for every coordinate and repetition, which makes
the revealed values uniform on that window whatever w is (the opened
parties' r are unconditioned). The witness bound 2^(B-1) is public: it is
the Cauchy--Schwarz bound |w_k| <= sqrt(Q(φ) Q*(d_k)), where Q(φ) is
fixed by the degree and d_k is the dual basis.

The two masks (the QuickSilver mask and the mask of the consistency hash)
are only ever used mod ℓ, and ℓ is known before the commitment, so their
VOLE coordinates live in F_ℓ: shares, sums and corrections are reduced
mod ℓ, and the masks are exactly uniform. Their corrections cost log2 ℓ
bits each. The two masks cannot be merged: with one mask, the difference
of the two masked values is a quadratic expression in w.

VOLE consistency check (as in FAEST [FAEST]_): a prover could send
corrections c_t that do not align the repetitions, so that K is not of the
form Δ u - V for a single u. The QuickSilver polynomial is then multivariate in
the small Δ_t and could vanish with probability about 1/N. So, with a random
hash h mod ℓ chosen after the commitments, the prover also sends ũ = h·u_1 and
ṽ_t = h·v_t (masked by the second mask) and the verifier checks
h·K'_t = Δ_t ũ - ṽ_t mod ℓ for every repetition.

Grinding (as in FAEST [FAEST]_): the challenge Δ is derived from
g = H(h_2, ctr), and the signer increments the 32-bit counter ctr until the
first ``grind`` bits of g are zero (2^grind hashes on average). A forger
must pay the same factor for every challenge it tries, so cheating costs
about 2^(τ log2 N + grind - 1) hashes, and τ = ⌈(128 - grind) / log2 N⌉
keeps the level of the version without grinding. After an abort the signer
starts again with fresh seeds. It must not continue with the next counter,
because that would open the rejected party's share.

REFERENCES:

- [VOLEitH2023]_ C. Baum et al., *Publicly verifiable zero-knowledge and
  post-quantum signatures from VOLE-in-the-head*. In: CRYPTO 2023, LNCS 14085,
  581--615. :doi:`10.1007/978-3-031-38554-4_19`.
- [QS2021]_ K. Yang, P. Sarkar, C. Weng and X. Wang, *QuickSilver: efficient
  and affordable zero-knowledge proofs for circuits and polynomials over any
  field*. In: ACM CCS 2021, 2986--3001. :doi:`10.1145/3460120.3484556`.
- [FAEST]_ The FAEST signature scheme, https://faest.info.

Usage::

    python spcsign/voleith_z.py p [N] [tau] [grind]

- ``p``: prime congruent to 3 mod 4.
- ``N``: parties per repetition, a power of 2 (default 256).
- ``tau``: repetitions (default ⌈(128 - grind) / log2 N⌉).
- ``grind``: grinding bits (default 16).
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
from sage.arith.misc import next_prime
from sage.matrix.constructor import matrix
from sage.misc.randstate import set_random_seed
from sage.rings.integer_ring import ZZ
from klpt2.iko import IKO
from spcsign.spc_sign import SPC, Statement

λ_BITS = 128
κ = 12                       # R = 2^(B + κ): abort rate about 16 τ 2^-κ
CTR_BITS = 32


def H(*parts):
    h = hashlib.shake_256()
    for x in parts:
        h.update(repr(x).encode())
        h.update(b'|')
    return h.digest(32)


def expand_ints(seed, sizes):
    """Integers r_k uniform in [0, 2^sizes[k]) from a seed."""
    nbytes = [(s + 7) // 8 for s in sizes]
    data = hashlib.shake_256(seed).digest(sum(nbytes))
    out, pos = [], 0
    for s, nb in zip(sizes, nbytes):
        out.append(int.from_bytes(data[pos:pos + nb], 'big') % 2 ** s)
        pos += nb
    return out


def public_bound(st):
    """Public bound on the witness coordinates of any SPC solution.

    For every φ with φ* μ φ = 2^n μ0, Q(φ) = trd tr(φ* μ φ) is fixed, and
    the k-th coordinate is the inner product of φ with the k-th dual basis
    vector, so |w_k| <= sqrt(Q(φ) (G^-1)_kk) with G the Gram matrix of the
    reduced basis.
    """
    μ = st.μ
    G = matrix(ZZ, 16, 16, [(IKO.CT(X) * μ * Y).trace().reduced_trace()
                            for X in st.E for Y in st.E])
    Q = ZZ((2 ** st.spc.n * st.spc.base).trace().reduced_trace())
    Gi = G.inverse()
    return max((Q * Gi[k, k]).floor().isqrt() + 1 for k in range(16))


class IntSign:
    """VOLE-in-the-head over Z for a Statement.

    ``B`` is the public witness size: |w_k| < 2^(B-1). The defaults use
    :func:`public_bound`.
    """

    def __init__(self, st, B=None, N=256, tau=None, grind=16):
        self.st, self.N, self.grind = st, N, grind
        self.B = B or int(public_bound(st)).bit_length() + 1
        B = self.B
        self.logN = N.bit_length() - 1
        assert 2 ** self.logN == N and 0 <= grind <= CTR_BITS
        self.tau = tau or -(-(λ_BITS - grind) // self.logN)
        self.m = 16                                # witness length
        self.L = self.m + 2                        # + QuickSilver, hash masks
        # verifier rejects witness corrections longer than this (binds |w|)
        self.cbits = B + κ + self.logN + 1
        # the fixed prime: |w_k| < W for any committed w, so
        # |f_j(w) - t_j| < D and ℓ > 2D
        W = 2 ** self.cbits + N * 2 ** (B + κ)
        D = max(sum(abs(c) for c in st.C[j].values()) * W ** 2
                + abs(st.target[j]) for j in range(6))
        # ℓ also exceeds N^τ (distinct challenges) and 2^λ (σ_j, h)
        self.ell = int(next_prime(max(2 * D + 1, 2 ** λ_BITS,
                                      N ** self.tau)))
        self.ell_bits = self.ell.bit_length()
        assert N ** self.tau < self.ell
        self.sizes = [B + κ] * self.m + [self.ell_bits + λ_BITS] * 2

    # --- shared pieces --------------------------------------------------
    def shares(self, seed):
        """A party's integer witness shares and its two mask shares mod ℓ."""
        r = expand_ints(seed, self.sizes)
        return r[:self.m] + [x % self.ell for x in r[self.m:]]

    def hashvec(self, h1):
        """Coefficients of the consistency hash (last index: mask, 1)."""
        d = hashlib.shake_256(h1 + b'hash').digest(48 * (self.L - 1))
        return [int.from_bytes(d[48 * k:48 * k + 48], 'big') % self.ell
                for k in range(self.L - 1)] + [1]

    def sigma(self, h1):
        return [int.from_bytes(hashlib.shake_256(h1 + bytes([j])).digest(48),
                               'big') % self.ell for j in range(6)]

    def ground(self, h2, ctr):
        """The challenge hash for a counter, or None if it fails grinding."""
        g = hashlib.shake_256(h2 + ctr.to_bytes(4, 'big')).digest(32)
        if int.from_bytes(g[:4], 'big') >> (CTR_BITS - self.grind):
            return None
        return g

    def deltas(self, g):
        d = hashlib.shake_256(g + b'delta').digest(4 * self.tau)
        return [int.from_bytes(d[4 * t:4 * t + 4], 'big') % self.N
                for t in range(self.tau)]

    def quad(self, X, σ, Δpow):
        """sum_j σ_j (f_j(X) - t_j Δ^2) mod ℓ."""
        st, ell = self.st, self.ell
        tot = 0
        for j in range(6):
            s = sum(c * X[i] * X[l] for (i, l), c in st.C[j].items())
            tot += σ[j] * (s - st.target[j] * Δpow)
        return tot % ell

    # --- prover ---------------------------------------------------------
    def sign(self, msg, w, salt=b'', zk=True):
        """Sign. ``zk=False`` skips the aborts (a cheater need not abort)."""
        N, τ, B, L, m, ell = self.N, self.tau, self.B, self.L, self.m, self.ell
        lo = 2 ** (B - 1)
        for attempt in range(1000):
            root = hashlib.shake_256(salt + attempt.to_bytes(4, 'big') +
                                     repr(w).encode() + msg).digest(32)
            seeds = [[hashlib.shake_256(root + bytes([t]) +
                                        i.to_bytes(4, 'big')).digest(16)
                      for i in range(N)] for t in range(τ)]
            r = [[self.shares(s) for s in row] for row in seeds]
            u = [[sum(r[t][i][k] for i in range(N)) for k in range(L)]
                 for t in range(τ)]
            v = [[sum(i * r[t][i][k] for i in range(N)) for k in range(L)]
                 for t in range(τ)]
            for t in range(τ):
                for k in range(m, L):
                    u[t][k] %= ell
                    v[t][k] %= ell
            c0 = [w[k] - u[0][k] for k in range(m)]
            ct = [[u[0][k] - u[t][k] for k in range(m)] +
                  [(u[0][k] - u[t][k]) % ell for k in range(m, L)]
                  for t in range(1, τ)]
            coms = [[H(s) for s in row] for row in seeds]
            h1 = H(msg, coms, c0, ct)
            σ = self.sigma(h1)
            V = [sum(N ** t * v[t][k] for t in range(τ)) for k in range(L)]
            # x_k(Δ) = w_k Δ - V_k
            # coefficients of Δ^1 and Δ^0
            A1 = A0 = 0
            for j in range(6):
                for (i, l), c in self.st.C[j].items():
                    A1 -= σ[j] * c * (w[i] * V[l] + w[l] * V[i])
                    A0 += σ[j] * c * V[i] * V[l]
            Bmsg = ((A1 + u[0][m]) % ell, (A0 - V[m]) % ell)
            hv = self.hashvec(h1)
            ũ = sum(a * b for a, b in zip(hv, u[0])) % ell
            ṽ = [sum(a * b for a, b in zip(hv, v[t])) % ell
                 for t in range(τ)]
            h2 = H(h1, Bmsg, ũ, ṽ)
            ctr = 0
            while (g := self.ground(h2, ctr)) is None:
                ctr += 1
            Δt = self.deltas(g)
            # Fiat--Shamir with aborts on the hidden parties' values.
            # An abort restarts with fresh seeds, never with the next counter.
            ok = all(-(2 ** (B + κ)) + lo <= w[k] - r[t][Δt[t]][k] <= -lo
                     for t in range(τ) for k in range(m))
            if zk and not ok:
                continue
            return {'c0': c0, 'ct': ct, 'B': Bmsg, 'h2': h2, 'ctr': ctr,
                    'ũ': ũ, 'ṽ': ṽ,
                    'open': [{i: seeds[t][i] for i in range(N)
                              if i != Δt[t]} for t in range(τ)],
                    'com_hidden': [coms[t][Δt[t]] for t in range(τ)],
                    'attempts': attempt + 1}
        raise RuntimeError("too many aborts")

    # --- verifier -------------------------------------------------------
    def verify(self, msg, sig):
        N, τ, L, m, ell = self.N, self.tau, self.L, self.m, self.ell
        if any(abs(c).bit_length() > self.cbits for c in sig['c0']):
            return False
        for row in sig['ct']:
            if any(abs(c).bit_length() > self.cbits for c in row[:m]):
                return False
            if any(not 0 <= c < ell for c in row[m:]):
                return False
        if not 0 <= sig['ctr'] < 2 ** CTR_BITS:
            return False
        g = self.ground(sig['h2'], sig['ctr'])
        if g is None:
            return False
        Δt = self.deltas(g)
        coms, K, Kp = [], [0] * L, []
        for t in range(τ):
            row = [None] * N
            Kt = [0] * L
            for i, s in sig['open'][t].items():
                row[i] = H(s)
                ri = self.shares(s)
                for k in range(L):
                    Kt[k] += (Δt[t] - i) * ri[k]
            row[Δt[t]] = sig['com_hidden'][t]
            coms.append(row)
            if t:
                Kt = [Kt[k] + Δt[t] * sig['ct'][t - 1][k] for k in range(L)]
            Kt = [x % ell for x in Kt]
            Kp.append(Kt)
            K = [(K[k] + N ** t * Kt[k]) % ell for k in range(L)]
        Δ = sum(N ** t * Δt[t] for t in range(τ))
        Kw = [(K[k] + Δ * sig['c0'][k]) % ell for k in range(m)]
        h1 = H(msg, coms, sig['c0'], sig['ct'])
        σ = self.sigma(h1)
        B1, B0 = sig['B']
        lhs = (self.quad(Kw, σ, Δ * Δ) + K[m]) % ell
        if lhs != (B1 * Δ + B0) % ell:
            return False
        hv = self.hashvec(h1)
        for t in range(τ):
            hk = sum(a * b for a, b in zip(hv, Kp[t])) % ell
            if hk != (Δt[t] * sig['ũ'] - sig['ṽ'][t]) % ell:
                return False
        return H(h1, sig['B'], sig['ũ'], sig['ṽ']) == sig['h2']

    # --- sizes ----------------------------------------------------------
    def size_bits(self, N=None, grind=None):
        """Signature size in bits, with a seed tree.

        Witness corrections c_0 and c_t (cbits each), mask corrections in
        c_t (log2 ℓ each). Per repetition a seed-tree path (λ log2 N), the
        hidden party's commitment (2λ) and ṽ_t. Once the two QuickSilver
        values, ũ, h_2 and the counter. For other N or grind, ℓ is the one
        those parameters would need.
        """
        N = N or self.N
        grind = self.grind if grind is None else grind
        S = self if (N, grind) == (self.N, self.grind) else \
            IntSign(self.st, self.B, N, None, grind)
        logN, τ, lb = S.logN, S.tau, S.ell_bits
        return (self.m * S.cbits + (τ - 1) * (self.m * S.cbits + 2 * lb)
                + τ * (λ_BITS * logN + 2 * λ_BITS + lb)
                + 3 * lb + 2 * λ_BITS + (CTR_BITS if grind else 0))


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    tau = int(sys.argv[3]) if len(sys.argv) > 3 else None
    grind = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    set_random_seed(0)
    spc = SPC(iko, n, base=iko.I2)
    μ, φ = spc.keygen()
    st = Statement(spc, μ)
    w = st.x_of(φ)
    assert st.check_integer(w)
    S = IntSign(st, None, N, tau, grind)
    wbits = max(abs(c) for c in w).bit_length()
    print(f"p = {p} ({p.nbits()} bits), n = {n}, N = {N}, tau = {S.tau}, "
          f"grind = {grind}; witness |w| {wbits} bits, public B = {S.B}; "
          f"fixed ℓ {S.ell_bits} bits", flush=True)
    t0 = time.time()
    sig = S.sign(b'hello', w)
    t1 = time.time()
    ok = S.verify(b'hello', sig)
    t2 = time.time()
    print(f"sign {t1 - t0:.1f}s ({sig['attempts']} attempt(s), ctr "
          f"{sig['ctr']}), verify {t2 - t1:.1f}s; valid {ok}; other message "
          f"{S.verify(b'bye', sig)}", flush=True)
    bad = list(w)
    bad[0] += 1
    print(f"wrong witness (one coordinate off by 1): "
          f"{S.verify(b'hello', S.sign(b'hello', bad, zk=False))}",
          flush=True)
    # w + ℓ e_0 satisfies the equations mod ℓ but not over Z: the length
    # check on c_0 must reject it
    fake = [w[0] + S.ell] + list(w[1:])
    print(f"witness correct only mod ℓ: "
          f"{S.verify(b'hello', S.sign(b'hello', fake, zk=False))}",
          flush=True)
    sig2 = dict(sig, ct=[list(row) for row in sig['ct']])
    sig2['ct'][0][0] += 1
    print(f"signature with one witness correction changed: "
          f"{S.verify(b'hello', sig2)}", flush=True)
    sig3 = dict(sig, ct=[list(row) for row in sig['ct']])
    sig3['ct'][0][S.m] += S.ell
    print(f"mask correction shifted by ℓ: {S.verify(b'hello', sig3)}",
          flush=True)
    print(f"counter changed: {S.verify(b'hello', dict(sig, ctr=sig['ctr'] + 1))}",
          flush=True)
    att = [S.sign(b'm%d' % k, w)['attempts'] for k in range(10)]
    print(f"attempts over 10 signatures (aborts): {att}", flush=True)
    sizes = ", ".join(f"N=2^{e}: {S.size_bits(2 ** e) / 8 / 1024:.2f} KiB"
                      for e in (8, 12, 16))
    old = ", ".join(f"N=2^{e}: {S.size_bits(2 ** e, 0) / 8 / 1024:.2f} KiB"
                    for e in (8, 12, 16))
    print(f"size with seed tree: {sizes} (without grinding: {old})",
          flush=True)
