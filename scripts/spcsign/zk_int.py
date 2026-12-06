"""SPC-Sign over the integers: VOLE-in-the-head with no range proof.

Same statement as ``zk_toy.py``: the signer knows the 16 integer coordinates
w of a connection φ (in a basis of M2(O0) reduced for trd tr(X* μ X)) with
f_j(w) = t_j for the 6 integer quadratic equations of φ* μ φ = 2^n μ0.

The earlier proofs worked in a field F_q and needed q > 2^n plus a range
proof, so that the equations mod q held over Z; every committed digit then
cost log2 q bits. Here the commitment itself is over Z:

- VOLE-in-the-head over Z. In repetition t each of N parties has a seed
  giving integers r_ti in [0, R); u_t = sum_i r_ti and v_t = sum_i i r_ti.
  For the hidden party Δ_t the verifier computes, from the other seeds,
  K_t = sum_{i != Δ_t} (Δ_t - i) r_ti = Δ_t u_t - v_t, an identity over Z.
  The corrections c_0 = w - u_1 and c_t = u_1 - u_t (t >= 2) are sent in
  clear; they are integers of about log2 R + log2 N bits, not log2 q.
  With Δ = sum_t Δ_t N^(t-1) and V = sum_t N^(t-1) v_t this gives one
  integer VOLE K_w = Δ w - V with Δ uniform in [0, N^τ).
- Check modulo a random prime. Only after the commitments are hashed is a
  prime ℓ of 192 bits derived; the prover proves sum_j σ_j (f_j(w) - t_j) = 0
  mod ℓ with one degree-2 QuickSilver check (two elements of F_ℓ). If w is
  not a solution over Z, the nonzero integer f_j(w) - t_j (at most a few
  hundred bits, since w = c_0 + u_1 is bounded by what was sent) has at most
  a handful of prime factors of 192 bits, so ℓ divides it with negligible
  probability.

No range proof is needed: any integer w with f_j(w) = t_j over Z is a
connection of degree exactly 2^n, i.e. an SPC solution. Zero knowledge for
the corrections uses Fiat--Shamir with aborts: once Δ_t is known, the signer
restarts unless w_k - r_{t,Δ_t,k} lies in the window [-R + 2^(B-1), -2^(B-1)]
for every coordinate and repetition, which makes the revealed values uniform
on that window whatever w is (the opened parties' r are unconditioned). The
QuickSilver mask is a VOLE value with range ℓ 2^128, statistically uniform
mod ℓ.

VOLE consistency check (as in FAEST): a prover could send corrections c_t
that do not align the repetitions, so that K is not of the form Δ u - V for
a single u; the QuickSilver polynomial is then multivariate in the small
Δ_t and could vanish with probability about 1/N. So, with a random hash
h mod ℓ chosen after the commitments, the prover also sends ũ = h·u_1 and
ṽ_t = h·v_t (masked by one more random VOLE index) and the verifier checks
h·K'_t = Δ_t ũ - ṽ_t mod ℓ for every repetition.

Usage::

    python spcsign/zk_int.py p [N] [tau]

- ``p``: prime congruent to 3 mod 4.
- ``N``: parties per repetition, a power of 2 (default 256).
- ``tau``: repetitions (default 128 / log2 N).
"""
import hashlib
import sys
import time
from sage.all import ZZ, next_prime, set_random_seed
from klpt2.iko import IKO
from spcsign.spc import SPC
from spcsign.zk_toy import Statement

λ_BITS = 128
ELL_BITS = 192
κ = 12                       # R = 2^(B + κ): abort rate about 16 τ 2^-κ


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


class IntSign:
    """VOLE-in-the-head over Z for a Statement."""

    def __init__(self, st, B, N=256, tau=None):
        self.st, self.B, self.N = st, B, N
        self.logN = N.bit_length() - 1
        assert 2 ** self.logN == N
        self.tau = tau or -(-λ_BITS // self.logN)
        self.m = 16                                # witness length
        # bit sizes of the r's: 16 witness coordinates, the QuickSilver
        # mask, the hash mask
        self.sizes = [B + κ] * self.m + [ELL_BITS + λ_BITS] * 2
        self.L = len(self.sizes)
        # verifier rejects corrections longer than this (binds |w|)
        self.cbits = [s + self.logN + 1 for s in self.sizes]

    # --- shared pieces --------------------------------------------------
    def prime(self, h1):
        h = int.from_bytes(hashlib.shake_256(h1 + b'ell').digest(24), 'big')
        return int(next_prime(2 ** (ELL_BITS - 1) + h % 2 ** (ELL_BITS - 1)))

    def hashvec(self, h1, ell):
        """Coefficients of the consistency hash (last index: mask, 1)."""
        d = hashlib.shake_256(h1 + b'hash').digest(32 * (self.L - 1))
        return [int.from_bytes(d[32 * k:32 * k + 32], 'big') % ell
                for k in range(self.L - 1)] + [1]

    def sigma(self, h1, ell):
        return [int.from_bytes(hashlib.shake_256(h1 + bytes([j])).digest(32),
                               'big') % ell for j in range(6)]

    def deltas(self, h2):
        d = hashlib.shake_256(h2 + b'delta').digest(4 * self.tau)
        return [int.from_bytes(d[4 * t:4 * t + 4], 'big') % self.N
                for t in range(self.tau)]

    def quad(self, X, σ, ell, Δpow):
        """sum_j σ_j (f_j(X) - t_j Δ^2) mod ell, X numbers or [c0, c1]."""
        st = self.st
        tot = 0
        for j in range(6):
            s = sum(c * X[i] * X[l] for (i, l), c in st.C[j].items())
            tot += σ[j] * (s - st.target[j] * Δpow)
        return tot % ell

    # --- prover ---------------------------------------------------------
    def sign(self, msg, w, salt=b'', zk=True):
        """Sign; ``zk=False`` skips the aborts (a cheater need not abort)."""
        N, τ, B, L = self.N, self.tau, self.B, self.L
        lo, hi = 2 ** (B - 1), None
        for attempt in range(1000):
            root = hashlib.shake_256(salt + bytes([attempt % 256]) +
                                     attempt.to_bytes(4, 'big') +
                                     repr(w).encode() + msg).digest(32)
            seeds = [[hashlib.shake_256(root + bytes([t]) +
                                        i.to_bytes(4, 'big')).digest(16)
                      for i in range(N)] for t in range(τ)]
            r = [[expand_ints(s, self.sizes) for s in row] for row in seeds]
            u = [[sum(r[t][i][k] for i in range(N)) for k in range(L)]
                 for t in range(τ)]
            v = [[sum(i * r[t][i][k] for i in range(N)) for k in range(L)]
                 for t in range(τ)]
            c0 = [w[k] - u[0][k] for k in range(self.m)]
            ct = [[u[0][k] - u[t][k] for k in range(L)] for t in range(1, τ)]
            coms = [[H(s) for s in row] for row in seeds]
            h1 = H(msg, coms, c0, ct)
            ell = self.prime(h1)
            σ = self.sigma(h1, ell)
            V = [sum(N ** t * v[t][k] for t in range(τ)) for k in range(L)]
            # x_k(Δ) = w_k Δ - V_k; coefficients of Δ^1 and Δ^0
            A1 = A0 = 0
            st = self.st
            for j in range(6):
                for (i, l), c in st.C[j].items():
                    A1 -= σ[j] * c * (w[i] * V[l] + w[l] * V[i])
                    A0 += σ[j] * c * V[i] * V[l]
            mask = u[0][self.m]
            Bmsg = ((A1 + mask) % ell, (A0 - V[self.m]) % ell)
            hv = self.hashvec(h1, ell)
            ũ = sum(a * b for a, b in zip(hv, u[0])) % ell
            ṽ = [sum(a * b for a, b in zip(hv, v[t])) % ell
                 for t in range(τ)]
            h2 = H(h1, Bmsg, ũ, ṽ)
            Δt = self.deltas(h2)
            # Fiat--Shamir with aborts on the hidden parties' values
            ok = all(-(2 ** (B + κ)) + lo <= w[k] - r[t][Δt[t]][k] <= -lo
                     for t in range(τ) for k in range(self.m))
            if zk and not ok:
                continue
            return {'c0': c0, 'ct': ct, 'B': Bmsg, 'h2': h2, 'ũ': ũ, 'ṽ': ṽ,
                    'open': [{i: seeds[t][i] for i in range(N)
                              if i != Δt[t]} for t in range(τ)],
                    'com_hidden': [coms[t][Δt[t]] for t in range(τ)],
                    'attempts': attempt + 1}
        raise RuntimeError("too many aborts")

    # --- verifier -------------------------------------------------------
    def verify(self, msg, sig):
        N, τ, L = self.N, self.tau, self.L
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
        Kw = [K[k] + Δ * sig['c0'][k] for k in range(self.m)]
        h1 = H(msg, coms, sig['c0'], sig['ct'])
        ell = self.prime(h1)
        σ = self.sigma(h1, ell)
        B1, B0 = sig['B']
        lhs = (self.quad(Kw, σ, ell, Δ * Δ) + K[self.m]) % ell
        if lhs != (B1 * Δ + B0) % ell:
            return False
        hv = self.hashvec(h1, ell)
        for t in range(τ):
            hk = sum(a * b for a, b in zip(hv, Kp[t])) % ell
            if hk != (Δt[t] * sig['ũ'] - sig['ṽ'][t]) % ell:
                return False
        return H(h1, sig['B'], sig['ũ'], sig['ṽ']) == sig['h2']

    # --- sizes ----------------------------------------------------------
    def size_bits(self, N=None):
        """Signature size in bits, with a seed tree.

        Corrections c_0 (witness only) and c_t (all indices, t >= 2); per
        repetition a seed-tree path (λ log2 N), the hidden party's
        commitment (2λ) and ṽ_t; once the two QuickSilver values, ũ and h2.
        """
        logN = (N or self.N).bit_length() - 1
        τ = -(-λ_BITS // logN)
        cb = [s + logN + 1 for s in self.sizes]
        return (sum(cb[:self.m]) + (τ - 1) * sum(cb)
                + τ * (λ_BITS * logN + 2 * λ_BITS + ELL_BITS)
                + 3 * ELL_BITS + 2 * λ_BITS)

if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    tau = int(sys.argv[3]) if len(sys.argv) > 3 else None
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    set_random_seed(0)
    spc = SPC(iko, n, base=iko.I2)
    μ, φ = spc.keygen()
    st = Statement(spc, μ)
    w = st.x_of(φ)
    assert st.check_integer(w)
    B = max(abs(c) for c in w).bit_length() + 1
    S = IntSign(st, B, N, tau)
    print(f"p = {p} ({p.nbits()} bits), n = {n}, B = {B}, N = {N}, "
          f"tau = {S.tau}, ℓ {ELL_BITS} bits", flush=True)
    t0 = time.time()
    sig = S.sign(b'hello', w)
    t1 = time.time()
    ok = S.verify(b'hello', sig)
    t2 = time.time()
    print(f"sign {t1 - t0:.1f}s ({sig['attempts']} attempt(s)), verify "
          f"{t2 - t1:.1f}s; valid {ok}; other message "
          f"{S.verify(b'bye', sig)}", flush=True)
    bad = list(w)
    bad[0] += 1
    print(f"wrong witness (one coordinate off by 1): "
          f"{S.verify(b'hello', S.sign(b'hello', bad))}", flush=True)
    # w + q0 e_0 satisfies the equations mod a fixed prime q0 of the same
    # size as ell, but not over Z: it must be rejected since ell is random
    q0 = int(next_prime(2 ** (ELL_BITS - 1)))
    fake = [w[0] + q0] + list(w[1:])
    print(f"witness correct only mod a fixed 192-bit prime: "
          f"{S.verify(b'hello', S.sign(b'hello', fake, zk=False))}",
          flush=True)
    sig2 = dict(sig, ct=[list(row) for row in sig['ct']])
    sig2['ct'][0][0] += 1
    print(f"signature with one correction changed: "
          f"{S.verify(b'hello', sig2)}", flush=True)
    att = [S.sign(b'm%d' % k, w)['attempts'] for k in range(10)]
    print(f"attempts over 10 signatures (aborts): {att}", flush=True)
    sizes = ", ".join(f"N=2^{e}: {S.size_bits(2 ** e) / 8 / 1024:.2f} KiB"
                      for e in (8, 12, 16))
    print(f"size with seed tree: {sizes}", flush=True)
