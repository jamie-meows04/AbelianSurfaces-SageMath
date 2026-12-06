"""Toy SPC-Sign: Fiat--Shamir MPC-in-the-head proof of a short connection.

The signer knows φ in M2(O0) with φ* μ φ = 2^n μ0 (an SPC solution; μ is
the public key). A signature is a non-interactive zero-knowledge proof of
knowledge of such a φ, bound to the message.

Statement over F_q: the 16 integer coordinates x of φ (in a basis of
M2(O0) that is LLL-reduced for the metric trd tr(X* μ X), so that x is
small) are given in binary,
x_i = -2^(B-1) + sum_j 2^j b_ij with bits b_ij, so |x_i| < 2^(B-1); the
products y_il = x_i x_l (i <= l) are extra witness values; the 6 integer
coordinates of φ* μ φ - 2^n μ0 are linear in the y_il and must vanish. With q
larger than twice the largest value these can take, the equations then hold
over Z, not only mod q (this is why the bits are needed: mod q, solutions
are easy to find).

MPC-in-the-head with N parties and additive sharing (shares from seeds, the
last party's witness shares corrected by an explicit "aux"), multiplications
b*b = b and x_i x_l = y_il checked in one batch with a random linear
combination and one dot-product triple, as in Baum--Nof style protocols.
Five moves, made non-interactive with SHAKE-256; tau repetitions. Soundness
error per repetition is about 1/N + M/q; tau = 128 / log2 N for 128 bits.

This is a toy: no seed trees, no optimisation; proof sizes are reported both
as produced and with the standard seed-tree formula. It shows completeness,
rejection of a wrong witness, and the size of a naive instantiation.

Usage::

    python spcsign/zk_toy.py p [N] [tau] [base]

- ``p``: prime congruent to 3 mod 4.
- ``N``: number of parties (default 8).
- ``tau``: repetitions (default 4; 128-bit security needs 128 / log2 N).
- ``base``: ``random`` (default; end of a public walk) or ``I2``. The
  witness size depends on how well the base is reduced, and SPC.reduce does
  not always find a small representative, so ``I2`` shows the best case.
"""
import hashlib
import sys
import time
from sage.all import ZZ, matrix, next_prime, set_random_seed, vector
from klpt2.iko import IKO
from spcsign.spc import SPC

λ_BITS = 128


def H(*parts):
    h = hashlib.shake_256()
    for x in parts:
        h.update(repr(x).encode())
        h.update(b'|')
    return h.digest(32)


def expand(seed, label, count, q):
    """count pseudo-random elements of F_q from a seed."""
    nbytes = (q.bit_length() + λ_BITS) // 8 + 1
    data = hashlib.shake_256(seed + label.encode()).digest(nbytes * count)
    return [int.from_bytes(data[k * nbytes:(k + 1) * nbytes], 'big') % q
            for k in range(count)]


class Statement:
    """The integer quadratic system for a public key μ."""

    def __init__(self, spc, μ):
        iko = spc.iko
        self.iko, self.spc, self.μ = iko, spc, μ
        B = iko.O0.basis()
        Z = iko.Hp(0)
        self.E = []
        for pos in range(4):
            for b in B:
                ent = [Z] * 4
                ent[pos] = b
                self.E.append(iko.matrix(*ent))
        # LLL-reduce the basis for the metric trd tr(X* μ X), in which every
        # connection of degree 2^n has the same small size; the witness
        # coordinates are then about sqrt(2^n) / p^(1/4).
        G16 = matrix(ZZ, 16, 16, [(IKO.CT(X) * μ * Y).trace().reduced_trace()
                                  for X in self.E for Y in self.E])
        U = G16.LLL_gram()
        self.T = U.T
        self.Tinv = self.T.inverse()
        self.E = [sum(int(self.T[r, c]) * self.E[c] for c in range(16))
                  for r in range(16)]
        tgt = 2 ** spc.n * spc.base
        self.target = self.coords(tgt)
        # f_j(x) = sum_{i<=l} C[j][(i,l)] x_i x_l
        f = [self.coords(IKO.CT(X) * μ * X) for X in self.E]
        self.pairs = [(i, l) for i in range(16) for l in range(i, 16)]
        self.C = [dict() for _ in range(6)]
        for (i, l) in self.pairs:
            if i == l:
                v = f[i]
            else:
                X, Y = self.E[i], self.E[l]
                v = [a - b - c for a, b, c in
                     zip(self.coords(IKO.CT(X + Y) * μ * (X + Y)),
                         f[i], f[l])]
            for j in range(6):
                if v[j]:
                    self.C[j][(i, l)] = int(v[j])

    def coords(self, M):
        """The 6 integer coordinates of a Hermitian matrix in M2(O0)."""
        c = self.iko.change_basis(M[0, 1])
        return [int(M[0, 0]), int(M[1, 1])] + [int(x) for x in c]

    def x_of(self, φ):
        """Coordinates of φ in the reduced basis."""
        v = vector(ZZ, [c for x in φ.list() for c in self.iko.change_basis(x)])
        w = v * self.Tinv
        assert all(c in ZZ for c in w)
        return [int(c) for c in w]

    def check_integer(self, x):
        y = {(i, l): x[i] * x[l] for (i, l) in self.pairs}
        return all(sum(c * y[k] for k, c in self.C[j].items())
                   == self.target[j] for j in range(6))


class ToySign:
    """MPC-in-the-head signature for a Statement."""

    def __init__(self, st, B, N=8, tau=4):
        self.st, self.B, self.N, self.tau = st, B, N, tau
        maxC = max(abs(c) for Cj in st.C for c in Cj.values())
        bound = 2 * len(st.pairs) * maxC * 2 ** (2 * B) + \
            2 * max(abs(t) for t in st.target)
        self.q = int(next_prime(2 ** (bound.bit_length() + 1)))
        self.nb = 16 * B                       # bits
        self.M = self.nb + len(st.pairs)       # multiplications

    # --- witness and circuit -------------------------------------------
    def witness(self, x):
        B = self.B
        bits = []
        for xi in x:
            v = xi + 2 ** (B - 1)
            assert 0 <= v < 2 ** B, "witness out of range"
            bits += [(v >> j) & 1 for j in range(B)]
        y = [x[i] * x[l] for (i, l) in self.st.pairs]
        return bits, y

    def x_lin(self, bits, const):
        """Shares of x from shares of bits (const added by party 0)."""
        B, q = self.B, self.q
        return [(sum(bits[B * i + j] << j for j in range(B))
                 - (2 ** (B - 1) if const else 0)) % q for i in range(16)]

    def mult_wires(self, bits, y, const):
        x = self.x_lin(bits, const)
        a = bits + [x[i] for (i, l) in self.st.pairs]
        b = bits + [x[l] for (i, l) in self.st.pairs]
        c = bits + y
        return a, b, c

    def linear_check(self, y, ρ, const):
        q = self.q
        idx = {k: t for t, k in enumerate(self.st.pairs)}
        tot = 0
        for j in range(6):
            s = sum(c * y[idx[k]] for k, c in self.st.C[j].items())
            if const:
                s -= self.st.target[j]
            tot += ρ[j] * s
        return tot % q

    # --- one party ------------------------------------------------------
    def party_shares(self, seed, k, aux):
        q, M = self.q, self.M
        nb, ny = self.nb, len(self.st.pairs)
        bits = expand(seed, 'b', nb, q)
        y = expand(seed, 'y', ny, q)
        u = expand(seed, 'u', M, q)
        v = expand(seed, 'v', M, q)
        w = expand(seed, 'w', 1, q)[0]
        if aux is not None and k == self.N - 1:
            bits = [(s + d) % q for s, d in zip(bits, aux[0])]
            y = [(s + d) % q for s, d in zip(y, aux[1])]
            w = (w + aux[2]) % q
        return bits, y, u, v, w

    def party_round2(self, k, sh, r, ρ):
        q = self.q
        bits, y, u, v, w = sh
        a, b, c = self.mult_wires(bits, y, k == 0)
        α = [(ri * ai + ui) % q for ri, ai, ui in zip(r, a, u)]
        β = [(bi + vi) % q for bi, vi in zip(b, v)]
        return α, β, c, u, v, w, bits, y

    def party_z(self, k, part, A, Bt, r, ρ):
        q = self.q
        _, _, c, u, v, w, bits, y = part
        z = (-sum(ai * vi for ai, vi in zip(A, v))
             - sum(ui * bi for ui, bi in zip(u, Bt))
             + w - sum(ri * ci for ri, ci in zip(r, c))) % q
        if k == 0:
            z = (z + sum(ai * bi for ai, bi in zip(A, Bt))) % q
        return (z + self.linear_check(y, ρ, k == 0)) % q

    # --- prover ---------------------------------------------------------
    def sign(self, msg, x, rng_seed=b'toy'):
        q, N, M = self.q, self.N, self.M
        bits, y = self.witness(x)
        reps = []
        for t in range(self.tau):
            root = hashlib.shake_256(rng_seed + bytes([t]) + msg).digest(16)
            seeds = [hashlib.shake_256(root + bytes([k])).digest(16)
                     for k in range(N)]
            raw = [self.party_shares(s, k, None) for k, s in
                   enumerate(seeds)]
            sb = [sum(r_[0][i] for r_ in raw) % q for i in range(self.nb)]
            sy = [sum(r_[1][i] for r_ in raw) % q
                  for i in range(len(self.st.pairs))]
            U = [sum(r_[2][i] for r_ in raw) % q for i in range(M)]
            V = [sum(r_[3][i] for r_ in raw) % q for i in range(M)]
            W = sum(r_[4] for r_ in raw) % q
            aux = ([(bi - s) % q for bi, s in zip(bits, sb)],
                   [(yi - s) % q for yi, s in zip(y, sy)],
                   (sum(a * b for a, b in zip(U, V)) - W) % q)
            shares = [self.party_shares(s, k, aux if k == N - 1 else None)
                      for k, s in enumerate(seeds)]
            coms = [H(s, aux if k == N - 1 else None)
                    for k, s in enumerate(seeds)]
            reps.append([seeds, aux, shares, coms])
        h1 = H(msg, [r_[3] for r_ in reps])
        chal = []
        for t, rep in enumerate(reps):
            r = expand(h1, f'r{t}', M, q)
            ρ = expand(h1, f'p{t}', 6, q)
            parts = [self.party_round2(k, sh, r, ρ)
                     for k, sh in enumerate(rep[2])]
            A = [sum(p_[0][i] for p_ in parts) % q for i in range(M)]
            Bt = [sum(p_[1][i] for p_ in parts) % q for i in range(M)]
            zs = [self.party_z(k, p_, A, Bt, r, ρ)
                  for k, p_ in enumerate(parts)]
            rep += [parts, A, Bt, zs]
            chal.append((A, Bt, zs))
        h2 = H(h1, chal)
        sig = {'h1': h1, 'h2': h2, 'reps': []}
        for t, rep in enumerate(reps):
            seeds, aux, shares, coms, parts, A, Bt, zs = rep
            hid = int.from_bytes(H(h2, t), 'big') % N
            sig['reps'].append({
                'open': {k: seeds[k] for k in range(N) if k != hid},
                'com_hidden': coms[hid], 'aux': aux,
                'αβ_hidden': (parts[hid][0], parts[hid][1]),
                'z_hidden': zs[hid]})
        return sig

    # --- verifier -------------------------------------------------------
    def verify(self, msg, sig):
        q, N, M = self.q, self.N, self.M
        h1, h2 = sig['h1'], sig['h2']
        all_coms, chal = [], []
        for t, rep in enumerate(sig['reps']):
            hid = int.from_bytes(H(h2, t), 'big') % N
            r = expand(h1, f'r{t}', M, q)
            ρ = expand(h1, f'p{t}', 6, q)
            coms, parts = [None] * N, [None] * N
            for k, s in rep['open'].items():
                aux = rep['aux'] if k == N - 1 else None
                coms[k] = H(s, aux)
                parts[k] = self.party_round2(
                    k, self.party_shares(s, k, aux), r, ρ)
            coms[hid] = rep['com_hidden']
            αh, βh = rep['αβ_hidden']
            A = [(αh[i] + sum(parts[k][0][i] for k in rep['open'])) % q
                 for i in range(M)]
            Bt = [(βh[i] + sum(parts[k][1][i] for k in rep['open'])) % q
                  for i in range(M)]
            zs = [None] * N
            for k in rep['open']:
                zs[k] = self.party_z(k, parts[k], A, Bt, r, ρ)
            zs[hid] = rep['z_hidden']
            if sum(zs) % q:
                return False
            all_coms.append(coms)
            chal.append((A, Bt, zs))
        return H(msg, all_coms) == h1 and H(h1, chal) == h2

    # --- sizes ----------------------------------------------------------
    def size_bits(self, seed_tree=True):
        """Proof size in bits (seed tree: λ log2 N seed bits)."""
        lq = self.q.bit_length()
        ny = len(self.st.pairs)
        seeds = (λ_BITS * (self.N.bit_length() - 1) if seed_tree
                 else λ_BITS * (self.N - 1))
        per_rep = (seeds + 2 * λ_BITS                  # seeds, hidden com
                   + (self.nb + ny + 1) * lq           # aux
                   + (2 * self.M + 1) * lq)            # hidden broadcast
        return 2 * 256 + self.tau * per_rep


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    tau = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    which = sys.argv[4] if len(sys.argv) > 4 else 'random'
    set_random_seed(0)
    spc = SPC(iko, n, base=iko.I2 if which == 'I2' else None)
    μ, φ = spc.keygen()
    st = Statement(spc, μ)
    x = st.x_of(φ)
    assert st.check_integer(x)
    B = max(abs(c) for c in x).bit_length() + 2
    S = ToySign(st, B, N, tau)
    print(f"p = {p}, n = {n}, base = {which}, B = {B} bits per "
          f"coordinate, q = {S.q.bit_length()} bits, M = {S.M} "
          f"multiplications, N = {N}, tau = {tau}", flush=True)
    t0 = time.time()
    sig = S.sign(b'hello', x)
    t1 = time.time()
    ok = S.verify(b'hello', sig)
    t2 = time.time()
    print(f"sign {t1 - t0:.1f}s, verify {t2 - t1:.1f}s, valid: {ok}, "
          f"other message: {S.verify(b'bye', sig)}", flush=True)
    bad = list(x)
    bad[0] += 1
    sig_bad = S.sign(b'hello', bad)
    print(f"wrong witness (one coordinate off by 1): "
          f"{S.verify(b'hello', sig_bad)}", flush=True)
    print(f"size: {S.size_bits() / 8 / 1024:.1f} KiB with a seed tree "
          f"(this tau); per 128-bit security tau = "
          f"{-(-128 // (N.bit_length() - 1))}: "
          f"{S.size_bits() * (-(-128 // (N.bit_length() - 1))) / tau / 8 / 1024:.0f}"
          f" KiB", flush=True)
