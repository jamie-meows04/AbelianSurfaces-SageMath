"""SIDH-style identification over SPC keys: key recovery by linear algebra.

The De Feo--Jao--Plut identification scheme, moved to the matrix world: the
public key is a vertex μ with secret walk φ (degree 2^n from I2). A round
commits to ψ: I2 -> ν1 with kernel R in A0[3^m] and to its push-forward
ψ': μ -> ν2 with kernel φ(R); on challenge 0 the prover opens R and φ(R).

Each opened pair gives Z-linear congruences on φ: for X in M2(O0) (16
integer coordinates), X(R) ⊆ φ(R) mod 3^m, i.e. e_μ(X r, s) = 0 for r in R and
s in φ(R) (φ(R) is maximal isotropic for the pairing of μ). After a few
rounds, the lattice of solutions contains φ as a very short vector for the
metric trd tr(X* μ X), and LLL returns it.

Torsion is handled abstractly: O0/3^m ≅ M2(Z/3^m) by i -> [[0,-1],[1,0]],
j -> [[a,b],[b,-a]] with a^2 + b^2 = -p, and E0[3^m] ≅ (Z/3^m)^2 with the
determinant pairing. This is exactly the information a challenge-0 opening
gives, up to the choice of basis.

Usage::

    python spcsign/sidh_id_attack.py p m [trials]

- ``p``: prime congruent to 3 mod 4 (e.g. 2305843009213693951 = 2^61 - 1).
- ``m``: commitments have degree 3^m.
- ``trials``: number of key pairs (default 3).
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
from sage.all import (ZZ, Zmod, block_matrix, identity_matrix, matrix,
                      random_vector, set_random_seed, vector)
from klpt2.iko import IKO
from spcsign.spc_sign import SPC


class Torsion:
    """Abstract model of A0[N] for N = 3^m with the action of M2(O0)."""

    def __init__(self, iko, N):
        self.iko, self.N = iko, N
        R = Zmod(N)
        self.R = R
        p = iko.p
        while True:
            a = R.random_element()
            c = R(-p) - a ** 2
            if c.is_square():
                b = c.sqrt()
                break
        I = matrix(R, [[0, -1], [1, 0]])
        J = matrix(R, [[a, b], [b, -a]])
        assert I ** 2 == -1 and J ** 2 == -p and I * J == -J * I
        one = identity_matrix(R, 2)
        inv2 = R(2) ** -1
        self.ρ_basis = [one, I, (I + J) * inv2, (one + I * J) * inv2]

    def ρ(self, x):
        """2x2 matrix of x in O0 (or of 1/2-integral quaternions)."""
        c = self.iko.change_basis(x)
        return sum(self.R(ci) * B for ci, B in zip(c, self.ρ_basis))

    def act(self, X):
        """4x4 matrix of X in M2(O0) on (Z/N)^4 = E0[N]^2."""
        return block_matrix(self.R, 2, 2, [self.ρ(x) for x in X.list()])

    def basis_matrices(self):
        """The 16 matrices act(E) for the Z-basis E of M2(O0)."""
        out = []
        B = self.iko.O0.basis()
        Z = self.iko.Hp(0)
        for pos in range(4):
            for b in B:
                ent = [Z] * 4
                ent[pos] = b
                out.append(self.act(self.iko.matrix(*ent)))
        return out

    def ω(self, u, v):
        """Product of the determinant pairings on the two factors."""
        return (u[0] * v[1] - u[1] * v[0]) + (u[2] * v[3] - u[3] * v[2])

    def random_lagrangian(self):
        """A random maximal isotropic free rank-2 subgroup of (Z/N)^4."""
        R = self.R
        while True:
            r1 = random_vector(R, 4)
            if all(ZZ(x) % 3 == 0 for x in r1):
                continue
            r2 = random_vector(R, 4)
            # make ω(r1, r2) = 0
            w = [self.ω(r1, e) for e in identity_matrix(R, 4).rows()]
            k = next((t for t in range(4) if ZZ(w[t]) % 3), None)
            if k is None:
                continue
            e = identity_matrix(R, 4).row(k)
            r2 = r2 - self.ω(r1, r2) * w[k] ** -1 * e
            M = matrix(R, [r1, r2]).change_ring(ZZ).change_ring(Zmod(3))
            if M.rank() == 2:
                return r1, r2


def metric(iko, μ):
    """Gram matrix of X -> trd tr(X* μ X) on the Z-basis of M2(O0).

    This is the natural size of a connection to μ: a connection φ of degree
    2^n from I2 has trd tr(φ* μ φ) = 4 * 2^n whatever basis μ is written in.
    """
    B = iko.O0.basis()
    Z = iko.Hp(0)
    E = []
    for pos in range(4):
        for b in B:
            ent = [Z] * 4
            ent[pos] = b
            E.append(iko.matrix(*ent))
    return matrix(ZZ, 16, 16, [(IKO.CT(X) * μ * Y).trace().reduced_trace()
                               for X in E for Y in E])


def recover(iko, T, μ, transcripts, E):
    """LLL attack: return short X with X(R) ⊆ S for all (R, S)."""
    N = T.N
    Aμ = T.act(μ)
    rows = []
    for (r1, r2), (s1, s2) in transcripts:
        for r in (r1, r2):
            for s in (s1, s2):
                rows.append([T.ω(Ek * r, Aμ * s) for Ek in E])
    A = matrix(ZZ, [[ZZ(x) for x in row] for row in rows])
    k = A.nrows()
    big = A.augment(N * identity_matrix(ZZ, k))
    K = big.right_kernel().basis_matrix()
    L = K.matrix_from_columns(range(16))
    L = L.echelon_form()
    L = L.matrix_from_rows([i for i in range(L.nrows()) if L[i]])
    B = iko.O0.basis()
    G16 = metric(iko, μ)
    GL = L * G16 * L.T
    U = GL.LLL_gram()
    L = U.T * L
    out = []
    for row in L.rows()[:4]:
        ent = [sum(ZZ(c) * b for c, b in zip(row[4 * t:4 * t + 4], B))
               for t in range(4)]
        out.append(iko.matrix(*ent))
    return out


def is_secret(φ, γ, iko):
    a = IKO.inverse(φ) * γ
    return all(x in iko.O0 for x in a.list()) and IKO.deg(a) == 1


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    m = int(sys.argv[2])
    trials = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    spc = SPC(iko, n, base=iko.I2)
    N = ZZ(3) ** m
    print(f"p = {p} ({p.nbits()} bits), n = {n}, N = 3^{m} "
          f"({N.nbits()} bits)", flush=True)
    for tr in range(trials):
        set_random_seed(tr)
        T = Torsion(iko, N)
        E = T.basis_matrices()
        μ, φ = spc.keygen()
        Aφ = T.act(φ)
        transcripts = []
        t0 = time.time()
        for rounds in range(1, 13):
            r1, r2 = T.random_lagrangian()
            transcripts.append(((r1, r2), (Aφ * r1, Aφ * r2)))
            cands = recover(iko, T, μ, transcripts, E)
            hit = [γ for γ in cands if is_secret(φ, γ, iko)
                   or is_secret(φ, -γ, iko)]
            if hit:
                γ = hit[0]
                print(f"trial {tr}: secret recovered after {rounds} "
                      f"challenge-0 openings "
                      f"(is_connection: {spc.is_connection(γ, μ)}"
                      f" or {spc.is_connection(-γ, μ)}), "
                      f"{time.time() - t0:.2f}s", flush=True)
                break
        else:
            print(f"trial {tr}: not recovered after 12 openings",
                  flush=True)
