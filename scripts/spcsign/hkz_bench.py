"""Time HKZ (BKZ with block size 16) against LLL for the SPCsign witness basis.

SPCsign writes the secret connection φ in a basis of M2(O0) reduced for the
quadratic form Q(X) = trd tr(X* μ X). This script compares, for random keys:

- LLL: Sage's ``LLL_gram`` on the 16 x 16 Gram matrix (what
  ``spcsign.spc_sign.Statement`` does);
- HKZ: the same LLL basis, then BKZ with block size 16 (a full HKZ reduction
  in dimension 16) with fpylll, on an integer basis obtained from a scaled
  Cholesky factor of the LLL-reduced Gram matrix. The transformation is
  exact, so the HKZ Gram matrix is computed exactly from it.

For each basis it reports the time, the bit size of the largest coordinate
of the secret witness, and the public bound B (the Cauchy--Schwarz bound
sqrt(Q(φ) (G^-1)_kk) used by ``zk_int.public_bound``), which is what sets
the signature size.

Usage::

    python spcsign/hkz_bench.py p [keys]

- ``p``: prime congruent to 3 mod 4 (e.g. 2^127 - 1).
- ``keys``: number of random keys (default 5).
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
from sage.all import ZZ, QQ, RealField, matrix, set_random_seed
from fpylll import IntegerMatrix, BKZ
from klpt2.iko import IKO
from spcsign.spc_sign import SPC

PREC = 320          # working precision of the Cholesky factor
SCALE = 100         # the integer basis is round(2^SCALE L)


def coords(iko, φ):
    return [c for x in φ.list() for c in iko.change_basis(x)]


def bounds(G, T, v, Q):
    """Largest witness bits and public-bound bits for basis rows T·E."""
    w = matrix(QQ, [v]) * T.inverse()
    assert all(c in ZZ for c in w[0])
    wbits = max(abs(ZZ(c)).nbits() for c in w[0])
    Gi = G.inverse()
    pb = max((Q * Gi[k, k]).floor().isqrt() + 1 for k in range(16))
    return wbits, pb.nbits()


def hkz(G1):
    """Unimodular U with U G1 U^T HKZ-reduced (rows), and its time."""
    t0 = time.time()
    L = G1.change_ring(RealField(PREC)).cholesky()      # G1 = L L^T
    A = (L * 2 ** SCALE).apply_map(lambda x: ZZ(x.round()))
    M = IntegerMatrix.from_matrix([list(r) for r in A.rows()])
    BKZ.reduction(M, BKZ.Param(block_size=16, flags=BKZ.AUTO_ABORT))
    Ar = matrix(ZZ, 16, 16, [[M[i, j] for j in range(16)]
                             for i in range(16)])
    U = Ar * A.inverse()
    t1 = time.time()
    assert all(c in ZZ for c in U.list()) and abs(U.det()) == 1
    return U.change_ring(ZZ), t1 - t0


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    keys = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    spc = SPC(iko, n, base=iko.I2)
    B = iko.O0.basis()
    Z = iko.Hp(0)
    E = []
    for pos in range(4):
        for b in B:
            ent = [Z] * 4
            ent[pos] = b
            E.append(iko.matrix(*ent))
    Q = ZZ((2 ** n * spc.base).trace().reduced_trace())
    print(f"p = {p.nbits()} bits, n = {n}, {keys} keys", flush=True)
    tl = th = 0
    for k in range(keys):
        set_random_seed(k)
        μ, φ = spc.keygen()
        G16 = matrix(ZZ, 16, 16, [(IKO.CT(X) * μ * Y).trace().reduced_trace()
                                  for X in E for Y in E])
        v = coords(iko, φ)
        t0 = time.time()
        T1 = G16.LLL_gram().T
        t1 = time.time()
        G1 = T1 * G16 * T1.T
        U, t_h = hkz(G1)
        T2 = U * T1
        G2 = U * G1 * U.T
        wl, bl = bounds(G1, T1, v, Q)
        wh, bh = bounds(G2, T2, v, Q)
        tl += t1 - t0
        th += t_h
        print(f"key {k}: Gram entries {max(abs(c) for c in G16.list()).nbits()}"
              f" bits; LLL {1000 * (t1 - t0):.1f} ms, HKZ extra "
              f"{1000 * t_h:.1f} ms; witness max bits LLL {wl} / HKZ {wh}; "
              f"public bound bits LLL {bl} / HKZ {bh}; b1 bits "
              f"{G1[0, 0].nbits()} / {G2[0, 0].nbits()}", flush=True)
    print(f"mean: LLL {1000 * tl / keys:.1f} ms, HKZ extra "
          f"{1000 * th / keys:.1f} ms", flush=True)
