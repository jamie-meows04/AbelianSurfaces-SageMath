"""One extra image of the secret breaks SPC: the centraliser attack.

Public key μ with secret φ (φ* μ φ = N μ0, N = 2^n). Many tempting SPC
protocols publish one more quadratic image of the secret, T = φ* ν φ, for a
public Hermitian ν:

- an algebraic linkability tag (ν = a fixed or per-event public vertex),
- an OPRF/VRF/blind evaluation where the key holder "applies φ" to a
  client form ν,
- key reuse: the same walk φ used from two different bases,
- a codomain ν' = N φ^{-*} ν φ^{-1} of a public form pushed through φ
  (then φ* ν' φ = N ν: the same situation with the roles swapped).

Then A = μ^{-1} ν and A' = (N μ0)^{-1} T satisfy

    A' = φ^{-1} μ^{-1} φ^{-*} φ* ν φ = φ^{-1} A φ,   i.e.   A φ = φ A',

a LINEAR equation in the 16 integer coordinates of φ. Its solutions form
φ·C(A'), with C(A') the centraliser of A' in M2(B), a field of degree 4
for generic A'. So the integral solutions are a rank-4 lattice in which φ
is very short (metric trd tr(X* μ X)), and LLL in dimension 4 returns ±φ.

Usage::

    python spcsign/centralizer_attack.py p [trials]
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
from sage.all import QQ, ZZ, matrix, set_random_seed
from klpt2.iko import IKO
from spcsign.spc_sign import SPC
from spcsign.sidh_id_attack import metric


def basis16(iko):
    """Z-basis of M2(O0): one basis element of O0 in one position."""
    B = iko.O0.basis()
    Z = iko.Hp(0)
    E = []
    for pos in range(4):
        for b in B:
            ent = [Z] * 4
            ent[pos] = b
            E.append(iko.matrix(*ent))
    return E


def qcoords(X):
    """16 rational coordinates of a 2x2 matrix over B (standard basis)."""
    return [c for x in X.list() for c in x.coefficient_tuple()]


def attack(iko, μ, target, ν, T, E=None):
    """Return ±φ from φ* μ φ = target and φ* ν φ = T, or ``None``."""
    E = E or basis16(iko)
    A = IKO.inverse(μ) * ν
    A1 = IKO.inverse(target) * T
    M = matrix(QQ, [qcoords(A * X - X * A1) for X in E])   # 16 x 16
    d = M.denominator()
    K = (d * M).change_ring(ZZ).left_kernel().basis_matrix()
    G = metric(iko, μ)
    U = (K * G * K.T).LLL_gram()
    L = U.T * K
    B = iko.O0.basis()
    for row in L.rows():
        X = iko.matrix(*[sum(ZZ(c) * b for c, b in zip(row[4 * t:4 * t + 4],
                                                       B))
                         for t in range(4)])
        if IKO.CT(X) * μ * X == target:
            return X, K.nrows()
    return None, K.nrows()


if __name__ == '__main__':
    p = ZZ(sys.argv[1])
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    spc = SPC(iko, n, base=iko.I2)
    E = basis16(iko)
    print(f"p = {p} ({p.nbits()} bits), n = {n}", flush=True)
    for tr in range(trials):
        set_random_seed(tr)
        μ, φ = spc.keygen()
        target = 2 ** n * spc.base
        # 1. tag/OPRF: φ* ν φ for a public vertex ν (end of a public walk)
        _, ν = spc.random_walk(iko.I2, 8)
        t0 = time.time()
        X, r = attack(iko, μ, target, ν, IKO.CT(φ) * ν * φ, E)
        ok1 = X is not None and (X == φ or X == -φ)
        t1 = time.time()
        # 2. codomain leak: ν' = codomain of a public ν0 under φ^{-1}-side,
        #    modelled as a second key on another base with the same walk
        ν0 = spc.random_walk(iko.I2, 8)[1]
        ν1 = 2 ** n * IKO.CT(IKO.inverse(φ)) * ν0 * IKO.inverse(φ)
        X2, _ = attack(iko, μ, target, ν1, 2 ** n * ν0, E)
        ok2 = X2 is not None and (X2 == φ or X2 == -φ)
        print(f"trial {tr}: kernel rank {r}; key from one tag: {ok1} "
              f"({t1 - t0:.2f}s); from a pushed-forward form: {ok2}",
              flush=True)
