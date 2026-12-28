"""Attacks on the SPC-LRS key image (``ring.py``).

1. ``toy p``: at toy sizes the attacker enumerates every connection of
   degree 2^n from the base to each ring member (``SPC.connections``) and
   compares tags. This de-anonymises (anonymity is exactly as hard as SPC)
   and counts how many distinct tags one key has: a key with several
   inequivalent witnesses can sign twice unlinkably.

2. ``events p k``: if tags used a different set of matrices A^(e) per event
   (and q exceeded the tag values), k events give 6k equations linear in the
   136 monomials y_a y_b, plus the 6 exact equations of φ* μ φ = 2^n μ0;
   from k = 22 on, linear algebra over Q gives all y_a y_b and so ±y.

Usage::

    python spcsign/ring_attacks.py toy p [keys]
    python spcsign/ring_attacks.py events p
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
from sage.all import (QQ, ZZ, matrix, random_matrix, set_random_seed,
                      vector)
from klpt2.iko import IKO
from spcsign.ring import SPCRing, small_form


def toy(p, keys=6):
    from sage.all import pari
    pari.allocatemem(2 ** 31, silent=True)
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    set_random_seed(1)
    base = small_form(iko, 2, 4)
    R = SPCRing(iko, n, qbits=ZZ(p).nbits(), base=base)
    print(f"p = {p}, n = {n}, base diagonal {base[0, 0]}, {base[1, 1]}",
          flush=True)
    ring = [R.keygen() for _ in range(keys)]
    for idx, (μ, φ) in enumerate(ring):
        t0 = time.time()
        st = {}
        sols = R.spc.connections(μ, 2 ** n, stats=st)
        tags = {R.tag(γ, μ) for γ in sols}
        dt = time.time() - t0
        print(f"key {idx}: {len(sols)} connections (ball {st['ball']}), "
              f"{len(tags)} distinct tag(s); secret's tag among them "
              f"{R.tag(φ, μ) in tags}; {dt:.1f}s", flush=True)


def events(p, kmax=24):
    iko = IKO(p)
    n = (p // 8).nbits() - 1
    R = SPCRing(iko, n)
    μ, φ = R.keygen()
    y = vector(ZZ, R.y_of(φ, μ))
    C = R.member(μ)[2]
    pairs = [(a, b) for a in range(16) for b in range(a, 16)]
    rows, rhs = [], []
    target = R.coords(R.N * R.μ0)
    for j in range(6):
        rows.append([C[j].get(ab, 0) for ab in pairs])
        rhs.append(target[j])
    for k in range(1, kmax + 1):
        for _ in range(6):
            X = random_matrix(ZZ, 16, 16, x=-2 ** 7, y=2 ** 7)
            A = X + X.T
            rows.append([A[a, b] * (1 if a == b else 2) for a, b in pairs])
            rhs.append(y * A * y)
        M = matrix(QQ, rows)
        r = M.rank()
        if r == len(pairs):
            m = M.solve_right(vector(QQ, rhs))
            mono = dict(zip(pairs, m))
            a0 = next(a for a in range(16) if mono[(a, a)])
            ya0 = QQ(mono[(a0, a0)]).sqrt()
            rec = vector(QQ, [mono[(min(a0, b), max(a0, b))] / ya0
                              for b in range(16)])
            print(f"k = {k} events: rank {r}/136, y recovered: "
                  f"{rec == y or rec == -y}", flush=True)
            return
        if k % 4 == 0 or k > 20:
            print(f"k = {k} events: rank {r}/136", flush=True)


if __name__ == '__main__':
    mode, p = sys.argv[1], ZZ(sys.argv[2])
    if mode == 'toy':
        toy(p, int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    else:
        events(p)
