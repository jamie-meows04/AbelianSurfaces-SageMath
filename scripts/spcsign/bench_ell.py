r"""
Benchmark SPC-Sign with `(\ell,\ell)`-walks for several primes `\ell`.

For each characteristic `p` and each prime `\ell`, this builds an
:class:`~spcsign.spc_ell.SPCEll` instance on the base `I_2` with the
default walk length `k` (the largest with `\ell^k \le p / 8`), generates a
key, and signs and verifies with :class:`~spcsign.zk_int.IntSign`. It
prints one Markdown table with:

- the parameters: `k`, the bits of `\ell^k`, the public witness size `B`
  (`|w_i| < 2^{B-1}`) and the actual largest witness coordinate, and the
  bits of the fixed check prime of the proof;
- timings: building the `(\ell,\ell)`-step matrices (once per `p` and
  `\ell`), key generation, signing and verification (means over
  ``reps`` messages; signing includes the aborts and grinding);
- sizes: the public key as the six quadratic forms of the statement and the
  signature with a seed tree for `N = 2^8, 2^{12}, 2^{16}` parties.

Usage::

    sage spcsign/bench_ell.py [p ...] [--ells=2,3,5,7] [--N=256]
        [--reps=3] [--grind=16]

- ``p``: characteristics, each congruent to 3 mod 4 (default 1019,
  2^61 - 1 and 2^127 - 1); ``2^e-1`` is accepted.
- ``--ells``: the primes `\ell`, comma separated (default 2,3,5,7).
- ``--N``: parties per repetition used for the timed signatures (default
  256).
- ``--reps``: signatures timed per instance (default 3).
- ``--grind``: grinding bits (default 16).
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

from sage.all import ZZ, set_random_seed

from klpt2.iko import IKO
from spcsign.spc_ell import SPCEll, StatementEll, public_bound_ell
from spcsign.zk_int import IntSign


def parse_prime(s):
    """Parse ``1019`` or ``2^127-1``."""
    if '^' in s:
        base, rest = s.split('^')
        e, _, c = rest.partition('-')
        return ZZ(base) ** int(e) - (int(c) if c else 0)
    return ZZ(s)


def pk_bits(st):
    """Bits of the public key given as the six quadratic forms and target."""
    coeffs = [c for C in st.C for c in C.values()] + list(st.target)
    return sum(abs(int(c)).bit_length() + 1 for c in coeffs)


def bench(p, ell, N, reps, grind):
    """Return a dictionary of measurements for one instance."""
    iko = IKO(p)
    set_random_seed(0)
    t = time.time()
    spc = SPCEll(iko, ell, base=iko.I2)
    spc.steps
    t_steps = time.time() - t
    t = time.time()
    μ, φ = spc.keygen()
    st = StatementEll(spc, μ)
    w = st.x_of(φ)
    B = int(public_bound_ell(st)).bit_length() + 1
    S = IntSign(st, B, N, None, grind)
    t_key = time.time() - t
    assert spc.is_connection(φ, μ) and st.check_integer(w)
    ts, tv, att = [], [], []
    for r in range(reps):
        msg = b'message %d' % r
        t = time.time()
        sig = S.sign(msg, w)
        ts.append(time.time() - t)
        t = time.time()
        ok = S.verify(msg, sig)
        tv.append(time.time() - t)
        assert ok, "signature does not verify"
        att.append(sig['attempts'])
    return {
        'p': p, 'ell': ell, 'k': spc.k, 'deg_bits': spc.degree.nbits(),
        'B': S.B, 'w_bits': max(abs(c) for c in w).bit_length(),
        'chk_bits': S.ell_bits, 'tau': S.tau,
        't_steps': t_steps, 't_key': t_key,
        't_sign': sum(ts) / reps, 't_verify': sum(tv) / reps,
        'attempts': sum(att) / reps, 'pk': pk_bits(st) / 8 / 1024,
        'sig': [S.size_bits(2 ** e) / 8 / 1024 for e in (8, 12, 16)],
    }


def pname(p):
    """Short name of ``p``: ``2^e-1`` for Mersenne primes."""
    if (p + 1).is_power_of(2):
        return f"2^{(p + 1).nbits() - 1}-1"
    return str(p)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opts = dict(a[2:].split('=', 1) for a in sys.argv[1:]
                if a.startswith('--'))
    primes = [parse_prime(a) for a in args] or \
        [ZZ(1019), ZZ(2) ** 61 - 1, ZZ(2) ** 127 - 1]
    ells = [int(x) for x in opts.get('ells', '2,3,5,7').split(',')]
    N = int(opts.get('N', 256))
    reps = int(opts.get('reps', 3))
    grind = int(opts.get('grind', 16))
    for p in primes:
        if p % 4 != 3:
            raise ValueError(f"p = {p} is not 3 mod 4")
    print(f"N = {N} for timings, grind = {grind}, {reps} signature(s) "
          f"per instance\n", flush=True)
    head = ("| p | ℓ | k | ℓ^k bits | B | max abs(w) bits | check prime "
            "bits | τ | steps (s) | keygen (s) | sign (s) | verify (s) | "
            "attempts | pk (KiB) | sig 2^8 / 2^12 / 2^16 (KiB) |")
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for p in primes:
        for ell in ells:
            r = bench(p, ell, N, reps, grind)
            sig = " / ".join(f"{x:.2f}" for x in r['sig'])
            print(f"| {pname(p)} | {ell} | {r['k']} | {r['deg_bits']} | "
                  f"{r['B']} | {r['w_bits']} | {r['chk_bits']} | "
                  f"{r['tau']} | {r['t_steps']:.1f} | {r['t_key']:.1f} | "
                  f"{r['t_sign']:.2f} | {r['t_verify']:.2f} | "
                  f"{r['attempts']:.1f} | {r['pk']:.2f} | {sig} |",
                  flush=True)
