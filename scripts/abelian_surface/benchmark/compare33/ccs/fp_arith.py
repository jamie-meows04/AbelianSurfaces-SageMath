r"""
Native `\mathbb{F}_{p^2}` arithmetic for the vendored KummerIsogenies code.

The original ``fp_arith.py`` (taken by Corte-Real Santos, Costello and Smith
from the ApresSQI codebase) represents `a_1 + i a_2` as a pair of Python
integers and counts operations. This replacement keeps the function names
used by ``kummer_arithmetic.py`` and ``isogeny33.py`` but works on Sage
finite field elements, so the timings use the same arithmetic as the rest of
the comparison.
"""


def fp2_add(a, b):
    """Return ``a + b``."""
    return a + b


def fp2_sub(a, b):
    """Return ``a - b``."""
    return a - b


def fp2_mul(a, b):
    """Return ``a * b``."""
    return a * b


def fp2_sqr(a):
    """Return ``a^2``."""
    return a * a


def fp2_inv(a):
    """Return ``1/a``."""
    return ~a


fp_mul = fp2_mul
