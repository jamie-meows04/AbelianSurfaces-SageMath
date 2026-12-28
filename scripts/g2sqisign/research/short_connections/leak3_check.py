"""Rerun leak3.py and check that the loop is a primitive non-integer element of End(E_1) = O_L(J_1).

Usage: python leak3_check.py p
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

import runpy, sys
D = '/mnt/project-files/scripts/g2sqisign/research/short_connections'
sys.path.insert(0, D)
sys.argv = ['leak3.py', sys.argv[1]]
g = runpy.run_path(D + '/leak3.py', run_name='__main__')
from sage.all import QQ, ZZ, matrix, FreeModule, lcm, gcd
iko, data, loop, coords8 = g['iko'], g['data'], g['loop'], g['coords8']
bs = list(iko.O0.basis()); B = iko.O0.quaternion_algebra()
S1, pol1, x = data[0]
S = matrix(QQ, [coords8(iko, (x[0]*b, x[1]*b)) for b in bs])
L = FreeModule(ZZ, 8).intersection(S.row_space())
J = [sum(c*b for c, b in zip(S.solve_left(w), bs)) for w in L.basis()]
I = B.ideal(J); OL = I.left_order()
print("J_1 norm:", I.norm(), " O_L(J_1) maximal?", OL.discriminant() == iko.O0.discriminant())
M = matrix(QQ, [list(B(e)) for e in OL.basis()])
c = M.solve_left(matrix(QQ, [list(loop)]))[0]
d = lcm([t.denominator() for t in c]); n = gcd([ZZ(t*d) for t in c])
γ = (d/n) * loop
print("primitive multiple γ in O_L(J_1):", γ in OL, " γ in Z?", all(t == 0 for t in list(γ)[1:]))
N = ZZ(γ.reduced_norm()); print("deg γ: bits", N.nbits(), " small factors", [f for f in N.factor(limit=10**5)][:-1] , " tr γ bits", ZZ(γ.reduced_trace()).nbits())
print("disc Z[γ] < 0:", γ.reduced_trace()**2 - 4*N < 0, " p =", iko.p, " γ in O_L with Z-coords:", [ZZ(t).nbits() for t in M.solve_left(matrix(QQ,[list(γ)]))[0]])
