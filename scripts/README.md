# scripts

Sage code for genus-2 isogeny cryptography (formerly `isogeny22/`).

| Package | Contents |
|---|---|
| `abelian_surface/` | `abelian_surface.py` (surfaces, Jacobians, products, (2,2)- and (3,3)-isogenies), `abelian_surface_hom.py` (morphism classes), `benchmark/bench_isogeny33.py` (timings of the (3,3)-isogenies), `third_party/richelot_aux.py` (MIT-licensed copy from Castryck-Decru-SageMath, used by the tests), `notes/` |
| `klpt2/` | `iko.py` (class `IKO`: the IKO correspondence, matrices ↔ (2,2)-chains), `cdklpt.py` (class `KLPT2`: the KLPT² algorithm of CDKLPT25); the unified α_p-level matrix model for all supersingular surfaces `unified_model.py` (class `UnifiedModel`: levels of any degree d, incl. LTZ (d = 2) and R₁ (d ≥ 3), and full levels) and its KLPT² `klpt2_unified.py` (class `KLPT2Unified`; replaced `ltz.py`, `klpt2_ltz.py`, `klpt2_ltz_opt.py` on 2026-11-15), `start_vertex.py`, `shape.py`; `notes/` (`klpt2_bugs.md`, `matrix_model_klpt2.md`); `research/` (`notes/r1_components.md`, `notes/unified_klpt2.md`; `tests/`) |
| `g2sqisign/` | `sqisign2_no_response.py`, `sqisign2_toy.py`; `research/` (near and short-connection experiments) |
| `spcsign/` | SPC-Sign (short polarised connections): `spc_sign.py` (class `SPC`: instances, key generation, exhaustive search; `Statement`: the integer quadratic system of a public key; `SPCSign`: key generation, signing and verification), the proof system `zk_int.py` (VOLE-in-the-head over Z), the earlier proof `zk_vole.py` (VOLE, radix digits), attacks `enum_attack.py`, `sidh_id_attack.py`, `gps_leak.py`, with `.log` runs. |
| `g2cgl/` | `cgl2_hash.py` (G2CGL, CDS), `cgl2_attacks.py` (Flynn–Ti, KLPT² collision, Ohashi–Onuki); `ltz_bfs.py`, `ltz_collision.py` (LTZ graph search and the matrix-level collision with `KLPT2Unified`, any level degree; runs in `ltz_collision.log`, `ltz_collision_compare.log`) |
| `tests/` | `test_*.py`, `run_all.py`; `data/split33_kernels.json` (split (3,3)-kernels for `test_isogenies33.py`); `klpt2_ltz/` (checks of `KLPT2Unified` on the LTZ graph incl. `t_shape.py`, `logs/`) |
| `notes/` | `code_conventions.md` |

## Installing

`scripts/` is installed as an editable package (`pyproject.toml`). With
Sage's Python, from `scripts/`:

```
python -m pip install -e .
```

After that, `abelian_surface`, `klpt2`, `g2cgl`, `g2sqisign` and `spcsign` import from
any directory, and edits take effect without reinstalling.

## Imports

Modules are imported by package, for example

```python
from sage.all import *
from abelian_surface.abelian_surface import EllipticProduct
from klpt2.iko import IKO
from klpt2.cdklpt import KLPT2
from klpt2.unified_model import UnifiedModel
from klpt2.klpt2_unified import KLPT2Unified
from g2cgl.cgl2_hash import CDSHash
```

Import `sage.all` before the library modules. No file changes `sys.path`;
test helpers in the same folder (e.g. `test_isogenies`) are found because
Python searches the running script's own folder.

## Runnable files

Usage and arguments are in each file's docstring.

- `tests/`: `run_all.py`, `test_*.py`
- `abelian_surface/benchmark/`: `bench_isogeny33.py`
- `tests/klpt2_ltz/`: `t2.py`, `t4.py`, `t5.py`, `t_opt.py`, `t_opt2.py`, `t_sv.py`, `t_aut.py`, `t_shape.py`, `model.py`, `icos.py`
- `klpt2/research/tests/`: `t_r1_connect.py`, `t_r1_bfs.py`, `r1_curve_bfs.py`, `t_unified_connect.py`, `t_d1_bfs.py`
- `g2cgl/`: `ltz_bfs.py`, `ltz_collision.py`
- `g2sqisign/research/`: `near/*.py`, `short_connections/*.py`
- `spcsign/`: `enum_attack.py`, `sidh_id_attack.py`, `gps_leak.py`, `zk_vole.py`, `zk_int.py`

## Third-party code

Parts of the library are adapted from MIT-licensed code (Castryck-Decru-SageMath, the KLPT2 proof of concept and qt-KLPT2). `THIRD_PARTY_NOTICES.txt` lists which files use which project, and each such file reproduces the licence notice in its header.
