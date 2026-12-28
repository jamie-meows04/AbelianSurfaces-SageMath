r"""
Run every test file of the ``scripts`` library.

Each ``test_*.py`` in this folder is run in its own process, with the same
arguments; the doctests of the modules are run separately with
``sage -t``.

Usage::

    sage tests/run_all.py [quick]

- ``quick``: pass ``quick`` to every test file for a shorter run.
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

import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == '__main__':
    failed = []
    for path in sorted(glob.glob(os.path.join(HERE, 'test_*.py'))):
        name = os.path.basename(path)
        t = time.time()
        result = subprocess.run([sys.executable, path] + sys.argv[1:],
                                capture_output=True, text=True)
        status = 'ok' if result.returncode == 0 else 'FAILED'
        print(f"{name:28s} {status:6s} {time.time() - t:7.1f}s", flush=True)
        if result.returncode:
            failed.append(name)
            print(result.stdout[-2000:] + result.stderr[-2000:])
    print(f"\n{len(failed)} failing file(s) {failed}")
    sys.exit(1 if failed else 0)
