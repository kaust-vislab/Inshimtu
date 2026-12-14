"""Launcher for interpreters without ``-m``:

    pvpython run_inshimtu2.py --watch out --pattern ... --script ...
    mpirun -np 4 pvbatch --sym run_inshimtu2.py --watch out ...

(pvbatch needs --sym, or the script runs on rank 0 only.)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inshimtu2.cli import main  # noqa: E402

rc = main()
# Return normally on success: under pvbatch, sys.exit skips MPI_Finalize and
# mpirun reports an abnormal exit.
if rc:
    sys.exit(rc)
