"""The script the launcher hands to pvpython or pvbatch (which need a script
file, not ``-m``). It lives in the package, so an installed Inshimtu has it."""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
# run as a script, Python put this package's own directory first on the path:
# the directory above it is the one to import the package from
if sys.path and os.path.abspath(sys.path[0] or os.curdir) == _here:
    sys.path[0] = os.path.dirname(_here)
else:
    sys.path.insert(0, os.path.dirname(_here))

from inshimtu2.cli import main  # noqa: E402

rc = main()
# Return normally on success: under pvbatch, sys.exit skips MPI_Finalize and
# mpirun reports an abnormal exit.
if rc:
    sys.exit(rc)
