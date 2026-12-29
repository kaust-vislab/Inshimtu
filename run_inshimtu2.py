"""Launcher for interpreters without ``-m``:

    pvbatch --sym run_inshimtu2.py --watch out --files ... --replay --scripts ...
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inshimtu2.cli import launch  # noqa: E402

launch()
