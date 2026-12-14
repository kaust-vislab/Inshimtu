"""A stand-in simulation: copies Gray-Scott steps into a directory, one at a time.

    python fake_sim.py OUTDIR STEP [STEP ...] [--fail]
"""
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GS = os.path.join(HERE, "data", "gray-scott", "pvti")

args = [a for a in sys.argv[1:] if a != "--fail"]
out, steps = args[0], [int(s) for s in args[1:]]
os.makedirs(out, exist_ok=True)
for s in steps:
    name = f"grayScott_step-{s:06d}"
    shutil.copytree(os.path.join(GS, name), os.path.join(out, name))
    shutil.copy(os.path.join(GS, name + ".pvti"), os.path.join(out, name + ".pvti"))
    time.sleep(0.3)
with open(os.path.join(os.path.dirname(os.path.abspath(out)), "sim_ran"), "w"):
    pass
sys.exit(3 if "--fail" in sys.argv else 0)
