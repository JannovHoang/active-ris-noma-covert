"""Run from the repository root with the existing CPU Python environment."""
import os
from pathlib import Path
import sys

# Gioi han thread trong process nay, khong sua cau hinh Python cua nguoi dung.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")
sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from physics_data.cli import main
else:
    from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
