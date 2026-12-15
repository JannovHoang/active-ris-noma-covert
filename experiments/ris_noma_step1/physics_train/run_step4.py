"""Entry point for reproducible CPU training on the updated-physics dataset."""
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physics_train.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
