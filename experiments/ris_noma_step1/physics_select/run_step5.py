"""Select updated networks and a short PSO budget using development only."""
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physics_select.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
