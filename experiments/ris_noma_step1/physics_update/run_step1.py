"""Run from any directory; output is confined to results/physics_update."""
from pathlib import Path
import sys

# Khong sinh __pycache__ trong snapshot hay thu muc ma da xac minh.
sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from physics_update.cli import main
else:
    from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

