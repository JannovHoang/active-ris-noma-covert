"""CLI entry for the development integration pilot."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from physics_pilot.cli import main
else:
    from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
