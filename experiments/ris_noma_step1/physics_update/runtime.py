"""Read-only authenticated bridge to the archived channel and numerical kernels."""
import hashlib
import importlib
from importlib.machinery import ModuleSpec
import json
from pathlib import Path
import sys
from types import ModuleType


HERE = Path(__file__).resolve().parent
_loaded_root = None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path, text=False):
    path = Path(path)
    # Cho phep LF/CRLF tren Windows, nhung khong chap nhan sua noi dung.
    b = path.read_text(encoding="utf-8-sig").encode("utf-8") if text else path.read_bytes()
    return hashlib.sha256(b).hexdigest()


class Runtime:
    def __init__(self, repo):
        global _loaded_root
        self.repo = Path(repo).resolve()
        self.development = self.repo / "results" / "step7h_development32"
        baseline = read_json(HERE / "baseline.json")
        self.verified_files = []
        for row in baseline["files"]:
            path = self.repo / row["path"]
            if not path.is_file() or digest(path, row["mode"] == "text_lf") != row["sha256"]:
                raise ValueError(f"Baseline file missing or changed: {path}")
            self.verified_files.append(path)
        package = self.development / "source_snapshot" / "step7h" / "frozen_runtime" / "ris_noma"
        if _loaded_root is not None and _loaded_root != package:
            raise RuntimeError("A process cannot switch authenticated runtime roots")
        # Alias rieng tranh nham voi package ris_noma dang hoat dong trong repo.
        name = "physics_update._legacy"
        sys.dont_write_bytecode = True
        if name not in sys.modules:
            # Snapshot dung namespace package, nen khong gia dinh co __init__.py.
            module = ModuleType(name)
            module.__package__ = name
            module.__path__ = [str(package)]
            module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
            module.__spec__.submodule_search_locations = [str(package)]
            sys.modules[name] = module
        _loaded_root = package
        self.namespace = name
        self.baseline = baseline
        self.plan = read_json(self.development / "plan.json")
        if self.plan["stage"] != "development":
            raise ValueError("Only the development archive is supported here")

    def module(self, name):
        return importlib.import_module(f"{self.namespace}.{name}")

    def context(self, job, samples, entropy):
        import numpy as np
        geometry = read_json(self.development / "inputs" / "stage_plan.json")["geometry_spec"]
        c, layout, metadata = self.module("continuous_data").geometry_from(
            geometry, read_json(self.development / "inputs" / "physics.json"),
            read_json(self.development / "inputs" / "dataset.json"), job, samples)
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        bank = self.module("channels").build_bank(c, layout, rng)
        return c, layout, bank, metadata

