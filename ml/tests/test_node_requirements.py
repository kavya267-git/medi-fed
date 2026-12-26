"""requirements-node.txt: a hospital node's machine installs only this file (scripts/setup_hospital.py), so it must
pin every package the node's code imports, at the coordinator's versions."""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = {"ml", "analytics", "app", "backend", "scripts", "hospital_agent", "experiments", "__future__"}
DIST_NAMES = {"PIL": "pillow", "sklearn": "scikit-learn"}
# Imported only where a node never goes: DICOM files in X-ray Predict (coordinator and agent) and the tests.
OPTIONAL = {"pydicom", "pytest"}


def _pins(path: Path) -> dict:
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            name, sep, version = line.partition("==")
            pins[name.strip().lower()] = version.strip() if sep else None
    return pins


def _third_party_imports(paths) -> set:
    found = set()
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                found.add(node.module.split(".")[0])
    return {name for name in found if name not in sys.stdlib_module_names and name not in LOCAL}


def _node_sources() -> list:
    # Every import counts, also those inside functions: the secure-aggregation one is (ml/training/hospital_node.py).
    files = [ROOT / "scripts" / "setup_hospital.py"]
    for package in ("ml", "analytics/privacy"):
        files += [path for path in (ROOT / package).rglob("*.py") if "tests" not in path.parts]
    return files


def test_node_requirements_list_every_package_the_node_imports():
    node = _pins(ROOT / "requirements-node.txt")
    needed = {DIST_NAMES.get(name, name).lower() for name in _third_party_imports(_node_sources()) - OPTIONAL}
    assert "cryptography" in needed  # the scan sees the lazy secure-aggregation import
    assert not sorted(needed - set(node)), f"requirements-node.txt lacks {sorted(needed - set(node))}"


def test_node_requirements_pin_the_coordinators_versions():
    node = _pins(ROOT / "requirements-node.txt")
    coordinator = _pins(ROOT / "backend" / "requirements.txt")
    for name, version in node.items():
        assert version, f"{name} is not pinned in requirements-node.txt"
        assert coordinator.get(name) == version, f"{name}: node {version}, coordinator {coordinator.get(name)}"
