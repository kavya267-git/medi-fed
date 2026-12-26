"""scripts/seed_demo.py runs more X-ray rounds than rounds of the other modalities."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "seed_demo.py"


def _module():
    spec = importlib.util.spec_from_file_location("seed_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_xray_gets_more_rounds_by_default():
    seed = _module()
    args = seed.parse_args([])
    assert seed.rounds_for("xray", args) == 8
    assert {seed.rounds_for(m, args) for m in ("ehr", "ecg", "diabetes")} == {3}
    args = seed.parse_args(["--rounds", "2", "--xray-rounds", "5"])
    assert (seed.rounds_for("ehr", args), seed.rounds_for("xray", args)) == (2, 5)
