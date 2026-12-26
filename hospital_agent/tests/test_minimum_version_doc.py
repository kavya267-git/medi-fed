"""docs/TEAM_SETUP.md names the minimum agent version; it must not be newer than the agent itself."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hospital_agent")]

from medifed_agent import __version__  # noqa: E402


def _version(text: str) -> tuple:
    return tuple(int(part) for part in text.split("."))


def test_team_setup_minimum_agent_version_exists():
    match = re.search(r"\*\*(\d+\.\d+\.\d+) or newer\*\*", (ROOT / "docs" / "TEAM_SETUP.md").read_text(encoding="utf-8"))
    assert match, "docs/TEAM_SETUP.md no longer states the minimum agent version"
    assert _version(match.group(1)) == (1, 6, 0)  # X-ray BatchNorm refresh (agent 1.6.0)
    assert _version(match.group(1)) <= _version(__version__)
