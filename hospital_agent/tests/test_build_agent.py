"""build_agent.py must leave medifed_agent/defaults.py exactly as it found it, with or without --server.

The script runs on a copy in a temporary folder, and PyInstaller is replaced by a stub that fails at once, so the
test needs neither PyInstaller nor the real defaults.py. Both line endings are tried: rewriting the file in text
mode changes LF bytes on Windows and CRLF bytes elsewhere, so the test catches it on every OS.
"""

from __future__ import annotations

import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

AGENT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("eol", ["\n", "\r\n"], ids=["LF", "CRLF"])
@pytest.mark.parametrize("server", [None, "https://coordinator.example.org"], ids=["no-server", "server"])
def test_build_leaves_defaults_byte_identical(tmp_path, monkeypatch, server, eol):
    (tmp_path / "medifed_agent").mkdir()
    shutil.copy(AGENT / "build_agent.py", tmp_path / "build_agent.py")
    defaults = tmp_path / "medifed_agent" / "defaults.py"
    original = eol.join(['"""Pre-filled address."""', "", 'DEFAULT_SERVER = ""', ""]).encode("utf-8")
    defaults.write_bytes(original)
    during_build = {}

    def pyinstaller_stub(*args, **kwargs):
        during_build["defaults"] = defaults.read_bytes()
        raise subprocess.CalledProcessError(1, "PyInstaller (not run in tests)")

    monkeypatch.setattr(subprocess, "run", pyinstaller_stub)
    monkeypatch.setattr(sys, "argv", ["build_agent.py"] + (["--server", server] if server else []))
    with pytest.raises(subprocess.CalledProcessError):
        runpy.run_path(str(tmp_path / "build_agent.py"), run_name="__main__")

    assert defaults.read_bytes() == original
    if server:
        assert f'DEFAULT_SERVER = "{server}"'.encode() in during_build["defaults"]
    else:
        assert during_build["defaults"] == original
