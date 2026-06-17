# tests/test_mission_control.py
#
# Tests for the non-UI helpers behind the Mission Control panel in
# dashboard/app.py: command construction, config discovery, process-status
# mapping, and output tailing. The Streamlit render itself is not unit-tested;
# these are the pieces that carry the logic. UI imports are handled so the real
# module loads, and the dashboard is resolved relative to this test.

from __future__ import annotations

import importlib.util
import os
import sys
import types

# app.py imports heavy UI deps (streamlit, cv2, altair). Use the real modules
# when installed; only stub what is genuinely missing. Conditional stubbing means
# cv2/altair (real deps here) are never stubbed, so they are never shadowed for
# other tests.
for _name in ("streamlit", "cv2", "altair"):
    if _name in sys.modules:
        continue
    try:
        __import__(_name)
    except Exception:
        sys.modules[_name] = types.ModuleType(_name)

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [
    os.path.join(_HERE, "..", "dashboard", "app.py"),
    os.path.join(_HERE, "..", "app.py"),
]
_APP = next((p for p in _CANDIDATES if os.path.exists(p)), None)
if _APP is None:
    import pytest

    pytest.skip(
        "dashboard app.py not found next to tests/", allow_module_level=True
    )

_spec = importlib.util.spec_from_file_location("dash_app_mc", _APP)
dash = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dash)


class _FakeProc:
    """Minimal Popen stand-in: poll() returns a preset value."""

    def __init__(self, code):
        self._code = code

    def poll(self):
        return self._code


# --- build_run_command ---------------------------------------------------

def test_command_has_adapter_steps_and_config():
    cmd = dash.build_run_command("mock", "config/settings.yaml", 30)
    assert cmd[-6:] == [
        "--adapter", "mock", "--steps", "30", "--config", "config/settings.yaml"
    ]
    assert cmd[:4] == ["uv", "run", "python", "main.py"]


def test_command_omits_config_when_none():
    cmd = dash.build_run_command("http", None, 50)
    assert "--config" not in cmd
    assert cmd[-4:] == ["--adapter", "http", "--steps", "50"]


def test_command_custom_base():
    cmd = dash.build_run_command("mock", None, 5, base=["python", "main.py"])
    assert cmd[:2] == ["python", "main.py"]


def test_command_rejects_nonpositive_steps():
    for bad in (0, -1):
        try:
            dash.build_run_command("mock", None, bad)
            assert False, "expected ValueError"
        except ValueError:
            pass


def test_command_rejects_noninteger_steps():
    try:
        dash.build_run_command("mock", None, "lots")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_command_requires_adapter():
    try:
        dash.build_run_command("", None, 10)
        assert False, "expected ValueError"
    except ValueError:
        pass


# --- discover_configs ----------------------------------------------------

def test_discover_configs_sorted(tmp_path):
    (tmp_path / "b.yaml").write_text("x: 1")
    (tmp_path / "a.yaml").write_text("y: 2")
    (tmp_path / "notes.txt").write_text("ignore me")
    names = [p.name for p in dash.discover_configs(tmp_path)]
    assert names == ["a.yaml", "b.yaml"]


def test_discover_configs_missing_dir(tmp_path):
    assert dash.discover_configs(tmp_path / "nope") == []


# --- process_status ------------------------------------------------------

def test_status_idle_when_no_proc():
    assert dash.process_status(None) == ("idle", None)


def test_status_running_when_poll_none():
    assert dash.process_status(_FakeProc(None)) == ("running", None)


def test_status_finished_on_zero():
    assert dash.process_status(_FakeProc(0)) == ("finished", 0)


def test_status_failed_on_nonzero():
    assert dash.process_status(_FakeProc(2)) == ("failed", 2)


# --- tail_text -----------------------------------------------------------

def test_tail_returns_last_lines(tmp_path):
    p = tmp_path / "out.txt"
    p.write_text("\n".join(f"line{i}" for i in range(50)) + "\n")
    tail = dash.tail_text(p, max_lines=5)
    assert tail.splitlines() == ["line45", "line46", "line47", "line48", "line49"]


def test_tail_missing_file_is_empty(tmp_path):
    assert dash.tail_text(tmp_path / "absent.txt") == ""
