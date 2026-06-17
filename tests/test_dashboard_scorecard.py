# tests/test_dashboard_scorecard.py
#
# Tests for override_source_counts in dashboard/app.py: the honest split of
# accepted overrides by logged provenance source. UI imports are handled so the
# real module loads with real pandas; the dashboard is resolved relative to this
# test, not the machine it was authored on. The real function is exercised, no
# copy, no drift.

from __future__ import annotations

import importlib.util
import os
import sys
import types

import pandas as pd

# app.py imports heavy UI deps (streamlit, cv2, altair). Use the real modules
# when installed; only stub what is genuinely missing. Conditional stubbing means
# cv2/altair (real deps here) are never stubbed, so they are never shadowed for
# other tests. An unconditional stub poisons cv2 across the suite.
for _name in ("streamlit", "cv2", "altair"):
    if _name in sys.modules:
        continue
    try:
        __import__(_name)
    except Exception:
        sys.modules[_name] = types.ModuleType(_name)

# Resolve the dashboard relative to this test; tests/ and dashboard/ are siblings.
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

_spec = importlib.util.spec_from_file_location("dash_app_scorecard", _APP)
dash = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dash)

osc = dash.override_source_counts


def test_counts_used_rows_by_source_most_common_first():
    df = pd.DataFrame({
        "reasoning_used": [True, True, True, True, False],
        "reasoning_source": ["vllm_vlm", "vllm_vlm", "vllm_vlm", "mock_vlm", "vllm_vlm"],
    })
    # the unused vllm_vlm row must NOT be counted
    assert osc(df) == [("vllm_vlm", 3), ("mock_vlm", 1)]


def test_no_used_rows_returns_empty():
    df = pd.DataFrame({
        "reasoning_used": [False, False],
        "reasoning_source": ["vllm_vlm", "oracle"],
    })
    assert osc(df) == []


def test_none_source_on_used_row_buckets_unknown():
    df = pd.DataFrame({
        "reasoning_used": [True, True],
        "reasoning_source": ["oracle", None],
    })
    assert osc(df) == [("oracle", 1), ("unknown", 1)]


def test_case_and_whitespace_normalized():
    df = pd.DataFrame({
        "reasoning_used": [True, True, True],
        "reasoning_source": ["VLLM_VLM", " vllm_vlm ", "vllm_vlm"],
    })
    assert osc(df) == [("vllm_vlm", 3)]


def test_missing_columns_return_empty():
    assert osc(pd.DataFrame({"step": [0, 1]})) == []
    assert osc(pd.DataFrame()) == []


def test_used_flag_nan_treated_as_false():
    df = pd.DataFrame({
        "reasoning_used": [True, None, True],
        "reasoning_source": ["oracle", "vllm_vlm", "oracle"],
    })
    # the None-used row is not an override
    assert osc(df) == [("oracle", 2)]
