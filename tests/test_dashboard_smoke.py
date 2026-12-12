from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_dashboard_renders_and_switches_controls() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.metric) == 5

    # Switch horizon to 90D, currency to AED, and scenario to STAGFLATION_JOINT.
    at.sidebar.radio[0].set_value(90).run()
    assert not at.exception
    at.sidebar.radio[1].set_value("AED").run()
    assert not at.exception
    at.sidebar.selectbox[0].set_value("STAGFLATION_JOINT").run()
    assert not at.exception
    assert len(at.metric) == 5
