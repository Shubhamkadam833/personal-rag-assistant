"""Tests for the shared growth calculation (rag/growth.py)."""
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from rag.growth import growth_between


@pytest.mark.parametrize("previous, current, change, percent, direction", [
    ("100", "125", "25", "25.00", "growth"),
    ("100", "80", "-20", "-20.00", "decline"),
    ("100", "100", "0", "0.00", "no change"),
    ("0.1", "0.3", "0.2", "200.00", "growth"),           # floats give 0.19999999999999998
    ("800", "801", "1", "0.13", "growth"),               # 0.125 rounds half up
    ("0.000001", "1000000000000000", "999999999999999.999999", "99999999999999999999900.00", "growth"),
])
def test_growth(previous, current, change, percent, direction):
    assert growth_between(Decimal(current), Decimal(previous)) == {
        "change": change, "growth_percent": percent, "direction": direction}


@pytest.mark.parametrize("previous, reason", [("0", "zero"), ("-5", "negative")])
def test_growth_from_a_zero_or_negative_base_is_undefined(previous, reason):
    out = growth_between(Decimal(10), Decimal(previous))
    assert out["growth_percent"] is None and out["direction"] == "undefined" and reason in out["note"]


def test_importing_it_loads_no_other_app_code():
    code = "import sys, rag.growth; print(sorted(m for m in sys.modules if m.startswith('rag')))"
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent,
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "['rag', 'rag.growth']"
