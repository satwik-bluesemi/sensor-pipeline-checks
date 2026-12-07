"""The cover script reproduces the Part 1 values: 1.76 upright, 0.57 flipped."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "validation" / "cover_pulse.py"


@pytest.fixture(scope="module")
def cover():
    spec = importlib.util.spec_from_file_location("cover_pulse", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cover_values()


def test_cover_heart_rate_is_75(cover):
    assert cover["bpm"] == pytest.approx(75.0, abs=0.05)


def test_cover_upright_ratio_is_1p76(cover):
    assert cover["ratio_upright"] == pytest.approx(1.76, abs=0.01)


def test_cover_flipped_ratio_is_0p57(cover):
    assert cover["ratio_flipped"] == pytest.approx(0.57, abs=0.01)
