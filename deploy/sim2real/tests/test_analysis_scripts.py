import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def metrics():
    return load(ROOT / "sim2real/tools/analysis/scenario_metrics.py", "scenario_metrics_under_test")


def test_dominant_frequency_finite_and_nan(metrics):
    dt = 0.02
    x = np.sin(2 * np.pi * 1.25 * np.arange(500) * dt)
    assert metrics.dominant_frequency(x, dt) == pytest.approx(1.25, abs=0.1)
    x[100] = np.nan
    assert metrics.dominant_frequency(x, dt) is None
    assert metrics.dominant_frequency(np.full(500, np.inf), dt) is None
