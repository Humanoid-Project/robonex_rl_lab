from pathlib import Path

import pytest

import robonex_can
import robonex_common

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("version", ["2.8.0", "2.8.4"])
def test_supported_common_versions_pass(version):
    assert robonex_can.common_version_problem(version) is None


@pytest.mark.parametrize("version", ["2.4.1", "2.7.0", "2.9.0", "2.12.1", "3.0.0", "2.8", "dev", None])
def test_other_common_versions_are_refused(version):
    problem = robonex_can.common_version_problem(version)
    assert problem and "robonex-common >= 2.8.0 and < 2.9.0" in problem and robonex_can.COMMON_PIN in problem


def test_requirements_pin_matches_the_guard_and_the_installed_common():
    requirement = next(line for line in (ROOT / "requirements.txt").read_text().splitlines() if "robonex-common" in line)
    assert requirement.endswith("@" + robonex_can.COMMON_PIN)
    assert robonex_can.common_version_problem(robonex_common.__version__) is None
