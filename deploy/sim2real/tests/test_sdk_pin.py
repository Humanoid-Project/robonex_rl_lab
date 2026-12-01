from pathlib import Path

import pytest

import robonex_can
import robonex_sdk_py

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("version", ["3.3.0", "3.3.4"])
def test_supported_sdk_versions_pass(version):
    assert robonex_can.sdk_version_problem(version) is None


@pytest.mark.parametrize("version", ["2.8.0", "3.0.0", "3.2.1", "3.4.0", "3.12.1", "4.0.0", "3.3", "dev", None])
def test_other_sdk_versions_are_refused(version):
    problem = robonex_can.sdk_version_problem(version)
    assert problem and "robonex-sdk-python >= 3.3.0 and < 3.4.0" in problem and robonex_can.SDK_PIN in problem


def test_requirements_pin_matches_the_guard_and_the_installed_sdk():
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    requirement = next(line for line in lines if "robonex-sdk-python" in line)
    assert requirement.startswith("robonex-sdk-python[can] @ git+")
    assert requirement.endswith("@" + robonex_can.SDK_PIN)
    assert not any("robonex-common" in line for line in lines)
    assert robonex_can.sdk_version_problem(robonex_sdk_py.__version__) is None


def test_no_deploy_module_imports_robonex_common():
    offenders = []
    sources = [
        path for sub in ("sim2real", "sim2sim", "etc", "sysid") for path in sorted((ROOT / sub).rglob("*.py"))
        if "tests" not in path.relative_to(ROOT).parts
    ]
    assert len(sources) > 15
    for path in sources:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "robonex_common" in line and line.strip() != 'COMMON_SOURCE = "src/robonex_common"':
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert offenders == []
