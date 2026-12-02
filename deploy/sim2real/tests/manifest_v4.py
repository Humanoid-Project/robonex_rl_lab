import json
from pathlib import Path

import robonex_sdk_py

from robot_defs.contract import installed_sdk_commit, sdk_motor_ids
from robot_defs.robot import control_gains

SPEC = Path(__file__).resolve().parents[1] / "robot_defs" / "manifest_schema4.json"
FIXTURE = Path(__file__).resolve().parent / "data" / "policy_manifest_v4.json"


def spec():
    return json.loads(SPEC.read_text())


def fixture():
    return json.loads(FIXTURE.read_text())


def restamp_schema4(data):
    known = spec()["properties"]
    manifest = {key: value for key, value in data.items() if key in known}
    order = manifest["joint_order"]
    gains = control_gains(manifest["robot_model"])
    manifest.update(
        schema_version=4,
        sdk_version=robonex_sdk_py.__version__,
        sdk_commit=installed_sdk_commit(),
        motor_ids=list(sdk_motor_ids(order)),
        kp=[gains[name][0] for name in order],
        kd=[gains[name][1] for name in order],
    )
    return manifest
