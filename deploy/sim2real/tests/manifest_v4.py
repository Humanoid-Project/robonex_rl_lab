import json
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1] / "robot_defs" / "manifest_schema4.json"
FIXTURE = Path(__file__).resolve().parent / "data" / "policy_manifest_v4.json"


def spec():
    return json.loads(SPEC.read_text())


def fixture():
    return json.loads(FIXTURE.read_text())

