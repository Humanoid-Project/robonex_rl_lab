import json
from pathlib import Path

import pytest

from robot_defs.contract import common_source_sha256
from robot_defs.paths import common_root

ROOT = Path(__file__).resolve().parents[1]


def test_c280_manifests_match_the_robonex_common_checkout():
    manifests = sorted(ROOT.glob("policies/2026-11-30_*_c280_*/policy_manifest.json"))
    if not manifests:
        pytest.skip("no 2026-11-30 _c280 manifests under policies/")
    try:
        root = common_root(anchors=(__file__,))
    except FileNotFoundError:
        pytest.skip("no robonex-common checkout found")
    digest = common_source_sha256(root)
    assert {json.loads(path.read_text())["common_sha256"] for path in manifests} == {digest}
