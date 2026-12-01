import json
import os
import tempfile
from pathlib import Path

import pytest

_MAP_DIR = Path(tempfile.mkdtemp(prefix="busmap_"))
(_MAP_DIR / "bus_map.json").write_text(json.dumps({"right_arm": "can0"}))
os.environ["ROBONEX_BUS_MAP"] = str(_MAP_DIR / "bus_map.json")

from robonex_sdk_py.robot.buses import bus_map as _bus_map

_bus_map.cache_clear()

import bench
import safety


def test_bus_map_fixture():
    from robonex_sdk_py.robot.joints import MOTOR_BY_ID
    assert MOTOR_BY_ID[21].channel == "can0"
    assert MOTOR_BY_ID[26].channel == "can4"


@pytest.mark.parametrize("name", ["ver2", "ver2_edu", "edu", "ver2_pro"])
def test_bench_variant_refuses_ver2_names(name):
    with pytest.raises(ValueError, match="Ver.3 only"):
        bench.variant_name(name)
    with pytest.raises(ValueError, match="Ver.3 only"):
        safety.fixed_model_path(name)
    assert bench.variant_name("ver3") == "ver3"
    assert bench.resolve_variant()[0] == "ver3"
    assert bench.VARIANT_IDS == {"ver3": tuple(range(1, 13)) + tuple(range(16, 28))}


def test_placeholder_banner_wording(capsys):
    ids = [16, 17, 18, 19, 20]
    bench.print_banner("ver3", "test", ids, {mid: mid for mid in ids}, "model.xml", interface="virtual")
    out = capsys.readouterr().out
    placeholders = [mid for mid in ids if 16 <= mid <= 27]
    if placeholders:
        cad = [mid for mid in placeholders if mid in (17, 18, 19, 22, 23, 24, 27)]
        rest = [mid for mid in placeholders if mid not in cad]
        assert (f"PLACEHOLDER : limits of ID {bench.format_ids(placeholders)} are not measured "
                f"(CAD contact edges: {bench.format_ids(cad)}; placeholders: {bench.format_ids(rest)})") in out
    else:
        assert "PLACEHOLDER" not in out
    assert "unmeasured" not in out
