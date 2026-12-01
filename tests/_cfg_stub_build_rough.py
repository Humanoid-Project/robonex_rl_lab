import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _cfg_stub_build as stub  # noqa: E402


def main(source_root, isaaclab_root):
    sys.meta_path.insert(0, stub._Finder())
    sys.path[:0] = [source_root, isaaclab_root]
    pkg = "robonex_walking.tasks.manager_based.robonex_walking"
    from isaaclab.utils import class_to_dict

    v2 = importlib.import_module(pkg + ".ver2_locomotion_v0_env_cfg")
    v3 = importlib.import_module(pkg + ".ver3_locomotion_v0_env_cfg")
    before = {"v2": class_to_dict(v2.RoboNexVer2LocomotionV0EnvCfg()), "v3": class_to_dict(v3.RoboNexVer3LocomotionV0EnvCfg()),
              "v3_legs": class_to_dict(v3.RoboNexVer3LocomotionV0EnvCfg(model_variant="legs"))}
    rough = importlib.import_module(pkg + ".ver3_locomotion_v1_env_cfg")
    out = {"rough": class_to_dict(rough._RoughTerrainEnvCfg())}
    for key, value in before.items():
        out[key + "_before"] = value
    out["v2_after"] = class_to_dict(v2.RoboNexVer2LocomotionV0EnvCfg())
    out["v3_after"] = class_to_dict(v3.RoboNexVer3LocomotionV0EnvCfg())
    out["v3_legs_after"] = class_to_dict(v3.RoboNexVer3LocomotionV0EnvCfg(model_variant="legs"))
    json.dump(stub._encode(out), sys.stdout, sort_keys=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
