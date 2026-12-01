import ast
import importlib.util
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EFFECTS = ROOT / "scripts/rsl_rl/deploy_effects.py"
EVAL = ROOT / "scripts/rsl_rl/eval_commands.py"
PROPORTIONS = {"flat": 0.15, "rough": 0.25, "slope_up": 0.15, "slope_down": 0.15, "stairs_up": 0.15,
               "stairs_down": 0.15}


def _effects():
    spec = importlib.util.spec_from_file_location("deploy_effects_terrain", EFFECTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _eval_cfg(rows=10, terrain=True):
    material = types.SimpleNamespace(static_friction=0.6, dynamic_friction=0.6, friction_combine_mode="average")
    friction = types.SimpleNamespace(params={"static_friction_range": (0.3, 1.0), "dynamic_friction_range": (0.3, 1.0)})
    if terrain:
        generator = types.SimpleNamespace(num_rows=rows, num_cols=20, difficulty_range=(0.0, 1.0), curriculum=True,
                                          sub_terrains={k: types.SimpleNamespace(proportion=v)
                                                        for k, v in PROPORTIONS.items()})
        scene = types.SimpleNamespace(ground=None, terrain=types.SimpleNamespace(
            terrain_type="generator", terrain_generator=generator, max_init_terrain_level=2,
            physics_material=material))
        curriculum = types.SimpleNamespace(lin_vel_cmd=object(), terrain_levels=object())
    else:
        scene = types.SimpleNamespace(ground=types.SimpleNamespace(spawn=types.SimpleNamespace(physics_material=material)))
        curriculum = types.SimpleNamespace(lin_vel_cmd=object())
    return types.SimpleNamespace(scene=scene, curriculum=curriculum,
                                 events=types.SimpleNamespace(randomize_friction=friction))


def test_terrain_eval_pins_one_difficulty_row_with_the_curriculum_off():
    effects = _effects()
    cfg = _eval_cfg()
    out = effects.apply_terrain_eval(cfg, "3")
    gen = cfg.scene.terrain.terrain_generator
    assert gen.difficulty_range == pytest.approx((0.3, 0.4))
    assert gen.num_rows == 10 and gen.curriculum is True
    assert cfg.scene.terrain.max_init_terrain_level == 9
    assert cfg.curriculum.terrain_levels is None and cfg.curriculum.lin_vel_cmd is not None
    assert out == {"row": 3, "rows": 10, "difficulty_range": pytest.approx([0.3, 0.4]),
                   "sub_terrains": list(PROPORTIONS), "curriculum_disabled": True}
    for row in range(10):
        for u in (0.0, 0.5, 0.999):
            band_low, band_high = 0.3, 0.4
            difficulty = band_low + (band_high - band_low) * (row + u) / 10
            assert (3 + 0.0) / 10 <= difficulty < 4 / 10


def test_terrain_eval_max_row_and_sub_terrain_filter():
    effects = _effects()
    cfg = _eval_cfg()
    out = effects.apply_terrain_eval(cfg, "max", ["stairs_up", "slope_down"])
    assert out["row"] == 9 and out["difficulty_range"] == pytest.approx([0.9, 1.0])
    assert list(cfg.scene.terrain.terrain_generator.sub_terrains) == ["slope_down", "stairs_up"]


def test_terrain_eval_refuses_bad_input_and_leaves_flat_tasks_alone():
    effects = _effects()
    for level, subs in (("10", None), ("-1", None), ("x", None), ("2", ["stairs"])):
        with pytest.raises(ValueError):
            effects.apply_terrain_eval(_eval_cfg(), level, subs)
    with pytest.raises(ValueError):
        effects.apply_terrain_eval(_eval_cfg(), None)
    flat = _eval_cfg(terrain=False)
    assert effects.apply_terrain_eval(flat, None) is None
    assert flat.curriculum.lin_vel_cmd is not None
    with pytest.raises(ValueError):
        effects.apply_terrain_eval(flat, "3")
    with pytest.raises(ValueError):
        effects.apply_terrain_eval(flat, None, ["stairs_up"])


def test_floor_friction_pin_reaches_the_terrain_material():
    effects = _effects()
    cfg = _eval_cfg()
    out = effects.pin_floor_friction(cfg, 0.4)
    material = cfg.scene.terrain.physics_material
    assert (material.static_friction, material.dynamic_friction) == (0.4, 0.4)
    assert cfg.events.randomize_friction.params["static_friction_range"] == (0.4, 0.4)
    assert out == {"mu": 0.4, "ground_combine": "average"}


def test_eval_commands_wires_the_terrain_option():
    text = EVAL.read_text()
    tree = ast.parse(text)
    args = {ast.literal_eval(n.args[0]) for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "attr", None) == "add_argument" and n.args and isinstance(n.args[0], ast.Constant)}
    assert {"--terrain_level", "--terrain_type"} <= args
    assert "apply_terrain_eval(env_cfg, args_cli.terrain_level, args_cli.terrain_type)" in text
    assert '"terrain": terrain_eval' in text
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = sorted((n.lineno, ast.unparse(n)) for n in ast.walk(main) if isinstance(n, ast.Call))
    first = next(line for line, c in calls if c.startswith("apply_terrain_eval"))
    make = next(line for line, c in calls if c.startswith("gym.make"))
    training = next(line for line, c in calls if c.startswith("apply_training_env_cfg"))
    assert training < first < make


ISAACLAB = Path.home() / "IsaacLab/source/isaaclab"
DESC = ROOT.parent / "robonex-description"
FLAT_EVAL = """
import importlib, json, sys
sys.path.insert(0, sys.argv[1] + "/tests")
import _cfg_stub_build as stub
sys.meta_path.insert(0, stub._Finder())
sys.path[:0] = [sys.argv[1] + "/source/robonex_walking", sys.argv[2]]
spec = importlib.util.spec_from_file_location("deploy_effects_flat", sys.argv[1] + "/scripts/rsl_rl/deploy_effects.py")
effects = importlib.util.module_from_spec(spec)
spec.loader.exec_module(effects)
arms = importlib.import_module("robonex_walking.tasks.manager_based.robonex_walking.robonex_walking_v3_arms_env_cfg")
cfg = arms.RoboNexWalkingV3ArmsRoughEnvCfg()
out = effects.apply_terrain_eval(cfg, sys.argv[3], ["flat"])
gen = cfg.scene.terrain.terrain_generator
out["generator"] = {name: type(sub).__name__ for name, sub in gen.sub_terrains.items()}
out["terrain_curriculum"] = cfg.curriculum.terrain_levels
json.dump(out, sys.stdout)
"""


@pytest.mark.skipif(not ((ISAACLAB / "isaaclab/utils/dict.py").exists() and (DESC / "ver3/ver3_constants.json").exists()),
                    reason="Isaac Lab source or robonex-description ver3 missing")
@pytest.mark.parametrize("level", ["0", "max"])
def test_flat_eval_of_the_terrain_task_keeps_only_the_flat_tiles(level):
    import json
    import subprocess
    import sys

    proc = subprocess.run([sys.executable, "-c", FLAT_EVAL, str(ROOT), str(ISAACLAB), level],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-4000:]
    out = json.loads(proc.stdout)
    assert out["sub_terrains"] == ["flat"]
    assert out["generator"] == {"flat": "MeshPlaneTerrainCfg"}
    assert out["row"] == (9 if level == "max" else 0) and out["rows"] == 10
    assert out["curriculum_disabled"] is True and out["terrain_curriculum"] is None
