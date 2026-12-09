import argparse
import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

ISAACLAB_TERRAINS = Path("source/isaaclab/isaaclab/terrains")
ROUGH_FUNCTION = "robonex_rl_lab.tasks.locomotion.mdp.terrain:random_uniform_scaled_terrain"
HF_FUNCTIONS = {
    "isaaclab.terrains.height_field.hf_terrains:pyramid_sloped_terrain",
    "isaaclab.terrains.height_field.hf_terrains:random_uniform_terrain",
    ROUGH_FUNCTION,
}
BOX_FUNCTIONS = {
    "isaaclab.terrains.trimesh.mesh_terrains:pyramid_stairs_terrain",
    "isaaclab.terrains.trimesh.mesh_terrains:inverted_pyramid_stairs_terrain",
}
FLAT_FUNCTION = "isaaclab.terrains.trimesh.mesh_terrains:flat_terrain"
CHECK_POINTS = 400


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
_Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)


def default_output_dir():
    data = Path(os.environ.get("HUMANOID_DATA", Path.home() / ".agents/departments/humanoid/data"))
    return data / "models" / "terrains"


def isaaclab_root(explicit):
    root = Path(explicit or os.environ.get("ISAACLAB_PATH", Path.home() / "IsaacLab")).expanduser().resolve()
    if not (root / ISAACLAB_TERRAINS / "height_field/hf_terrains.py").is_file():
        raise SystemExit(f"Isaac Lab source not found under {root} (set ISAACLAB_PATH or --isaaclab)")
    return root


def load_isaaclab_terrains(root):
    base = root / ISAACLAB_TERRAINS
    for name, path in (("isaaclab", base.parent), ("isaaclab.terrains", base),
                       ("isaaclab.terrains.height_field", base / "height_field"),
                       ("isaaclab.terrains.trimesh", base / "trimesh")):
        module = sys.modules.get(name)
        if module is None or getattr(module, "__path__", None) != [str(path)]:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
    return {
        "isaaclab.terrains.height_field.hf_terrains": importlib.import_module("isaaclab.terrains.height_field.hf_terrains"),
        "isaaclab.terrains.trimesh.mesh_terrains": importlib.import_module("isaaclab.terrains.trimesh.mesh_terrains"),
    }


def git_commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def terrain_generator_cfg(env_yaml):
    with open(env_yaml, "r", encoding="utf-8") as stream:
        env = yaml.load(stream, Loader=_Loader)
    try:
        generator = env["scene"]["terrain"]["terrain_generator"]
    except (KeyError, TypeError):
        raise SystemExit(f"{env_yaml} has no scene.terrain.terrain_generator (a flat-only task?)") from None
    if not generator or not generator.get("sub_terrains"):
        raise SystemExit(f"{env_yaml} has no sub_terrains")
    return generator


def scaled_noise_range(difficulty, amplitude_range, vertical_scale):
    low, high = amplitude_range
    levels = int(round((low + difficulty * (high - low)) / vertical_scale, 9))
    return (-levels * vertical_scale, levels * vertical_scale)


def sub_terrain_function(modules, function):
    if function == ROUGH_FUNCTION:
        uniform = modules["isaaclab.terrains.height_field.hf_terrains"].random_uniform_terrain

        def rough(difficulty, cfg):
            cfg.noise_range = scaled_noise_range(difficulty, cfg.amplitude_range, cfg.vertical_scale)
            cfg.noise_step = cfg.vertical_scale
            return uniform(difficulty, cfg)

        return rough
    module, name = function.split(":")
    if module not in modules:
        raise SystemExit(f"unsupported sub-terrain function {function}")
    return getattr(modules[module], name)


def hfield_heights(meshes, cfg):
    if len(meshes) != 1:
        raise RuntimeError(f"height-field terrain returned {len(meshes)} meshes")
    count = int(cfg.size[0] / cfg.horizontal_scale) + 1, int(cfg.size[1] / cfg.horizontal_scale) + 1
    vertices = np.asarray(meshes[0].vertices, dtype=np.float64).reshape(count[0], count[1], 3)
    i, j = np.meshgrid(np.arange(count[0]), np.arange(count[1]), indexing="ij")
    if not (np.allclose(vertices[..., 0], i * cfg.horizontal_scale, atol=1e-5)
            and np.allclose(vertices[..., 1], j * cfg.horizontal_scale, atol=1e-5)):
        raise RuntimeError("slope_threshold moved height-field vertices off the grid; a MuJoCo hfield cannot match")
    return np.rint(vertices[..., 2] / cfg.vertical_scale).astype(np.int16)


def mesh_boxes(meshes):
    boxes = []
    for mesh in meshes:
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        low, high = vertices.min(axis=0), vertices.max(axis=0)
        corners = np.isclose(vertices, low, atol=1e-7) | np.isclose(vertices, high, atol=1e-7)
        if len(vertices) != 8 or not corners.all():
            raise RuntimeError("a stairs mesh is not an axis-aligned box")
        half = (high - low) / 2.0
        if np.all(half > 1e-9):
            boxes.append(np.concatenate([(high + low) / 2.0, half]))
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 6)


def surface_heights(meshes, points):
    import trimesh

    mesh = trimesh.util.concatenate(meshes)
    origins = np.column_stack([points, np.full(len(points), 50.0)])
    directions = np.tile([0.0, 0.0, -1.0], (len(points), 1))
    locations, rays, _ = trimesh.ray.ray_triangle.RayMeshIntersector(mesh).intersects_location(
        origins, directions, multiple_hits=True)
    heights = np.full(len(points), np.nan)
    for ray, z in zip(rays, locations[:, 2]):
        heights[ray] = z if np.isnan(heights[ray]) else max(heights[ray], z)
    return heights


def build(env_yaml, terrain, difficulty, tiles, seed, isaaclab):
    generator = terrain_generator_cfg(env_yaml)
    if terrain not in generator["sub_terrains"]:
        raise SystemExit(f"terrain {terrain!r} not in {sorted(generator['sub_terrains'])}")
    sub = dict(generator["sub_terrains"][terrain])
    function = sub.pop("function")
    sub.pop("proportion", None)
    sub.pop("flat_patch_sampling", None)
    sub["size"] = tuple(sub.get("size") or generator["size"])
    if function == FLAT_FUNCTION:
        kind = "flat"
    elif function in HF_FUNCTIONS:
        kind = "hfield"
    elif function in BOX_FUNCTIONS:
        kind = "boxes"
    else:
        raise SystemExit(f"unsupported sub-terrain function {function} for {terrain}")
    modules = load_isaaclab_terrains(isaaclab)
    make = None if kind == "flat" else sub_terrain_function(modules, function)
    size = sub["size"]
    half_grid = tiles // 2
    heights, offsets, boxes, center_meshes, origin = [], [], [], None, np.array([size[0] / 2, size[1] / 2, 0.0])
    for index, (row, col) in enumerate((r, c) for r in range(-half_grid, half_grid + 1)
                                       for c in range(-half_grid, half_grid + 1)):
        corner = np.array([row * size[0] - size[0] / 2, col * size[1] - size[1] / 2])
        if kind == "flat":
            continue
        cfg = SimpleNamespace(**sub)
        np.random.seed(seed + index)
        meshes, tile_origin = make(difficulty, cfg)
        if row == 0 and col == 0:
            center_meshes, origin = meshes, np.asarray(tile_origin, dtype=np.float64)
        if kind == "hfield":
            heights.append(hfield_heights(meshes, cfg))
            offsets.append(corner)
        else:
            tile_boxes = mesh_boxes(meshes)
            tile_boxes[:, :2] += corner
            boxes.append(tile_boxes)
    rng = np.random.default_rng(seed)
    check_xy = rng.uniform(-0.49, 0.49, size=(CHECK_POINTS, 2)) * np.asarray(size)
    if center_meshes is None:
        check_z = np.zeros(CHECK_POINTS)
    else:
        check_z = surface_heights(center_meshes, check_xy + np.asarray(size) / 2.0)
    meta = {
        "terrain": terrain, "kind": kind, "difficulty": difficulty, "tiles": tiles, "seed": seed,
        "function": function, "sub_terrain": {k: (list(v) if isinstance(v, tuple) else v) for k, v in sub.items()},
        "env_yaml": str(Path(env_yaml).resolve()), "isaaclab": str(isaaclab), "isaaclab_commit": git_commit(isaaclab),
        "origin_z": float(origin[2]),
        "note": "tiles are copies of one sub-terrain at one difficulty, centred on the origin tile; "
                "rough tiles use np.random.seed(seed + tile index)",
    }
    arrays = {
        "meta": np.array(json.dumps(meta)),
        "check_xyz": np.column_stack([check_xy, check_z]),
    }
    if kind == "hfield":
        arrays.update(heights=np.stack(heights), corners=np.stack(offsets),
                      horizontal_scale=np.float64(sub["horizontal_scale"]),
                      vertical_scale=np.float64(sub["vertical_scale"]))
    elif kind == "boxes":
        arrays["boxes"] = np.concatenate(boxes)
    return meta, arrays


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Write a MuJoCo copy of one training sub-terrain (npz for "
                                                 "play_v3_mujoco.py --terrain).")
    parser.add_argument("--env-yaml", type=Path, required=True, help="a run's params/env.yaml")
    parser.add_argument("--terrain", nargs="+", required=True, help="sub-terrain names, or 'all'")
    parser.add_argument("--difficulty", type=float, nargs="+", required=True, help="0..1, Isaac Lab difficulty")
    parser.add_argument("--tiles", type=int, default=3, help="odd grid size of identical tiles around the origin")
    parser.add_argument("--seed", type=int, default=0, help="np.random seed for random terrains")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: $HUMANOID_DATA/models/terrains")
    parser.add_argument("--isaaclab", type=Path, default=None, help="Isaac Lab checkout (default: $ISAACLAB_PATH or ~/IsaacLab)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file built from other values")
    args = parser.parse_args(argv)
    if args.tiles < 1 or args.tiles % 2 == 0:
        parser.error("--tiles must be a positive odd number")
    if any(not 0.0 <= d <= 1.0 for d in args.difficulty):
        parser.error("--difficulty must be in [0, 1]")
    if not args.env_yaml.is_file():
        parser.error(f"env.yaml not found: {args.env_yaml}")
    return args


def terrain_file_name(terrain, difficulty):
    return f"{terrain}_d{difficulty:.2f}.npz"


def main(argv=None):
    args = parse_args(argv)
    isaaclab = isaaclab_root(args.isaaclab)
    out_dir = (args.out_dir or default_output_dir()).expanduser()
    names = list(terrain_generator_cfg(args.env_yaml)["sub_terrains"]) if args.terrain == ["all"] else args.terrain
    out_dir.mkdir(parents=True, exist_ok=True)
    for terrain in names:
        for difficulty in args.difficulty:
            meta, arrays = build(args.env_yaml, terrain, difficulty, args.tiles, args.seed, isaaclab)
            path = out_dir / terrain_file_name(terrain, difficulty)
            if path.exists() and not args.force:
                old = json.loads(str(np.load(path)["meta"]))
                keys = ("terrain", "difficulty", "tiles", "seed", "function", "sub_terrain")
                if any(old.get(k) != meta[k] for k in keys):
                    raise SystemExit(f"{path} exists and was built from other values; use --force to replace it")
            np.savez_compressed(path, **arrays)
            print(f"{path}  kind={meta['kind']}  origin_z={meta['origin_z']:+.3f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
