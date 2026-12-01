import os
import subprocess
from pathlib import Path

COMMON_REPO_NAMES = ("robonex-common",)
DESCRIPTION_REPO_NAMES = ("robonex-description", "robonex_description")
BALANCING_REPO_NAMES = ("robonex-balancing", "robonex_balancing")
WALKING_REPO_NAMES = ("robonex-walking", "robonex_walking")
DEPLOY_REPO_NAMES = ("robonex-deploy",)
IMU_REPO_NAMES = ("IMU_N100_Test", "imu-n100-test")
TRAINING_REPO_NAMES = ("robonex_rl_lab",)
SDK_REPO_NAMES = ("robonex_sdk_python",)

DESCRIPTION_FILES = {
    "ver2": {
        "constants": "robots/ver2_description/config/ver2_constants.json",
        "scene": "robots/ver2_description/mjcf/scene_edu.xml",
        "urdf": "robots/ver2_description/urdf/ver2_closed_loop.urdf",
        "usd": "robots/ver2_description/usd/ver2_closed_loop/ver2_closed_loop.usd",
    },
    "ver3": {
        "constants": "robots/ver3_description/config/ver3_constants.json",
        "scene": "robots/ver3_description/mjcf/scene_full.xml",
        "urdf": "robots/ver3_description/urdf/ver3_closed_loop.urdf",
        "usd": "robots/ver3_description/usd/ver3_closed_loop/ver3_closed_loop.usd",
    },
}
LEGACY_DESCRIPTION_FILES = {
    "ver2/ver2_constants.json": DESCRIPTION_FILES["ver2"]["constants"],
    "ver2/mujoco/robot/edu/scene.xml": DESCRIPTION_FILES["ver2"]["scene"],
    "ver2/isaac/edu/closed_loop_mesh/robonex_edu_closed_loop_mesh.urdf": DESCRIPTION_FILES["ver2"]["urdf"],
    "ver2/isaac/edu/closed_loop_mesh/robonex_edu_closed_loop_mesh.usd": DESCRIPTION_FILES["ver2"]["usd"],
    "ver3/ver3_constants.json": DESCRIPTION_FILES["ver3"]["constants"],
    "ver3/mujoco/robot/full/scene.xml": DESCRIPTION_FILES["ver3"]["scene"],
    "ver3/isaac/full/closed_loop_mesh/robonex_ver3_full_closed_loop_mesh.urdf": DESCRIPTION_FILES["ver3"]["urdf"],
    "ver3/isaac/full/closed_loop_mesh/robonex_ver3_full_closed_loop_mesh.usd": DESCRIPTION_FILES["ver3"]["usd"],
}


def description_file(version, kind):
    return DESCRIPTION_FILES[version][kind]


def current_description_path(relative_path):
    return LEGACY_DESCRIPTION_FILES.get(str(relative_path), str(relative_path))


def description_version(relative_path):
    path = current_description_path(str(relative_path).replace("\\", "/"))
    for version in DESCRIPTION_FILES:
        if path.startswith(f"robots/{version}_description/"):
            return version
    head = path.split("/", 1)[0]
    return head.split("-", 1)[0] if head.startswith("ver") else None


def description_relative(root, relative_path):
    root = Path(root)
    if (root / relative_path).is_file():
        return str(relative_path)
    relative_path = str(relative_path)
    mapped = LEGACY_DESCRIPTION_FILES.get(relative_path)
    if mapped is not None and (root / mapped).is_file():
        return mapped
    legacy = [old for old, new in LEGACY_DESCRIPTION_FILES.items() if new == relative_path and (root / old).is_file()]
    if legacy:
        return legacy[0]
    raise FileNotFoundError(f"{root / relative_path} not found, and no known old or new location of it exists in {root}")


def resolve_repo(names, env_var=None, explicit=None, anchors=()):
    configured = explicit or (os.environ.get(env_var) if env_var else None)
    if configured:
        root = Path(configured).expanduser().resolve()
        if not root.is_dir():
            label = env_var or "configured path"
            raise FileNotFoundError(f"{label} does not exist: {root}")
        return root
    candidates = (names,) if isinstance(names, str) else tuple(names)
    search = [Path.cwd().resolve()]
    search.extend(Path(anchor).resolve() for anchor in anchors)
    search.append(Path(__file__).resolve())
    for anchor in search:
        for parent in (anchor, *anchor.parents):
            for name in candidates:
                candidate = parent / name
                if candidate.is_dir():
                    return candidate
    hint = f" or set {env_var}" if env_var else ""
    raise FileNotFoundError(f"{candidates[0]} checkout not found; clone it as a sibling{hint}")


def repo_file(names, relative_path, env_var=None, explicit=None, anchors=()):
    root = resolve_repo(names, env_var=env_var, explicit=explicit, anchors=anchors)
    target = root / relative_path
    if not target.is_file():
        raise FileNotFoundError(target)
    return target


def description_model(relative_path, explicit=None, anchors=()):
    return repo_file(
        DESCRIPTION_REPO_NAMES,
        relative_path,
        env_var="ROBONEX_DESCRIPTION_ROOT",
        explicit=explicit,
        anchors=anchors,
    )


def git_commit(path):
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def git_dirty(path):
    return bool(
        subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
