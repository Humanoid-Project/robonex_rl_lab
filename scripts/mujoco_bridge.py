from pathlib import Path

import mujoco
import numpy as np
from robonex_common.paths import DESCRIPTION_REPO_NAMES, resolve_repo

LEGACY_PATHS_FILE = Path("robots") / "legacy_paths.yaml"
MOTOR = "motor"
FIXED_BASE_HEIGHT_M = 1.6
POSITION = "position"


def legacy_paths(root):
    path = Path(root) / LEGACY_PATHS_FILE
    if not path.is_file():
        return {}
    mapping = {}
    in_paths = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith((" ", "\t")):
            in_paths = line.strip() == "paths:"
            continue
        if in_paths and ":" in line:
            old, _, new = line.strip().partition(":")
            mapping[old.strip().strip("'\"")] = new.strip().strip("'\"")
    return mapping


def description_relative(root, relative_path):
    root = Path(root)
    candidates = [relative_path] if isinstance(relative_path, (str, Path)) else list(relative_path)
    mapping = legacy_paths(root)
    for candidate in candidates:
        if (root / candidate).is_file():
            return str(candidate)
        mapped = mapping.get(str(candidate))
        if mapped and (root / mapped).is_file():
            return mapped
    raise FileNotFoundError(
        f"none of {', '.join(str(c) for c in candidates)} exists under {root}"
        + (f" (and {LEGACY_PATHS_FILE} maps none of them)" if mapping else f" (no {LEGACY_PATHS_FILE} there)")
        + "; check out a robonex-description that has this scene, or re-export the policy against it"
    )


def description_file(relative_path, explicit=None, anchors=()):
    root = resolve_repo(DESCRIPTION_REPO_NAMES, env_var="ROBONEX_DESCRIPTION_ROOT", explicit=explicit,
                        anchors=anchors)
    return root / description_relative(root, relative_path)


def load_fixed_base(path, height=FIXED_BASE_HEIGHT_M):
    spec = mujoco.MjSpec.from_file(str(path))
    welded = []
    for body in spec.worldbody.bodies:
        for joint in list(body.joints):
            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                spec.delete(joint)
                body.pos = [body.pos[0], body.pos[1], height]
                welded.append(body.name)
    for key in list(spec.keys):
        spec.delete(key)
    return spec.compile(), welded


def actuator_kind(model, actuator_id):
    if int(model.actuator_trntype[actuator_id]) != int(mujoco.mjtTrn.mjTRN_JOINT):
        return None
    if int(model.actuator_dyntype[actuator_id]) != int(mujoco.mjtDyn.mjDYN_NONE):
        return None
    if int(model.actuator_gaintype[actuator_id]) != int(mujoco.mjtGain.mjGAIN_FIXED):
        return None
    gain = model.actuator_gainprm[actuator_id]
    bias = model.actuator_biasprm[actuator_id]
    bias_type = int(model.actuator_biastype[actuator_id])
    if bias_type == int(mujoco.mjtBias.mjBIAS_NONE) and gain[0] == 1.0 and not np.any(gain[1:3]) \
            and not np.any(bias[:3]):
        return MOTOR
    if bias_type == int(mujoco.mjtBias.mjBIAS_AFFINE) and gain[0] > 0.0 and not np.any(gain[1:3]) \
            and bias[0] == 0.0 and np.isclose(bias[1], -gain[0]) and bias[2] <= 0.0:
        return POSITION
    return None


def actuator_name(model, actuator_id):
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id) or f"actuator {actuator_id}"


def require_kind(model, actuator_id):
    kind = actuator_kind(model, actuator_id)
    if kind is None:
        raise RuntimeError(
            f"MuJoCo {actuator_name(model, actuator_id)} is neither a torque motor nor a position servo on one "
            "joint; refusing to drive it"
        )
    return kind


def joint_range(model, actuator_id):
    joint_id = int(model.actuator_trnid[actuator_id, 0])
    if not model.jnt_limited[joint_id]:
        raise RuntimeError(f"MuJoCo joint of {actuator_name(model, actuator_id)} has no range")
    return tuple(float(v) for v in model.jnt_range[joint_id])


def torque_limit(model, actuator_id):
    kind = require_kind(model, actuator_id)
    if kind == MOTOR:
        limited = model.actuator_ctrllimited[actuator_id]
        values = model.actuator_ctrlrange[actuator_id]
    else:
        limited = model.actuator_forcelimited[actuator_id]
        values = model.actuator_forcerange[actuator_id]
    if not limited:
        return float("inf")
    return float(np.max(np.abs(values)))


def servo_gains(model, actuator_id):
    if require_kind(model, actuator_id) != POSITION:
        return None
    return float(model.actuator_gainprm[actuator_id, 0]), float(-model.actuator_biasprm[actuator_id, 2])


def as_position_servos(model, gains_by_actuator):
    converted = []
    for actuator_id in range(model.nu):
        kind = require_kind(model, actuator_id)
        if kind == POSITION:
            continue
        if actuator_id not in gains_by_actuator:
            raise RuntimeError(f"no kp/kd for MuJoCo {actuator_name(model, actuator_id)}; refusing to drive it")
        kp, kd = gains_by_actuator[actuator_id]
        limit = torque_limit(model, actuator_id)
        model.actuator_gainprm[actuator_id, :] = 0.0
        model.actuator_gainprm[actuator_id, 0] = kp
        model.actuator_biastype[actuator_id] = mujoco.mjtBias.mjBIAS_AFFINE
        model.actuator_biasprm[actuator_id, :] = 0.0
        model.actuator_biasprm[actuator_id, 1] = -kp
        model.actuator_biasprm[actuator_id, 2] = -kd
        model.actuator_ctrlrange[actuator_id] = joint_range(model, actuator_id)
        model.actuator_ctrllimited[actuator_id] = 1
        if np.isfinite(limit):
            model.actuator_forcerange[actuator_id] = (-limit, limit)
            model.actuator_forcelimited[actuator_id] = 1
        converted.append(actuator_id)
    return converted


class PDBridge:
    def __init__(self, model, actuator_ids, kp, kd):
        self.actuator_ids = np.asarray(actuator_ids, dtype=np.int32)
        joint_ids = model.actuator_trnid[self.actuator_ids, 0]
        self.qpos_addresses = model.jnt_qposadr[joint_ids].astype(np.int32)
        self.dof_addresses = model.jnt_dofadr[joint_ids].astype(np.int32)
        self.kp = np.asarray(kp, dtype=np.float64).copy()
        self.kd = np.asarray(kd, dtype=np.float64).copy()
        self.limits = np.array([torque_limit(model, int(a)) for a in self.actuator_ids], dtype=np.float64)
        for actuator_id, limit in zip(self.actuator_ids, self.limits):
            actuator_id = int(actuator_id)
            model.actuator_gainprm[actuator_id, :] = 0.0
            model.actuator_gainprm[actuator_id, 0] = 1.0
            model.actuator_biastype[actuator_id] = mujoco.mjtBias.mjBIAS_NONE
            model.actuator_biasprm[actuator_id, :] = 0.0
            model.actuator_forcelimited[actuator_id] = 0
            if np.isfinite(limit):
                model.actuator_ctrlrange[actuator_id] = (-limit, limit)
                model.actuator_ctrllimited[actuator_id] = 1
            else:
                model.actuator_ctrllimited[actuator_id] = 0
        self.targets = np.zeros(len(self.actuator_ids), dtype=np.float64)

    def torques(self, data):
        position = data.qpos[self.qpos_addresses]
        velocity = data.qvel[self.dof_addresses]
        torque = self.kp * (self.targets - position) - self.kd * velocity
        return np.clip(torque, -self.limits, self.limits)

    def apply(self, data, override=None):
        torque = self.torques(data)
        if override:
            for index, value in override.items():
                torque[index] = np.clip(value, -self.limits[index], self.limits[index])
        data.ctrl[self.actuator_ids] = torque
        return torque
