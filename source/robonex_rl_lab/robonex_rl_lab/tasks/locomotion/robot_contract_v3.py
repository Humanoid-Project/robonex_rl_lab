import json
import math
import xml.etree.ElementTree as ET

from robonex_rl_lab.assets.robots import ver2 as _ver2_names
from robonex_rl_lab.assets.robots import ver3 as _ver3_names
from robonex_rl_lab.assets.robots.paths import DESCRIPTION_REPO_NAMES, repo_file
from robonex_rl_lab.assets.robots.robonex import MOTOR_PHYSICS, PEAK_TORQUE, RATED_TORQUE, VELOCITY_LIMIT

V2_POLICY_JOINT_ORDER = _ver2_names.POLICY_JOINT_ORDER
VER3_POLICY_JOINT_ORDER = _ver3_names.POLICY_JOINT_ORDER

from . import robot_contract_v2 as v2

MODEL_VERSION = "ver3"
VARIANTS = ("full", "legs")


def _constants():
    path = repo_file(
        DESCRIPTION_REPO_NAMES,
        "%s/%s_constants.json" % (MODEL_VERSION, MODEL_VERSION),
        env_var="ROBONEX_DESCRIPTION_ROOT",
        anchors=(__file__,),
    )
    return path, json.loads(path.read_text())


CONSTANTS_PATH, CONSTANTS = _constants()


def robot_usd(variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown ver3 variant {variant!r}; expected one of {VARIANTS}")
    return repo_file(
        DESCRIPTION_REPO_NAMES,
        "%s/isaac/%s/closed_loop_mesh/robonex_%s_%s_closed_loop_mesh.usd" % (MODEL_VERSION, variant, MODEL_VERSION, variant),
        env_var="ROBONEX_DESCRIPTION_ROOT",
        anchors=(__file__,),
    )


BODY_MAP = {
    "l_foot": "left_ankle_pitch_link",
    "r_foot": "right_ankle_pitch_link",
    "l_ankle_link": "left_ankle_roll_link",
    "r_ankle_link": "right_ankle_roll_link",
}


def v3_name(name):
    if name in BODY_MAP:
        return BODY_MAP[name]
    if name.startswith("l_"):
        return "left_" + name[2:]
    if name.startswith("r_"):
        return "right_" + name[2:]
    return name


LEG_JOINTS = tuple(v3_name(n) for n in v2.LEG_JOINTS)
LEG_ARTICULATION_ORDER = tuple(CONSTANTS["policy_joint_order"])
if set(LEG_JOINTS) != set(VER3_POLICY_JOINT_ORDER) or len(LEG_JOINTS) != len(VER3_POLICY_JOINT_ORDER):
    raise RuntimeError(f"ver3 leg joints {LEG_JOINTS} are not the rl_lab robot definition's ver3 policy joints {VER3_POLICY_JOINT_ORDER}")
if tuple(v3_name(n) for n in V2_POLICY_JOINT_ORDER) != VER3_POLICY_JOINT_ORDER:
    raise RuntimeError("the ver2 -> ver3 leg name map disagrees with the rl_lab ver3 names by motor id")
if LEG_ARTICULATION_ORDER != VER3_POLICY_JOINT_ORDER:
    diff = [(i, a, e) for i, (a, e) in enumerate(zip(LEG_ARTICULATION_ORDER, VER3_POLICY_JOINT_ORDER)) if a != e]
    raise RuntimeError(
        f"ver3 leg articulation order {LEG_ARTICULATION_ORDER} ({CONSTANTS_PATH} policy_joint_order) differs from "
        f"robonex_rl_lab VER3_POLICY_JOINT_ORDER {VER3_POLICY_JOINT_ORDER} (index, got, expected: "
        f"{diff or 'lengths differ'})")
V2_TO_V3 = {n: v3_name(n) for n in v2.LEG_JOINTS}
V2_TO_V3.update(BODY_MAP)
V2_TO_V3.update({n: v3_name(n) for n in ("l_hip_roll_link", "r_hip_roll_link", "l_knee_link", "r_knee_link")})
FEET = ("left_ankle_pitch_link", "right_ankle_pitch_link")
HAND_BODIES = ("left_wrist_roll_link", "right_wrist_roll_link")

ARM_JOINTS = tuple(
    "%s_%s_joint" % (side, role)
    for side in ("left", "right")
    for role in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")
)
NECK_JOINTS = ("neck_yaw_joint", "neck_pitch_joint")
UPPER_JOINTS = ARM_JOINTS + NECK_JOINTS

MASS_KG = float(CONSTANTS["variant_mass_kg"][next(iter(CONSTANTS["variant_mass_kg"]))])
BASE_HEIGHT = CONSTANTS["home_base_height"]
FOOT_ORIGIN_REST_HEIGHT = CONSTANTS["foot_origin_rest_height"]
FOOT_SOLE_CORNERS = tuple(tuple(c) for c in CONSTANTS["foot_sole_corners"])

ACTION_OFFSETS = {V2_TO_V3[k]: v for k, v in v2.ACTION_OFFSETS.items()}
ACTION_SCALES = {V2_TO_V3[k]: v for k, v in v2.ACTION_SCALES.items()}
ACTION_CLIPS = {V2_TO_V3[k]: v for k, v in v2.ACTION_CLIPS.items()}
FOOT_ROLL_PAIRS = tuple((v3_name(u), v3_name(l), s) for u, l, s in v2.FOOT_ROLL_PAIRS)
JOINT_ZERO_OFFSET_RANGE = {name: (0.0, 0.0) for name in LEG_JOINTS}

_default = dict(CONSTANTS["default_actuated_pos"])
for _name in LEG_JOINTS:
    if abs(_default[_name] - ACTION_OFFSETS[_name]) > 1e-9:
        raise RuntimeError(f"{_name}: ver3 default {_default[_name]} differs from the ver2 leg default {ACTION_OFFSETS[_name]}")
for _name in UPPER_JOINTS:
    if abs(_default.get(_name, 0.0)) > 1e-9:
        raise RuntimeError(f"{_name}: ver3 default pose is expected to be 0, got {_default[_name]}")
_limits = {k: tuple(v) for k, v in CONSTANTS["provisional_limits"].items()}
for _name in LEG_JOINTS:
    v2_lim = v2.JOINT_LIMITS[next(k for k, v in V2_TO_V3.items() if v == _name)]
    if max(abs(a - b) for a, b in zip(_limits[_name], v2_lim)) > 1e-9:
        raise RuntimeError(f"{_name}: ver3 limits {_limits[_name]} differ from ver2 {v2_lim}")
NECK_LIMITS = {name: _limits[name] for name in NECK_JOINTS}
ARM_LIMITS = {name: _limits[name] for name in ARM_JOINTS}


def _isaac_passive_name(name):
    for ax, idx in (("_x", ":0"), ("_y", ":1"), ("_z", ":2")):
        if "_coupler_joint" in name and name.endswith(ax) and name.removesuffix(ax).endswith("_coupler_joint"):
            return name[: -len(ax)] + idx
    return name


def closed_loop_default_joint_pos(variant):
    pos = {name: float(_default[name]) for name in LEG_JOINTS}
    pos.update({_isaac_passive_name(n): v for n, v in CONSTANTS["home_passive_pos"].items()})
    if variant == "full":
        pos.update({name: 0.0 for name in UPPER_JOINTS})
    return pos


UPPER_MOTOR = {
    "shoulder_pitch": "rs02",
    "shoulder_roll": "rs10p",
    "shoulder_yaw": "rs00",
    "elbow": "rs00",
    "wrist_roll": "rs05",
    "neck_yaw": "rs05",
    "neck_pitch": "rs05",
}
UPPER_GAINS = {
    "shoulder_pitch": (40.0, 2.0),
    "shoulder_roll": (40.0, 2.0),
    "shoulder_yaw": (40.0, 2.0),
    "elbow": (40.0, 2.0),
    "wrist_roll": (10.0, 0.5),
    "neck_yaw": (20.0, 1.0),
    "neck_pitch": (20.0, 1.0),
}
UPPER_ARMATURE = {motor: MOTOR_PHYSICS[motor]["armature"] for motor in sorted(set(UPPER_MOTOR.values()))}
UPPER_VELOCITY_LIMIT = {motor: VELOCITY_LIMIT[motor] for motor in sorted(set(UPPER_MOTOR.values()))}
ARM_ROLE = {name: name.split("_", 1)[1].removesuffix("_joint") for name in ARM_JOINTS}
ARM_MOTOR = {name: UPPER_MOTOR[role] for name, role in ARM_ROLE.items()}
ARM_RATED_TORQUE = {name: float(RATED_TORQUE[motor]) for name, motor in ARM_MOTOR.items()}


def isaac_urdf(variant):
    if variant not in VARIANTS:
        raise ValueError(f"unknown ver3 variant {variant!r}; expected one of {VARIANTS}")
    return repo_file(
        DESCRIPTION_REPO_NAMES,
        "%s/isaac/%s/closed_loop_mesh/robonex_%s_%s_closed_loop_mesh.urdf" % (MODEL_VERSION, variant, MODEL_VERSION, variant),
        env_var="ROBONEX_DESCRIPTION_ROOT",
        anchors=(__file__,),
    )


def _rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
            (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
            (-sp, cp * sr, cp * cr))


def _matmul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _matvec(a, v):
    return tuple(sum(a[i][k] * v[k] for k in range(3)) for i in range(3))


def urdf_joint_frames(urdf_path):
    root = ET.parse(str(urdf_path)).getroot()
    joints = {}
    parent_joint = {}
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        xyz = tuple(float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split())
        rpy = tuple(float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split())
        axis = joint.find("axis")
        joints[joint.get("name")] = {
            "parent": joint.find("parent").get("link"),
            "child": joint.find("child").get("link"),
            "xyz": xyz,
            "rot": _rpy_matrix(*rpy),
            "axis": tuple(float(v) for v in axis.get("xyz").split()) if axis is not None else None,
        }
        parent_joint[joint.find("child").get("link")] = joint.get("name")
    frames = {}

    def frame(name):
        if name not in frames:
            joint = joints[name]
            above = parent_joint.get(joint["parent"])
            rot, pos = (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0)) if above is None else frame(above)
            offset = _matvec(rot, joint["xyz"])
            frames[name] = (_matmul(rot, joint["rot"]), tuple(p + o for p, o in zip(pos, offset)))
        return frames[name]

    out = {}
    for name, joint in joints.items():
        rot, pos = frame(name)
        out[name] = {"pos": pos, "axis": None if joint["axis"] is None else _matvec(rot, joint["axis"]),
                     "parent": joint["parent"], "child": joint["child"]}
    return out


def mirror_joint_name(name):
    for a, b in (("left_", "right_"), ("right_", "left_")):
        if name.startswith(a):
            return b + name[len(a):]
    raise ValueError(f"joint {name!r} has no left_/right_ prefix")


def urdf_mirror_signs(names, urdf_path=None):
    frames = urdf_joint_frames(urdf_path or isaac_urdf("full"))
    signs = {}
    for name in names:
        mirror = mirror_joint_name(name)
        a, b = frames[name]["axis"], frames[mirror]["axis"]
        if a is None or b is None:
            raise ValueError(f"{name} / {mirror}: not a revolute joint pair")
        reflected = (-a[0], a[1], -a[2])
        sign = sum(r * v for r, v in zip(reflected, b))
        if abs(abs(sign) - 1.0) > 1e-6:
            raise ValueError(f"{name} -> {mirror}: axes {a} and {b} are not mirror images (dot {sign:.6f})")
        signs[name] = 1.0 if sign > 0 else -1.0
    return signs

if not math.isfinite(MASS_KG) or MASS_KG < 20.0:
    raise RuntimeError(f"ver3 mass {MASS_KG} looks wrong ({CONSTANTS_PATH})")
