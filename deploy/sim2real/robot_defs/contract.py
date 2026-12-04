import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, fields
from importlib import metadata
from pathlib import Path

import robonex_sdk_py
from robonex_sdk_py.robot.joints import ALL_MOTORS, JOINT_BY_ID, MOTOR_BY_ID
from robonex_sdk_py.robstride.specs import MOTOR_SPECS
from robonex_sdk_py.safety.limits import DEFAULT_LIMIT_MARGIN_RAD, joint_limit_for

from .robot import (
    ACTION_POSES,
    DEFAULT_ACTION_MARGIN_RAD,
    POLICY_SLEW_MAX_ACCEL,
    POLICY_SLEW_MAX_SPEED,
    action_normalization,
    action_pose,
    arm_action_normalization,
    control_gains,
    robot_model,
)

ACTION_CONTRACT_TOLERANCE_RAD = 1.0e-9
GAIN_TOLERANCE = 1.0e-9
SUPPORTED_SCHEMAS = (4, 5)
CURRENT_SCHEMA = 5
SUPPORTED_ROBOT_MODELS = ("ver3",)
SDK_DISTRIBUTION = "robonex-sdk-python"
UNKNOWN_SDK_COMMIT = "unknown"
OPTIONAL_FIELDS = ("action_pose",)


def unsupported_schema_message(schema_version, supported=SUPPORTED_SCHEMAS):
    if schema_version == 3:
        return (
            "policy manifest schema 3 is no longer supported: it carries the retired training-source hash. "
            "Re-export the policy with the schema-4 exporter (robonex_rl_lab scripts/export_policy_manifest.py), "
            "which records sdk_version, sdk_commit, motor_ids, kp and kd instead"
        )
    return (f"unsupported policy manifest schema: {schema_version} "
            f"(this reader reads schema {', '.join(str(v) for v in supported)})")


def sdk_major_minor(version):
    parts = str(version).split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        raise ValueError(f"sdk_version {version!r} is not a MAJOR.MINOR.PATCH version") from None


def installed_sdk_commit():
    try:
        direct_url = json.loads(metadata.distribution(SDK_DISTRIBUTION).read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError):
        return UNKNOWN_SDK_COMMIT
    return str(direct_url.get("vcs_info", {}).get("commit_id") or UNKNOWN_SDK_COMMIT)


def sdk_motor_ids(joint_order):
    by_hardware_name = {joint.hardware_name: joint.motor_id for joint in ALL_MOTORS}
    motor_ids = []
    for name in joint_order:
        hardware_name = str(name).removesuffix("_joint")
        if hardware_name not in by_hardware_name:
            raise ValueError(f"joint {name} has no motor in robonex-sdk-python (hardware name {hardware_name})")
        motor_ids.append(by_hardware_name[hardware_name])
    return tuple(motor_ids)


def check_sdk_fields(sdk_version, sdk_commit):
    installed = robonex_sdk_py.__version__
    if sdk_major_minor(sdk_version) != sdk_major_minor(installed):
        raise ValueError(
            f"policy was exported with robonex-sdk-python {sdk_version}, but {installed} is installed: "
            "a different SDK minor may change limits and gains; re-export the policy on this SDK"
        )
    if not sdk_commit:
        raise ValueError("sdk_commit must be a commit id or \"unknown\"")


def check_gains(model, joint_order, motor_ids, kp_values, kd_values):
    gains = control_gains(model)
    for name, motor_id, kp, kd in zip(joint_order, motor_ids, kp_values, kd_values):
        spec = MOTOR_SPECS[MOTOR_BY_ID[motor_id].motor_model]
        if not (0.0 <= kp <= spec.kp_max and 0.0 <= kd <= spec.kd_max):
            raise ValueError(
                f"gain out of range for {name}: kp={kp}, kd={kd}; {spec.name} allows "
                f"kp 0..{spec.kp_max}, kd 0..{spec.kd_max}"
            )
        want_kp, want_kd = gains[name]
        if abs(kp - want_kp) > GAIN_TOLERANCE or abs(kd - want_kd) > GAIN_TOLERANCE:
            raise ValueError(
                f"gain mismatch for {name}: manifest kp/kd=({kp}, {kd}), deploy control gains=({want_kp}, {want_kd}). "
                "The policy was trained with other gains than deploy commands"
            )


def sdk_notes(sdk_version, sdk_commit):
    installed = robonex_sdk_py.__version__
    installed_commit = installed_sdk_commit()
    notes = [
        f"SDK         : manifest robonex-sdk-python {sdk_version} (commit {sdk_commit}), "
        f"installed {installed} (commit {installed_commit})"
    ]
    if sdk_version != installed:
        notes.append(f"Note: SDK patch differs (manifest {sdk_version}, installed {installed}); same minor, accepted")
    if sdk_commit == UNKNOWN_SDK_COMMIT:
        notes.append("Warning: the manifest's sdk_commit is unknown (exported from an editable or local SDK install)")
    return notes


def parse_observation_terms(terms):
    term_sizes = []
    history_length = None
    for entry in terms:
        name, _, spec = str(entry).partition(":")
        size, _, history = spec.partition("x")
        try:
            size = int(size)
            history = int(history) if history else 1
        except ValueError as error:
            raise ValueError(f"malformed observation term: {entry!r}") from error
        if not name or size < 1 or history < 1:
            raise ValueError(f"malformed observation term: {entry!r}")
        if history_length is None:
            history_length = history
        elif history_length != history:
            raise ValueError("every observation term must share one history length")
        term_sizes.append((name, size))
    return tuple(term_sizes), history_length or 1


@dataclass(frozen=True)
class PolicyContract:
    schema_version: int
    task: str
    policy_file: str
    policy_sha256: str
    description_sha256: str
    training_sha256: str
    description_model: str
    joint_order: tuple[str, ...]
    observation_terms: tuple[str, ...]
    action_offsets: tuple[float, ...]
    action_scales: tuple[float, ...]
    target_clips: tuple[tuple[float, float], ...]
    runner_action_clip: float
    observation_size: int
    action_size: int
    policy_hz: float
    description_commit: str
    training_commit: str
    robot_model: str
    foot_roll_limit: float
    foot_roll_coeffs: tuple[float, ...]
    foot_roll_pairs: tuple[tuple[str, str, float], ...]
    sdk_version: str
    sdk_commit: str
    motor_ids: tuple[int, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    action_pose: str = "home"

    @classmethod
    def from_dict(cls, data):
        schema_version = int(data.get("schema_version", 0))
        if schema_version != 4:
            raise ValueError(unsupported_schema_message(schema_version, (4,)))
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"policy manifest has fields schema {schema_version} does not define: {', '.join(unknown)}")
        try:
            contract = cls(
                schema_version=schema_version,
                task=str(data["task"]),
                policy_file=str(data["policy_file"]),
                policy_sha256=str(data["policy_sha256"]),
                description_sha256=str(data["description_sha256"]),
                training_sha256=str(data["training_sha256"]),
                description_model=str(data["description_model"]),
                joint_order=tuple(data["joint_order"]),
                observation_terms=tuple(data["observation_terms"]),
                action_offsets=tuple(float(value) for value in data["action_offsets"]),
                action_scales=tuple(float(value) for value in data["action_scales"]),
                target_clips=tuple((float(bounds[0]), float(bounds[1])) for bounds in data["target_clips"]),
                runner_action_clip=float(data["runner_action_clip"]),
                observation_size=int(data["observation_size"]),
                action_size=int(data["action_size"]),
                policy_hz=float(data["policy_hz"]),
                description_commit=str(data["description_commit"]),
                training_commit=str(data["training_commit"]),
                robot_model=str(data["robot_model"]),
                foot_roll_limit=float(data["foot_roll_limit"]),
                foot_roll_coeffs=tuple(float(value) for value in data["foot_roll_coeffs"]),
                foot_roll_pairs=tuple((str(pair[0]), str(pair[1]), float(pair[2])) for pair in data["foot_roll_pairs"]),
                sdk_version=str(data["sdk_version"]),
                sdk_commit=str(data["sdk_commit"]),
                motor_ids=tuple(int(value) for value in data["motor_ids"]),
                kp=tuple(float(value) for value in data["kp"]),
                kd=tuple(float(value) for value in data["kd"]),
                action_pose=str(data.get("action_pose", "home")),
            )
        except KeyError as error:
            raise ValueError(f"policy manifest is missing field: {error.args[0]}") from error
        contract.validate()
        return contract

    @classmethod
    def load(cls, path):
        with Path(path).open("r", encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))

    def validate(self):
        if self.schema_version != 4:
            raise ValueError(unsupported_schema_message(self.schema_version, (4,)))
        numbers = (
            *self.action_offsets,
            *self.action_scales,
            *(bound for bounds in self.target_clips for bound in bounds),
            self.runner_action_clip,
            self.policy_hz,
            self.foot_roll_limit,
            *self.foot_roll_coeffs,
            *self.kp,
            *self.kd,
        )
        if not all(math.isfinite(value) for value in numbers):
            raise ValueError("policy manifest contains a non-finite number (NaN or infinity)")
        if self.robot_model not in SUPPORTED_ROBOT_MODELS:
            raise ValueError(
                f"policy manifest robot_model {self.robot_model} is not supported: deploy runs Ver.3 policies "
                f"only (robot_model {', '.join(SUPPORTED_ROBOT_MODELS)}); Ver.2 support was removed"
            )
        model = robot_model(self.robot_model)
        expected_roll = model.foot_roll
        actual_roll = (self.foot_roll_limit, tuple(self.foot_roll_coeffs), tuple(tuple(p) for p in self.foot_roll_pairs))
        wanted_roll = (0.0, (), ()) if expected_roll is None else (
            expected_roll.limit, tuple(expected_roll.coeffs), tuple(tuple(p) for p in expected_roll.pairs))
        if actual_roll != wanted_roll:
            raise ValueError(
                f"foot-roll clip mismatch for {self.robot_model}: manifest {actual_roll}, robot_defs {wanted_roll}"
            )
        for name, value in (
            ("policy_sha256", self.policy_sha256),
            ("description_sha256", self.description_sha256),
            ("training_sha256", self.training_sha256),
        ):
            if len(value) != 64 or any(character not in "0123456789abcdef" for character in value.lower()):
                raise ValueError(f"{name} must be a SHA-256 digest")
        if self.action_size != len(self.joint_order):
            raise ValueError("action_size and joint_order length differ")
        if len(set(self.joint_order)) != len(self.joint_order):
            raise ValueError("joint_order contains duplicates")
        if any(name in model.passive_joints for name in self.joint_order):
            raise ValueError("policy must not target passive closed-loop joints")
        actuated = {model.names_by_id[motor_id] for motor_id in JOINT_BY_ID}
        if any(name not in actuated for name in self.joint_order):
            raise ValueError("joint_order contains an unknown or passive joint")
        if tuple(self.joint_order) != tuple(model.policy_joint_order):
            raise ValueError(
                "joint_order must match POLICY_JOINT_ORDER exactly; "
                "a permuted order swaps legs at deploy time without any error"
            )
        if len(self.action_offsets) != self.action_size or len(self.action_scales) != self.action_size:
            raise ValueError("action normalization length differs from action_size")
        if len(self.target_clips) != self.action_size:
            raise ValueError("target_clips length differs from action_size")
        if any(scale <= 0.0 for scale in self.action_scales):
            raise ValueError("action scales must be positive")
        if any(lower >= upper for lower, upper in self.target_clips):
            raise ValueError("target clip lower bound must be smaller than upper bound")
        if self.runner_action_clip <= 0.0 or self.policy_hz <= 0.0:
            raise ValueError("runner_action_clip and policy_hz must be positive")
        if self.observation_size <= 0:
            raise ValueError("observation_size must be positive")
        if not self.task or not self.description_model or not self.observation_terms:
            raise ValueError("task, description_model, and observation_terms are required")
        term_sizes, history_length = parse_observation_terms(self.observation_terms)
        declared = sum(size for _, size in term_sizes) * history_length
        if declared != self.observation_size:
            raise ValueError(
                f"observation_terms sum to {declared} but the manifest "
                f"declares observation_size={self.observation_size}"
            )
        offsets, scales, clips = action_normalization(model=self.robot_model, pose=self.action_pose)
        for index, name in enumerate(self.joint_order):
            expected = (offsets[name], scales[name], clips[name][0], clips[name][1])
            actual = (
                self.action_offsets[index],
                self.action_scales[index],
                self.target_clips[index][0],
                self.target_clips[index][1],
            )
            if any(abs(a - b) > ACTION_CONTRACT_TOLERANCE_RAD for a, b in zip(actual, expected)):
                raise ValueError(
                    f"action contract mismatch for {name}: "
                    f"manifest offset/scale/clip={actual}, robot_defs={expected}. "
                    "The policy was trained against a different joint definition, so its "
                    "actions map to different targets now. Retrain and export a new manifest."
                )
        self.validate_sdk()

    @property
    def joint_defaults(self):
        return self.action_offsets

    def term_slices(self):
        return {"joint_pos": slice(0, len(self.joint_order))}

    def validate_sdk(self):
        check_sdk_fields(self.sdk_version, self.sdk_commit)
        for name, values in (("motor_ids", self.motor_ids), ("kp", self.kp), ("kd", self.kd)):
            if len(values) != len(self.joint_order):
                raise ValueError(f"{name} has {len(values)} entries, joint_order has {len(self.joint_order)}")
        expected_ids = sdk_motor_ids(self.joint_order)
        if tuple(self.motor_ids) != expected_ids:
            raise ValueError(
                f"motor_ids mismatch: manifest {list(self.motor_ids)}, robonex-sdk-python {list(expected_ids)} "
                "for the same joint_order"
            )
        check_gains(self.robot_model, self.joint_order, self.motor_ids, self.kp, self.kd)

    def sdk_notes(self):
        return sdk_notes(self.sdk_version, self.sdk_commit)

    def to_dict(self):
        data = {
            "schema_version": self.schema_version,
            "task": self.task,
            "policy_file": self.policy_file,
            "policy_sha256": self.policy_sha256,
            "description_sha256": self.description_sha256,
            "training_sha256": self.training_sha256,
            "description_model": self.description_model,
            "joint_order": list(self.joint_order),
            "observation_terms": list(self.observation_terms),
            "action_offsets": list(self.action_offsets),
            "action_scales": list(self.action_scales),
            "target_clips": [list(bounds) for bounds in self.target_clips],
            "runner_action_clip": self.runner_action_clip,
            "observation_size": self.observation_size,
            "action_size": self.action_size,
            "policy_hz": self.policy_hz,
            "description_commit": self.description_commit,
            "training_commit": self.training_commit,
            "robot_model": self.robot_model,
            "foot_roll_limit": self.foot_roll_limit,
            "foot_roll_coeffs": list(self.foot_roll_coeffs),
            "foot_roll_pairs": [list(pair) for pair in self.foot_roll_pairs],
            "sdk_version": self.sdk_version,
            "sdk_commit": self.sdk_commit,
            "motor_ids": list(self.motor_ids),
            "kp": list(self.kp),
            "kd": list(self.kd),
        }
        if self.action_pose != "home":
            data["action_pose"] = self.action_pose
        return data

    def save(self, path):
        with Path(path).open("w", encoding="utf-8") as stream:
            json.dump(self.to_dict(), stream, indent=2, ensure_ascii=False)
            stream.write("\n")

    def verify_policy(self, manifest_path):
        policy_path = Path(manifest_path).resolve().parent / self.policy_file
        if not policy_path.is_file():
            raise FileNotFoundError(policy_path)
        actual_hash = sha256_file(policy_path)
        if actual_hash != self.policy_sha256:
            raise ValueError(f"policy hash mismatch: expected {self.policy_sha256}, got {actual_hash}")
        return policy_path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_paths(paths, root):
    root = Path(root).resolve()
    resolved = sorted({Path(path).resolve() for path in paths}, key=lambda path: path.as_posix())
    if not resolved:
        raise ValueError("no files selected for SHA-256")
    digest = hashlib.sha256()
    for path in resolved:
        if not path.is_file():
            raise FileNotFoundError(path)
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def python_source_sha256(repo_root, relative_roots):
    repo_root = Path(repo_root).resolve()
    paths = []
    for relative_root in relative_roots:
        source = repo_root / relative_root
        if source.is_file() and source.suffix == ".py":
            paths.append(source)
        elif source.is_dir():
            paths.extend(source.rglob("*.py"))
    return sha256_paths(paths, repo_root)


def mujoco_bundle_sha256(description_root, description_model):
    description_root = Path(description_root).resolve()
    pending = [(description_root / description_model).resolve()]
    visited = set()
    assets = set()
    while pending:
        xml_path = pending.pop()
        if xml_path in visited:
            continue
        if not xml_path.is_file():
            raise FileNotFoundError(xml_path)
        visited.add(xml_path)
        root = ET.parse(xml_path).getroot()
        compiler = root.find("compiler")
        mesh_dir = xml_path.parent
        texture_dir = xml_path.parent
        if compiler is not None:
            if compiler.get("meshdir"):
                mesh_dir = (xml_path.parent / compiler.get("meshdir")).resolve()
            if compiler.get("texturedir"):
                texture_dir = (xml_path.parent / compiler.get("texturedir")).resolve()
        for include in root.iter("include"):
            pending.append((xml_path.parent / include.attrib["file"]).resolve())
        for element in root.iter():
            file_name = element.get("file")
            if not file_name or element.tag == "include":
                continue
            asset_dir = texture_dir if element.tag == "texture" else mesh_dir
            assets.add((asset_dir / file_name).resolve())
    return sha256_paths(visited | assets, description_root)


SCHEMA5_FIXED_OBSERVATIONS = {
    "imu_ang_vel": 3,
    "projected_gravity": 3,
    "velocity_commands": 3,
    "gait_phase": 2,
}
SCHEMA5_JOINT_OBSERVATIONS = {
    "joint_pos_rel": ("joint_pos", "position"),
    "joint_vel_rel": ("joint_pos", "velocity"),
    "arm_joint_pos_rel": ("arm_pos", "position"),
    "arm_joint_vel_rel": ("arm_pos", "velocity"),
}
SCHEMA5_ACTION_OBSERVATION = "last_action"
SCHEMA5_REQUIRED = (
    "schema_version", "task", "policy_file", "policy_sha256", "description_sha256", "training_sha256",
    "description_model", "description_commit", "training_commit", "robot_model", "sdk_version", "sdk_commit",
    "policy_hz", "observation_terms", "observation_size", "action_terms", "action_size", "held_joints",
    "runner_action_clip", "foot_roll_limit", "foot_roll_coeffs", "foot_roll_pairs",
)
ACTION_TERM_FIELDS = (
    "name", "joint_order", "motor_ids", "default_joint_pos", "offsets", "scales", "clips", "kp", "kd", "slew",
    "foot_roll",
)
SLEW_FIELDS = ("enabled", "max_speed", "max_accel")
HELD_JOINT_FIELDS = ("joint_order", "motor_ids", "targets", "kp", "kd")


def _exact_fields(data, wanted, where):
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be an object")
    missing = [name for name in wanted if name not in data]
    if missing:
        raise ValueError(f"{where} is missing field: {missing[0]}")
    unknown = sorted(set(data) - set(wanted))
    if unknown:
        raise ValueError(f"{where} has fields schema 5 does not define: {', '.join(unknown)}")


def _floats(values, where):
    out = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in out):
        raise ValueError(f"{where} contains a non-finite number (NaN or infinity)")
    return out


def _int(value, where):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} must be an integer, got {value!r}")
    return value


def _ints(values, where):
    return tuple(_int(value, where) for value in values)


def _is_hex(value, length):
    return len(value) == length and all(character in "0123456789abcdef" for character in value)


@dataclass(frozen=True)
class ActionTerm:
    name: str
    joint_order: tuple[str, ...]
    motor_ids: tuple[int, ...]
    default_joint_pos: tuple[float, ...]
    offsets: tuple[float, ...]
    scales: tuple[float, ...]
    clips: tuple[tuple[float, float], ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    slew_enabled: bool
    slew_max_speed: float
    slew_max_accel: float
    foot_roll: bool

    @classmethod
    def from_dict(cls, data, index):
        where = f"action_terms[{index}]"
        _exact_fields(data, ACTION_TERM_FIELDS, where)
        _exact_fields(data["slew"], SLEW_FIELDS, where + ".slew")
        if not isinstance(data["foot_roll"], bool) or not isinstance(data["slew"]["enabled"], bool):
            raise ValueError(f"{where}: foot_roll and slew.enabled must be true or false")
        if any(not isinstance(bounds, (list, tuple)) or len(bounds) != 2 for bounds in data["clips"]):
            raise ValueError(f"{where}.clips: every clip is [lower, upper]")
        return cls(
            name=str(data["name"]),
            joint_order=tuple(str(name) for name in data["joint_order"]),
            motor_ids=_ints(data["motor_ids"], where + ".motor_ids"),
            default_joint_pos=_floats(data["default_joint_pos"], where + ".default_joint_pos"),
            offsets=_floats(data["offsets"], where + ".offsets"),
            scales=_floats(data["scales"], where + ".scales"),
            clips=tuple(_floats(bounds, where + ".clips") for bounds in data["clips"]),
            kp=_floats(data["kp"], where + ".kp"),
            kd=_floats(data["kd"], where + ".kd"),
            slew_enabled=data["slew"]["enabled"],
            slew_max_speed=float(data["slew"]["max_speed"]),
            slew_max_accel=float(data["slew"]["max_accel"]),
            foot_roll=data["foot_roll"],
        )

    @property
    def size(self):
        return len(self.joint_order)

    def to_dict(self):
        return {
            "name": self.name,
            "joint_order": list(self.joint_order),
            "motor_ids": list(self.motor_ids),
            "default_joint_pos": list(self.default_joint_pos),
            "offsets": list(self.offsets),
            "scales": list(self.scales),
            "clips": [list(bounds) for bounds in self.clips],
            "kp": list(self.kp),
            "kd": list(self.kd),
            "slew": {"enabled": self.slew_enabled, "max_speed": self.slew_max_speed, "max_accel": self.slew_max_accel},
            "foot_roll": self.foot_roll,
        }


@dataclass(frozen=True)
class HeldJoints:
    joint_order: tuple[str, ...]
    motor_ids: tuple[int, ...]
    targets: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]

    @classmethod
    def from_dict(cls, data):
        _exact_fields(data, HELD_JOINT_FIELDS, "held_joints")
        return cls(
            joint_order=tuple(str(name) for name in data["joint_order"]),
            motor_ids=_ints(data["motor_ids"], "held_joints.motor_ids"),
            targets=_floats(data["targets"], "held_joints.targets"),
            kp=_floats(data["kp"], "held_joints.kp"),
            kd=_floats(data["kd"], "held_joints.kd"),
        )

    def to_dict(self):
        return {
            "joint_order": list(self.joint_order),
            "motor_ids": list(self.motor_ids),
            "targets": list(self.targets),
            "kp": list(self.kp),
            "kd": list(self.kd),
        }


@dataclass(frozen=True)
class PolicyContractV5:
    schema_version: int
    task: str
    policy_file: str
    policy_sha256: str
    description_sha256: str
    training_sha256: str
    description_model: str
    description_commit: str
    training_commit: str
    robot_model: str
    sdk_version: str
    sdk_commit: str
    policy_hz: float
    observation_terms: tuple[str, ...]
    observation_size: int
    action_terms: tuple[ActionTerm, ...]
    action_size: int
    held_joints: HeldJoints
    runner_action_clip: float
    foot_roll_limit: float
    foot_roll_coeffs: tuple[float, ...]
    foot_roll_pairs: tuple[tuple[str, str, float], ...]

    @classmethod
    def from_dict(cls, data):
        schema_version = int(data.get("schema_version", 0))
        if schema_version != 5:
            raise ValueError(unsupported_schema_message(schema_version, (5,)))
        _exact_fields(data, SCHEMA5_REQUIRED, "policy manifest")
        if not isinstance(data["action_terms"], list) or not data["action_terms"]:
            raise ValueError("action_terms must be a non-empty list")
        contract = cls(
            schema_version=schema_version,
            task=str(data["task"]),
            policy_file=str(data["policy_file"]),
            policy_sha256=str(data["policy_sha256"]),
            description_sha256=str(data["description_sha256"]),
            training_sha256=str(data["training_sha256"]),
            description_model=str(data["description_model"]),
            description_commit=str(data["description_commit"]),
            training_commit=str(data["training_commit"]),
            robot_model=str(data["robot_model"]),
            sdk_version=str(data["sdk_version"]),
            sdk_commit=str(data["sdk_commit"]),
            policy_hz=float(data["policy_hz"]),
            observation_terms=tuple(str(term) for term in data["observation_terms"]),
            observation_size=_int(data["observation_size"], "observation_size"),
            action_terms=tuple(ActionTerm.from_dict(term, index) for index, term in enumerate(data["action_terms"])),
            action_size=_int(data["action_size"], "action_size"),
            held_joints=HeldJoints.from_dict(data["held_joints"]),
            runner_action_clip=float(data["runner_action_clip"]),
            foot_roll_limit=float(data["foot_roll_limit"]),
            foot_roll_coeffs=_floats(data["foot_roll_coeffs"], "foot_roll_coeffs"),
            foot_roll_pairs=tuple((str(pair[0]), str(pair[1]), float(pair[2])) for pair in data["foot_roll_pairs"]),
        )
        contract.validate()
        return contract

    @classmethod
    def load(cls, path):
        with Path(path).open("r", encoding="utf-8") as stream:
            return cls.from_dict(json.load(stream))

    def _flat(self, field_name):
        return tuple(value for term in self.action_terms for value in getattr(term, field_name))

    @property
    def joint_order(self):
        return self._flat("joint_order")

    @property
    def motor_ids(self):
        return self._flat("motor_ids")

    @property
    def joint_defaults(self):
        return self._flat("default_joint_pos")

    @property
    def action_offsets(self):
        return self._flat("offsets")

    @property
    def action_scales(self):
        return self._flat("scales")

    @property
    def target_clips(self):
        return self._flat("clips")

    @property
    def kp(self):
        return self._flat("kp")

    @property
    def kd(self):
        return self._flat("kd")

    def term_slices(self):
        slices = {}
        start = 0
        for term in self.action_terms:
            slices[term.name] = slice(start, start + term.size)
            start += term.size
        return slices

    def term(self, name):
        for term in self.action_terms:
            if term.name == name:
                return term
        raise KeyError(name)

    def validate(self):
        if not all(math.isfinite(value) for value in (self.policy_hz, self.runner_action_clip, self.foot_roll_limit)):
            raise ValueError("policy manifest contains a non-finite number (NaN or infinity)")
        if self.robot_model not in SUPPORTED_ROBOT_MODELS:
            raise ValueError(
                f"policy manifest robot_model {self.robot_model} is not supported: deploy runs Ver.3 policies "
                f"only (robot_model {', '.join(SUPPORTED_ROBOT_MODELS)})"
            )
        for name in ("policy_sha256", "description_sha256", "training_sha256"):
            if not _is_hex(getattr(self, name), 64):
                raise ValueError(f"{name} must be a SHA-256 digest")
        for name in ("description_commit", "training_commit"):
            if not _is_hex(getattr(self, name), 40):
                raise ValueError(f"{name} must be a 40-character git commit id")
        if not self.task or not self.description_model or not self.policy_file:
            raise ValueError("task, description_model and policy_file are required")
        if self.runner_action_clip <= 0.0 or self.policy_hz <= 0.0:
            raise ValueError("runner_action_clip and policy_hz must be positive")
        check_sdk_fields(self.sdk_version, self.sdk_commit)
        model = robot_model(self.robot_model)
        self._validate_terms(model)
        self._validate_held(model)
        self._validate_coverage(model)
        self._validate_foot_roll(model)
        self._validate_observation()

    def _validate_terms(self, model):
        names = [term.name for term in self.action_terms]
        if len(set(names)) != len(names):
            raise ValueError(f"action term names repeat: {names}")
        if not self.action_terms[0].foot_roll:
            raise ValueError(
                f"action term {self.action_terms[0].name} comes first, but the leg (foot_roll) term must be "
                "action_terms[0]: the policy's first outputs drive the legs"
            )
        if self.action_size != sum(term.size for term in self.action_terms):
            raise ValueError(
                f"action_size {self.action_size} differs from the action terms' total "
                f"{sum(term.size for term in self.action_terms)}"
            )
        actuated = {model.names_by_id[motor_id] for motor_id in MOTOR_BY_ID}
        gains_by_name = control_gains(self.robot_model)
        for term in self.action_terms:
            where = f"action term {term.name}"
            for field_name in ("motor_ids", "default_joint_pos", "offsets", "scales", "clips", "kp", "kd"):
                if len(getattr(term, field_name)) != term.size:
                    raise ValueError(f"{where}: {field_name} has {len(getattr(term, field_name))} entries, "
                                     f"joint_order has {term.size}")
            if term.size == 0 or len(set(term.joint_order)) != term.size:
                raise ValueError(f"{where}: joint_order is empty or repeats a joint")
            if any(name in model.passive_joints for name in term.joint_order):
                raise ValueError(f"{where}: policy must not target passive closed-loop joints")
            if any(name not in actuated or name not in gains_by_name for name in term.joint_order):
                raise ValueError(f"{where}: joint_order contains an unknown or passive joint")
            self._check_motor_ids(where, term.joint_order, term.motor_ids)
            if any(scale <= 0.0 for scale in term.scales):
                raise ValueError(f"{where}: action scales must be positive")
            for name, motor_id, default, offset, (lower, upper) in zip(
                term.joint_order, term.motor_ids, term.default_joint_pos, term.offsets, term.clips
            ):
                if not lower < upper:
                    raise ValueError(f"{where}: target clip lower bound must be smaller than upper bound for {name}")
                margin = DEFAULT_ACTION_MARGIN_RAD if motor_id in JOINT_BY_ID else DEFAULT_LIMIT_MARGIN_RAD
                sdk_lower, sdk_upper = joint_limit_for(motor_id, margin=margin, robot=self.robot_model)
                if lower < sdk_lower - ACTION_CONTRACT_TOLERANCE_RAD or upper > sdk_upper + ACTION_CONTRACT_TOLERANCE_RAD:
                    raise ValueError(
                        f"{where}: target clip of {name} ({lower}, {upper}) leaves the robonex-sdk-python joint "
                        f"limit less {margin} rad ({sdk_lower}, {sdk_upper}) of motor {motor_id}"
                    )
                for label, value in (("default_joint_pos", default), ("offset", offset)):
                    if not lower <= value <= upper:
                        raise ValueError(f"{where}: {label} of {name} ({value}) is outside its target clip "
                                         f"({lower}, {upper})")
            if (term.slew_enabled, term.slew_max_speed, term.slew_max_accel) != (
                True, POLICY_SLEW_MAX_SPEED, POLICY_SLEW_MAX_ACCEL
            ):
                raise ValueError(
                    f"{where}: slew enabled={term.slew_enabled} max_speed={term.slew_max_speed} "
                    f"max_accel={term.slew_max_accel}, but deploy limits every policy target to "
                    f"{POLICY_SLEW_MAX_SPEED} rad/s and {POLICY_SLEW_MAX_ACCEL} rad/s^2"
                )
            check_gains(self.robot_model, term.joint_order, term.motor_ids, term.kp, term.kd)
            if term.foot_roll:
                self._validate_leg_term(model, term)
            else:
                self._validate_arm_term(term)

    def _validate_leg_term(self, model, term):
        if tuple(term.joint_order) != tuple(model.policy_joint_order):
            raise ValueError(
                f"action term {term.name}: the foot-roll term's joint_order must match POLICY_JOINT_ORDER exactly; "
                "a permuted order swaps legs at deploy time without any error"
            )
        if any(abs(a - b) > ACTION_CONTRACT_TOLERANCE_RAD for a, b in zip(term.default_joint_pos, term.offsets)):
            raise ValueError(f"action term {term.name}: leg offsets must equal default_joint_pos")
        poses = ["home", *sorted(ACTION_POSES)]
        for pose in poses:
            defaults = action_pose(self.robot_model, pose)
            if all(abs(defaults[name] - value) <= ACTION_CONTRACT_TOLERANCE_RAD
                   for name, value in zip(term.joint_order, term.default_joint_pos)):
                break
        else:
            raise ValueError(
                f"action term {term.name}: default_joint_pos matches no robot_defs pose ({', '.join(poses)})"
            )
        offsets, scales, clips = action_normalization(model=self.robot_model, pose=pose)
        for index, name in enumerate(term.joint_order):
            expected = (offsets[name], scales[name], clips[name][0], clips[name][1])
            actual = (term.offsets[index], term.scales[index], term.clips[index][0], term.clips[index][1])
            if any(abs(a - b) > ACTION_CONTRACT_TOLERANCE_RAD for a, b in zip(actual, expected)):
                raise ValueError(
                    f"action contract mismatch for {name}: manifest offset/scale/clip={actual}, "
                    f"robot_defs={expected}. Retrain and export a new manifest."
                )

    def _validate_arm_term(self, term):
        defaults, scales, clips = arm_action_normalization(self.robot_model)
        outside = [name for name in term.joint_order if name not in defaults]
        if outside:
            raise ValueError(
                f"action term {term.name}: {outside} are not arm joints; only the leg term (foot_roll) and arm "
                f"joints {sorted(defaults)} may be policy actions, the neck stays in held_joints"
            )
        if tuple(term.joint_order) != tuple(defaults):
            raise ValueError(
                f"action term {term.name}: joint_order must be the arm motor order {list(defaults)} "
                "(left 16-20, right 21-25, as trained); a permuted order swaps arms at deploy time without any error"
            )
        for index, name in enumerate(term.joint_order):
            expected = (defaults[name], scales[name], clips[name][0], clips[name][1])
            actual = (term.default_joint_pos[index], term.scales[index], term.clips[index][0], term.clips[index][1])
            if any(abs(a - b) > ACTION_CONTRACT_TOLERANCE_RAD for a, b in zip(actual, expected)):
                raise ValueError(
                    f"action contract mismatch for {name}: manifest default/scale/clip={actual}, "
                    f"robot_defs={expected}. Retrain and export a new manifest."
                )

    def _validate_held(self, model):
        held = self.held_joints
        for field_name in ("motor_ids", "targets", "kp", "kd"):
            if len(getattr(held, field_name)) != len(held.joint_order):
                raise ValueError(f"held_joints: {field_name} has {len(getattr(held, field_name))} entries, "
                                 f"joint_order has {len(held.joint_order)}")
        if len(set(held.joint_order)) != len(held.joint_order):
            raise ValueError("held_joints: joint_order repeats a joint")
        if not held.joint_order:
            return
        self._check_motor_ids("held_joints", held.joint_order, held.motor_ids)
        for name, motor_id, target in zip(held.joint_order, held.motor_ids, held.targets):
            if name not in model.hold_joint_pos or abs(target - model.hold_joint_pos[name]) > ACTION_CONTRACT_TOLERANCE_RAD:
                raise ValueError(
                    f"held_joints: target of {name} ({target}) differs from the robot_defs hold pose "
                    f"({model.hold_joint_pos.get(name)})"
                )
            lower, upper = joint_limit_for(motor_id, margin=DEFAULT_ACTION_MARGIN_RAD, robot=self.robot_model)
            if not lower <= target <= upper:
                raise ValueError(f"held_joints: target of {name} ({target}) is outside ({lower}, {upper}), the "
                                 f"robonex-sdk-python limit of motor {motor_id} less {DEFAULT_ACTION_MARGIN_RAD} rad")
        check_gains(self.robot_model, held.joint_order, held.motor_ids, held.kp, held.kd)

    def _check_motor_ids(self, where, joint_order, motor_ids):
        expected = sdk_motor_ids(joint_order)
        if tuple(motor_ids) != expected:
            raise ValueError(
                f"{where}: motor_ids mismatch: manifest {list(motor_ids)}, robonex-sdk-python {list(expected)} "
                "for the same joint_order"
            )

    def _validate_coverage(self, model):
        seen = {}
        for owner, motor_ids in [(term.name, term.motor_ids) for term in self.action_terms] + [
            ("held_joints", self.held_joints.motor_ids)
        ]:
            for motor_id in motor_ids:
                if motor_id in seen:
                    raise ValueError(f"motor {motor_id} is in both {seen[motor_id]} and {owner}")
                seen[motor_id] = owner
        robot_ids = {joint.motor_id for joint in ALL_MOTORS}
        missing = sorted(robot_ids - set(seen))
        extra = sorted(set(seen) - robot_ids)
        if missing or extra:
            raise ValueError(
                f"action terms + held_joints must cover the robot's {len(robot_ids)} motors exactly: "
                f"missing {missing}, unknown {extra}"
            )

    def _validate_foot_roll(self, model):
        roll_terms = [term for term in self.action_terms if term.foot_roll]
        expected = model.foot_roll
        actual = (self.foot_roll_limit, tuple(self.foot_roll_coeffs), tuple(tuple(p) for p in self.foot_roll_pairs))
        wanted = (0.0, (), ()) if expected is None else (
            expected.limit, tuple(expected.coeffs), tuple(tuple(p) for p in expected.pairs))
        if actual != wanted:
            raise ValueError(f"foot-roll clip mismatch for {self.robot_model}: manifest {actual}, robot_defs {wanted}")
        if len(roll_terms) != (0 if expected is None else 1):
            raise ValueError(f"exactly one action term must carry foot_roll for {self.robot_model}, "
                             f"got {[term.name for term in roll_terms]}")
        if roll_terms:
            names = set(roll_terms[0].joint_order)
            if any(upper not in names or lower not in names for upper, lower, _ in self.foot_roll_pairs):
                raise ValueError(f"foot_roll_pairs name joints outside the action term {roll_terms[0].name}")

    def _validate_observation(self):
        term_sizes, history_length = parse_observation_terms(self.observation_terms)
        names = [name for name, _ in term_sizes]
        if len(set(names)) != len(names):
            raise ValueError(f"observation_terms repeat a term: {names}")
        action_terms = {term.name: term for term in self.action_terms}
        for name, size in term_sizes:
            if name in SCHEMA5_FIXED_OBSERVATIONS:
                wanted = SCHEMA5_FIXED_OBSERVATIONS[name]
            elif name in SCHEMA5_JOINT_OBSERVATIONS:
                term_name = SCHEMA5_JOINT_OBSERVATIONS[name][0]
                if term_name not in action_terms:
                    raise ValueError(f"observation term {name} reads action term {term_name}, which the manifest lacks")
                wanted = action_terms[term_name].size
            elif name == SCHEMA5_ACTION_OBSERVATION:
                wanted = self.action_size
            else:
                raise ValueError(f"observation term {name} is not known to deploy")
            if size != wanted:
                raise ValueError(f"observation term {name} has size {size}, deploy expects {wanted}")
        declared = sum(size for _, size in term_sizes) * history_length
        if declared != self.observation_size:
            raise ValueError(
                f"observation_terms sum to {declared} but the manifest declares observation_size={self.observation_size}"
            )

    def sdk_notes(self):
        return sdk_notes(self.sdk_version, self.sdk_commit)

    def to_dict(self):
        return {
            "schema_version": self.schema_version,
            "task": self.task,
            "policy_file": self.policy_file,
            "policy_sha256": self.policy_sha256,
            "description_sha256": self.description_sha256,
            "training_sha256": self.training_sha256,
            "description_model": self.description_model,
            "description_commit": self.description_commit,
            "training_commit": self.training_commit,
            "robot_model": self.robot_model,
            "sdk_version": self.sdk_version,
            "sdk_commit": self.sdk_commit,
            "policy_hz": self.policy_hz,
            "observation_terms": list(self.observation_terms),
            "observation_size": self.observation_size,
            "action_terms": [term.to_dict() for term in self.action_terms],
            "action_size": self.action_size,
            "held_joints": self.held_joints.to_dict(),
            "runner_action_clip": self.runner_action_clip,
            "foot_roll_limit": self.foot_roll_limit,
            "foot_roll_coeffs": list(self.foot_roll_coeffs),
            "foot_roll_pairs": [list(pair) for pair in self.foot_roll_pairs],
        }

    def verify_policy(self, manifest_path):
        return PolicyContract.verify_policy(self, manifest_path)


def contract_from_dict(data):
    schema_version = int(data.get("schema_version", 0))
    if schema_version == 4:
        return PolicyContract.from_dict(data)
    if schema_version == 5:
        return PolicyContractV5.from_dict(data)
    raise ValueError(unsupported_schema_message(schema_version))


def load_contract(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        return contract_from_dict(json.load(stream))
