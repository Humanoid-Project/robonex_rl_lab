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

from .robot import action_normalization, control_gains, robot_model

ACTION_CONTRACT_TOLERANCE_RAD = 1.0e-9
GAIN_TOLERANCE = 1.0e-9
SUPPORTED_SCHEMAS = (4,)
CURRENT_SCHEMA = 4
SUPPORTED_ROBOT_MODELS = ("ver3",)
SDK_DISTRIBUTION = "robonex-sdk-python"
UNKNOWN_SDK_COMMIT = "unknown"
OPTIONAL_FIELDS = ("action_pose",)


def unsupported_schema_message(schema_version):
    if schema_version == 3:
        return (
            "policy manifest schema 3 is no longer supported: it carries the retired training-source hash. "
            "Re-export the policy with the schema-4 exporter (robonex_rl_lab scripts/export_policy_manifest.py), "
            "which records sdk_version, sdk_commit, motor_ids, kp and kd instead"
        )
    return f"unsupported policy manifest schema: {schema_version} (deploy reads schema {CURRENT_SCHEMA} only)"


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
        if schema_version not in SUPPORTED_SCHEMAS:
            raise ValueError(unsupported_schema_message(schema_version))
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
        if self.schema_version not in SUPPORTED_SCHEMAS:
            raise ValueError(unsupported_schema_message(self.schema_version))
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

    def validate_sdk(self):
        installed = robonex_sdk_py.__version__
        if sdk_major_minor(self.sdk_version) != sdk_major_minor(installed):
            raise ValueError(
                f"policy was exported with robonex-sdk-python {self.sdk_version}, but {installed} is installed: "
                "a different SDK minor may change limits and gains; re-export the policy on this SDK"
            )
        if not self.sdk_commit:
            raise ValueError("sdk_commit must be a commit id or \"unknown\"")
        for name, values in (("motor_ids", self.motor_ids), ("kp", self.kp), ("kd", self.kd)):
            if len(values) != len(self.joint_order):
                raise ValueError(f"{name} has {len(values)} entries, joint_order has {len(self.joint_order)}")
        expected_ids = sdk_motor_ids(self.joint_order)
        if tuple(self.motor_ids) != expected_ids:
            raise ValueError(
                f"motor_ids mismatch: manifest {list(self.motor_ids)}, robonex-sdk-python {list(expected_ids)} "
                "for the same joint_order"
            )
        gains = control_gains(self.robot_model)
        for name, motor_id, kp, kd in zip(self.joint_order, self.motor_ids, self.kp, self.kd):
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

    def sdk_notes(self):
        installed = robonex_sdk_py.__version__
        installed_commit = installed_sdk_commit()
        notes = [
            f"SDK         : manifest robonex-sdk-python {self.sdk_version} (commit {self.sdk_commit}), "
            f"installed {installed} (commit {installed_commit})"
        ]
        if self.sdk_version != installed:
            notes.append(f"Note: SDK patch differs (manifest {self.sdk_version}, installed {installed}); same minor, accepted")
        if self.sdk_commit == UNKNOWN_SDK_COMMIT:
            notes.append("Warning: the manifest's sdk_commit is unknown (exported from an editable or local SDK install)")
        return notes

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
