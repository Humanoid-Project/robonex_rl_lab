import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import robonex_sdk_py
from robonex_sdk_py.robot.joints import JOINT_BY_HARDWARE_NAME, JOINT_BY_ID, MOTOR_BY_ID
from robonex_sdk_py.robstride.specs import MOTOR_SPECS

from robonex_rl_lab.assets.robots.robonex import action_normalization, control_gains, robot_model

ACTION_CONTRACT_TOLERANCE_RAD = 1.0e-9
SUPPORTED_SCHEMAS = (4,)
CURRENT_SCHEMA = 4
SDK_COMMIT_PATTERN = re.compile(r"^([0-9a-f]{40}|unknown)$")
SDK_VERSION_PATTERN = re.compile(r"^([0-9]+)\.([0-9]+)\.([0-9]+)")


def policy_motor_ids(model, joint_order):
    profile = robot_model(model)
    motor_ids = []
    for name in joint_order:
        hardware_name = MOTOR_BY_ID[profile.motor_id_for(name)].hardware_name
        motor_ids.append(JOINT_BY_HARDWARE_NAME[hardware_name].motor_id)
    return tuple(motor_ids)


def sdk_major_minor(version):
    match = SDK_VERSION_PATTERN.match(str(version))
    if match is None:
        raise ValueError(f"sdk_version {version!r} is not MAJOR.MINOR.PATCH")
    return int(match.group(1)), int(match.group(2))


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
    sdk_version: str
    sdk_commit: str
    motor_ids: tuple[int, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    robot_model: str = "ver3"
    foot_roll_limit: float = 0.0
    foot_roll_coeffs: tuple[float, ...] = ()
    foot_roll_pairs: tuple[tuple[str, str, float], ...] = ()
    action_pose: str = "home"

    @classmethod
    def from_dict(cls, data):
        schema_version = int(data.get("schema_version", 0))
        if schema_version not in SUPPORTED_SCHEMAS:
            raise ValueError(f"unsupported policy manifest schema: {schema_version}")
        extra = {}
        if schema_version >= 3:
            try:
                extra = dict(
                    robot_model=str(data["robot_model"]),
                    foot_roll_limit=float(data["foot_roll_limit"]),
                    foot_roll_coeffs=tuple(float(value) for value in data["foot_roll_coeffs"]),
                    foot_roll_pairs=tuple(
                        (str(pair[0]), str(pair[1]), float(pair[2])) for pair in data["foot_roll_pairs"]
                    ),
                    action_pose=str(data.get("action_pose", "home")),
                )
            except KeyError as error:
                raise ValueError(f"policy manifest is missing field: {error.args[0]}") from error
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
                sdk_version=str(data["sdk_version"]),
                sdk_commit=str(data["sdk_commit"]),
                motor_ids=tuple(int(value) for value in data["motor_ids"]),
                kp=tuple(float(value) for value in data["kp"]),
                kd=tuple(float(value) for value in data["kd"]),
                **extra,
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
            raise ValueError(f"unsupported policy manifest schema: {self.schema_version}")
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
        model = robot_model(self.robot_model)
        expected_roll = model.foot_roll
        actual_roll = (self.foot_roll_limit, tuple(self.foot_roll_coeffs), tuple(tuple(p) for p in self.foot_roll_pairs))
        wanted_roll = (0.0, (), ()) if expected_roll is None else (
            expected_roll.limit, tuple(expected_roll.coeffs), tuple(tuple(p) for p in expected_roll.pairs))
        if actual_roll != wanted_roll:
            raise ValueError(
                f"foot-roll clip mismatch for {self.robot_model}: manifest {actual_roll}, robonex_rl_lab {wanted_roll}"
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
        if sdk_major_minor(self.sdk_version) != sdk_major_minor(robonex_sdk_py.__version__):
            raise ValueError(
                f"policy was exported with robonex-sdk-python {self.sdk_version}, "
                f"but {robonex_sdk_py.__version__} is installed; major.minor must match"
            )
        if not SDK_COMMIT_PATTERN.match(self.sdk_commit):
            raise ValueError("sdk_commit must be a 40-character git commit or 'unknown'")
        if len(self.motor_ids) != self.action_size or len(self.kp) != self.action_size or len(self.kd) != self.action_size:
            raise ValueError("motor_ids, kp and kd must each list one value per joint_order entry")
        expected_ids = policy_motor_ids(self.robot_model, self.joint_order)
        if tuple(self.motor_ids) != expected_ids:
            raise ValueError(f"motor_ids {list(self.motor_ids)} differ from the SDK motor IDs {list(expected_ids)}")
        gains = control_gains(self.robot_model)
        for index, name in enumerate(self.joint_order):
            spec = MOTOR_SPECS[JOINT_BY_ID[self.motor_ids[index]].motor_model]
            kp, kd = self.kp[index], self.kd[index]
            if not (0.0 <= kp <= spec.kp_max and 0.0 <= kd <= spec.kd_max):
                raise ValueError(f"gains of {name} (kp={kp}, kd={kd}) are outside the {spec.name} range "
                                 f"0..{spec.kp_max} / 0..{spec.kd_max}")
            want_kp, want_kd = gains[name]
            if abs(kp - want_kp) > ACTION_CONTRACT_TOLERANCE_RAD or abs(kd - want_kd) > ACTION_CONTRACT_TOLERANCE_RAD:
                raise ValueError(
                    f"control gain mismatch for {name}: manifest kp/kd=({kp}, {kd}), "
                    f"robonex_rl_lab=({want_kp}, {want_kd}). The policy was trained with other gains."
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
                    f"manifest offset/scale/clip={actual}, robonex_rl_lab={expected}. "
                    "The policy was trained against a different joint definition, so its "
                    "actions map to different targets now. Retrain and export a new manifest."
                )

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
        }
        if self.schema_version >= 3:
            data.update(
                robot_model=self.robot_model,
                foot_roll_limit=self.foot_roll_limit,
                foot_roll_coeffs=list(self.foot_roll_coeffs),
                foot_roll_pairs=[list(pair) for pair in self.foot_roll_pairs],
            )
            if self.action_pose != "home":
                data["action_pose"] = self.action_pose
        data.update(
            sdk_version=self.sdk_version,
            sdk_commit=self.sdk_commit,
            motor_ids=list(self.motor_ids),
            kp=list(self.kp),
            kd=list(self.kd),
        )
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
