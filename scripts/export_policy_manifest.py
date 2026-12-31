import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path


def _robonex_rl_lab_package():
    if "robonex_rl_lab" not in sys.modules:
        import types

        package = types.ModuleType("robonex_rl_lab")
        package.__path__ = [str(Path(__file__).resolve().parents[1] / "source/robonex_rl_lab/robonex_rl_lab")]
        sys.modules["robonex_rl_lab"] = package


_robonex_rl_lab_package()

from robonex_rl_lab.assets.robots.paths import (
    DESCRIPTION_REPO_NAMES,
    current_description_path,
    description_file,
    description_relative,
    description_version,
    git_commit,
    resolve_repo,
)
from robonex_rl_lab.assets.robots.robonex import (
    ACTION_POSES,
    ROBOT_MODELS,
    RUNNER_ACTION_CLIP,
    VER3_MODELS,
    action_normalization,
    robot_model,
)
from robonex_rl_lab.assets.robots.ver2 import DEFAULT_JOINT_POS, POLICY_JOINT_ORDER
from robonex_rl_lab.assets.robots.ver3 import POLICY_JOINT_ORDER as VER3_POLICY_JOINT_ORDER
from robonex_rl_lab.policy.contract import (
    CURRENT_SCHEMA,
    PolicyContract,
    mujoco_bundle_sha256,
    policy_motor_ids,
    python_source_sha256,
    sha256_file,
)
from robonex_rl_lab.policy.runtime import (
    ACTION_SIZE,
    OBSERVATION_FRAME_SIZE,
    OBSERVATION_TERM_SIZES,
)

TASKS = {"ver2_edu": "RoboNex-Ver2-Locomotion-v0"}
DESCRIPTION_MODELS = {"ver2_edu": description_file("ver2", "scene")}
VER3_TASKS = {"full": "RoboNex-Ver3-Locomotion-v0"}
VER3_DESCRIPTION_MODELS = {"full": description_file("ver3", "scene")}
ROBOT_MODEL_CHOICES = tuple(sorted({*TASKS, *VER3_MODELS}))
SCENE_BY_TRAINED_MODEL = {"/ver2-3/": description_file("ver2", "scene"), "/ver2/": description_file("ver2", "scene"),
                          "/robots/ver2_description/": description_file("ver2", "scene")}
RETIRED_TRAINED_MODELS = ("/ver2-2/",)
CURRENT_VER2_FROM_RUN_DATE = "2026-11-02"
VER2_4_FROM_RUN_DATE = "2026-11-15"
CURRENT_POSE_KNEE_CRANK = -0.23648024059811287
PREVIOUS_VER2_BUNDLE_SHA256 = "61b6d3f93bc5cf9f4f9f78df432af598f56fe10854abe6dbf56a3dc4ee1ef0d2"
PREVIOUS_VER2_EXAMPLE_ROOT = "/home/polygon/humanoid_project/worktrees/desc-ver2-3-old"


def _description_text(saved_env):
    return saved_env.read_text().replace("robonex_description/", "robonex-description/")


def trained_on_previous_ver2(saved_env):
    text = _description_text(saved_env)
    if "robonex-description/ver2-3/" in text:
        return True
    if "robonex-description/robots/ver2_description/" in text:
        return False
    if "robonex-description/ver2/" in text:
        return saved_env.parent.parent.name[:10] < VER2_4_FROM_RUN_DATE
    return None


def check_description_bundle(saved_env, bundle_sha256, previous=None):
    if previous is None:
        previous = trained_on_previous_ver2(saved_env)
    if previous is True and bundle_sha256 != PREVIOUS_VER2_BUNDLE_SHA256:
        raise SystemExit(
            f"{saved_env}: the run was trained on the previous ver2 (Ver.2-3, 25.567 kg), but the description "
            f"checkout has bundle sha256 {bundle_sha256}, not {PREVIOUS_VER2_BUNDLE_SHA256}; pass --description-root "
            f"or ROBONEX_DESCRIPTION_ROOT pointing at a checkout of robonex-description 6c0409b "
            f"(e.g. {PREVIOUS_VER2_EXAMPLE_ROOT})"
        )
    if previous is False and bundle_sha256 == PREVIOUS_VER2_BUNDLE_SHA256:
        raise SystemExit(
            f"{saved_env}: the run was trained on the current ver2 (Ver.2-4), but the description checkout is the "
            "previous model (Ver.2-3, 25.567 kg); pass --description-root or ROBONEX_DESCRIPTION_ROOT pointing at "
            "the current robonex-description"
        )


def trained_description_model(saved_env):
    text = _description_text(saved_env)
    for marker in RETIRED_TRAINED_MODELS:
        if "robonex-description" + marker in text:
            raise SystemExit(f"{saved_env}: trained on the removed robonex-description{marker} model; it cannot be exported")
    if "robonex-description/ver2-3/" in text:
        return SCENE_BY_TRAINED_MODEL["/ver2-3/"]
    if "robonex-description/robots/ver2_description/" in text:
        return SCENE_BY_TRAINED_MODEL["/robots/ver2_description/"]
    if "robonex-description/ver2/" in text:
        run_date = saved_env.parent.parent.name[:10]
        if run_date < CURRENT_VER2_FROM_RUN_DATE:
            raise SystemExit(f"{saved_env}: run dated {run_date} was trained on the removed old ver2 model (ver2-1); it cannot be exported")
        return SCENE_BY_TRAINED_MODEL["/ver2/"]
    return None


def description_model_warning(requested, trained):
    if requested is None or trained is None or description_version(requested) == description_version(trained):
        return None
    return f"WARNING: --description-model {requested}, but the checkpoint was trained on {trained}"


def description_model_refusal(requested, robot, trained):
    if requested is None:
        return None
    if (description_version(requested) == "ver3") != (robot in VER3_MODELS):
        return f"--description-model {requested} is not a model of robot {robot}; a ver3 policy needs a ver3 scene and the reverse"
    if robot in VER3_MODELS and current_description_path(requested) != current_description_path(trained):
        return f"--description-model {requested}, but the checkpoint was trained on {trained}"
    return None

RECEIPT_VERSION = 1


DEFAULT_POLICY_HZ = 50.0


def policy_hz_from_saved_env(saved_env):
    """Policy rate from a run's saved `params/env.yaml`, or None if it cannot be read.

    `1 / (sim.dt * decimation)` is the rate the checkpoint was actually trained at, which is what
    the manifest should carry. Importing the task config instead would pull in `isaaclab.sim` and
    force a Kit launch on every export, so the YAML is read directly.
    """
    if saved_env is None or not saved_env.is_file():
        return None
    try:
        import yaml

        cfg = yaml.unsafe_load(saved_env.read_text())
        dt = float(cfg["sim"]["dt"])
        decimation = int(cfg["decimation"])
    except Exception:
        return None
    if dt <= 0 or decimation <= 0:
        return None
    return 1.0 / (dt * decimation)


def write_receipt(manifest_path, policy, checkpoint, training_root, contract):
    """Record what this manifest was actually built from, beside it.

    The manifest itself is reconstructed entirely from the *current* checkout, so exporting
    an old checkpoint stamps it with today's geometry and nothing downstream can tell. This
    sidecar does not change the schema-2 contract; it states the provenance the manifest
    cannot carry, including the case where the checkpoint was not supplied.
    """
    import json
    from datetime import datetime, timezone

    receipt = {
        "receipt_version": RECEIPT_VERSION,
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest_sha256": sha256_file(manifest_path),
        "policy_sha256": contract.policy_sha256,
        "training_commit": contract.training_commit,
        "training_source_sha256": contract.training_sha256,
        "robot_model": contract.robot_model,
    }
    if checkpoint is None:
        receipt["checkpoint"] = None
        receipt["provenance"] = (
            "UNVERIFIED: no --checkpoint given. Every geometry field in the manifest comes "
            "from the current checkout, not from the run that produced this policy."
        )
    else:
        checkpoint = checkpoint.expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        run_dir = checkpoint.parent
        saved_env = run_dir / "params" / "env.yaml"
        receipt["checkpoint"] = str(checkpoint)
        receipt["checkpoint_sha256"] = sha256_file(checkpoint)
        receipt["run_dir"] = str(run_dir)
        receipt["policy_hz_source"] = "checkpoint params/env.yaml"
        receipt["saved_env_yaml_sha256"] = (
            sha256_file(saved_env) if saved_env.is_file() else None
        )
        receipt["training_action_stage"] = saved_slew(saved_env) if saved_env.is_file() else None
        receipt["provenance"] = (
            "checkpoint recorded; the manifest's action normalisation and foot-roll clip were read "
            "from its saved params/env.yaml and matched to exactly one robonex_rl_lab robot model"
            if saved_env.is_file()
            else "checkpoint recorded, but the run saved no params/env.yaml to compare against"
        )
    path = manifest_path.with_name("export_receipt.json")
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if checkpoint is None:
        print("WARNING: no --checkpoint given; %s records this manifest as UNVERIFIED" % path)
    print(path)


def saved_robot_identity(saved_env):
    spec = importlib.util.spec_from_file_location(
        "_export_deploy_effects", Path(__file__).resolve().parent / "rsl_rl" / "deploy_effects.py")
    effects = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(effects)
    usd_path, _ = effects.saved_robot(saved_env.parent.parent / "model.pt")
    return effects.robot_identity(usd_path)


def saved_ver3_variant(saved_env):
    identity = saved_robot_identity(saved_env)
    if identity is None or identity[0] != "ver3":
        return None
    if identity[1] not in VER3_TASKS:
        raise SystemExit(f"{saved_env}: trained on ver3/{identity[1]}, which no export task covers ({', '.join(VER3_TASKS)})")
    return identity[1]


def check_ver3_joint_order(saved_env, variant, description_root):
    record_path = saved_env.with_name("joint_order.json")
    if record_path.is_file():
        import json

        record = json.loads(record_path.read_text(encoding="utf-8"))
        if tuple(record["action_joint_names"]) != VER3_POLICY_JOINT_ORDER:
            raise SystemExit(f"{record_path}: action joint order {record['action_joint_names']} differs from "
                             f"robonex_rl_lab VER3_POLICY_JOINT_ORDER {list(VER3_POLICY_JOINT_ORDER)}")
        if record.get("task") not in (None, VER3_TASKS[variant]):
            raise SystemExit(f"{record_path}: task {record['task']}, but the run's robot is ver3/{variant} "
                             f"({VER3_TASKS[variant]})")
        return str(record_path)
    import json

    constants = Path(description_root) / description_relative(description_root, description_file("ver3", "constants"))
    order = tuple(json.loads(constants.read_text(encoding="utf-8"))["policy_joint_order"])
    if order != VER3_POLICY_JOINT_ORDER:
        raise SystemExit(f"{constants}: policy_joint_order {list(order)} differs from robonex_rl_lab "
                         f"VER3_POLICY_JOINT_ORDER {list(VER3_POLICY_JOINT_ORDER)}")
    return f"{constants} policy_joint_order (the run saved no params/joint_order.json)"


def saved_action_normalization(saved_env, order=POLICY_JOINT_ORDER):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
    Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    action = yaml.load(saved_env.read_text(), Loader=Loader)["actions"]["joint_pos"]
    missing = [n for n in order if n not in action["offset"] or n not in action["scale"] or n not in action["clip"]]
    if missing:
        raise SystemExit(f"{saved_env}: action normalisation lacks {missing}")
    return ({n: float(action["offset"][n]) for n in order},
            {n: float(action["scale"][n]) for n in order},
            {n: tuple(float(v) for v in action["clip"][n]) for n in order})


def saved_action_block(saved_env):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
    Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    return yaml.load(saved_env.read_text(), Loader=Loader)["actions"]["joint_pos"]


def saved_extra_action_terms(saved_env):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
    Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    actions = (yaml.load(saved_env.read_text(), Loader=Loader) or {}).get("actions") or {}
    return {name: list((term or {}).get("joint_names") or []) for name, term in actions.items()
            if name != "joint_pos" and term is not None}


def extra_action_refusal(saved_env, extra):
    unknown = {name: joints for name, joints in extra.items() if name not in SCHEMA5_EXTRA_TERMS}
    if not unknown:
        return None
    terms = ", ".join(f"{name} ({len(joints)} joints)" for name, joints in unknown.items())
    return (f"{saved_env}: this policy has action terms the schema-5 manifest does not define: {terms}; "
            f"only {', '.join(SCHEMA5_EXTRA_TERMS)} is exported next to the leg term, so no deploy manifest is written")


def saved_roll(action):
    limit = float(action.get("foot_roll_limit") or 0.0)
    if limit <= 0.0:
        return (0.0, (), ())
    return (limit,
            tuple(float(v) for v in action.get("foot_roll_coeffs", ())),
            tuple((str(p[0]), str(p[1]), float(p[2])) for p in action.get("foot_roll_pairs", ())))


def saved_action_pose(saved_env):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    return str((yaml.load(saved_env.read_text(), Loader=Loader) or {}).get("action_pose") or "home")


SAVED_POLICY_TERM_NAMES = {"actions": "last_action"}
OBSERVATION_GROUP_FIELDS = ("concatenate_terms", "concatenate_dim", "enable_corruption", "history_length", "flatten_history_dim")


def saved_policy_history(saved_env):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
    Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    cfg = yaml.load(saved_env.read_text(), Loader=Loader) or {}
    policy = (cfg.get("observations") or {}).get("policy")
    if not isinstance(policy, dict):
        raise SystemExit(f"{saved_env}: no observations.policy group; the history length cannot be read from the run")
    terms = [(name, value) for name, value in policy.items() if name not in OBSERVATION_GROUP_FIELDS and value is not None]
    names = tuple(SAVED_POLICY_TERM_NAMES.get(name, name) for name, _ in terms)
    wanted = tuple(name for name, _ in OBSERVATION_TERM_SIZES)
    if names != wanted:
        raise SystemExit(f"{saved_env}: policy observation terms {list(names)}, but robonex_rl_lab assembles {list(wanted)}")
    group = policy.get("history_length")
    histories = set()
    for name, term in terms:
        history = group if group is not None else (term or {}).get("history_length", 0)
        flatten = policy.get("flatten_history_dim", True) if group is not None else (term or {}).get("flatten_history_dim", True)
        history = int(history or 0)
        if history < 0:
            raise SystemExit(f"{saved_env}: policy term {name} has history_length {history}")
        if history > 0 and not flatten:
            raise SystemExit(f"{saved_env}: policy term {name} keeps an unflattened history; the deploy layout needs a flat vector")
        histories.add(max(history, 1))
    if len(histories) != 1:
        raise SystemExit(f"{saved_env}: policy terms use different history lengths {sorted(histories)}; deploy needs one")
    return histories.pop()


def onnx_input_width(policy):
    try:
        import onnx
    except ImportError:
        onnx = None
    if onnx is not None:
        model = onnx.load(str(policy), load_external_data=False)
        initializers = {item.name for item in model.graph.initializer}
        inputs = [item for item in model.graph.input if item.name not in initializers]
        if len(inputs) != 1:
            raise SystemExit(f"{policy}: expected one ONNX input, found {len(inputs)}")
        dims = inputs[0].type.tensor_type.shape.dim
        return int(dims[-1].dim_value) if dims and dims[-1].HasField("dim_value") else None
    try:
        import onnxruntime
    except ImportError:
        raise SystemExit(f"{policy}: neither onnx nor onnxruntime is installed; the ONNX input width cannot be checked")
    inputs = onnxruntime.InferenceSession(str(policy), providers=["CPUExecutionProvider"]).get_inputs()
    if len(inputs) != 1:
        raise SystemExit(f"{policy}: expected one ONNX input, found {len(inputs)}")
    width = inputs[0].shape[-1] if inputs[0].shape else None
    return width if isinstance(width, int) else None


def check_onnx_width(policy, observation_size):
    width = onnx_input_width(policy)
    if width != observation_size:
        raise SystemExit(
            f"{policy}: ONNX input width {width}, but the run's policy observation is {observation_size} "
            f"({OBSERVATION_FRAME_SIZE} x history); export the ONNX from this run's checkpoint"
        )


def infer_robot_model(saved_env, offsets, scales, clips, tolerance=1.0e-9, models=None):
    models = ROBOT_MODELS if models is None else models
    roll = saved_roll(saved_action_block(saved_env))
    matches = []
    for name, pose in [(n, p) for n in models for p in ("home", *sorted(ACTION_POSES))]:
        profile = models[name]
        want_offsets, want_scales, want_clips = action_normalization(0.01, model=name, pose=pose)
        same_actions = all(
            abs(offsets[j] - want_offsets[j]) <= tolerance
            and abs(scales[j] - want_scales[j]) <= tolerance
            and all(abs(a - b) <= tolerance for a, b in zip(clips[j], want_clips[j]))
            for j in profile.policy_joint_order
        )
        want_roll = (0.0, (), ()) if profile.foot_roll is None else (
            profile.foot_roll.limit, tuple(profile.foot_roll.coeffs), tuple(tuple(p) for p in profile.foot_roll.pairs))
        if same_actions and roll == want_roll:
            matches.append((name, pose))
    if len(matches) != 1:
        raise SystemExit(
            f"{saved_env}: the saved action normalisation and foot-roll clip match {len(matches)} robonex_rl_lab robot "
            f"models ({', '.join(sorted(models))}); exactly one must match. This checkpoint cannot be deployed "
            "under the current contract."
        )
    return matches[0]


SDK_DISTRIBUTION = "robonex-sdk-python"
GAIN_RANDOMIZATION_FUNC = "randomize_actuator_gains"


def sdk_identity():
    import robonex_sdk_py

    distribution = importlib.metadata.distribution(SDK_DISTRIBUTION)
    version = distribution.version
    if version != robonex_sdk_py.__version__:
        raise SystemExit(f"{SDK_DISTRIBUTION} metadata says {version}, but robonex_sdk_py.__version__ is "
                         f"{robonex_sdk_py.__version__} ({robonex_sdk_py.__file__})")
    text = distribution.read_text("direct_url.json")
    data = json.loads(text) if text else {}
    commit = str((data.get("vcs_info") or {}).get("commit_id") or "unknown")
    installed = Path(distribution.locate_file("robonex_sdk_py/__init__.py")).resolve()
    if commit != "unknown" and installed != Path(robonex_sdk_py.__file__).resolve():
        print(f"WARNING: robonex_sdk_py is imported from {robonex_sdk_py.__file__}, not from the installed "
              f"{SDK_DISTRIBUTION} {version}; sdk_commit recorded as unknown")
        commit = "unknown"
    if commit == "unknown":
        print(f"WARNING: {SDK_DISTRIBUTION} {version} has no recorded git commit (editable or local install); "
              "sdk_commit is 'unknown'")
    return version, commit


def _saved_gain(value, name, field, saved_env, group):
    if isinstance(value, dict):
        if name in value:
            return float(value[name])
        matches = [gain for pattern, gain in value.items() if re.fullmatch(str(pattern), name)]
        if len(matches) != 1:
            raise SystemExit(f"{saved_env}: actuator {group} {field} names {name} {len(matches)} times; expected once")
        value = matches[0]
    if value is None:
        raise SystemExit(f"{saved_env}: actuator {group} leaves {field} of {name} to the USD; the trained gain is unknown")
    return float(value)


def saved_control_gains(saved_env, order):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
    Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    cfg = yaml.load(saved_env.read_text(), Loader=Loader) or {}
    actuators = ((cfg.get("scene") or {}).get("robot") or {}).get("actuators")
    if not isinstance(actuators, dict) or not actuators:
        raise SystemExit(f"{saved_env}: no scene.robot.actuators; the gains the policy was trained with cannot be read")
    kp, kd = [], []
    for name in order:
        groups = [(group, term) for group, term in actuators.items() if isinstance(term, dict) and any(
            re.fullmatch(str(expr), name) for expr in (term.get("joint_names_expr") or ()))]
        if len(groups) != 1:
            raise SystemExit(f"{saved_env}: joint {name} is driven by {len(groups)} actuator groups; expected one")
        group, term = groups[0]
        kp.append(_saved_gain(term.get("stiffness"), name, "stiffness", saved_env, group))
        kd.append(_saved_gain(term.get("damping"), name, "damping", saved_env, group))
    if not all(math.isfinite(value) for value in (*kp, *kd)):
        raise SystemExit(f"{saved_env}: a saved gain is not finite")
    for event, term in ((cfg.get("events") or {}).items()):
        if not isinstance(term, dict) or not str(term.get("func") or "").endswith(GAIN_RANDOMIZATION_FUNC):
            continue
        params = term.get("params") or {}
        identity = {"scale": (1.0, 1.0), "add": (0.0, 0.0)}.get(params.get("operation", "abs"))
        for field in ("stiffness_distribution_params", "damping_distribution_params"):
            spread = params.get(field)
            if spread is not None and tuple(float(v) for v in spread) != identity:
                print(f"WARNING: {saved_env}: event {event} randomizes {field} {list(spread)} "
                      f"({params.get('operation')}); kp/kd record the nominal gains")
    return tuple(kp), tuple(kd)


def saved_slew(saved_env):
    action = saved_action_block(saved_env)
    return {
        "slew_enabled": action.get("slew_enabled"),
        "max_speed": action.get("max_speed"),
        "max_accel": action.get("max_accel"),
        "class_type": action.get("class_type"),
    }


SCHEMA5 = 5
SCHEMA5_EXTRA_TERMS = ("arm_pos",)
SCHEMA5_FIXED_OBSERVATIONS = {"imu_ang_vel": 3, "projected_gravity": 3, "velocity_commands": 3, "gait_phase": 2}
SCHEMA5_JOINT_OBSERVATIONS = {
    "joint_pos_rel": "joint_pos",
    "joint_vel_rel": "joint_pos",
    "arm_joint_pos_rel": "arm_pos",
    "arm_joint_vel_rel": "arm_pos",
}
SCHEMA5_ACTION_OBSERVATION = "last_action"
SCHEMA5_JOINT_FIELDS = {"joint_pos_rel": "pos", "joint_vel_rel": "vel", "arm_joint_pos_rel": "pos", "arm_joint_vel_rel": "vel"}
SCHEMA5_GAIT_PERIOD_S = 0.8
SCHEMA5_NECK_EVENT_FUNC = "randomize_neck_target"


def saved_cfg(saved_env):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))
    Loader.add_multi_constructor("", lambda loader, suffix, node: None)
    return yaml.load(saved_env.read_text(), Loader=Loader) or {}


def saved_term_order(saved_env, name, term):
    names = [str(joint) for joint in (term.get("joint_names") or ())]
    if not names or len(set(names)) != len(names):
        raise SystemExit(f"{saved_env}: action term {name} has no joint_names or repeats one")
    if not term.get("preserve_order"):
        raise SystemExit(f"{saved_env}: action term {name} does not preserve its joint order, so the saved "
                         "joint_names are not the policy output order")
    if term.get("use_default_offset"):
        raise SystemExit(f"{saved_env}: action term {name} uses the asset default as offset; the manifest needs "
                         "the explicit offsets")
    if any(not isinstance(term.get(field), dict) for field in ("offset", "scale", "clip")):
        raise SystemExit(f"{saved_env}: action term {name} needs per-joint offset, scale and clip")
    missing = [n for n in names if any(n not in term[field] for field in ("offset", "scale", "clip"))]
    if missing:
        raise SystemExit(f"{saved_env}: action term {name} lacks offset, scale or clip of {missing}")
    if float(term.get("foot_roll_limit") or 0.0) != 0.0 or term.get("foot_roll_pairs"):
        raise SystemExit(f"{saved_env}: action term {name} carries a foot-roll clip; only the leg term may")
    if term.get("actuation_delay_substeps") is not None:
        raise SystemExit(f"{saved_env}: action term {name} has an actuation delay; the manifest cannot carry it")
    if float(term.get("lowpass_hz") or 0.0) != 0.0:
        raise SystemExit(f"{saved_env}: action term {name} has a target low-pass; the manifest cannot carry it")
    return tuple(names)


def saved_slew_block(saved_env, name, term):
    enabled = term.get("slew_enabled")
    if not isinstance(enabled, bool):
        raise SystemExit(f"{saved_env}: action term {name} does not say whether the slew limiter is on")
    speed, accel = float(term.get("max_speed") or 0.0), float(term.get("max_accel") or 0.0)
    if enabled and (speed <= 0.0 or accel <= 0.0):
        raise SystemExit(f"{saved_env}: action term {name} has the slew limiter on without positive limits")
    return {"enabled": enabled, "max_speed": speed, "max_accel": accel}


def saved_default_joint_pos(saved_env, cfg, names):
    defaults = (((cfg.get("scene") or {}).get("robot") or {}).get("init_state") or {}).get("joint_pos") or {}
    missing = [name for name in names if name not in defaults]
    if missing:
        raise SystemExit(f"{saved_env}: scene.robot.init_state.joint_pos lacks {missing}; the default the "
                         "relative joint observations subtract is unknown")
    return [float(defaults[name]) for name in names]


def saved_held_joints(saved_env, cfg, profile, driven):
    robot = (cfg.get("scene") or {}).get("robot") or {}
    actuators = robot.get("actuators") or {}
    patterns = [str(expr) for term in actuators.values() if isinstance(term, dict)
                for expr in (term.get("joint_names_expr") or ())]
    defaults = (robot.get("init_state") or {}).get("joint_pos") or {}
    held = [name for name in defaults
            if name not in driven and any(re.fullmatch(pattern, name) for pattern in patterns)]
    held.sort(key=profile.motor_id_for)
    moved = [name for name in held if float(defaults[name]) != 0.0]
    if moved:
        raise SystemExit(f"{saved_env}: held joints {moved} have a non-zero default; a joint without an action term "
                         "is driven to 0 in training, so the held target is ambiguous")
    for event, term in (cfg.get("events") or {}).items():
        if not isinstance(term, dict) or not str(term.get("func") or "").endswith(SCHEMA5_NECK_EVENT_FUNC):
            continue
        scale = (term.get("params") or {}).get("range_scale")
        if scale is None or float(scale) != 0.0:
            raise SystemExit(f"{saved_env}: event {event} moves the held joints in training (range_scale {scale}); "
                             "the manifest can only hold them at a fixed target")
    kp, kd = saved_control_gains(saved_env, held) if held else ((), ())
    return {
        "joint_order": held,
        "motor_ids": [int(profile.motor_id_for(name)) for name in held],
        "targets": [float(defaults[name]) for name in held],
        "kp": list(kp),
        "kd": list(kd),
    }


def saved_observation_terms(saved_env, cfg, terms):
    policy = (cfg.get("observations") or {}).get("policy")
    if not isinstance(policy, dict):
        raise SystemExit(f"{saved_env}: no observations.policy group")
    history = policy.get("history_length")
    if history is None or int(history) < 1 or not policy.get("flatten_history_dim", True):
        raise SystemExit(f"{saved_env}: the policy group needs one flattened history_length >= 1, found {history}")
    if not policy.get("concatenate_terms", True):
        raise SystemExit(f"{saved_env}: the policy group does not concatenate its terms")
    history = int(history)
    orders = {term["name"]: tuple(term["joint_order"]) for term in terms}
    action_size = sum(len(order) for order in orders.values())
    sizes = []
    for saved_name, value in policy.items():
        if saved_name in OBSERVATION_GROUP_FIELDS or value is None:
            continue
        name = SAVED_POLICY_TERM_NAMES.get(saved_name, saved_name)
        if not isinstance(value, dict):
            raise SystemExit(f"{saved_env}: policy term {saved_name} is not a term config")
        if value.get("scale") is not None or value.get("clip") is not None or value.get("modifiers"):
            raise SystemExit(f"{saved_env}: policy term {saved_name} has a scale, clip or modifier; deploy applies none")
        if name == "gait_phase" and float((value.get("params") or {}).get("period") or 0.0) != SCHEMA5_GAIT_PERIOD_S:
            raise SystemExit(f"{saved_env}: gait_phase period {(value.get('params') or {}).get('period')}, but deploy "
                             f"runs the gait clock at {SCHEMA5_GAIT_PERIOD_S} s")
        if name in SCHEMA5_FIXED_OBSERVATIONS:
            size = SCHEMA5_FIXED_OBSERVATIONS[name]
        elif name == SCHEMA5_ACTION_OBSERVATION:
            size = action_size
        elif name in SCHEMA5_JOINT_OBSERVATIONS:
            owner = SCHEMA5_JOINT_OBSERVATIONS[name]
            if owner not in orders:
                raise SystemExit(f"{saved_env}: policy term {saved_name} reads action term {owner}, which the run lacks")
            if (value.get("params") or {}).get("field") != SCHEMA5_JOINT_FIELDS[name]:
                raise SystemExit(f"{saved_env}: policy term {saved_name} reads field "
                                 f"{(value.get('params') or {}).get('field')!r}, not {SCHEMA5_JOINT_FIELDS[name]!r}")
            asset = ((value.get("params") or {}).get("asset_cfg") or {})
            joints = tuple(str(joint) for joint in (asset.get("joint_names") or ()))
            ordered = bool(asset.get("preserve_order"))
            if (joints != orders[owner]) if ordered else (set(joints) != set(orders[owner]) or len(joints) != len(orders[owner])):
                raise SystemExit(f"{saved_env}: policy term {saved_name} reads joints {list(joints)}, but action "
                                 f"term {owner} drives {list(orders[owner])}")
            if not ordered and owner != "joint_pos":
                raise SystemExit(f"{saved_env}: policy term {saved_name} does not preserve its joint order")
            size = len(joints)
        else:
            raise SystemExit(f"{saved_env}: policy observation term {saved_name} is not one the schema-5 manifest defines")
        if int(value.get("history_length") or 0) not in (0, history):
            raise SystemExit(f"{saved_env}: policy term {saved_name} overrides the group history length")
        sizes.append((name, size))
    names = [name for name, _ in sizes]
    if len(set(names)) != len(names) or SCHEMA5_ACTION_OBSERVATION not in names:
        raise SystemExit(f"{saved_env}: policy observation terms {names} repeat a term or lack {SCHEMA5_ACTION_OBSERVATION}")
    return [f"{name}:{size}x{history}" for name, size in sizes], sum(size for _, size in sizes) * history, history


def check_with_deploy_reader(manifest):
    reader_root = Path(__file__).resolve().parents[1] / "deploy" / "sim2real"
    if not (reader_root / "robot_defs" / "contract.py").is_file():
        raise SystemExit(f"{reader_root}/robot_defs/contract.py is missing; the schema-5 manifest cannot be checked")
    sys.path.insert(0, str(reader_root))
    try:
        from robot_defs.contract import contract_from_dict

        return contract_from_dict(json.loads(json.dumps(manifest)))
    except ValueError as error:
        raise SystemExit(f"robonex_rl_lab/deploy refuses this manifest: {error}")
    finally:
        sys.path.remove(str(reader_root))


def export_schema5(args, policy, output, saved_env, description_root, training_root, policy_hz):
    from types import SimpleNamespace

    if not args.checkpoint.expanduser().resolve().is_file():
        raise SystemExit(f"{args.checkpoint} is not a file")
    if policy_hz_from_saved_env(saved_env) is None:
        raise SystemExit(f"{saved_env}: sim.dt and decimation cannot be read; the policy rate is unknown")
    cfg = saved_cfg(saved_env)
    variant = saved_ver3_variant(saved_env)
    if variant is None:
        raise SystemExit(f"{saved_env}: an arms policy must be trained on a ver3 model")
    record_path = saved_env.with_name("joint_order.json")
    if not record_path.is_file():
        raise SystemExit(f"{record_path} is missing; the resolved leg action order of this run is unknown")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if tuple(record["action_joint_names"]) != VER3_POLICY_JOINT_ORDER:
        raise SystemExit(f"{record_path}: action joint order {record['action_joint_names']} differs from "
                         f"robonex_rl_lab VER3_POLICY_JOINT_ORDER {list(VER3_POLICY_JOINT_ORDER)}")
    task = str(record.get("task") or "")
    if not task or (args.task is not None and args.task != task):
        raise SystemExit(f"{record_path}: the run's task is {task!r}, --task {args.task!r}")
    actions = cfg.get("actions") or {}
    if any(term is None for term in actions.values()) or list(actions)[:1] != ["joint_pos"]:
        raise SystemExit(f"{saved_env}: the leg term joint_pos must be the first action term and no term may be "
                         f"empty, found {list(actions)}")
    leg = actions["joint_pos"]
    if leg.get("use_default_offset") or leg.get("actuation_delay_substeps") is not None:
        raise SystemExit(f"{saved_env}: the leg term uses the asset default as offset or an actuation delay; "
                         "the manifest cannot carry either")
    if set(leg.get("joint_names") or ()) != set(VER3_POLICY_JOINT_ORDER) or leg.get("preserve_order"):
        raise SystemExit(f"{saved_env}: leg action joints {leg.get('joint_names')} are not the ver3 policy joints in "
                         "articulation order")
    offsets, scales, clips = saved_action_normalization(saved_env, VER3_POLICY_JOINT_ORDER)
    inferred, pose = infer_robot_model(saved_env, offsets, scales, clips, models=VER3_MODELS)
    if pose != "home" or saved_action_pose(saved_env) != pose:
        raise SystemExit(f"{saved_env}: leg action pose {pose!r} (saved {saved_action_pose(saved_env)!r}); only home is exported")
    if args.robot_model is not None and args.robot_model != inferred:
        raise SystemExit(f"--robot-model {args.robot_model}, but the checkpoint was trained as {inferred}")
    profile = robot_model(inferred)
    print(f"robot model: {inferred}, task {task} (from {record_path})")

    trained = VER3_DESCRIPTION_MODELS[variant]
    refusal = description_model_refusal(args.description_model, inferred, trained)
    if refusal is not None:
        raise SystemExit(refusal)
    description_model = description_relative(description_root, args.description_model or trained)
    description_sha256 = mujoco_bundle_sha256(description_root, description_model)

    leg_order = tuple(profile.policy_joint_order)
    leg_kp, leg_kd = saved_control_gains(saved_env, leg_order)
    roll = profile.foot_roll
    terms = [{
        "name": "joint_pos",
        "joint_order": list(leg_order),
        "motor_ids": [int(v) for v in policy_motor_ids(inferred, leg_order)],
        "default_joint_pos": saved_default_joint_pos(saved_env, cfg, leg_order),
        "offsets": [offsets[name] for name in leg_order],
        "scales": [scales[name] for name in leg_order],
        "clips": [list(clips[name]) for name in leg_order],
        "kp": list(leg_kp),
        "kd": list(leg_kd),
        "slew": saved_slew_block(saved_env, "joint_pos", leg),
        "foot_roll": True,
    }]
    for name, term in actions.items():
        if name == "joint_pos" or term is None:
            continue
        order = saved_term_order(saved_env, name, term)
        kp, kd = saved_control_gains(saved_env, order)
        terms.append({
            "name": name,
            "joint_order": list(order),
            "motor_ids": [int(profile.motor_id_for(joint)) for joint in order],
            "default_joint_pos": saved_default_joint_pos(saved_env, cfg, order),
            "offsets": [float(term["offset"][joint]) for joint in order],
            "scales": [float(term["scale"][joint]) for joint in order],
            "clips": [[float(v) for v in term["clip"][joint]] for joint in order],
            "kp": list(kp),
            "kd": list(kd),
            "slew": saved_slew_block(saved_env, name, term),
            "foot_roll": False,
        })
    recorded = [(str(term.get("name")), [str(joint) for joint in term.get("joint_names") or ()])
                for term in record.get("action_terms") or ()]
    if recorded != [(term["name"], term["joint_order"]) for term in terms]:
        raise SystemExit(f"{record_path}: the run recorded action terms {recorded}, but the saved env gives "
                         f"{[(term['name'], term['joint_order']) for term in terms]}")
    if list(record.get("policy_action_joint_names") or ()) != [joint for term in terms for joint in term["joint_order"]]:
        raise SystemExit(f"{record_path}: policy_action_joint_names differs from the action terms' joints in order")
    agent_path = saved_env.with_name("agent.yaml")
    clip_actions = saved_cfg(agent_path).get("clip_actions") if agent_path.is_file() else None
    if clip_actions is None or float(clip_actions) != float(RUNNER_ACTION_CLIP):
        raise SystemExit(f"{agent_path}: clip_actions {clip_actions}, but robonex_rl_lab RUNNER_ACTION_CLIP is "
                         f"{RUNNER_ACTION_CLIP}")
    driven = {joint for term in terms for joint in term["joint_order"]}
    observation_terms, observation_size, history_length = saved_observation_terms(saved_env, cfg, terms)
    width = onnx_input_width(policy)
    if width != observation_size:
        raise SystemExit(f"{policy}: ONNX input width {width}, but the run's policy observation is {observation_size}; "
                         "export the ONNX from this run's checkpoint")
    print(f"observation history: {history_length} (from {saved_env}), observation_size {observation_size}")
    sdk_version, sdk_commit = sdk_identity()
    print(f"robonex-sdk-python {sdk_version} ({sdk_commit}); kp/kd from {saved_env} scene.robot.actuators")
    manifest = {
        "schema_version": SCHEMA5,
        "task": task,
        "policy_file": os.path.relpath(policy, output.parent),
        "policy_sha256": sha256_file(policy),
        "description_sha256": description_sha256,
        "training_sha256": python_source_sha256(training_root, ("source", "scripts")),
        "description_model": description_model,
        "description_commit": git_commit(description_root),
        "training_commit": git_commit(training_root),
        "robot_model": inferred,
        "sdk_version": sdk_version,
        "sdk_commit": sdk_commit,
        "policy_hz": float(policy_hz),
        "observation_terms": observation_terms,
        "observation_size": int(observation_size),
        "action_terms": terms,
        "action_size": sum(len(term["joint_order"]) for term in terms),
        "held_joints": saved_held_joints(saved_env, cfg, profile, driven),
        "runner_action_clip": float(RUNNER_ACTION_CLIP),
        "foot_roll_limit": float(roll.limit),
        "foot_roll_coeffs": [float(v) for v in roll.coeffs],
        "foot_roll_pairs": [[str(pair[0]), str(pair[1]), float(pair[2])] for pair in roll.pairs],
    }
    check_with_deploy_reader(manifest)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_receipt(output, policy, args.checkpoint, training_root, SimpleNamespace(
        policy_sha256=manifest["policy_sha256"], training_commit=manifest["training_commit"],
        training_sha256=manifest["training_sha256"], robot_model=inferred))
    print(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--description-root", type=Path)
    parser.add_argument("--description-model", default=None, help="Default: the robot model's MuJoCo scene")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="The .pt this ONNX was exported from. Recorded in the sidecar receipt so the "
             "manifest can be traced back to a training artifact; without it the receipt "
             "says so explicitly",
    )
    parser.add_argument(
        "--actions-from-checkpoint",
        action="store_true",
        help="Take action offsets/scales/clips and the task id from the checkpoint's params/env.yaml "
             "instead of the robonex_rl_lab robot definition (needed for the Ver.2 tasks, whose limits and default pose differ)",
    )
    parser.add_argument("--task", default=None, help="Default: the robot model's training task")
    parser.add_argument("--robot-model", default=None, choices=ROBOT_MODEL_CHOICES,
                        help="Robot profile in the robonex_rl_lab robot definition. It is inferred from the checkpoint's saved "
                             "params/env.yaml and this must agree")
    args = parser.parse_args()

    policy = args.policy.expanduser().resolve()
    if not policy.is_file():
        raise FileNotFoundError(policy)
    output = args.output.expanduser().resolve() if args.output else policy.with_name("policy_manifest.json")
    description_root = resolve_repo(
        DESCRIPTION_REPO_NAMES,
        env_var="ROBONEX_DESCRIPTION_ROOT",
        explicit=args.description_root,
        anchors=(__file__,),
    )
    training_root = Path(__file__).resolve().parents[1]

    # Prefer the rate the checkpoint was trained at over a literal. policy_hz drives the deploy
    # control period and the gait clock, so a stale value changes what the robot does with no
    # shape mismatch to catch it.
    policy_hz = DEFAULT_POLICY_HZ
    if args.checkpoint is not None:
        derived = policy_hz_from_saved_env(
            args.checkpoint.expanduser().resolve().parent / "params" / "env.yaml"
        )
        if derived is not None:
            policy_hz = derived
        else:
            print("WARNING: could not read sim.dt/decimation from the checkpoint's params/env.yaml; "
                  f"falling back to {DEFAULT_POLICY_HZ} Hz")

    saved_env = args.checkpoint.expanduser().resolve().parent / "params" / "env.yaml"
    if not saved_env.is_file():
        raise SystemExit(f"{saved_env} is missing; the export cannot be checked against the run")
    extra = saved_extra_action_terms(saved_env)
    refusal = extra_action_refusal(saved_env, extra)
    if refusal is not None:
        raise SystemExit(refusal)
    if extra:
        export_schema5(args, policy, output, saved_env, description_root, training_root, policy_hz)
        return
    ver3_variant = saved_ver3_variant(saved_env)
    if ver3_variant is None:
        offsets, scales, clips = saved_action_normalization(saved_env)
        inferred, pose = infer_robot_model(saved_env, offsets, scales, clips)
    else:
        print(f"ver3 policy joint order: {check_ver3_joint_order(saved_env, ver3_variant, description_root)}")
        names = saved_action_block(saved_env).get("joint_names")
        if names is None or set(names) != set(VER3_POLICY_JOINT_ORDER):
            raise SystemExit(f"{saved_env}: action joints {names} are not the ver3 policy joints {list(VER3_POLICY_JOINT_ORDER)}")
        offsets, scales, clips = saved_action_normalization(saved_env, VER3_POLICY_JOINT_ORDER)
        inferred, pose = infer_robot_model(saved_env, offsets, scales, clips, models=VER3_MODELS)
    if saved_action_pose(saved_env) != pose:
        raise SystemExit(f"{saved_env}: action_pose {saved_action_pose(saved_env)!r}, but its offsets match pose {pose!r}")
    if args.robot_model is not None and args.robot_model != inferred:
        raise SystemExit(f"--robot-model {args.robot_model}, but the checkpoint was trained as {inferred}")
    args.robot_model = inferred
    print(f"robot model: {inferred}, action pose: {pose} (inferred from {saved_env})")
    trained = trained_description_model(saved_env) if ver3_variant is None else VER3_DESCRIPTION_MODELS[ver3_variant]
    if trained is None and args.description_model is None:
        raise SystemExit(f"{saved_env} names no known robonex-description model; pass --description-model explicitly")
    refusal = description_model_refusal(args.description_model, args.robot_model, trained)
    if refusal is not None:
        raise SystemExit(refusal)
    warning = description_model_warning(args.description_model, trained)
    if warning is not None:
        print(warning, file=sys.stderr)
    if args.description_model is None and trained is not None:
        args.description_model = trained
        print(f"description model: {trained} (the model the checkpoint was trained on)")
    args.description_model = args.description_model or DESCRIPTION_MODELS[args.robot_model]
    args.description_model = description_relative(description_root, args.description_model)
    description_sha256 = mujoco_bundle_sha256(description_root, args.description_model)
    if trained is not None and current_description_path(args.description_model) == current_description_path(trained) \
            and ver3_variant is None:
        new_pose = abs(DEFAULT_JOINT_POS["l_knee_pitch_joint"] - CURRENT_POSE_KNEE_CRANK) < 1e-12
        check_description_bundle(saved_env, description_sha256, previous=False if new_pose else None)
    if pose != "home":
        raise SystemExit(f"{saved_env}: action pose {pose!r} has no training task; only home is exported")
    pose_task = VER3_TASKS[ver3_variant] if ver3_variant is not None else TASKS[args.robot_model]
    if args.task is not None and args.task != pose_task and (
            ver3_variant is not None or args.task in VER3_TASKS.values()):
        raise SystemExit(f"--task {args.task}, but the checkpoint was trained with action pose {pose!r} ({pose_task})")
    args.task = args.task or pose_task
    history_length = saved_policy_history(saved_env)
    observation_size = OBSERVATION_FRAME_SIZE * history_length
    check_onnx_width(policy, observation_size)
    print(f"observation history: {history_length} (from {saved_env}), observation_size {observation_size}")

    profile = robot_model(args.robot_model)
    joint_order = profile.policy_joint_order
    kp, kd = saved_control_gains(saved_env, joint_order)
    sdk_version, sdk_commit = sdk_identity()
    print(f"robonex-sdk-python {sdk_version} ({sdk_commit}); kp/kd from {saved_env} scene.robot.actuators")
    roll = profile.foot_roll
    roll_fields = dict(
        robot_model=args.robot_model,
        foot_roll_limit=roll.limit,
        foot_roll_coeffs=tuple(roll.coeffs),
        foot_roll_pairs=tuple(tuple(pair) for pair in roll.pairs),
        action_pose=pose,
    )
    contract = PolicyContract(
        schema_version=CURRENT_SCHEMA,
        task=args.task,
        policy_file=os.path.relpath(policy, output.parent),
        policy_sha256=sha256_file(policy),
        description_sha256=description_sha256,
        training_sha256=python_source_sha256(training_root, ("source", "scripts")),
        description_model=args.description_model,
        joint_order=joint_order,
        observation_terms=tuple(
            f"{name}:{size}x{history_length}" for name, size in OBSERVATION_TERM_SIZES
        ),
        action_offsets=tuple(offsets[name] for name in joint_order),
        action_scales=tuple(scales[name] for name in joint_order),
        target_clips=tuple(clips[name] for name in joint_order),
        runner_action_clip=RUNNER_ACTION_CLIP,
        observation_size=observation_size,
        action_size=ACTION_SIZE,
        policy_hz=policy_hz,
        description_commit=git_commit(description_root),
        training_commit=git_commit(training_root),
        sdk_version=sdk_version,
        sdk_commit=sdk_commit,
        motor_ids=policy_motor_ids(args.robot_model, joint_order),
        kp=kp,
        kd=kd,
        **roll_fields,
    )
    contract.validate()
    contract.save(output)
    write_receipt(output, policy, args.checkpoint, training_root, contract)
    print(output)


if __name__ == "__main__":
    main()
