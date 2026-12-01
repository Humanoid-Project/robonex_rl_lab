import json

POSES = ("home", "lean25")
MODELS = ("ver3", "ver2_edu")


def _model(robot_model, action_normalization, control_gains, action_pose, name):
    model = robot_model(name)
    return {
        "names_by_id": {str(k): v for k, v in sorted(model.names_by_id.items())},
        "policy_joint_order": list(model.policy_joint_order),
        "passive_joints": list(model.passive_joints),
        "motor_ids": list(model.motor_ids),
        "joint_limits_by_id": {str(k): list(v) for k, v in sorted(model.joint_limits_by_id().items())},
        "stop_limits_by_id": {str(k): list(v) for k, v in sorted(model.stop_limits_by_id().items())},
        "default_joint_pos": dict(sorted(model.default_joint_pos.items())),
        "hold_joint_pos": dict(sorted(model.hold_joint_pos.items())),
        "foot_roll": [model.foot_roll.limit, list(model.foot_roll.coeffs), [list(p) for p in model.foot_roll.pairs]],
        "action_pose": {pose: dict(sorted(action_pose(name, pose).items())) for pose in POSES},
        "action_normalization": {
            pose: [
                {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in sorted(part.items())}
                for part in action_normalization(model=name, pose=pose)
            ]
            for pose in POSES
        },
        "control_gains": {k: list(v) for k, v in sorted(control_gains(name).items())},
    }


def build(robot_model, action_normalization, control_gains, action_pose, limits_by_id, models_by_id, rated_torque,
          motor_specs, imu_constants):
    snapshot = {
        "models": {name: _model(robot_model, action_normalization, control_gains, action_pose, name) for name in MODELS},
        "motor_limits_by_id": {str(k): list(v) for k, v in sorted(limits_by_id.items())},
        "motor_models_by_id": {str(k): v for k, v in sorted(models_by_id.items())},
        "rated_torque": dict(sorted(rated_torque.items())),
        "motor_specs": {k: [getattr(v, f) for f in sorted(vars(v)) if isinstance(getattr(v, f), (int, float))]
                        for k, v in sorted(motor_specs.items())},
        "imu": dict(sorted(imu_constants.items())),
    }
    return json.loads(json.dumps(snapshot))
