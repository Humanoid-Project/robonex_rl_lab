try:
    import numpy as np
except ImportError:  # pragma: no cover
    raise ImportError("numpy is required; install numpy")

from robonex_sdk_py.safety.foot_roll import clip_foot_roll

from .contract import parse_observation_terms

OBSERVATION_TERM_SIZES = (
    ("joint_pos_rel", 12),
    ("joint_vel_rel", 12),
    ("imu_ang_vel", 3),
    ("projected_gravity", 3),
    ("velocity_commands", 3),
    ("gait_phase", 2),
    ("last_action", 12),
)
OBSERVATION_FRAME_SIZE = sum(size for _, size in OBSERVATION_TERM_SIZES)
OBSERVATION_HISTORY_LENGTH = 5
OBSERVATION_SIZE = OBSERVATION_FRAME_SIZE * OBSERVATION_HISTORY_LENGTH
ACTION_SIZE = 12
JOINT_OBSERVATION_SOURCES = {
    "joint_pos_rel": ("joint_pos", "joint_pos"),
    "joint_vel_rel": ("joint_vel", "joint_pos"),
    "arm_joint_pos_rel": ("joint_pos", "arm_pos"),
    "arm_joint_vel_rel": ("joint_vel", "arm_pos"),
}
FIXED_OBSERVATION_SOURCES = {
    "imu_ang_vel": "ang_vel",
    "projected_gravity": "gravity",
    "velocity_commands": "command",
    "gait_phase": "gait_phase",
    "last_action": "last_action",
}
LEGACY_SOURCES = tuple(
    (JOINT_OBSERVATION_SOURCES[name][0] if name in JOINT_OBSERVATION_SOURCES else FIXED_OBSERVATION_SOURCES[name], None)
    for name, _ in OBSERVATION_TERM_SIZES
)


FIXED_OBSERVATION_SIZES = {
    "imu_ang_vel": 3,
    "projected_gravity": 3,
    "velocity_commands": 3,
    "gait_phase": 2,
}


def observation_sources(term_sizes, term_slices):
    names = [name for name, _ in term_sizes]
    if len(set(names)) != len(names):
        raise ValueError(f"observation_terms repeat a term: {names}")
    action_size = sum(part.stop - part.start for part in term_slices.values())
    sources = []
    for name, size in term_sizes:
        if name in FIXED_OBSERVATION_SIZES and size != FIXED_OBSERVATION_SIZES[name]:
            raise ValueError(f"observation term {name} has size {size}, deploy expects {FIXED_OBSERVATION_SIZES[name]}")
        if name == "last_action" and size != action_size:
            raise ValueError(f"observation term last_action has size {size}, the action terms have {action_size}")
        if name in JOINT_OBSERVATION_SOURCES:
            key, term_name = JOINT_OBSERVATION_SOURCES[name]
            if term_name not in term_slices:
                raise ValueError(f"observation term {name} reads action term {term_name}, which the manifest lacks")
            part = term_slices[term_name]
            if part.stop - part.start != size:
                raise ValueError(f"observation term {name} has size {size}, action term {term_name} has "
                                 f"{part.stop - part.start} joints")
            sources.append((key, part))
        elif name in FIXED_OBSERVATION_SOURCES:
            sources.append((FIXED_OBSERVATION_SOURCES[name], None))
        else:
            raise ValueError(f"observation term {name} is not known to deploy")
    return tuple(sources)


def assemble_observation_frame(
    joint_pos, joint_vel, ang_vel, gravity, command, gait_phase, last_action, frame_size=None, sources=LEGACY_SOURCES
):
    values = {
        "joint_pos": np.asarray(joint_pos, dtype=np.float32).reshape(-1),
        "joint_vel": np.asarray(joint_vel, dtype=np.float32).reshape(-1),
        "ang_vel": np.asarray(ang_vel, dtype=np.float32).reshape(-1),
        "gravity": np.asarray(gravity, dtype=np.float32).reshape(-1),
        "command": np.asarray(command, dtype=np.float32).reshape(-1),
        "gait_phase": np.asarray(gait_phase, dtype=np.float32).reshape(-1),
        "last_action": np.asarray(last_action, dtype=np.float32).reshape(-1),
    }
    frame = np.concatenate(
        [values[key] if part is None else values[key][part] for key, part in sources]
    ).astype(np.float32)
    expected = OBSERVATION_FRAME_SIZE if frame_size is None else int(frame_size)
    if frame.shape != (expected,):
        raise ValueError(f"observation frame must have {expected} values, got {frame.shape[0]}")
    if not np.isfinite(frame).all():
        raise ValueError("observation frame contains a non-finite value")
    return frame


class ObservationHistory:
    """Isaac Lab observation history layout.

    Isaac Lab keeps one circular buffer per observation term and flattens each
    buffer on its own (oldest entry first) before concatenating the terms. The
    result is term-major, not frame-major, so a frame-major buffer would feed the
    policy a silently scrambled vector.
    """

    def __init__(self, term_sizes=OBSERVATION_TERM_SIZES, history_length=OBSERVATION_HISTORY_LENGTH, sources=None):
        if history_length < 1:
            raise ValueError(f"history_length must be at least 1, got {history_length}")
        self.term_sizes = tuple((str(name), int(size)) for name, size in term_sizes)
        self.sources = LEGACY_SOURCES if sources is None else tuple(sources)
        self.history_length = int(history_length)
        self.frame_size = sum(size for _, size in self.term_sizes)
        self.expected_size = self.frame_size * self.history_length
        self._frames = None

    @classmethod
    def from_contract(cls, contract):
        """Build the layout declared by a policy manifest.

        Each entry of ``observation_terms`` is ``name:size`` or ``name:sizexhistory``.
        """
        term_sizes, history_length = parse_observation_terms(contract.observation_terms)
        layout = cls(term_sizes, history_length, observation_sources(term_sizes, contract.term_slices()))
        if layout.expected_size != int(contract.observation_size):
            raise ValueError(
                f"observation_terms sum to {layout.expected_size} but the manifest "
                f"declares observation_size={contract.observation_size}"
            )
        return layout

    def reset(self):
        self._frames = None

    def append(self, frame):
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.shape != (self.frame_size,):
            raise ValueError(f"observation frame must have {self.frame_size} values, got {frame.shape[0]}")
        if self._frames is None:
            self._frames = np.repeat(frame[None, :], self.history_length, axis=0)
        else:
            frames = np.empty_like(self._frames)
            frames[:-1] = self._frames[1:]
            frames[-1] = frame
            self._frames = frames
        return self

    def observation(self):
        if self._frames is None:
            raise RuntimeError("append() at least one frame before reading the observation")
        frames = self._frames
        layout = (frames.shape, *[size for _, size in self.term_sizes])
        cached = getattr(self, "_gather", None)
        if cached is None or cached[0] != layout:
            index = np.arange(frames.size).reshape(frames.shape)
            pieces = []
            offset = 0
            for size in layout[1:]:
                pieces.append(index[:, offset : offset + size].reshape(-1))
                offset += size
            cached = (layout, np.concatenate(pieces))
            self._gather = cached
        observation = frames.take(cached[1])
        if observation.shape != (self.expected_size,):
            raise ValueError(f"observation must have {self.expected_size} values, got {observation.shape[0]}")
        if not np.isfinite(observation).all():
            raise ValueError("observation contains a non-finite value")
        return observation


GAIT_PERIOD_S = 0.8
GAIT_COMMAND_DEADBAND = 0.05


def gait_phase_at(step_index, period=GAIT_PERIOD_S, step_dt=1.0 / 50.0, command=None, deadband=GAIT_COMMAND_DEADBAND):
    """The (sin, cos) gait clock the policy was trained against.

    It is derived from the controller's own step counter, so it needs no sensor.
    Reset the counter whenever the observation history is reset.
    """
    if command is not None and not float(np.linalg.norm(np.asarray(command, dtype=np.float64))) > deadband:
        return np.zeros(2, dtype=np.float32)
    phase = (float(step_index) * step_dt) % period / period
    angle = 2.0 * np.pi * phase
    return np.array([np.sin(angle), np.cos(angle)], dtype=np.float32)


def assemble_observation(
    joint_pos, joint_vel, ang_vel, gravity, command, gait_phase, last_action, history=None
):
    if history is None:
        history = ObservationHistory()
    frame = assemble_observation_frame(
        joint_pos, joint_vel, ang_vel, gravity, command, gait_phase, last_action,
        frame_size=history.frame_size, sources=history.sources,
    )
    return history.append(frame).observation()


class ActionPipeline:
    def __init__(self, contract):
        self.scales = np.asarray(contract.action_scales, dtype=np.float32)
        self.offsets = np.asarray(contract.action_offsets, dtype=np.float32)
        self.runner_clip = float(contract.runner_action_clip)
        self.target_low = np.asarray([pair[0] for pair in contract.target_clips], dtype=np.float32)
        self.target_high = np.asarray([pair[1] for pair in contract.target_clips], dtype=np.float32)
        self.action_size = int(contract.action_size)
        self.policy_call_count = 0
        self.runner_clip_count = 0
        self.target_clip_count = 0
        self.roll_clip_count = 0
        self.roll_limit = float(contract.foot_roll_limit)
        self.roll_coeffs = tuple(contract.foot_roll_coeffs)
        self.roll_pairs = []
        if self.roll_limit > 0.0:
            order = list(contract.joint_order)
            for upper_name, lower_name, sign in contract.foot_roll_pairs:
                indices = (order.index(upper_name), order.index(lower_name))
                bounds = []
                for index in indices:
                    low, high = sign * float(self.target_low[index]), sign * float(self.target_high[index])
                    bounds.append((min(low, high), max(low, high)))
                self.roll_pairs.append((indices[0], indices[1], float(sign), bounds[0], bounds[1]))

    def clip_roll(self, targets):
        targets = np.array(targets, dtype=np.float64, copy=True).reshape(-1)
        changed = False
        for upper_index, lower_index, sign, upper_range, lower_range in self.roll_pairs:
            target_upper = targets[upper_index]
            target_lower = targets[lower_index]
            upper, lower = clip_foot_roll(
                sign * target_upper,
                sign * target_lower,
                upper_range,
                lower_range,
                self.roll_coeffs,
                self.roll_limit,
            )
            upper, lower = sign * float(upper), sign * float(lower)
            changed |= upper != target_upper or lower != target_lower
            targets[upper_index], targets[lower_index] = upper, lower
        return targets, changed

    def apply(self, raw_action, max_raw_action=None):
        action = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if action.shape != (self.action_size,):
            raise ValueError(f"action must have {self.action_size} values, got {action.shape[0]}")
        if not np.isfinite(action).all():
            raise ValueError("action contains a non-finite value")
        if max_raw_action is not None:
            raw_max = float(np.max(np.abs(action)))
            if raw_max > max_raw_action:
                raise ValueError(f"Raw action limit exceeded: {raw_max:.6f} > {max_raw_action:.6f}")
        clipped = np.clip(action, -self.runner_clip, self.runner_clip)
        scaled = clipped * self.scales + self.offsets
        targets = np.clip(scaled, self.target_low, self.target_high)
        self.policy_call_count += 1
        self.runner_clip_count += int(np.count_nonzero(clipped != action))
        self.target_clip_count += int(np.count_nonzero(targets != scaled))
        if self.roll_pairs:
            rolled_targets, rolled = self.clip_roll(targets)
            targets = rolled_targets.astype(np.float32)
            self.roll_clip_count += int(rolled)
        return clipped, targets
