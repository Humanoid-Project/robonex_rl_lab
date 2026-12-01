import math

import pytest

import safety
from robonex_sdk_py.safety.foot_roll import foot_roll
from robonex_can import motor_ids_by_name
from robot_defs.robot import ROBOT_MODELS
from test_policy_to_real_timing import POLICY_TO_REAL, FakeClock, FakeJoints, FakeMotor, load_module

PROFILE = ROBOT_MODELS["ver2_edu"]
ROLL = PROFILE.foot_roll
LIMITS = PROFILE.joint_limits_by_id()
STOPS = PROFILE.stop_limits_by_id()
PAIRS = [(motor_ids_by_name("ver2_edu")[u], motor_ids_by_name("ver2_edu")[l], float(s)) for u, l, s in ROLL.pairs]
ANKLE_IDS = [mid for upper, lower, _ in PAIRS for mid in (upper, lower)]
WIDE_ANKLE_LIMITS = {
    motor_ids_by_name("ver2_edu")[name]: (math.radians(lower), math.radians(upper))
    for name, (lower, upper) in {
        "l_ankle_upper_joint": (-16.0, 50.0), "l_ankle_lower_joint": (-50.0, 30.0),
        "r_ankle_upper_joint": (-50.0, 16.0), "r_ankle_lower_joint": (-30.0, 50.0),
    }.items()
}


def leaving_start(upper_deg=49.8, lower_deg=-18.3):
    starts = {}
    for upper, lower, sign in PAIRS:
        starts[upper], starts[lower] = sign * math.radians(upper_deg), sign * math.radians(lower_deg)
    return starts


def roll_deg(positions, pair):
    upper, lower, sign = pair
    return abs(math.degrees(foot_roll(sign * positions[upper], sign * positions[lower], ROLL.coeffs)))


def peak_roll(history):
    return max(roll_deg(positions, pair) for positions in history for pair in PAIRS)


class IdealMotor:
    def __init__(self, motor_id, position, clock, history):
        self.motor_id = motor_id
        self.clock = clock
        self.history = history
        self.last_position = position
        self.last_velocity = 0.0
        self.last_torque = 0.0
        self.last_temp = 30.0
        self.last_fault = 0
        self.last_mode_status = safety.MODE_RUNNING
        self.last_feedback_time = clock.now
        self.velocities = []

    def control(self, pos, vel, kp, kd, torque=0.0):
        self.last_position = pos
        self.last_velocity = vel
        self.last_feedback_time = self.clock.now
        self.velocities.append(vel)
        if self.history and self.motor_id not in self.history[-1]:
            self.history[-1][self.motor_id] = pos
        else:
            self.history.append({self.motor_id: pos})


def test_wide_ankle_limits_match_the_mirrored_pairs():
    for upper, lower, sign in PAIRS:
        start = leaving_start()
        for mid in (upper, lower):
            low, high = WIDE_ANKLE_LIMITS[mid]
            assert low < start[mid] < high


def axis_path_peak(upper_rad, lower_rad, pair, steps=120):
    upper, lower, _ = pair
    span = max(abs(upper_rad), abs(lower_rad))
    peak = 0.0
    for index in range(steps + 1):
        travel = span * index / steps
        positions = {
            upper: math.copysign(max(abs(upper_rad) - travel, 0.0), upper_rad),
            lower: math.copysign(max(abs(lower_rad) - travel, 0.0), lower_rad),
        }
        peak = max(peak, roll_deg(positions, pair))
    return peak


def test_ankle_box_keeps_zero_paths_in_the_band():
    worst = 0.0
    for pair in PAIRS:
        upper, lower, _ = pair
        for i in range(41):
            for j in range(41):
                start = {
                    upper: LIMITS[upper][0] + (LIMITS[upper][1] - LIMITS[upper][0]) * i / 40,
                    lower: LIMITS[lower][0] + (LIMITS[lower][1] - LIMITS[lower][0]) * j / 40,
                }
                if roll_deg(start, pair) < math.degrees(ROLL.limit):
                    worst = max(worst, axis_path_peak(start[upper], start[lower], pair))
    assert worst <= math.degrees(ROLL.limit) + 0.2


@pytest.fixture(scope="module")
def ptr():
    return load_module("policy_to_real_roll", POLICY_TO_REAL)


def approach(ptr, roll_pairs):
    clock = FakeClock()
    real_time = ptr.time
    ptr.time = clock
    try:
        log = []
        starts = leaving_start(49.0, -17.5)
        motors = {mid: FakeMotor(mid, starts[mid], log, safety.MODE_RUNNING) for mid in starts}
        joints = FakeJoints(motors, clock)
        joints.poll()
        commander = ptr.TargetCommander(motors, starts, ptr.SETTINGS)
        history = []

        class Recorder:
            def record(self, label, commands):
                history.append(dict(commands))

        ptr.approach_pose(commander, joints, {mid: 0.0 for mid in starts}, motors, WIDE_ANKLE_LIMITS, ptr.SETTINGS,
                          "default", ptr.FaultMonitor(), recorder=Recorder(), roll_pairs=roll_pairs, roll=ROLL,
                          command_limits=WIDE_ANKLE_LIMITS)
    finally:
        ptr.time = real_time
    return history, log, commander


def test_approach_pose_leaves_the_band_without_the_projection(ptr, capsys):
    history, _, _ = approach(ptr, ())
    assert peak_roll(history) > 13.0


def test_approach_pose_stays_in_the_band(ptr, capsys):
    history, log, commander = approach(ptr, PAIRS)
    assert peak_roll(history) <= math.degrees(ROLL.limit) + 1e-6
    assert all(commander.commands[mid] == pytest.approx(0.0, abs=1e-12) for mid in ANKLE_IDS)
    assert max(abs(entry[2]) for entry in log) <= ptr.SETTINGS.approach_max_speed * 1.15
