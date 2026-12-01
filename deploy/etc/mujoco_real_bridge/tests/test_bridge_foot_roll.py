import math

import pytest

import mujoco_to_real
import real_to_mujoco
from test_foot_roll_moves import (
    LIMITS,
    PAIRS,
    ROLL,
    STOPS,
    WIDE_ANKLE_LIMITS,
    ANKLE_IDS,
    IdealMotor,
    leaving_start,
    peak_roll,
    roll_deg,
)
from test_policy_to_real_timing import FakeClock


def zero_move(monkeypatch, starts, roll_pairs, limits=WIDE_ANKLE_LIMITS):
    clock = FakeClock()
    monkeypatch.setattr(mujoco_to_real, "time", clock)
    history = []
    motors = {mid: IdealMotor(mid, starts[mid], clock, history) for mid in starts}
    args = type("Args", (), {})()
    args.rate, args.max_speed, args.max_accel, args.zero_tolerance_deg = 100.0, 0.10, 0.25, 3.0
    args.feedback_timeout, args.overspeed, args.max_error_deg, args.max_temp = 0.30, 2.0, 25.0, 70.0
    args.kp = {mid: 20.0 for mid in starts}
    args.kd = {mid: 1.0 for mid in starts}
    final = mujoco_to_real.move_to_zero(motors, {}, starts, limits, args, roll_pairs, ROLL, command_limits=limits)
    return final, history, motors


def test_zero_move_refuses_a_start_outside_the_stop_limits(monkeypatch, capsys):
    with pytest.raises(RuntimeError, match="left the safe joint range"):
        zero_move(monkeypatch, leaving_start(), PAIRS, limits=STOPS)


def test_zero_move_leaves_the_band_without_the_projection(monkeypatch, capsys):
    _, history, _ = zero_move(monkeypatch, leaving_start(), ())
    assert roll_deg(leaving_start(), PAIRS[0]) < 12.0
    assert peak_roll(history) > 13.0


def test_zero_move_stays_in_the_band(monkeypatch, capsys):
    final, history, motors = zero_move(monkeypatch, leaving_start(), PAIRS)
    assert peak_roll(history) <= math.degrees(ROLL.limit) + 1e-6
    assert all(final[mid] == pytest.approx(0.0, abs=1e-12) for mid in ANKLE_IDS)
    assert max(abs(v) for motor in motors.values() for v in motor.velocities) <= 0.10 * 1.15


def test_zero_move_never_raises_an_out_of_band_start(monkeypatch, capsys):
    starts = leaving_start(49.8, -16.7)
    start_roll = roll_deg(starts, PAIRS[0])
    assert 12.0 < start_roll < 13.0
    final, history, motors = zero_move(monkeypatch, starts, PAIRS)
    assert peak_roll(history) <= start_roll + 1e-6
    assert all(final[mid] == pytest.approx(0.0, abs=1e-12) for mid in ANKLE_IDS)
    assert max(abs(v) for motor in motors.values() for v in motor.velocities) <= 0.10 * 1.15


def test_mujoco_to_real_blocks_a_start_roll_outside_the_band(tmp_path, monkeypatch, capsys):
    args = mujoco_to_real.parse_args([])
    measured = {mid: 0.0 for mid in args.motor_ids}
    for upper, lower, sign in PAIRS:
        measured[upper], measured[lower] = sign * math.radians(20.0), sign * math.radians(20.0)
    assert roll_deg(measured, PAIRS[0]) > 13.0
    monkeypatch.setattr(mujoco_to_real, "parse_args", lambda argv=None: args)
    monkeypatch.setattr(mujoco_to_real, "check_foreign_traffic", lambda ids, interface, allow=False: [])
    monkeypatch.setattr(mujoco_to_real, "open_checked", lambda opener, *a: ({}, {mid: None for mid in args.motor_ids}, {}))
    monkeypatch.setattr(mujoco_to_real, "stop_idle_motors", lambda *a, **k: [])
    monkeypatch.setattr(mujoco_to_real, "inspect_zero_positions", lambda motors, tol, limits: (dict(measured), []))

    def never(*_a, **_k):
        raise AssertionError("must not get past the preflight check")

    monkeypatch.setattr(mujoco_to_real, "confirm_hardware", never)
    monkeypatch.setattr(mujoco_to_real, "enable_with_runtime_feedback", never)
    monkeypatch.setattr(mujoco_to_real, "LocalViewer", _NoViewer)
    assert mujoco_to_real.main([]) == 1
    out = capsys.readouterr().out
    assert "start foot roll" in out and "outside the 12 deg band" in out


def test_real_to_mujoco_flags_multiturn_mechpos():
    limits = {1: (-math.radians(90.0), math.radians(90.0))}
    assert real_to_mujoco.position_state(math.radians(365.6), limits[1], 0.05)[1] == "MULTITURN"
    assert real_to_mujoco.position_state(math.radians(5.6), limits[1], 0.05)[1] == "OK"
    with pytest.raises(RuntimeError, match="zero_sta"):
        real_to_mujoco.validate_positions({1: math.radians(365.6)}, limits, 0.05)


def test_mujoco_to_real_run_splits_stop_and_command_limits(tmp_path, monkeypatch, capsys):
    seen = {}

    class Viewer:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def stop(self):
            pass

    def session(args, setup, box, receiver):
        seen.update(setup)
        return None

    monkeypatch.setattr(mujoco_to_real, "LocalViewer", Viewer)
    monkeypatch.setattr(mujoco_to_real, "run_session", session)
    assert mujoco_to_real.main([]) == 0
    capsys.readouterr()
    args = mujoco_to_real.parse_args([])
    margin = math.radians(args.limit_margin_deg)
    legs = [mid for mid in seen["motor_ids"] if mid in STOPS]
    assert legs
    for mid in legs:
        assert seen["hard_limits"][mid] == STOPS[mid]
        assert seen["command_limits"][mid] == pytest.approx((LIMITS[mid][0] + margin, LIMITS[mid][1] - margin))


def test_mujoco_to_real_blocks_an_ankle_start_outside_the_command_range(tmp_path, monkeypatch, capsys):
    args = mujoco_to_real.parse_args([])
    margin = math.radians(args.limit_margin_deg)
    measured = {mid: 0.0 for mid in args.motor_ids}
    upper, lower, sign = PAIRS[0]
    measured[upper], measured[lower] = sign * math.radians(30.0), sign * math.radians(-3.0)
    assert LIMITS[upper][1] - margin < measured[upper] < STOPS[upper][1]
    assert roll_deg(measured, PAIRS[0]) < math.degrees(ROLL.limit)
    monkeypatch.setattr(mujoco_to_real, "parse_args", lambda argv=None: args)
    monkeypatch.setattr(mujoco_to_real, "check_foreign_traffic", lambda ids, interface, allow=False: [])
    monkeypatch.setattr(mujoco_to_real, "open_checked", lambda opener, *a: ({}, {mid: None for mid in args.motor_ids}, {}))
    monkeypatch.setattr(mujoco_to_real, "stop_idle_motors", lambda *a, **k: [])
    monkeypatch.setattr(mujoco_to_real, "inspect_zero_positions", lambda motors, tol, limits: (dict(measured), []))

    def never(*_a, **_k):
        raise AssertionError("must not get past the preflight check")

    monkeypatch.setattr(mujoco_to_real, "confirm_hardware", never)
    monkeypatch.setattr(mujoco_to_real, "enable_with_runtime_feedback", never)
    monkeypatch.setattr(mujoco_to_real, "LocalViewer", _NoViewer)
    assert mujoco_to_real.main([]) == 1
    out = capsys.readouterr().out
    assert f"ID {upper} start" in out and "outside the ankle command range" in out


class _NoViewer:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass

    def stop(self):
        pass


@pytest.mark.parametrize("consent", [False, True])
def test_mujoco_to_real_aux_motor_needs_placeholder_consent_before_can(consent, tmp_path, monkeypatch, capsys):
    argv = ["--motor-id", "1", "27"] + (["--allow-placeholder-limits"] if consent else [])
    args = mujoco_to_real.parse_args(argv)
    monkeypatch.setattr(mujoco_to_real, "parse_args", lambda argv=None: args)
    reached = []

    def foreign(ids, interface, allow=False):
        reached.append(list(ids))
        raise RuntimeError("test stop at the foreign-traffic check")

    def never(*_a, **_k):
        raise AssertionError("CAN must not be opened")

    monkeypatch.setattr(mujoco_to_real, "check_foreign_traffic", foreign)
    monkeypatch.setattr(mujoco_to_real, "open_checked", never)
    monkeypatch.setattr(mujoco_to_real, "LocalViewer", _NoViewer)
    assert mujoco_to_real.main([]) == 1
    out = capsys.readouterr().out
    if consent:
        assert reached and "Placeholder : motor IDs 27 move inside placeholder limits" in out
    else:
        assert not reached and "motor IDs 27 have placeholder limits" in out and "--allow-placeholder-limits" in out
