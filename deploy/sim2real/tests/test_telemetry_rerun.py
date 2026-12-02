import csv
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "sim2real" / "tools" / "analysis" / "telemetry_rerun.py"
JOINTS = ("left_hip_yaw", "left_knee_pitch")


def load():
    spec = importlib.util.spec_from_file_location("telemetry_rerun_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_run(folder, rows=20, phases=True, meta=True, stop_at=None, damaged=False):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "20260101_000000_live_telemetry.csv"
    header = ["t_s", "wall_time", "step", "dt_ms", "cmd_vx", "cmd_vy", "cmd_wz",
              "gravity_x", "gravity_y", "gravity_z", "gyro_x", "gyro_y", "gyro_z",
              "quat_w", "quat_x", "quat_y", "quat_z"]
    for joint in JOINTS:
        header += [f"{joint}.{field}" for field in
                   ("age_ms", "pos", "vel", "torque", "temp", "fault", "raw_action", "target", "commanded")]
    header.append("stop_reason")
    lines = []
    for step in range(rows):
        row = [0.02 * step, 1000.0 + 0.02 * step, step, 20.0, 0.1, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.01,
               1.0, 0.0, 0.0, 0.0]
        for index, _ in enumerate(JOINTS):
            row += [15.0, 0.1 * index + 0.001 * step, 0.0, 1.5, 30.0, 0, 0.0, 0.2, 0.1 * index + 0.002 * step]
        row.append("ID 4 tracking error is too large (+26.00 deg)" if step == stop_at else "")
        lines.append(",".join(str(value) for value in row))
    if damaged:
        lines.insert(3, "1.0,\0\0\0,broken")
    path.write_text(",".join(header) + "\n" + "\n".join(lines) + ("\n" if lines else ""))
    if phases:
        phase_header = ["t_s", "wall_time", "phase", "gravity_x", "gravity_y", "gravity_z"]
        phase_header += [f"{joint}.{field}" for joint in JOINTS for field in ("pos", "commanded")]
        with (folder / (path.stem + "_phases.csv")).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(phase_header)
            for index, label in enumerate(("enabled", "default", "default", "brake")):
                wall = 999.0 + 0.3 * index if label != "brake" else 1000.0 + 0.02 * rows
                writer.writerow([index, wall, label, 0.0, 0.0, -1.0] + [0.05, 0.0] * len(JOINTS))
    if meta:
        (folder / (path.stem + "_meta.json")).write_text(json.dumps({
            "task": "RoboNex-Walking-V3-v0", "robot_model": "ver3", "settings": {"max_error_deg": 25.0},
            "end": {"exit": "stop requested (Ctrl-C)", "shutdown": {"stop_sent": [1, 4]}},
        }))
    return path


def rrd_text(path):
    rerun = Path(sys.executable).with_name("rerun")
    if not rerun.is_file():
        rerun = shutil.which("rerun")
    if not rerun:
        pytest.skip("rerun CLI not found next to the interpreter")
    verified = subprocess.run([str(rerun), "rrd", "verify", str(path)], capture_output=True, text=True)
    assert verified.returncode == 0, verified.stderr
    printed = subprocess.run([str(rerun), "rrd", "print", "-vvv", str(path)], capture_output=True, text=True)
    assert printed.returncode == 0, printed.stderr
    return printed.stdout


def test_helpers():
    module = load()
    assert module.joint_names(["t_s", "a.pos", "a.vel", "b.pos"]) == ["a", "b"]
    assert np.allclose(module.wrap_deg(np.array([190.0, -190.0, 10.0])), [-170.0, 170.0, 10.0])
    assert module.tilt_deg(np.array([0.0]), np.array([0.0]), np.array([-1.0]))[0] == pytest.approx(0.0)
    assert module.tilt_deg(np.array([1.0]), np.array([0.0]), np.array([-1.0]))[0] == pytest.approx(45.0)


def test_full_run_writes_every_view_source(tmp_path):
    pytest.importorskip("rerun")
    module = load()
    path = write_run(tmp_path / "run", stop_at=19)
    out = tmp_path / "run.rrd"
    assert module.main([str(path), "--out", str(out)]) == 0
    text = rrd_text(out)
    for entity in ("/real/position/left_knee_pitch/measured", "/real/position/left_knee_pitch/commanded",
                   "/real/position/left_knee_pitch/target", "/real/tracking_error/left_knee_pitch",
                   "/real/torque/left_hip_yaw", "/real/temperature/left_hip_yaw", "/real/imu/tilt_deg",
                   "/real/imu/gyro/z", "/real/command/vx", "/real/timing/dt_ms", "/world/imu",
                   "/real/phases/position/left_knee_pitch/measured", "/real/events", "/real/meta"):
        assert entity in text, entity
    assert "STOP: ID 4 tracking error is too large" in text
    assert "phase: enabled" in text and "phase: brake" in text and "exit: stop requested" in text
    assert "with 20 rows" in text


def test_values_are_degrees_of_the_csv(tmp_path, capsys):
    pytest.importorskip("rerun")
    module = load()
    path = write_run(tmp_path / "run", rows=3)
    out = tmp_path / "run.rrd"
    assert module.main([str(path), "--out", str(out)]) == 0
    text = rrd_text(out)
    assert f"{math.degrees(0.1):.12f}"[:9] in text and f"{math.degrees(0.1 + 0.002):.12f}"[:9] in text
    assert "3 rows, 2 joints" in capsys.readouterr().out


def test_damaged_lines_are_skipped_and_reported(tmp_path, capsys):
    pytest.importorskip("rerun")
    module = load()
    path = write_run(tmp_path / "run", damaged=True)
    assert module.main([str(path), "--out", str(tmp_path / "run.rrd")]) == 0
    assert "20 rows" in capsys.readouterr().out
    damaged = {}
    module.load_table(path, damaged)
    assert damaged[str(path)] == 1


def test_run_that_stopped_before_the_policy_still_shows_phases_and_exit(tmp_path, capsys):
    pytest.importorskip("rerun")
    module = load()
    path = write_run(tmp_path / "run", rows=0)
    out = tmp_path / "run.rrd"
    assert module.main([str(path), "--out", str(out)]) == 0
    text = rrd_text(out)
    assert "/real/phases/position/left_knee_pitch/measured" in text and "exit: stop requested" in text
    assert "0 rows, 2 joints" in capsys.readouterr().out


def test_meta_markdown_shows_the_sdk_identity(tmp_path):
    text = load().meta_markdown({"sdk_version": "3.3.0", "sdk_commit": "unknown", "task": "t"}, tmp_path / "run.csv")
    assert "- **sdk_version**: `3.3.0`" in text and "- **sdk_commit**: `unknown`" in text


def test_meta_only_run_shows_the_refusal(tmp_path):
    pytest.importorskip("rerun")
    module = load()
    path = write_run(tmp_path / "run", rows=0, phases=False)
    out = tmp_path / "run.rrd"
    assert module.main([str(path), "--out", str(out)]) == 0
    text = rrd_text(out)
    assert "exit: stop requested" in text and "/real/meta" in text


def test_sim_trace_next_to_the_robot(tmp_path):
    pytest.importorskip("rerun")
    module = load()
    path = write_run(tmp_path / "run")
    trace = tmp_path / "trace.csv"
    with trace.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t_s", "gravity_x", "gravity_y", "gravity_z"]
                        + [f"{joint}.{field}" for joint in JOINTS for field in ("pos", "vel", "torque", "target")])
        for step in range(10):
            writer.writerow([0.02 * step, 0.0, 0.0, -1.0] + [0.1, 0.0, 1.0, 0.12] * len(JOINTS))
    out = tmp_path / "both.rrd"
    assert module.main([str(path), "--sim", str(trace), "--out", str(out)]) == 0
    text = rrd_text(out)
    assert "/sim/position/left_knee_pitch/measured" in text and "/sim/position/left_knee_pitch/target" in text
    assert "sim measured" in text


def test_refusals(tmp_path, capsys):
    pytest.importorskip("rerun")
    module = load()
    path = write_run(tmp_path / "run")
    out = tmp_path / "run.rrd"
    out.write_text("keep")
    with pytest.raises(SystemExit):
        module.main([str(path), "--out", str(out)])
    assert out.read_text() == "keep"
    with pytest.raises(SystemExit):
        module.parse_args([])
    empty = write_run(tmp_path / "empty", rows=0, phases=False, meta=False)
    assert module.main([str(empty), "--out", str(tmp_path / "empty.rrd")]) == 1
    assert "no policy steps, no phases file and no meta file" in capsys.readouterr().err


def test_missing_rerun_gives_the_laptop_hint(monkeypatch):
    module = load()
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("rerun"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(SystemExit, match="laptop analysis tool"):
        module.import_rerun()
