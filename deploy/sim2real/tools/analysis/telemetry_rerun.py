#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

TEXT_COLUMNS = ("stop_reason", "phase")
ANGLE_FIELDS = ("pos", "commanded", "target")
QUANTITIES = (
    ("velocity", "vel", 1.0),
    ("torque", "torque", 1.0),
    ("temperature", "temp", 1.0),
    ("raw_action", "raw_action", 1.0),
    ("feedback_age_ms", "age_ms", 1.0),
)
TIMING = ("dt_ms", "inference_ms", "send_ms", "late_ms", "tick_period_ms", "imu_age_ms", "poll_ms", "obs_ms")
COMMANDS = (("vx", "cmd_vx"), ("vy", "cmd_vy"), ("wz", "cmd_wz"))
SIM_ROOT = "sim"
REAL_ROOT = "real"


def import_rerun():
    try:
        import rerun
        import rerun.blueprint
    except ImportError:
        raise SystemExit(
            "rerun-sdk is not installed. This is a laptop analysis tool: "
            "`.venv/bin/pip install rerun-sdk` in the deploy venv (not needed on the robot computer)."
        )
    return rerun


def load_table(path, damaged=None):
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    clean = [line for line in lines if "\0" not in line]
    if damaged is not None:
        damaged[str(path)] = len(lines) - len(clean)
    if not clean:
        raise ValueError(f"{path} is empty")
    try:
        reader = csv.reader(clean)
        header = next(reader)
        width = len(header)
        rows = [row for row in reader if len(row) == width]
    except csv.Error as error:
        raise ValueError(f"{path}: {error}") from None
    if damaged is not None:
        damaged[str(path)] += len(clean) - 1 - len(rows)
    numeric = {}
    text = {}
    for index, name in enumerate(header):
        values = [row[index] if index < len(row) else "" for row in rows]
        if name in TEXT_COLUMNS:
            text[name] = values
            continue
        column = np.full(len(values), np.nan)
        for row_index, value in enumerate(values):
            try:
                column[row_index] = float(value)
            except ValueError:
                pass
        numeric[name] = column
    return header, numeric, text


def joint_names(header):
    names = []
    for name in header:
        if name.endswith(".pos"):
            joint = name[: -len(".pos")]
            if joint not in names:
                names.append(joint)
    return names


def wrap_deg(values):
    return (values + 180.0) % 360.0 - 180.0


def tilt_deg(gx, gy, gz):
    norm = np.sqrt(gx * gx + gy * gy + gz * gz)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.clip(-gz / norm, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


class Logger:
    def __init__(self, rr, time_columns):
        self.rr = rr
        self.time_columns = time_columns
        self.series = []

    def scalars(self, entity, values, name=None):
        values = np.asarray(values, dtype=np.float64)
        keep = np.isfinite(values)
        if not keep.any():
            return False
        rr = self.rr
        indexes = [rr.TimeColumn(timeline, **{kind: data[keep]}) for timeline, kind, data in self.time_columns]
        rr.send_columns(entity, indexes=indexes, columns=rr.Scalars.columns(scalars=values[keep]))
        rr.log(entity, rr.SeriesLines(names=name or entity.rsplit("/", 1)[-1]), static=True)
        self.series.append(entity)
        return True

    def events(self, entity, times, texts, level):
        rr = self.rr
        for index, text in zip(times, texts):
            for timeline, kind, data in self.time_columns:
                rr.set_time(timeline, **{kind: float(data[index])})
            rr.log(entity, rr.TextLog(text, level=level))


def time_columns(wall, policy_time):
    columns = []
    if wall is not None and np.isfinite(wall).all():
        columns.append(("wall_time", "timestamp", wall))
    columns.append(("policy_time", "duration", policy_time))
    return columns


def log_joint_table(log, root, header, numeric, joints):
    logged = 0
    for joint in joints:
        for field in ANGLE_FIELDS:
            column = numeric.get(f"{joint}.{field}")
            if column is None:
                continue
            label = "measured" if field == "pos" else field
            name = label if root == REAL_ROOT else f"{root.rsplit('/', 1)[-1]} {label}"
            logged += log.scalars(f"{root}/position/{joint}/{label}", wrap_deg(np.degrees(column)), name)
        commanded = numeric.get(f"{joint}.commanded", numeric.get(f"{joint}.target"))
        measured = numeric.get(f"{joint}.pos")
        if commanded is not None and measured is not None:
            logged += log.scalars(f"{root}/tracking_error/{joint}", wrap_deg(np.degrees(commanded - measured)), joint)
        for quantity, field, scale in QUANTITIES:
            column = numeric.get(f"{joint}.{field}")
            if column is not None:
                logged += log.scalars(f"{root}/{quantity}/{joint}", column * scale, joint)
    return logged


def log_body(log, root, numeric):
    axes = "xyz"
    gravity = [numeric.get(f"gravity_{axis}") for axis in axes]
    if all(column is not None for column in gravity):
        for axis, column in zip(axes, gravity):
            log.scalars(f"{root}/imu/gravity/{axis}", column, axis)
        log.scalars(f"{root}/imu/tilt_deg", tilt_deg(*gravity), "tilt")
    for axis in axes:
        column = numeric.get(f"gyro_{axis}")
        if column is not None:
            log.scalars(f"{root}/imu/gyro/{axis}", column, axis)
    for label, name in COMMANDS:
        column = numeric.get(name)
        if column is not None:
            log.scalars(f"{root}/command/{label}", column, label)
    for name in TIMING:
        column = numeric.get(name)
        if column is not None:
            log.scalars(f"{root}/timing/{name}", column, name)


def log_attitude(rr, log, numeric):
    names = ("quat_w", "quat_x", "quat_y", "quat_z")
    if not all(name in numeric for name in names):
        return False
    w, x, y, z = (numeric[name] for name in names)
    keep = np.isfinite(w) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if not keep.any():
        return False
    quaternions = np.stack([x[keep], y[keep], z[keep], w[keep]], axis=1)
    indexes = [rr.TimeColumn(timeline, **{kind: data[keep]}) for timeline, kind, data in log.time_columns]
    rr.send_columns("world/imu", indexes=indexes, columns=rr.Transform3D.columns(quaternion=quaternions))
    rr.log("world/imu/body", rr.Boxes3D(half_sizes=[[0.10, 0.15, 0.25]]), static=True)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    return True


def meta_markdown(meta, path):
    lines = [f"# {path.name}", ""]
    for key in ("task", "robot_model", "policy_file", "policy_sha256", "training_commit", "sdk_version",
                "sdk_commit", "written_utc", "command", "held_at_zero"):
        if key in meta:
            lines.append(f"- **{key}**: `{meta[key]}`")
    settings = meta.get("settings") or {}
    if settings:
        lines += ["", "## Settings", ""] + [f"- {key}: {value}" for key, value in settings.items()]
    end = meta.get("end") or {}
    if end:
        lines += ["", "## End", ""]
        for key in ("exit", "policy_steps", "policy_seconds", "worst_period_ms", "worst_inference_ms",
                    "rows_recorded", "rows_dropped"):
            if key in end:
                lines.append(f"- {key}: {end[key]}")
        for key in ("shutdown", "fault_history", "thermal", "foreign_frames", "start_recheck"):
            if key in end:
                lines += ["", f"### {key}", "", "```", json.dumps(end[key], indent=2, default=str)[:4000], "```"]
    return "\n".join(lines)


def log_real(rr, path, summary):
    damaged = {}
    header, numeric, text = load_table(path, damaged)
    wall = numeric.get("wall_time", np.zeros(0))
    rows = int(np.isfinite(wall).sum())
    phases_path = path.with_name(path.stem + "_phases.csv")
    phase = None
    if phases_path.is_file():
        phase_header, phase_numeric, phase_text = load_table(phases_path, damaged)
        phase_wall = phase_numeric.get("wall_time", np.zeros(0))
        if np.isfinite(phase_wall).any():
            phase = (phase_header, phase_numeric, phase_text, phase_wall)
    meta_path = path.with_name(path.stem + "_meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
    if not rows and phase is None and meta is None:
        raise ValueError(f"{path} has no policy steps, no phases file and no meta file")
    if rows:
        start = float(np.nanmin(wall))
    elif phase is not None:
        start = float(np.nanmin(phase[3]))
    else:
        start = 0.0
    joints = joint_names(header) if rows else []
    summary["rows"] = rows
    summary["damaged_lines"] = sum(damaged.values())
    if phase is not None:
        phase_header, phase_numeric, phase_text, phase_wall = phase
        keep = np.isfinite(phase_wall)
        phase_numeric = {name: column[keep] for name, column in phase_numeric.items()}
        labels = [label for label, kept in zip(phase_text.get("phase", []), keep) if kept]
        phase_wall = phase_wall[keep]
        phase_log = Logger(rr, time_columns(phase_wall, phase_wall - start))
        log_joint_table(phase_log, f"{REAL_ROOT}/phases", phase_header, phase_numeric, joint_names(phase_header))
        log_body(phase_log, f"{REAL_ROOT}/phases", phase_numeric)
        changes = [i for i, label in enumerate(labels) if i == 0 or label != labels[i - 1]]
        phase_log.events(f"{REAL_ROOT}/events", changes, [f"phase: {labels[i]}" for i in changes], "INFO")
        summary["phase_rows"] = len(phase_wall)
        joints = joints or joint_names(phase_header)
    summary["joints"] = joints
    summary["series"] = 0
    last_log = None
    if rows:
        keep = np.isfinite(wall)
        numeric = {name: column[keep] for name, column in numeric.items()}
        text = {name: [value for value, kept in zip(values, keep) if kept] for name, values in text.items()}
        wall = wall[keep]
        log = Logger(rr, time_columns(wall, wall - start))
        summary["series"] = log_joint_table(log, REAL_ROOT, header, numeric, joints)
        log_body(log, REAL_ROOT, numeric)
        summary["attitude"] = log_attitude(rr, log, numeric)
        stops = [i for i, reason in enumerate(text.get("stop_reason", [])) if reason.strip()]
        if stops:
            log.events(f"{REAL_ROOT}/events", stops, [f"STOP: {text['stop_reason'][i]}" for i in stops], "ERROR")
        summary["stops"] = [text["stop_reason"][i] for i in stops]
        last_log = (log, int(np.argmax(wall)))
    elif phase is not None:
        last_log = (phase_log, int(np.argmax(phase_wall)))
    if meta is not None:
        rr.log(f"{REAL_ROOT}/meta", rr.TextDocument(meta_markdown(meta, meta_path), media_type="text/markdown"),
               static=True)
        end = meta.get("end") or {}
        exit_text = end.get("exit")
        if exit_text:
            summary["exit"] = exit_text
            if last_log is not None:
                last_log[0].events(f"{REAL_ROOT}/events", [last_log[1]], [f"exit: {exit_text}"], "WARN")
            else:
                rr.log(f"{REAL_ROOT}/events", rr.TextLog(f"exit: {exit_text}", level="WARN"), static=True)
    return joints


def log_sim(rr, path, root, summary):
    header, numeric, _ = load_table(path)
    joints = joint_names(header)
    if not joints or "t_s" not in numeric:
        raise ValueError(f"{path} is not an isaac2mujoco trace (needs t_s and <joint>.pos columns)")
    log = Logger(rr, time_columns(None, numeric["t_s"] - float(np.nanmin(numeric["t_s"]))))
    summary["series"] = log_joint_table(log, root, header, numeric, joints)
    log_body(log, root, numeric)
    summary["rows"] = len(numeric["t_s"])
    summary["joints"] = joints
    return joints


def blueprint(rr, joints, roots, has_attitude):
    rrb = rr.blueprint
    position_views = [
        rrb.TimeSeriesView(origin="/", name=joint,
                           contents=[f"+ /{root}/position/{joint}/**" for root in roots]
                           + [f"+ /{REAL_ROOT}/phases/position/{joint}/**"])
        for joint in joints
    ]

    def per_root(quantity, name):
        return rrb.TimeSeriesView(origin="/", name=name,
                                  contents=[f"+ /{root}/{quantity}/**" for root in roots])

    tabs = [
        rrb.Grid(*position_views, name="Position (deg)", grid_columns=4),
        per_root("tracking_error", "Tracking error (deg)"),
        per_root("torque", "Torque (N·m)"),
        per_root("temperature", "Temperature (°C)"),
        per_root("velocity", "Velocity (rad/s)"),
        per_root("feedback_age_ms", "Feedback age (ms)"),
        rrb.Vertical(per_root("imu/tilt_deg", "Tilt (deg)"), per_root("imu/gravity", "Gravity"),
                     per_root("imu/gyro", "Gyro (rad/s)"), name="IMU"),
        rrb.Vertical(per_root("command", "Velocity command"), per_root("timing", "Loop timing (ms)"),
                     name="Command & timing"),
    ]
    if has_attitude:
        tabs.append(rrb.Spatial3DView(origin="/world", name="IMU attitude"))
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Tabs(*tabs),
            rrb.Vertical(rrb.TextLogView(origin=f"/{REAL_ROOT}/events", name="Events"),
                         rrb.TextDocumentView(origin=f"/{REAL_ROOT}/meta", name="Run info")),
            column_shares=[4, 1],
        ),
        collapse_panels=False,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Open isaac2real --telemetry recordings (and isaac2mujoco --trace files) in Rerun on the "
                    "laptop: joint position/command/target, tracking error, torque, temperature, IMU, timing, stop "
                    "events and run info. Read-only on the input files."
    )
    parser.add_argument("telemetry", nargs="?", type=Path,
                        help="<stamp>_live_telemetry.csv; the _phases.csv and _meta.json next to it are read too")
    parser.add_argument("--sim", action="append", type=Path, default=[], metavar="TRACE",
                        help="isaac2mujoco --trace CSV to show next to the robot data (repeatable; on policy_time)")
    parser.add_argument("--out", type=Path,
                        help="write a .rrd file (default: next to the telemetry CSV, <stem>.rrd)")
    parser.add_argument("--spawn", action="store_true", help="open the Rerun viewer instead of only writing the .rrd")
    args = parser.parse_args(argv)
    if args.telemetry is None and not args.sim:
        parser.error("give a telemetry CSV, --sim TRACE, or both")
    return args


def main(argv=None):
    args = parse_args(argv)
    rr = import_rerun()
    name = args.telemetry.stem if args.telemetry else args.sim[0].stem
    rr.init(f"robonex_{name}", spawn=args.spawn)
    out = args.out
    if out is None and not args.spawn:
        out = (args.telemetry or args.sim[0]).with_suffix(".rrd")
    if out is not None:
        if out.exists():
            raise SystemExit(f"{out} already exists; pass another --out")
        rr.save(out)
    roots, joints, report = [], [], {}
    has_attitude = False
    try:
        if args.telemetry:
            summary = {}
            joints = log_real(rr, args.telemetry, summary)
            roots.append(REAL_ROOT)
            has_attitude = summary.get("attitude", False)
            report[str(args.telemetry)] = summary
        for index, trace in enumerate(args.sim):
            root = SIM_ROOT if len(args.sim) == 1 else f"{SIM_ROOT}{index + 1}"
            summary = {}
            sim_joints = log_sim(rr, trace, root, summary)
            joints = joints or sim_joints
            roots.append(root)
            report[str(trace)] = summary
    except (OSError, ValueError) as error:
        rr.disconnect()
        print(f"telemetry_rerun: {error}", file=sys.stderr)
        return 1
    rr.send_blueprint(blueprint(rr, joints, roots, has_attitude))
    if out is not None:
        rr.disconnect()
    for source, summary in report.items():
        print(f"{source}: {summary.get('rows', 0)} rows, {len(summary.get('joints', []))} joints, "
              f"{summary.get('series', 0)} joint series"
              + (f", {summary['phase_rows']} phase rows" if "phase_rows" in summary else "")
              + (f", exit: {summary['exit']}" if "exit" in summary else "")
              + (f", {summary['damaged_lines']} damaged line(s) skipped" if summary.get("damaged_lines") else "")
              + (f", {len(summary['stops'])} stop row(s)" if summary.get("stops") else ""))
    if out is not None:
        print(f"wrote {out}  (open with: rerun {out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
