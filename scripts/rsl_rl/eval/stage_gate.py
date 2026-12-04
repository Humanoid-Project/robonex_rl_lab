import argparse
import json
import math
import re
import sys
from pathlib import Path

DEFAULT_THRESHOLDS = Path(__file__).with_name("stage_gate_thresholds.json")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
FIELD = re.compile(r"^\s*([A-Za-z_/ ]+?):\s*(-?[0-9.]+(?:[eE][-+]?[0-9]+)?|nan|inf|-inf)\s*$")


def check(checks, name, value, limit, kind):
    if limit is None:
        return
    if value is None or not math.isfinite(value):
        ok = False
    elif kind == "max":
        ok = value <= limit
    else:
        ok = value >= limit
    checks.append({"name": name, "value": value, "limit": limit, "kind": kind, "ok": ok})


def worst(*values):
    if any(v is None or not math.isfinite(v) for v in values):
        return None
    return max(values)


def parse_train_log(text):
    rows, row = [], None
    for line in ANSI.sub("", text).replace("\r", "\n").split("\n"):
        if "Learning iteration" in line:
            row = {}
            rows.append(row)
            continue
        match = FIELD.match(line)
        if row is not None and match:
            row[match.group(1).strip()] = float(match.group(2))
    return [r for r in rows if r]


def gate_train(text, limits):
    rows = parse_train_log(text)[-int(limits["last_iterations"]):]
    checks = []

    def mean(key):
        values = [r[key] for r in rows if key in r]
        return sum(values) / len(values) if values else None

    check(checks, "iterations_read", float(len(rows)), float(limits["last_iterations"]), "min")
    check(checks, "mean_episode_length", mean("Mean episode length"), limits["episode_length_min"], "min")
    check(checks, "termination_time_out", mean("Episode_Termination/time_out"), limits["time_out_min"], "min")
    reward = mean("Mean reward")
    checks.append({"name": "mean_reward_finite", "value": reward, "limit": None, "kind": "finite",
                   "ok": reward is not None and math.isfinite(reward)})
    return checks


def gate_quick(result, limits):
    checks = []

    def missing(name):
        checks.append({"name": name, "value": None, "limit": None, "kind": "present", "ok": False})

    for cell in limits["cells"]:
        row = result.get(cell)
        if row is None:
            missing(cell + ".present")
            continue
        standing = all(abs(v) < 1e-9 for v in row["command"])
        straight = not standing and all(abs(v) < 1e-9 for v in row["command"][1:])
        check(checks, cell + ".failed_env_fraction", row["failed_env_fraction"], limits["failed_env_fraction_max"], "max")
        check(checks, cell + ".err_vx", row["err_vx"], limits["err_vx_max"], "max")
        check(checks, cell + ".err_wz", row["err_wz"], limits["err_wz_max"], "max")
        check(checks, cell + ".err_vy", row.get("err_vy"), limits.get("err_vy_max"), "max")
        motion = row.get("motion") or {}
        channels = motion.get("per_channel") or {}
        if not channels:
            missing(cell + ".motion")
            continue
        for joint, m in channels.items():
            label = cell + "." + joint.replace("_joint", "")
            if joint in ("base_roll", "base_pitch"):
                check(checks, label + ".p2p", m["p2p"], limits["base_tilt_p2p_max_rad"], "max")
                continue
            if m.get("unit", "rad") != "rad":
                continue
            if standing:
                arm = "mean_minus_target" in m
                check(checks, label + ".p2p_standing", m["p2p"],
                      limits["stop_arm_p2p_max_rad" if arm else "stop_p2p_max_rad"], "max")
            if m.get("p2p_over_reference") is not None:
                check(checks, label + ".swing_over_reference", m["p2p_over_reference"],
                      limits["swing_over_reference_max"], "max")
            if not standing and "harmonic" not in m:
                missing(label + ".harmonic")
            if "harmonic" in m:
                amp = m.get("harmonic_amp") or {}
                check(checks, label + ".nonharmonic_amp", amp.get("other"), limits["nonharmonic_amp_max_rad"], "max")
                if "mean_minus_target" in m:
                    check(checks, label + ".double_gait_amp", amp.get("h2"), limits.get("arm_double_gait_amp_max_rad"), "max")
                if m["p2p"] >= limits["min_p2p_rad"]:
                    check(checks, label + ".stride_regularity", m.get("stride_regularity"),
                          limits.get("stride_regularity_min"), "min")
            if "mean_minus_target" in m:
                check(checks, label + ".offset_from_target", abs(m["mean_minus_target"]),
                      limits["arm_offset_max_rad"], "max")
        for pair, sym in (motion.get("symmetry") or {}).items():
            if straight and sym["p2p_mean"] >= limits["min_p2p_rad"]:
                check(checks, "%s.%s.symmetry_index" % (cell, pair.replace("_joint", "")), sym["p2p_index"],
                      limits["symmetry_index_max"], "max")
        load = row.get("load") or {}
        if "torque_rms_over_rated_max" not in load:
            missing(cell + ".load")
        else:
            check(checks, "%s.torque_rms_over_rated@%s" % (cell, load["torque_rms_over_rated_max_joint"]),
                  load["torque_rms_over_rated_max"], limits["torque_rms_over_rated_max"], "max")
            check(checks, "%s.vel_peak_over_limit@%s" % (cell, load["vel_peak_over_limit_max_joint"]),
                  load["vel_peak_over_limit_max"], limits["vel_peak_over_limit_max"], "max")
            for group, values in (load.get("target_second_diff_rad") or {}).items():
                check(checks, "%s.target_second_diff.%s" % (cell, group), values["mean"],
                      limits.get("target_second_diff_max_rad"), "max")
            if abs(row["command"][0]) > 0.05:
                check(checks, cell + ".cost_of_transport", load.get("cost_of_transport"),
                      limits.get("cost_of_transport_max"), "max")
        if standing:
            check(checks, cell + ".drift_m", (row.get("base") or {}).get("drift_m"), limits["stop_drift_max_m"], "max")
            check(checks, cell + ".touchdown_hz", worst(row.get("touchdown_hz_l"), row.get("touchdown_hz_r")),
                  limits["stop_touchdown_hz_max"], "max")
    return checks


def gate_mujoco(results, limits):
    checks = []
    for path, result in results:
        label = Path(path).stem
        checks.append({"name": label + ".no_fall", "value": float(bool(result.get("fall_detected"))), "limit": 0.0,
                       "kind": "max", "ok": not result.get("fall_detected") and result.get("status") == "timeout"})
        check(checks, label + ".tilt_abs_max_deg", worst(result.get("roll_abs_max_deg"), result.get("pitch_abs_max_deg")),
              limits["tilt_abs_max_deg"], "max")
        segments = result.get("segments") or []
        if not segments:
            checks.append({"name": label + ".segments", "value": None, "limit": None, "kind": "present", "ok": False})
        for i, segment in enumerate(segments):
            for key, limit in (("err_vx", "err_vx_max"), ("err_wz", "err_wz_max")):
                value = segment.get(key)
                check(checks, "%s.seg%d.%s" % (label, i, key), None if value is None else abs(value), limits[limit], "max")
    if not results:
        checks.append({"name": "results", "value": None, "limit": None, "kind": "present", "ok": False})
    return checks


def report(stage, checks, out, advisory=()):
    for c in checks:
        c["advisory"] = c["name"].rsplit(".", 1)[-1].split("@")[0] in advisory
    failed = [c for c in checks if not c["ok"] and not c["advisory"]]
    notes = [c for c in checks if not c["ok"] and c["advisory"]]
    verdict = "PASS" if not failed else "FAIL"
    for label, rows in (("NOTE", notes), ("FAIL", failed)):
        for c in rows:
            print("GATE %s %s %s value %s limit %s (%s)" % (stage, label, c["name"], c["value"], c["limit"], c["kind"]))
    print("GATE %s %s checks %d failed %d notes %d" % (stage, verdict, len(checks), len(failed), len(notes)), flush=True)
    if out:
        Path(out).write_text(json.dumps({"stage": stage, "verdict": verdict, "failed": failed, "notes": notes,
                                         "checks": checks}, indent=1))
    return 0 if not failed else 3


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "quick", "mujoco"))
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    limits = json.loads(Path(args.thresholds).read_text())[args.stage]
    if args.stage == "train":
        checks = gate_train(Path(args.inputs[0]).read_text(errors="replace"), limits)
    elif args.stage == "quick":
        checks = gate_quick(json.loads(Path(args.inputs[0]).read_text()), limits)
    else:
        checks = gate_mujoco([(p, json.loads(Path(p).read_text())) for p in args.inputs], limits)
    return report(args.stage, checks, args.out, limits.get("advisory", ()))


if __name__ == "__main__":
    sys.exit(main())
