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
    if value is None or not math.isfinite(value):
        ok = False
    elif kind == "max":
        ok = value <= limit
    else:
        ok = value >= limit
    checks.append({"name": name, "value": value, "limit": limit, "kind": kind, "ok": ok})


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
    for cell in limits["cells"]:
        row = result.get(cell)
        if row is None:
            checks.append({"name": cell + ".present", "value": None, "limit": None, "kind": "present", "ok": False})
            continue
        command = row["command"]
        check(checks, cell + ".failed_env_fraction", row["failed_env_fraction"], limits["failed_env_fraction_max"], "max")
        check(checks, cell + ".err_vx", row["err_vx"], limits["err_vx_max"], "max")
        check(checks, cell + ".err_wz", row["err_wz"], limits["err_wz_max"], "max")
        motion = (row.get("motion") or {}).get("per_channel") or {}
        if not motion:
            checks.append({"name": cell + ".motion", "value": None, "limit": None, "kind": "present", "ok": False})
            continue
        standing = all(abs(v) < 1e-9 for v in command)
        for joint, m in motion.items():
            label = cell + "." + joint.replace("_joint", "")
            if joint in ("base_roll", "base_pitch"):
                check(checks, label + ".p2p", m["p2p_rad"], limits["base_tilt_p2p_max_rad"], "max")
                continue
            if standing:
                check(checks, label + ".p2p_standing", m["p2p_rad"], limits["stop_p2p_max_rad"], "max")
            if m.get("p2p_over_reference") is not None:
                check(checks, label + ".swing_over_reference", m["p2p_over_reference"],
                      limits["swing_over_reference_max"], "max")
            if m["p2p_rad"] >= limits["fast_power_min_p2p_rad"]:
                check(checks, label + ".fast_power_frac", m["fast_power_frac"], limits["fast_power_frac_max"], "max")
            if "mean_minus_target_rad" in m:
                check(checks, label + ".offset_from_target", abs(m["mean_minus_target_rad"]),
                      limits["arm_offset_max_rad"], "max")
    return checks


def gate_mujoco(results, limits):
    checks = []
    for path, result in results:
        label = Path(path).stem
        checks.append({"name": label + ".no_fall", "value": float(bool(result.get("fall_detected"))), "limit": 0.0,
                       "kind": "max", "ok": not result.get("fall_detected") and result.get("status") == "timeout"})
        tilt = max(result.get("roll_abs_max_deg", float("nan")), result.get("pitch_abs_max_deg", float("nan")))
        check(checks, label + ".tilt_abs_max_deg", tilt, limits["tilt_abs_max_deg"], "max")
        for i, segment in enumerate(result.get("segments", [])):
            check(checks, "%s.seg%d.err_vx" % (label, i), abs(segment["err_vx"]), limits["err_vx_max"], "max")
            check(checks, "%s.seg%d.err_wz" % (label, i), abs(segment["err_wz"]), limits["err_wz_max"], "max")
    if not results:
        checks.append({"name": "results", "value": None, "limit": None, "kind": "present", "ok": False})
    return checks


def report(stage, checks, out):
    failed = [c for c in checks if not c["ok"]]
    verdict = "PASS" if not failed else "FAIL"
    for c in failed:
        print("GATE %s FAIL %s value %s limit %s (%s)" % (stage, c["name"], c["value"], c["limit"], c["kind"]))
    print("GATE %s %s checks %d failed %d" % (stage, verdict, len(checks), len(failed)), flush=True)
    if out:
        Path(out).write_text(json.dumps({"stage": stage, "verdict": verdict, "failed": failed, "checks": checks}, indent=1))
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
    return report(args.stage, checks, args.out)


if __name__ == "__main__":
    sys.exit(main())
