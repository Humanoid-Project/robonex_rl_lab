from __future__ import annotations

import math
from pathlib import Path
import time

import can
from robonex_sdk_py.robot.buses import bus_map_path
from robonex_sdk_py.robot.joints import ACTUATED_JOINTS, ALL_MOTORS, JOINT_BY_ID, MOTOR_BY_ID
from robonex_sdk_py.robstride.specs import MOTOR_SPECS

from robot_defs.robot import CONTROL_GAINS_BY_ID, VER3, VER3_MODELS

VARIANT_IDS = {name: tuple(model.motor_ids) for name, model in VER3_MODELS.items()}
ROBOT_VARIANTS = {name: name for name in VARIANT_IDS}
VER2_NAMES = ("ver2", "ver2_edu", "edu", "ver2_pro", "ver2_max", "pro", "max")
VER2_NOTE = "not driven by robonex-deploy on robonex-sdk-python 3 (one robot generation per SDK major; Ver.3 only)"
LEG_MOTOR_IDS = tuple(joint.motor_id for joint in ACTUATED_JOINTS)
GROUP_ORDER = ("left_leg", "right_leg", "head", "left_arm", "right_arm")
GROUP_ALIASES = {
    **{group: (group,) for group in GROUP_ORDER},
    "legs": ("left_leg", "right_leg"),
    "arms": ("left_arm", "right_arm"),
}
MOTOR_BY_NAME = {
    name: MOTOR_BY_ID[motor_id]
    for model in VER3_MODELS.values()
    for motor_id, joint_name in model.names_by_id.items()
    for name in (joint_name, joint_name.removesuffix("_joint"))
}
MOTOR_BY_NAME.update({joint.hardware_name: joint for joint in ALL_MOTORS})
SYS_NET = Path("/sys/class/net")
CAN_BITRATE = 1000000
FOREIGN_TRAFFIC_WAIT_S = 0.5
FOREIGN_HAND_CHECK = "ps -eo pid,lstart,tty,args | grep -E 'python|candump|cansend' | grep -v grep"
PLACEHOLDER_LIMIT_MOTOR_IDS = tuple(sorted(motor_id for motor_id in MOTOR_BY_ID if motor_id not in JOINT_BY_ID))
CAD_LIMIT_MOTOR_IDS = (17, 18, 19, 22, 23, 24, 27)
PLACEHOLDER_CONSENT_FLAG = "--allow-placeholder-limits"


class PlaceholderLimitError(ValueError):
    pass


def limit_status(motor_id):
    if motor_id in CAD_LIMIT_MOTOR_IDS:
        return "cad"
    if motor_id in PLACEHOLDER_LIMIT_MOTOR_IDS:
        return "placeholder"
    if motor_id in JOINT_BY_ID:
        return "measured"
    raise ValueError(f"motor ID {motor_id} is not a registered motor")


def placeholder_motor_ids(motor_ids):
    return tuple(sorted({motor_id for motor_id in motor_ids if limit_status(motor_id) != "measured"}))


def require_placeholder_consent(motor_ids, allowed):
    found = placeholder_motor_ids(motor_ids)
    if found and not allowed:
        ids = ", ".join(str(motor_id) for motor_id in found)
        raise PlaceholderLimitError(
            f"motor IDs {ids} have placeholder limits (not measured); "
            f"pass {PLACEHOLDER_CONSENT_FLAG} to move them inside those limits"
        )
    return found


def variant_name(value):
    if value in VER2_NAMES:
        raise ValueError(f"{value} is {VER2_NOTE}")
    if value not in VARIANT_IDS:
        raise ValueError(f"unknown robot variant {value!r} (known: {', '.join(VARIANT_IDS)})")
    return value


def resolve_variant():
    return VER3.name, "robonex-sdk-python 3 (Ver.3 only)"


def add_placeholder_consent_flag(parser):
    parser.add_argument(
        PLACEHOLDER_CONSENT_FLAG,
        dest="allow_placeholder_limits",
        action="store_true",
        help=(
            "Allow arm and head motors (IDs 16-27), whose limits are not measured yet (CAD contact edges or placeholders), to be enabled "
            "and moved inside those limits; without it any such motor is refused before a CAN bus is opened"
        ),
    )


def motion_gate(motor_ids, allow_placeholder_limits):
    from robonex_can import refuse_blocked_motors

    refuse_blocked_motors(motor_ids)
    return placeholder_consent(motor_ids, allow_placeholder_limits)


def placeholder_consent(motor_ids, allowed):
    try:
        found = require_placeholder_consent(motor_ids, allowed)
    except PlaceholderLimitError as error:
        raise RuntimeError(f"{error}. Motors will not be enabled.") from None
    if found:
        print(f"Placeholder : motor IDs {format_ids(found)} move inside placeholder limits ({PLACEHOLDER_CONSENT_FLAG})")
    return found


def format_ids(motor_ids):
    ids = sorted(set(motor_ids))
    if not ids:
        return "none"
    runs = []
    start = previous = ids[0]
    for mid in ids[1:]:
        if mid == previous + 1:
            previous = mid
            continue
        runs.append((start, previous))
        start = previous = mid
    runs.append((start, previous))
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in runs)


SELECTION_WORDS = f"motor IDs, groups ({', '.join([*GROUP_ALIASES, 'all'])}) or joint names (e.g. left_knee_pitch)"


def selection_help():
    return f"{SELECTION_WORDS[0].upper()}{SELECTION_WORDS[1:]}; mix freely. Default: the 12 leg motors"


def _token_ids(token, variant, variant_ids):
    word = token.strip().lower()
    if word == "all":
        return set(variant_ids)
    if word in GROUP_ALIASES:
        groups = GROUP_ALIASES[word]
        ids = {joint.motor_id for joint in ALL_MOTORS if joint.group in groups and joint.motor_id in variant_ids}
        if not ids:
            raise ValueError(f"{variant} has no {word} motors (its motors: {format_ids(variant_ids)})")
        return ids
    if word in MOTOR_BY_NAME:
        return {MOTOR_BY_NAME[word].motor_id}
    try:
        return {int(word, 0)}
    except ValueError:
        raise ValueError(f"unknown motor selection {token!r}; use {SELECTION_WORDS}") from None


def resolve_motor_ids(tokens, variant):
    variant_ids = set(VARIANT_IDS[variant])
    if not tokens:
        return list(LEG_MOTOR_IDS)
    ids = set()
    for token in tokens:
        ids |= _token_ids(token, variant, variant_ids)
    outside = sorted(ids - variant_ids)
    if outside:
        raise ValueError(
            f"motor ID {format_ids(outside)} is not on {variant}; {variant} has {format_ids(variant_ids)}"
        )
    return sorted(ids)


def check_gain_table():
    missing = [joint.motor_id for joint in ALL_MOTORS if joint.motor_id not in CONTROL_GAINS_BY_ID]
    if missing:
        raise RuntimeError(f"robot_defs has no gain entry for motor ID {format_ids(missing)}")


def bench_gains(motor_ids, scale=1.0):
    kp_by_motor, kd_by_motor, capped = {}, {}, []
    for mid in motor_ids:
        joint = MOTOR_BY_ID[mid]
        spec = MOTOR_SPECS[joint.motor_model]
        kp, kd = CONTROL_GAINS_BY_ID[mid]
        kp_by_motor[mid] = min(kp * scale, spec.kp_max)
        kd_by_motor[mid] = min(kd * scale, spec.kd_max)
        if kp * scale > spec.kp_max or kd * scale > spec.kd_max:
            capped.append(mid)
    return kp_by_motor, kd_by_motor, capped


def placeholder_ids(motor_ids):
    found = set(placeholder_motor_ids(motor_ids))
    return [mid for mid in motor_ids if mid in found]


def bus_plan(motor_ids):
    plan = {}
    for mid in sorted(motor_ids):
        joint = MOTOR_BY_ID[mid]
        entry = plan.setdefault(joint.channel, {})
        entry.setdefault(joint.group, []).append(mid)
    return dict(sorted(plan.items()))


def channel_state(channel, interface="socketcan", sys_net=SYS_NET):
    if interface != "socketcan":
        return "ok"
    device = Path(sys_net) / channel
    if not device.exists():
        return "missing"
    try:
        flags = int((device / "flags").read_text().strip(), 16)
    except (OSError, ValueError):
        return "ok"
    return "ok" if flags & 0x1 else "down"


def channel_packets(channel, sys_net=SYS_NET):
    statistics = Path(sys_net) / channel / "statistics"
    return tuple(int((statistics / name).read_text().strip()) for name in ("tx_packets", "rx_packets"))


def foreign_traffic_lines(motor_ids, interface="socketcan", sys_net=SYS_NET, wait_s=FOREIGN_TRAFFIC_WAIT_S,
                          sleep=time.sleep):
    if interface != "socketcan":
        return []
    channels = [channel for channel in bus_plan(motor_ids) if (Path(sys_net) / channel).exists()]
    if not channels:
        return []
    before = {}
    lines = []
    for channel in channels:
        try:
            before[channel] = channel_packets(channel, sys_net)
        except (OSError, ValueError) as error:
            lines.append(f"{channel}: cannot read tx/rx packet counters ({error})")
    sleep(wait_s)
    for channel, (tx0, rx0) in before.items():
        try:
            tx1, rx1 = channel_packets(channel, sys_net)
        except (OSError, ValueError) as error:
            lines.append(f"{channel}: cannot read tx/rx packet counters ({error})")
            continue
        if tx1 != tx0 or rx1 != rx0:
            lines.append(
                f"{channel}: {(tx1 - tx0) / wait_s:.0f} tx/s, {(rx1 - rx0) / wait_s:.0f} rx/s "
                "while this program has not opened it"
            )
    return lines


def check_foreign_traffic(motor_ids, interface="socketcan", allow=False, sys_net=SYS_NET,
                          wait_s=FOREIGN_TRAFFIC_WAIT_S, sleep=time.sleep):
    lines = foreign_traffic_lines(motor_ids, interface, sys_net, wait_s, sleep)
    if not lines:
        return []
    text = (
        "CAN traffic before this program opened the bus (another program is using it):\n  "
        + "\n  ".join(lines)
        + f"\n  Find it by hand: {FOREIGN_HAND_CHECK}"
    )
    if not allow:
        raise RuntimeError(
            text + "\n  Stop that program first; --allow-foreign-readers runs anyway (bench use only)."
        )
    print("Warning: " + text + "\n  Continuing because of --allow-foreign-readers.")
    return lines


def up_command(channel):
    return f"sudo ip link set {channel} up type can bitrate {CAN_BITRATE}"


def channel_fix_lines(channel, groups, state):
    users = ", ".join(f"{group} {format_ids(ids)}" for group, ids in groups.items())
    reason = {
        "missing": f"no such interface on this machine (adapter unplugged, or wrong name in {bus_map_path()})",
        "down": "interface is down",
    }.get(state, state)
    return [f"{channel}: {reason}; needed by {users}", f"    {up_command(channel)}"]


def channel_problems(motor_ids, interface="socketcan", sys_net=SYS_NET):
    lines = []
    for channel, groups in bus_plan(motor_ids).items():
        state = channel_state(channel, interface, sys_net)
        if state != "ok":
            lines.extend(channel_fix_lines(channel, groups, state))
    return lines


def open_checked(open_hardware, motor_ids, interface, host_id, sys_net=SYS_NET):
    problems = channel_problems(motor_ids, interface, sys_net)
    if problems:
        raise RuntimeError("CAN channel not ready:\n  " + "\n  ".join(problems))
    try:
        return open_hardware(motor_ids, interface, host_id)
    except (OSError, can.CanError) as error:
        lines = []
        for channel, groups in bus_plan(motor_ids).items():
            lines.extend(channel_fix_lines(channel, groups, "could not be opened"))
        raise RuntimeError(f"Could not open CAN ({error}):\n  " + "\n  ".join(lines)) from None


def sim_state(motor_id, actuator_ids):
    return "ok" if motor_id in actuator_ids else "not in sim"


def print_banner(variant, source, motor_ids, actuator_ids, model_name, not_in_sim="not simulated",
                 interface="socketcan", sys_net=SYS_NET):
    variant_ids = VARIANT_IDS[variant]
    print(f"Robot       : {variant} (from {source})")
    print(f"Variant has : {format_ids(variant_ids)}")
    print(f"Selected    : {format_ids(motor_ids)} ({len(motor_ids)} motors)")
    print(f"CAN buses   : (map {bus_map_path()})")
    for channel, groups in bus_plan(motor_ids).items():
        users = ", ".join(f"{group} {format_ids(ids)}" for group, ids in groups.items())
        state = channel_state(channel, interface, sys_net)
        print(f"  {channel:<6} ← {users}" + ("" if state == "ok" else f"  [{state}]"))
    unmodelled = sorted(mid for mid in variant_ids if mid not in actuator_ids)
    if unmodelled:
        print(f"WARNING     : {model_name} has no actuator for {len(unmodelled)} {variant} motor(s): "
              f"{format_ids(unmodelled)}")
    not_simulated = [mid for mid in motor_ids if mid not in actuator_ids]
    if not_simulated:
        print(f"Not in sim  : {len(not_simulated)} selected — {format_ids(not_simulated)} ({not_in_sim})")
    placeholders = placeholder_ids(motor_ids)
    if placeholders:
        cad = [mid for mid in placeholders if limit_status(mid) == "cad"]
        guessed = [mid for mid in placeholders if mid not in cad]
        print(f"PLACEHOLDER : limits of ID {format_ids(placeholders)} are not measured "
              f"(CAD contact edges: {format_ids(cad)}; placeholders: {format_ids(guessed)}); kp/kd from robot_defs")


def print_table(headers, rows, indent="  "):
    widths = [max([len(str(header))] + [len(str(row[i])) for row in rows]) for i, header in enumerate(headers)]
    for line in (headers, *rows):
        cells = [
            f"{str(cell):<{widths[i]}}" if i == 1 else f"{str(cell):>{widths[i]}}"
            for i, cell in enumerate(line)
        ]
        print(indent + " ".join(cells).rstrip())


def deg_text(radians, width=8):
    if radians is None:
        return "--"
    return f"{math.degrees(radians):+{width}.2f}deg"
