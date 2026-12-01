# deploy

## Setup
```bash
# Example
cd ~/humanoid_project
git clone https://github.com/Humanoid-Project/robonex_rl_lab.git
git clone https://github.com/Humanoid-Project/robonex_description.git robonex-description
git clone --branch v2.8.0 https://github.com/Humanoid-Project/robonex_sdk_python.git robonex-common
cd robonex_rl_lab/deploy
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ln -s <policy folder> policies
```

`robonex-sdk-python` is pinned in `requirements.txt` — see [`robonex_sdk_python/README.md`](https://github.com/Humanoid-Project/robonex_sdk_python/blob/v3.2.1/README.md). The `robonex-common` checkout (sibling or `ROBONEX_COMMON_ROOT`) is only hashed against the manifest's `common_sha256`, never imported.

<br>

## Structure

```text
deploy/
├── README.md
├── requirements.txt
├── policies/
├── results/
├── sim2sim/
│   ├── isaac2mujoco.py
│   ├── mujoco_bridge.py
│   └── tests/
├── sim2real/
│   ├── isaac2real.py
│   ├── safety.py
│   ├── bench.py
│   ├── gravity_bc.py
│   ├── robonex_can.py
│   ├── robot_defs/
│   │   ├── robot.py
│   │   ├── ver3.py
│   │   ├── contract.py
│   │   ├── runtime.py
│   │   └── paths.py
│   ├── tools/
│   │   └── analysis/
│   │       ├── scenario_metrics.py
│   │       ├── telemetry_rerun.py
│   │       └── timing_report.py
│   └── tests/
├── etc/
│   └── mujoco_real_bridge/
│       ├── mujoco_to_real.py
│       ├── real_to_mujoco.py
│       ├── slider_sender.py
│       ├── slider_link.py
│       └── tests/
└── sysid/
    ├── joint_probe.py
    ├── analyze_probe.py
    └── tests/
```

<br>

## Tests

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `ROBONEX_DESCRIPTION_ROOT` | No | Sibling `robonex-description` | robonex-description checkout for the MuJoCo scenes |
| `ROBONEX_COMMON_ROOT` | No | Sibling `robonex-common` | robonex-common checkout hashed against `common_sha256` |
| `ROBONEX_METRICS_BASELINE` | No | - | Unmodified `isaac2mujoco.py` for the trace append-only check |

```bash
# Example
cd ~/humanoid_project/robonex_rl_lab/deploy
source .venv/bin/activate
python -m pytest -q

python -m pytest -q sim2real/tests
```

<br>

## sim2sim

### `isaac2mujoco.py`

Runs a Ver.3 policy in MuJoCo with the deploy PD (`robot_defs` kp/kd per motor ID) on the 12 policy joints and the 12 held arm/neck joints. The manifest next to the policy is checked first (policy file, MuJoCo bundle, action contract, `robonex-common` source); a non-`ver3` manifest is refused.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--policy` | `Required` | ONNX policy path |
| - | `--output` | - | JSON output path |
| - | `--duration` | Until the viewer closes | Stop after this many simulated seconds |
| - | `--headless` | Off | Run without a viewer; requires `--duration` |
| - | `--vx` / `--vy` / `--wz` | `0.3` / `0.0` / `0.0` | Constant velocity command (m/s, m/s, rad/s) |
| - | `--scenario` | - | Command schedule `T:VX,VY,WZ;...` in seconds; replaces `--vx/--vy/--wz` |
| - | `--trace` | - | Per-policy-step CSV trace for `scenario_metrics.py` |
| - | `--metrics-settle-s` | `1.0` | Seconds excluded at the start of each constant-command metrics segment |
| - | `--slew-limit` | Off | Pass targets through the deploy slew limiter (6 rad/s, 120 rad/s²) |
| - | `--joint-friction` | Model value | Coulomb friction on the 12 motor joints, RS02 then RS03 (N·m) |
| - | `--match-isaac` | Off | Robot-robot collisions off and passive-joint damping 0, as in the Isaac model |
| - | `--hip-yaw-kp` | `robot_defs` | Hip-yaw position gain override (diagnostic) |
| - | `--hip-yaw-backlash` | - | Hip-yaw free play in rad, no torque inside it (diagnostic) |

```bash
# Example
cd ~/humanoid_project/robonex_rl_lab/deploy
source .venv/bin/activate

python3 sim2sim/isaac2mujoco.py \
  --policy policies/<run>/policy.onnx

# Keyboard walk with the deploy slew limiter and measured joint friction
python3 sim2sim/isaac2mujoco.py \
  --policy policies/<run>/policy.onnx \
  --vx 0.0 \
  --slew-limit \
  --joint-friction 0.14 0.47

# Fixed command scenario with a trace, no viewer
python3 sim2sim/isaac2mujoco.py \
  --policy policies/<run>/policy.onnx \
  --headless \
  --duration 60 \
  --scenario "0:0,0,0;5:0.1,0,0;15:0.2,0,0;25:0.3,0,0;35:0,0,0;40:0,0.15,0;48:0,0,0.3;56:0,0,0" \
  --slew-limit \
  --joint-friction 0.14 0.47 \
  --trace /tmp/scenario_trace.csv \
  --output /tmp/sim2sim.json
```

<br>

## sim2real

Hardware tools drive `ver3` only; CAN channels from `~/.config/robonex/bus_map.json` (default below). Arm and head limits (`16`–`27`) are unmeasured, so a tool that enables any of them needs `--allow-placeholder-limits`; RS10P `17` / `22` are refused (stop and parameter-read frames only).

| ID | Joint | Group | Model | Default CAN |
| --- | --- | --- | --- | --- |
| `1`–`6` | `left_hip_yaw` … `left_ankle_lower` | `left_leg` | rs02/rs03 | `can0` |
| `7`–`12` | `right_hip_yaw` … `right_ankle_lower` | `right_leg` | rs02/rs03 | `can1` |
| `13`–`15` | reserved | `waist` | - | - |
| `16`–`20` | `left_shoulder_pitch`, `left_shoulder_roll`, `left_shoulder_yaw`, `left_elbow`, `left_wrist_roll` | `left_arm` | rs02, rs10p, rs00, rs00, rs05 | `can2` |
| `21`–`25` | `right_shoulder_pitch`, `right_shoulder_roll`, `right_shoulder_yaw`, `right_elbow`, `right_wrist_roll` | `right_arm` | rs02, rs10p, rs00, rs00, rs05 | `can3` |
| `26`–`27` | `neck_yaw`, `neck_pitch` (`28` reserved) | `head` | rs05 | `can4` |

### `isaac2real.py`

Runs a Ver.3 policy on the 12 leg motors and holds the 12 arm/neck motors (`16`–`27`) at their hold pose, or previews it read-only with `--read`.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--policy` | `Required` | ONNX policy path (manifest next to it) |
| - | `--read` | Off | Read-only preview; no motor is commanded |
| - | `--vx` / `--vy` / `--wz` | `0.0` | Constant velocity command inside the trained envelope |
| - | `--keyboard` | Off | Steer the command with w/s, q/e, a/d, SPACE |
| - | `--gravity-bc` | Off | Policy gravity = AHRS projected gravity rotated by a slow bias correction (40-tick window, 1 s low-pass, ≤ 8° per axis); refused for a policy without `projected_gravity` or not at 50 Hz |
| - | `--telemetry` | Off | Per-step CSV plus `_arrays.npz` and, live only, `_phases.csv` and `_meta.json`; no path = timestamped file under `results/isaac2real`; an existing file is never overwritten |
| - | `--log` | Off | Save terminal output; no path = timestamped file under `results/isaac2real` |
| - | `--gain-scale` | `1.0` | Fraction of the trained per-joint gains |
| - | `--ankle-gain-scale` | `1.0` | Extra factor 1–2 on the four ankle motors' kp and kd (diagnostic; trained at 1.0) |
| - | `--max-tilt-deg` | `40` | Trunk tilt stop |
| - | `--approach-tolerance-deg` | `1.0` | Default-pose tolerance before policy control |
| - | `--fresh-feedback` | Off | Repeat each motor's last MIT frame at the start of every tick and wait up to 5 ms for the replies |
| - | `--allow-foreign-readers` | Off | Start even when the CAN channels already carry traffic; warn instead of refusing (bench only) |
| - | `--allow-placeholder-limits` | Off | Allow the arm and head motors `16`–`27` to be enabled inside their unmeasured limits |

```bash
# Example
cd ~/humanoid_project/robonex_rl_lab/deploy
source .venv/bin/activate

python3 sim2real/isaac2real.py \
  --policy policies/<run>/policy.onnx \
  --allow-placeholder-limits \
  --keyboard \
  --approach-tolerance-deg 5 \
  --telemetry \
  --log

# Read-only timing capture, no motor commanded
python3 sim2real/isaac2real.py \
  --policy policies/<run>/policy.onnx \
  --read \
  --telemetry

# Read-only gravity bias-correction capture, no motor commanded
python3 sim2real/isaac2real.py \
  --policy policies/<run>/policy.onnx \
  --read \
  --gravity-bc \
  --telemetry \
  --log
```

| Output | Description |
| --- | --- |
| `<stamp>_live_telemetry.csv` | Per-step feedback age, position, velocity, torque, temperature, fault and mode per motor, raw and fed-back action, target, commanded position, slew velocity, IMU vectors, loop and IMU timing columns, `stop_reason` last |
| `gravity_bc_*` | `--gravity-bc` only: corrected gravity the policy saw, correction about base x and y, window full; `gravity_*` stay the raw AHRS gravity |
| `*_arrays.npz` | Per-step `obs` (235), `raw_action`, `policy_action`, `targets`, `pos`, `vel`, `torque`, `gyro`, `gravity`, `velocity_command`, `commanded`, `t_s`, `wall_time`, `step`; first 60000 steps |
| `*_phases.csv` | Live only: per-joint feedback at enable, every approach tick and every brake cycle (100 Hz) |
| `*_meta.json` | Policy identity, settings, saved motor parameters, git state, CAN and IMU counters; `end` holds the exit reason, approach errors, shutdown report and run statistics |
| `<stamp>_read_telemetry.csv` | `--read`: observation, action, targets and IMU timing per step |

<br>

### `scenario_metrics.py`

Per-command-segment metrics for hardware telemetry and `isaac2mujoco.py` traces: speed (sim only), heading drift, yaw-rate oscillation, roll/pitch, joint tracking, torque.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `csv` | `Required` | One or more `*_live_telemetry.csv` or sim trace CSVs |
| - | `--settle` | `2.0` | Seconds skipped after every command change |
| - | `--min-ramp` | `0.999` | Hardware rows with a lower policy ramp are skipped |
| - | `--output` | - | JSON output path |

```bash
# Example
python3 sim2real/tools/analysis/scenario_metrics.py \
  results/isaac2real/<stamp>_live_telemetry.csv \
  --output /tmp/metrics.json
```

<br>

### `telemetry_rerun.py`

Laptop-only Rerun view of an `isaac2real.py --telemetry` recording: joint position / command / target, tracking error, torque, temperature, velocity, feedback age, IMU, loop timing, phases, stop rows and the `_meta.json` run info, with optional `isaac2mujoco.py --trace` CSVs on `policy_time`. Needs `rerun-sdk` in the laptop venv (not in `requirements.txt`, not on the robot computer); reads the inputs only.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `telemetry` | - | `*_live_telemetry.csv` (optional when `--sim` is given) |
| - | `--sim` | - | `isaac2mujoco.py --trace` CSV, repeatable |
| - | `--out` | `<telemetry stem>.rrd`; none with `--spawn` | Output `.rrd`; an existing file is refused |
| - | `--spawn` | Off | Open the Rerun viewer directly |

```bash
# Example
.venv/bin/pip install rerun-sdk
python3 sim2real/tools/analysis/telemetry_rerun.py \
  results/isaac2real/<stamp>_live_telemetry.csv
rerun results/isaac2real/<stamp>_live_telemetry.rrd

python3 sim2real/tools/analysis/telemetry_rerun.py \
  results/isaac2real/<stamp>_live_telemetry.csv \
  --sim /tmp/scenario_trace.csv \
  --spawn
```

<br>

### `timing_report.py`

IMU host age, host age per window and its slope, device-vs-host clock rate, seq gaps, tick period jitter and per-joint feedback age from an `isaac2real.py --telemetry` CSV; stop rows are skipped, and a file with only stop rows or missing timing columns exits 1.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `csv` | `Required` | One or more `*_live_telemetry.csv` or `*_read_telemetry.csv` |
| - | `--d0-ms` | - | Fixed IMU delay before the host stamp (ms, ≥ 0); omitted prints the bound as a function of d0 |
| - | `--budget-ms` | `15.0` | Trained IMU age range upper end (ms, > 0) |
| - | `--floor-ms` | `2.5` | Trained IMU age range lower end (ms, ≥ 0) |
| - | `--window` | `5.0` | Host age window (s, > 0) |
| - | `--output` | - | JSON output path |

```bash
# Example
python3 sim2real/tools/analysis/timing_report.py \
  results/isaac2real/<stamp>_read_telemetry.csv

python3 sim2real/tools/analysis/timing_report.py \
  results/isaac2real/<stamp>_live_telemetry.csv \
  --d0-ms 3.5 \
  --output /tmp/timing.json
```

<br>

## etc/mujoco_real_bridge

Bench tools between the MuJoCo fixed scene and the real motors. The bench tools turn torque-motor actuators of the fixed scene into position servos at load (sliders are joint angles); motors without a MuJoCo actuator show `not in sim`.

### `mujoco_to_real.py`

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--motor-id` | `legs` (`1`–`12`) | IDs, groups (`left_leg`, `right_leg`, `head`, `left_arm`, `right_arm`, `legs`, `arms`, `all`) or joint names (`left_knee_pitch`); `not in sim` motors are moved to zero and held |
| - | `--remote` | - | Host running `slider_sender.py`; no viewer here, slider targets come over UDP port `47021` |
| - | `--dry-run` | Off | Print variant, buses and the per-motor kp/kd/limit table, then exit; no CAN bus is opened |
| - | `--allow-foreign-readers` | Off | Start even when the CAN channels already carry traffic; warn instead of refusing |
| - | `--allow-placeholder-limits` | Off | Allow the arm and head motors `16`–`27` to be enabled inside their unmeasured limits |

```bash
# Example
cd ~/humanoid_project/robonex_rl_lab/deploy
source .venv/bin/activate

python3 etc/mujoco_real_bridge/mujoco_to_real.py --dry-run
python3 etc/mujoco_real_bridge/mujoco_to_real.py --dry-run --motor-id all

python3 etc/mujoco_real_bridge/mujoco_to_real.py
python3 etc/mujoco_real_bridge/mujoco_to_real.py --motor-id left_leg
python3 etc/mujoco_real_bridge/mujoco_to_real.py --motor-id 4
python3 etc/mujoco_real_bridge/mujoco_to_real.py --motor-id head --allow-placeholder-limits

# Jetson without a display (run inside tmux)
python3 etc/mujoco_real_bridge/mujoco_to_real.py --remote <laptop-ip>
```

<br>

### `slider_sender.py`

Runs the MuJoCo Control sliders on a computer with a display and sends them to `mujoco_to_real.py --remote`; opens no CAN bus.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--robot-host` | `Required` | Robot computer running `mujoco_to_real.py --remote <this computer>` |
| - | `--robot` | `ver3` | Robot variant; only `ver3` |
| - | `--rate` | `50` | Send rate in Hz (10–200) |

```bash
# Example
cd ~/humanoid_project/robonex_rl_lab/deploy
source .venv/bin/activate

python3 etc/mujoco_real_bridge/slider_sender.py --robot-host <jetson-ip>
```

<br>

### `real_to_mujoco.py`

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--motor-id` | `legs` (`1`–`12`) | Same selection as `mujoco_to_real.py`; `not in sim` motors are read and printed only |
| - | `--once` | Off | Read once, print one table, exit; no viewer, no stop frame |

```bash
# Example
python3 etc/mujoco_real_bridge/real_to_mujoco.py
python3 etc/mujoco_real_bridge/real_to_mujoco.py --motor-id 4
python3 etc/mujoco_real_bridge/real_to_mujoco.py --motor-id head

python3 etc/mujoco_real_bridge/real_to_mujoco.py --once
python3 etc/mujoco_real_bridge/real_to_mujoco.py --once --motor-id all
```

<br>

## sysid

### `joint_probe.py`

Drives ONE motor of a hung robot around its current position and logs feedback at the command rate; refuses a PD torque demand (kp × amplitude) above the motor's continuous rating.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--motor-id` | `Required` | The single `ver3` motor to move |
| - | `--profile` | `Required` | `step` (latency), `triangle` (hysteresis), `chirp` (frequency response) |
| - | `--amplitude` | `0.05` | rad, at most 0.15 |
| - | `--duration` | `20.0` | s, at most 120 |
| - | `--hold` | `1.0` | step: seconds per level |
| - | `--period` | `10.0` | triangle: seconds per cycle |
| - | `--f0` / `--f1` | `0.2` / `5.0` | chirp: start / end frequency (Hz) |
| - | `--rate` | `200.0` | Command and feedback rate (Hz), 50–250 |
| - | `--gain-scale` | `1.0` | Fraction of the walking gains |
| - | `--output` | `results/sysid/<stamp>_id<ID>_<profile>.csv` | CSV path (never overwritten) |
| - | `--allow-foreign-readers` | Off | Start even when the CAN channel already carries traffic; warn instead of refusing |
| - | `--allow-placeholder-limits` | Off | Allow an arm or head motor (`16`–`27`) inside its unmeasured limits |

```bash
# Example
python3 sysid/joint_probe.py --motor-id 1 --profile step --amplitude 0.05
python3 sysid/joint_probe.py --motor-id 1 --profile triangle --amplitude 0.05 --period 10 --duration 30
python3 sysid/joint_probe.py --motor-id 1 --profile chirp --amplitude 0.03 --f0 0.2 --f1 5 --duration 40
python3 sysid/joint_probe.py --motor-id 27 --profile step --amplitude 0.05 --allow-placeholder-limits
```

<br>

### `analyze_probe.py`

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `csv` | `Required` | One or more `joint_probe.py` recordings |
| - | `--threshold-deg` | `0.2` | Step: motion-onset threshold |
| - | `--output` | - | JSON output path |

```bash
# Example
python3 sysid/analyze_probe.py results/sysid/*_id1_*.csv --output /tmp/probe.json
```

<br>

## License

Part of robonex_rl_lab: licensed under the [PolyForm Noncommercial License 1.0.0](../LICENSE). Copyright 2026 RoboNex. See [NOTICE](../NOTICE).
