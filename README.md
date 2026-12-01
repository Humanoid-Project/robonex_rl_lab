# RoboNex RL Lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-5.1.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-2.3.2-silver)](https://isaac-sim.github.io/IsaacLab)
[![License](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-yellow.svg)](https://polyformproject.org/licenses/noncommercial/1.0.0)

## Overview

This project provides reinforcement learning environments for RoboNex humanoid robots, built on top of
[IsaacLab](https://github.com/isaac-sim/IsaacLab).

Currently supports RoboNex **Ver.2** (12-DoF legs) and **Ver.3** (12-DoF legs, 5-DoF arms, 2-DoF neck).

| Task | Robot | Description |
| --- | --- | --- |
| `RoboNex-Ver2-Locomotion-v0` | Ver.2 | Velocity tracking on flat ground |
| `RoboNex-Ver3-Locomotion-v1` | Ver.3 | Velocity tracking with a terrain curriculum (rough ground, slopes, steps); the policy also drives the 10 arm joints |

<!--
<div align="center">

| <div align="center"> Isaac Lab </div> | <div align="center"> MuJoCo </div> | <div align="center"> Physical </div> |
| --- | --- | --- |
| <img src="TODO_isaaclab.gif" width="240px"> | <img src="TODO_mujoco.gif" width="240px"> | <img src="TODO_physical.gif" width="240px"> |

</div>
-->

<br>

## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)
  (tested with Isaac Sim 5.1.0, Isaac Lab 2.3.2 on Ubuntu 22.04).
- Install the RoboNex RL Lab environments.

  - Clone this repository and the robot description side by side, outside the `IsaacLab` directory:

    ```bash
    git clone https://github.com/Humanoid-Project/robonex_rl_lab.git
    git clone https://github.com/Humanoid-Project/robonex-description.git
    ```
  - Use a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    conda activate isaacsim
    python -m pip install -e robonex_rl_lab/source/robonex_rl_lab
    ```

    `robonex-common` is installed with it at the version pinned by `ROBONEX_COMMON_VERSION` in `robot_contract_v2.py`.
- Prepare the robot model files

  - The USD files are not in git. Build them from the URDF in `robonex-description` (closed loops are added in a second step):

    ```bash
    cd robonex-description
    ~/IsaacLab/isaaclab.sh -p ~/IsaacLab/scripts/tools/convert_urdf.py \
      $PWD/ver3/isaac/full/closed_loop_mesh/robonex_ver3_full_closed_loop_mesh.urdf \
      $PWD/ver3/isaac/full/closed_loop_mesh/robonex_ver3_full_closed_loop_mesh.usd \
      --joint-stiffness 40.0 --joint-damping 2.0 --headless
    ~/IsaacLab/isaaclab.sh -p ver3/isaac/scripts/apply_physical_loops.py \
      ver3/isaac/full/closed_loop_mesh/robonex_ver3_full_closed_loop_mesh.usd --headless
    ```
  - The description is found as a sibling directory, or set `ROBONEX_DESCRIPTION_ROOT`:

    | Variable | Required | Default | Description |
    | --- | :---: | --- | --- |
    | `ROBONEX_DESCRIPTION_ROOT` | No | Sibling `robonex-description` | Description checkout |

- Verify that the environments are correctly installed by:

  - Listing the available tasks:

    ```bash
    python scripts/list_envs.py
    ```
  - Running a task:

    ```bash
    python scripts/rsl_rl/train.py --headless --task RoboNex-Ver3-Locomotion-v1
    ```
  - Inference with a trained agent:

    ```bash
    python scripts/rsl_rl/play.py --task RoboNex-Ver3-Locomotion-v1
    ```

<br>

## Structure

```text
robonex_rl_lab/
├── README.md
├── scripts/
│   ├── list_envs.py
│   ├── zero_agent.py
│   ├── random_agent.py
│   ├── export_policy_manifest.py
│   └── rsl_rl/
│       ├── train.py
│       ├── play.py
│       ├── cli_args.py
│       ├── eval_commands.py
│       ├── sim_joint_trace.py
│       ├── export_actor_cpu.py
│       └── eval/judge.py
├── tests/
│   └── pre-train.sh
└── source/robonex_rl_lab/
```

| Task | Model |
| --- | --- |
| `RoboNex-Ver2-Locomotion-v0` | `robonex-description` ver2 closed-loop mesh USD, flat ground, 12 leg actions |
| `RoboNex-Ver3-Locomotion-v0` | `robonex-description` ver3 full closed-loop mesh USD, flat ground, 12 leg actions |
| `RoboNex-Ver3-Locomotion-v1` | Same ver3 model, generated terrain, 12 leg + 10 arm actions |

<br>

## Test

### `tests/pre-train.sh`

Runs every test in `tests/` with pytest; extra arguments go to pytest.

```bash
# Example
cd ~/humanoid_project/robonex_rl_lab
conda activate isaacsim

./tests/pre-train.sh
./tests/pre-train.sh -k slew
```

<br>

## Train

### `scripts/rsl_rl/train.py`

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--task` | - | Gym task id |
| - | `--num_envs` | cfg (`512`) | Parallel environments |
| - | `--max_iterations` | cfg | PPO iterations |
| - | `--seed` | cfg | Environment seed |
| - | `--agent` | `rsl_rl_cfg_entry_point` | Agent config entry point |
| - | `--resume` | Off | Resume from a checkpoint |
| - | `--load_run` | - | Run folder to resume |
| - | `--checkpoint` | - | Checkpoint file to resume |
| - | `--experiment_name` | Task config | Log folder under `logs/rsl_rl/` |
| - | `--run_name` | - | Run-name suffix |
| - | `--logger` | - | `wandb`, `tensorboard`, or `neptune` |
| - | `--log_project_name` | - | wandb / neptune project |
| - | `--video` | Off | Record videos |
| - | `--video_length` | `200` | Recorded steps |
| - | `--video_interval` | `2000` | Steps between recordings |
| - | `--distributed` | Off | Multi-GPU / multi-node training |
| - | `--export_io_descriptors` | Off | Export IO descriptors |

Logs go to `logs/rsl_rl/robonex_walking_v2_edu/<date>_<run_name>/`.

```bash
# Example
cd ~/humanoid_project/robonex_rl_lab
conda activate isaacsim

python scripts/rsl_rl/train.py \
  --task RoboNex-Ver2-Locomotion-v0 \
  --num_envs 4096 \
  --max_iterations 1000 \
  --seed 42 \
  --run_name example \
  --headless
```

<br>

## Play

### `scripts/rsl_rl/play.py`

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--task` | - | Gym task id |
| - | `--num_envs` | cfg | Parallel environments |
| - | `--seed` | cfg | Environment seed |
| - | `--agent` | `rsl_rl_cfg_entry_point` | Agent config entry point |
| - | `--load_run` | Latest | Run folder to load |
| - | `--checkpoint` | Latest | Checkpoint file |
| - | `--export_only` | Off | Export the policy and exit |
| - | `--real-time` | Off | Pace playback to wall clock |
| - | `--video` | Off | Record a video |
| - | `--video_length` | `200` | Recorded steps |
| - | `--disable_fabric` | Off | Use USD I/O instead of fabric |
| - | `--use_pretrained_checkpoint` | Off | Pre-trained checkpoint from Nucleus |

```bash
# Example
python scripts/rsl_rl/play.py \
  --task RoboNex-Ver2-Locomotion-v0 \
  --num_envs 1 \
  --load_run 2026-10-15_00-00-00_example

# Export only
python scripts/rsl_rl/play.py \
  --task RoboNex-Ver2-Locomotion-v0 \
  --num_envs 1 \
  --headless \
  --export_only \
  --checkpoint logs/rsl_rl/robonex_walking_v2_edu/2026-10-15_00-00-00_example/model_999.pt
```

| Output | Description |
| --- | --- |
| `<run>/exported/<checkpoint>/policy.onnx` | ONNX policy with observation normalizer |
| `<run>/exported/<checkpoint>/policy.pt` | TorchScript policy with observation normalizer |

<br>

## Evaluate

### `scripts/rsl_rl/eval_commands.py`

Evaluates one checkpoint on a fixed grid of velocity commands (`fwd_slow`, `fwd_max`, `fwd_goal`, `stop`, `back`,
`turn_*`, `strafe_*`, `diag*`).

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--checkpoint` | `Required` | Checkpoint file |
| - | `--task` | `RoboNex-Ver2-Locomotion-v0` | Gym task id |
| - | `--num_envs` | `512` | Parallel environments |
| - | `--seed` | `0` | Environment seed |
| - | `--warmup_steps` | `120` | Steps before measuring |
| - | `--measure_steps` | `880` | Measured steps |
| - | `--cells` | All | Comma-separated command cells |
| - | `--out` | - | Result JSON path |
| - | `--training_cfg` | Off | Build the env from the checkpoint's `params/env.yaml` |
| - | `--strict` | Off | Exit when the env disagrees with the checkpoint's `params/env.yaml` |
| - | `--slew_limit` | Off | Deploy slew limiter (`6 rad/s`, `120 rad/s²`) |
| - | `--no_push` | Off | Disable push events |
| - | `--push_interval` | Training | Push interval `LOW HIGH` (s) |
| - | `--hip_yaw_kp_nominal` | Off | Nominal hip-yaw stiffness |
| - | `--gravity_bias_off` | Off | Zero the projected-gravity bias |
| - | `--obs_delay` | `0` | Joint observation delay (steps) |
| - | `--obs_delay_pin` | `-1` | Fix a trained random joint observation delay (steps) |
| - | `--actuation_delay` | Training | Actuation delay `LOW HIGH` (physics substeps) |
| - | `--joint_friction` | Training | Coulomb joint friction `RS02 RS03` (N·m) |
| - | `--floor_friction` | Training | Foot-floor friction |
| - | `--terrain_level` | - | Terrain task difficulty row `ROW` or `max`, terrain curriculum off (required on a terrain task) |
| - | `--terrain_type` | All | Terrain task sub-terrains to keep (e.g. `stairs_up`) |
| - | `--com_pin` | `0 0 0` | Base CoM offset `X Y Z` (m) |
| - | `--com_keep_training` | Off | Keep the training CoM randomization |
| - | `--load_pin` | No load | Base load `FX FY FZ TX TY TZ` (N, N·m) |
| - | `--load_keep_training` | Off | Keep the training base-load randomization |
| - | `--deploy_overspeed` | `10.0` | Deploy-stop joint speed (rad/s) |
| - | `--deploy_max_error_deg` | `25.0` | Deploy-stop tracking error (deg) |
| - | `--deploy_max_tilt_deg` | `40.0` | Deploy-stop trunk tilt (deg) |
| - | `--deploy_limit_margin` | `0.05` | Deploy-stop joint limit margin (rad) |

```bash
# Example
python scripts/rsl_rl/eval_commands.py \
  --checkpoint logs/rsl_rl/robonex_walking_v2_edu/2026-10-15_00-00-00_example/model_999.pt \
  --training_cfg \
  --slew_limit \
  --out eval/example.json \
  --headless

# Ver3 v1 policy on flat ground (terrain task, flat tiles only)
python scripts/rsl_rl/eval_commands.py \
  --task RoboNex-Ver3-Locomotion-v1 \
  --checkpoint logs/rsl_rl/robonex_walking_v3/2026-12-01_00-00-00_example/model_1999.pt \
  --training_cfg \
  --slew_limit \
  --terrain_level 0 \
  --terrain_type flat \
  --out eval/example_flat.json \
  --headless
```

<br>

### `scripts/rsl_rl/eval/judge.py`

Checks an `eval_commands.py` JSON against the walking acceptance criteria and prints `PASS` or `FAIL`.

```bash
# Example
python scripts/rsl_rl/eval/judge.py eval/example.json
```

<br>

### `scripts/rsl_rl/sim_joint_trace.py`

Records a per-step joint trace in the same column layout as the hardware telemetry.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--checkpoint` | `Required` | Checkpoint file |
| - | `--out` | `Required` | Trace CSV path |
| - | `--task` | `RoboNex-Ver2-Locomotion-v0` | Gym task id |
| - | `--num_envs` | `64` | Parallel environments |
| - | `--env_index` | `0` | Env whose trace is written |
| - | `--seed` | `0` | Environment seed |
| - | `--vx` | `0.0` | Forward command (m/s) |
| - | `--vy` | `0.0` | Lateral command (m/s) |
| - | `--wz` | `0.0` | Yaw-rate command (rad/s) |
| - | `--scenario` | - | Command schedule `t:vx,vy,wz;...`; replaces `--vx/--vy/--wz` |
| - | `--warmup_steps` | `150` | Steps before recording |
| - | `--measure_steps` | `1650` | Recorded steps |
| - | `--registry_cfg` | Off | Use the current task config instead of the checkpoint's |
| - | `--keep_randomization` | Off | Keep domain randomization and pushes |
| - | `--slew_limit` | Off | Deploy slew limiter (`6 rad/s`, `120 rad/s²`) |
| - | `--set` | - | Override a float in the env config (`key=value`, repeatable) |
| - | `--obs_delay` | `0` | Joint observation delay (steps) |
| - | `--obs_delay_pin` | `-1` | Fix a trained random joint observation delay (steps) |
| - | `--actuation_delay` | Config | Actuation delay `LOW HIGH` (physics substeps) |
| - | `--com_pin` | `0 0 0` | Base CoM offset `X Y Z` (m) |
| - | `--com_keep_training` | Off | Keep the config CoM randomization |
| - | `--load_pin` | No load | Base load `FX FY FZ TX TY TZ` (N, N·m) |
| - | `--load_keep_training` | Off | Keep the config base-load randomization |

```bash
# Example
python scripts/rsl_rl/sim_joint_trace.py \
  --checkpoint logs/rsl_rl/robonex_walking_v2_edu/2026-10-15_00-00-00_example/model_999.pt \
  --scenario "0:0,0,0;10:0.3,0,0;20:0,0,0" \
  --slew_limit \
  --out trace/example.csv \
  --headless
```

| Output | Description |
| --- | --- |
| `<out>` | Per-step joint trace CSV |
| `<out>.meta.json` | Command, delays and config of the trace |

<br>

## Export

### `scripts/rsl_rl/export_actor_cpu.py`

Exports the actor and its observation normalizer to ONNX on the CPU, without Isaac Sim.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `checkpoint` | `Required` | Checkpoint file |
| - | `--output` | `Required` | ONNX path |
| - | `--eps` | `0.01` | Normalizer eps |

```bash
# Example
python scripts/rsl_rl/export_actor_cpu.py \
  logs/rsl_rl/robonex_walking_v2_edu/2026-10-15_00-00-00_example/model_999.pt \
  --output exported/policy.onnx
```

<br>

### `scripts/export_policy_manifest.py`

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `policy` | `Required` | ONNX policy path |
| - | `--checkpoint` | `Required` | Checkpoint the ONNX came from |
| - | `--output` | `<policy_dir>/policy_manifest.json` | Manifest path |
| - | `--description-root` | Sibling checkout | `robonex-description` path |
| - | `--common-root` | Sibling checkout | `robonex-common` path |
| - | `--description-model` | Auto-detected | Free-base scene of the model the checkpoint was trained on |
| - | `--robot-model` | Auto-detected | `robonex-common` robot profile; must match the checkpoint |
| - | `--task` | Auto-detected | Task id stored in the manifest |
| - | `--actions-from-checkpoint` | Off | Kept for older commands; the checkpoint's actions are always used |

```bash
# Example
python scripts/export_policy_manifest.py \
  logs/rsl_rl/robonex_walking_v2_edu/2026-10-15_00-00-00_example/exported/model_999/policy.onnx \
  --checkpoint logs/rsl_rl/robonex_walking_v2_edu/2026-10-15_00-00-00_example/model_999.pt \
  --description-model ver2/mujoco/robot/edu/scene.xml
```

| Output | Description |
| --- | --- |
| `policy_manifest.json` | Policy, model bundle, `robonex-common` and training-source fingerprints |
| `export_receipt.json` | Checkpoint and training slew stage of the export |

<br>

## Tools

### `scripts/list_envs.py`

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--keyword` | - | Filter registered tasks |

```bash
# Example
python scripts/list_envs.py --keyword Walking
```

<br>

### `scripts/zero_agent.py`

Sends a zero normalized action, i.e. the action offset (default pose) of each joint.

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--task` | - | Gym task id |
| - | `--num_envs` | cfg | Parallel environments |
| - | `--disable_fabric` | Off | Use USD I/O instead of fabric |

```bash
# Example
python scripts/zero_agent.py \
  --task RoboNex-Ver2-Locomotion-v0 \
  --num_envs 1
```

<br>

### `scripts/random_agent.py`

| Command | Option | Default | Description |
| --- | --- | --- | --- |
| - | `--task` | - | Gym task id |
| - | `--num_envs` | cfg | Parallel environments |
| - | `--disable_fabric` | Off | Use USD I/O instead of fabric |

```bash
# Example
python scripts/random_agent.py \
  --task RoboNex-Ver2-Locomotion-v0 \
  --num_envs 1
```

<br>

<!--
## Deploy

After training, test the policy in MuJoCo (sim2sim), then deploy it on the robot (sim2real).

### Setup

```bash
# Example
TODO
```

### Sim2Sim

```bash
# Example
TODO
```

### Sim2Real

```bash
# Example
TODO
```

<br>

-->

## License

Licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Copyright 2026 RoboNex. Files from the Isaac Lab
template keep their BSD 3-Clause headers. See [NOTICE](NOTICE).
