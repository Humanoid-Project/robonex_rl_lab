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
    git clone https://github.com/Humanoid-Project/robonex_description.git
    ```
  - Use a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    conda activate isaacsim
    python -m pip install -e robonex_rl_lab/source/robonex_rl_lab
    ```

    `robonex-sdk-python` is installed with it at the version pinned by `ROBONEX_SDK_VERSION` in `assets/robots/robonex.py`.
- Prepare the robot model files

  - The Isaac USDs (closed loops applied) are in `robonex_description` at
    `robots/ver2_description/usd/ver2_closed_loop/ver2_closed_loop.usd` and
    `robots/ver3_description/usd/ver3_closed_loop/ver3_closed_loop.usd`. Rebuild one after a URDF change (the second
    step needs `scripts/apply_physical_loops.py`, which the description keeps local, not in git):

    ```bash
    cd robonex_description
    ~/IsaacLab/isaaclab.sh -p ~/IsaacLab/scripts/tools/convert_urdf.py \
      $PWD/robots/ver3_description/urdf/ver3_closed_loop.urdf \
      $PWD/robots/ver3_description/usd/ver3_closed_loop/ver3_closed_loop.usd \
      --joint-stiffness 40.0 --joint-damping 2.0 --headless
    ~/IsaacLab/isaaclab.sh -p robots/ver3_description/scripts/apply_physical_loops.py \
      robots/ver3_description/usd/ver3_closed_loop/ver3_closed_loop.usd --headless
    ```
  - The description is found as a sibling directory, or set `ROBONEX_DESCRIPTION_ROOT`:

    | Variable | Required | Default | Description |
    | --- | :---: | --- | --- |
    | `ROBONEX_DESCRIPTION_ROOT` | No | Sibling `robonex_description` or `robonex-description` | Description checkout |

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
