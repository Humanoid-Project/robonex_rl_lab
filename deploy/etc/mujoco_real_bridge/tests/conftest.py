import sys
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[3]
for sub in ("sim2sim", "sim2real", "sim2real/tests", "etc/mujoco_real_bridge", "etc/mujoco_real_bridge/tests"):
    path = str(DEPLOY / sub)
    if path not in sys.path:
        sys.path.insert(0, path)
