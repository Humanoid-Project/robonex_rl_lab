import sys
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[2]
for sub in ("sim2sim", "sim2real", "sim2real/tests", "sysid", "sysid/tests"):
    path = str(DEPLOY / sub)
    if path not in sys.path:
        sys.path.insert(0, path)
