import inspect
import math

import numpy as np
import pytest

from test_policy_to_real_recording import run_full_deploy
from test_policy_to_real_timing import modules


class ScriptedSource:
    instances = []

    def __init__(self, limits):
        self.limits = limits
        self.calls = []
        self.values = [(0.1, 0.0, 0.0), (0.9, -0.5, float("nan")), (math.nan, 0.0, 0.0), (0.2, 0.1, -0.1)]
        self.seen = []
        ScriptedSource.instances.append(self)

    def start(self):
        self.calls.append("start")
        return True

    def stop(self):
        self.calls.append("stop")

    def poll(self, command):
        self.calls.append("poll")
        if self.values:
            command[:] = self.values.pop(0)
            return "scripted"
        self.seen.append(tuple(float(v) for v in command))
        return None

    def legend(self):
        return "scripted source"


def params(function):
    return list(inspect.signature(function).parameters)


def test_keyboard_command_interface_is_the_command_source_interface(modules):
    _, module = modules
    assert params(module.KeyboardCommand.__init__) == ["self", "limits"]
    assert params(module.KeyboardCommand.start) == ["self"]
    assert params(module.KeyboardCommand.stop) == ["self"]
    assert params(module.KeyboardCommand.poll) == ["self", "command"]
    assert params(module.KeyboardCommand.legend) == ["self"]
    assert params(module.main) == ["argv", "command_source"]
    assert params(module.run_deploy)[-1] == "command_source"
    assert module.COMMAND_LIMITS == ((-0.2, 0.5), (-0.2, 0.2), (-0.2, 0.2))
    assert module.SETTINGS.ramp_seconds == 1.0 and module.SETTINGS.command_hold_seconds == 0.5


def test_bound_command_clamps_and_zeroes(modules):
    _, module = modules
    limits = module.COMMAND_LIMITS
    command = np.array([0.9, -0.5, 0.1], dtype=np.float32)
    note = module.bound_command(command, limits)
    assert command.tolist() == pytest.approx([0.5, -0.2, 0.1])
    assert "vx +0.90 clamped to +0.50" in note and "vy -0.50 clamped to -0.20" in note
    command[:] = (0.1, math.inf, 0.0)
    assert module.bound_command(command, limits) == "non-finite command zeroed"
    assert command.tolist() == [0.0, 0.0, 0.0]
    command[:] = (0.1, 0.0, -0.1)
    assert module.bound_command(command, limits) is None


def test_command_source_drives_the_live_loop_inside_the_envelope(modules, monkeypatch, tmp_path, capsys):
    _, module = modules
    ScriptedSource.instances.clear()
    run = run_full_deploy(module, monkeypatch, tmp_path, command_source=ScriptedSource)
    out = capsys.readouterr().out
    assert run.error is None
    source = ScriptedSource.instances[-1]
    assert source.limits == module.COMMAND_LIMITS
    assert source.calls[0] == "start" and source.calls[-1] == "stop" and "poll" in source.calls
    assert "scripted source" in out
    assert "non-finite command zeroed" in out
    assert source.seen and all(seen == pytest.approx((0.2, 0.1, -0.1)) for seen in source.seen)


def test_main_refuses_a_command_source_with_keyboard_or_read(modules, monkeypatch, tmp_path):
    _, module = modules
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"")
    monkeypatch.setattr(module, "run_logged", lambda args, command_source=None: 0)
    with pytest.raises(SystemExit, match="--keyboard and command_source"):
        module.main(["--policy", str(policy), "--keyboard"], command_source=ScriptedSource)
    with pytest.raises(SystemExit, match="no effect in --read mode"):
        module.main(["--policy", str(policy), "--read"], command_source=ScriptedSource)
    seen = []
    monkeypatch.setattr(module, "run_logged", lambda args, command_source=None: seen.append(command_source) or 0)
    assert module.main(["--policy", str(policy)], command_source=ScriptedSource) == 0
    assert seen == [ScriptedSource]
