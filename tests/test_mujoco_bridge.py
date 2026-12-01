import mujoco
import numpy as np
import pytest

import mujoco_bridge as bridge

XML = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.001" gravity="0 0 0"/>
  <worldbody>
    <body name="a"><joint name="j1" type="hinge" range="-0.5 0.7" armature="0.01"/><geom size="0.1" mass="1"/></body>
    <body name="b" pos="1 0 0"><joint name="j2" type="hinge" range="-1 1" armature="0.01"/><geom size="0.1" mass="1"/></body>
    <body name="c" pos="2 0 0"><joint name="j3" type="hinge" range="-1 1" armature="0.01"/><geom size="0.1" mass="1"/></body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-17 17"/>
    <position name="p2" joint="j2" kp="40" kv="2" ctrlrange="-1 1" forcerange="-60 60"/>
    <velocity name="v3" joint="j3" kv="3"/>
  </actuator>
</mujoco>
"""


def model():
    return mujoco.MjModel.from_xml_string(XML)


def test_actuator_kinds_and_limits():
    m = model()
    assert bridge.actuator_kind(m, 0) == bridge.MOTOR
    assert bridge.actuator_kind(m, 1) == bridge.POSITION
    assert bridge.actuator_kind(m, 2) is None
    assert bridge.torque_limit(m, 0) == 17.0 and bridge.torque_limit(m, 1) == 60.0
    assert bridge.joint_range(m, 0) == pytest.approx((-0.5, 0.7))
    assert bridge.servo_gains(m, 1) == (40.0, 2.0) and bridge.servo_gains(m, 0) is None
    with pytest.raises(RuntimeError, match="neither a torque motor nor a position servo"):
        bridge.require_kind(m, 2)


def test_torque_motor_becomes_a_position_servo_whose_ctrl_is_an_angle():
    m = model()
    m.actuator_dyntype[2] = mujoco.mjtDyn.mjDYN_NONE
    m.actuator_biastype[2] = mujoco.mjtBias.mjBIAS_NONE
    m.actuator_gainprm[2, 0] = 1.0
    m.actuator_biasprm[2, :] = 0.0
    converted = bridge.as_position_servos(m, {0: (100.0, 2.0), 2: (40.0, 2.0)})
    assert converted == [0, 2]
    assert bridge.actuator_kind(m, 0) == bridge.POSITION and bridge.servo_gains(m, 0) == (100.0, 2.0)
    assert tuple(m.actuator_ctrlrange[0]) == pytest.approx((-0.5, 0.7))
    assert tuple(m.actuator_forcerange[0]) == pytest.approx((-17.0, 17.0)) and m.actuator_forcelimited[0]
    d = mujoco.MjData(m)
    d.ctrl[0] = 0.3
    for _ in range(3000):
        mujoco.mj_step(m, d)
    assert d.qpos[0] == pytest.approx(0.3, abs=0.02)


def test_conversion_refuses_unknown_types_and_missing_gains():
    m = model()
    with pytest.raises(RuntimeError, match="v3 is neither"):
        bridge.as_position_servos(m, {0: (1.0, 0.1)})
    m = model()
    m.actuator_dyntype[2] = mujoco.mjtDyn.mjDYN_NONE
    m.actuator_biastype[2] = mujoco.mjtBias.mjBIAS_NONE
    m.actuator_gainprm[2, 0] = 1.0
    m.actuator_biasprm[2, :] = 0.0
    with pytest.raises(RuntimeError, match="no kp/kd"):
        bridge.as_position_servos(m, {0: (1.0, 0.1)})


def test_pd_bridge_clips_to_the_torque_limit_and_drives_servos_too():
    m = model()
    pd = bridge.PDBridge(m, [0, 1], [100.0, 40.0], [2.0, 2.0])
    assert all(bridge.actuator_kind(m, a) == bridge.MOTOR for a in (0, 1))
    assert list(pd.limits) == [17.0, 60.0]
    d = mujoco.MjData(m)
    pd.targets[:] = [0.5, -0.1]
    torque = pd.apply(d)
    assert torque[0] == 17.0 and torque[1] == pytest.approx(-4.0)
    assert list(d.ctrl[:2]) == pytest.approx([17.0, -4.0])
    torque = pd.apply(d, {1: 100.0})
    assert torque[1] == 60.0


def test_legacy_paths(tmp_path):
    (tmp_path / "robots" / "v_description").mkdir(parents=True)
    (tmp_path / "robots" / "v_description" / "scene.xml").write_text("<mujoco/>")
    (tmp_path / "robots" / "legacy_paths.yaml").write_text(
        "schema: 1\npaths:\n  v/mujoco/scene.xml: robots/v_description/scene.xml\n  'v/other.xml': robots/missing.xml\n"
    )
    assert bridge.legacy_paths(tmp_path) == {"v/mujoco/scene.xml": "robots/v_description/scene.xml",
                                             "v/other.xml": "robots/missing.xml"}
    assert bridge.description_relative(tmp_path, "v/mujoco/scene.xml") == "robots/v_description/scene.xml"
    assert bridge.description_relative(tmp_path, "robots/v_description/scene.xml") == "robots/v_description/scene.xml"
    with pytest.raises(FileNotFoundError):
        bridge.description_relative(tmp_path, "v/other.xml")


def test_included_robot_hash_follows_the_scene_include(tmp_path):
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("isaac_to_mujoco_include", root / "scripts/sim_to_sim/isaac_to_mujoco.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "ver2_edu.xml").write_text("<mujoco/>")
    scene = tmp_path / "scene_edu.xml"
    scene.write_text('<mujoco><include file="ver2_edu.xml"/></mujoco>')
    assert module.sibling_robot_hash(scene) == module.file_hash(tmp_path / "ver2_edu.xml")
    scene.write_text("<mujoco/>")
    assert module.sibling_robot_hash(scene) is None


def test_new_layout_without_legacy_file_and_clear_refusal(tmp_path):
    new = tmp_path / "robots" / "ver2_description" / "mjcf"
    new.mkdir(parents=True)
    (new / "scene_edu_fixed.xml").write_text("<mujoco/>")
    candidates = ("robots/ver2_description/mjcf/scene_edu_fixed.xml", "ver2/mujoco/robot/edu/scene_fixed.xml")
    assert bridge.description_relative(tmp_path, candidates) == candidates[0]
    old = tmp_path / "old"
    (old / "ver2" / "mujoco" / "robot" / "edu").mkdir(parents=True)
    (old / "ver2" / "mujoco" / "robot" / "edu" / "scene_fixed.xml").write_text("<mujoco/>")
    assert bridge.description_relative(old, candidates) == candidates[1]
    with pytest.raises(FileNotFoundError, match="no robots/legacy_paths.yaml there"):
        bridge.description_relative(tmp_path, "ver2/mujoco/robot/edu/scene.xml")


def test_free_base_scene_is_welded_in_memory(tmp_path):
    scene = tmp_path / "scene.xml"
    scene.write_text("""
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="base_link" pos="0 0 0.9"><freejoint name="root"/><geom size="0.1" mass="2"/>
      <body name="leg" pos="0 0 -0.3"><joint name="knee" type="hinge" range="-1 0"/><geom size="0.05" mass="1"/></body>
    </body>
  </worldbody>
  <actuator><motor name="knee" joint="knee" ctrlrange="-60 60"/></actuator>
  <keyframe><key name="home" qpos="0 0 0.9 1 0 0 0 -0.2"/></keyframe>
</mujoco>
""")
    model, welded = bridge.load_fixed_base(scene)
    assert welded == ["base_link"]
    assert model.njnt == 1 and model.nkey == 0 and model.nq == 1
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    assert data.xpos[base][2] == pytest.approx(bridge.FIXED_BASE_HEIGHT_M)
    for _ in range(200):
        mujoco.mj_step(model, data)
    assert data.xpos[base][2] == pytest.approx(bridge.FIXED_BASE_HEIGHT_M)
