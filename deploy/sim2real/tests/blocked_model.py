import robonex_can


def block_model(monkeypatch, model="rs10p", reason="model blocked for this test"):
    monkeypatch.setattr(robonex_can, "BLOCKED_MOTOR_MODELS", {model: reason})
    monkeypatch.setattr(robonex_can, "BLOCKED_MOTOR_IDS", {
        joint.motor_id: robonex_can._blocked_label(joint.motor_id)
        for joint in robonex_can.ALL_MOTORS if joint.motor_model == model
    })
