import math

import torch

LEG_TERM = "joint_pos"
SWING_PAIRS = (
    ("left_shoulder_pitch_joint", "right_hip_pitch_joint"),
    ("right_shoulder_pitch_joint", "left_hip_pitch_joint"),
)


def action_term_names(manager):
    names = getattr(manager, "active_terms", None)
    return [LEG_TERM] if not names else [str(n) for n in names]


def action_blocks(manager):
    names = action_term_names(manager)
    if names == [LEG_TERM]:
        return [(LEG_TERM, manager.get_term(LEG_TERM), slice(None))]
    if names[0] != LEG_TERM:
        raise ValueError(f"the leg term {LEG_TERM!r} must come first in the action vector, got {names}")
    dims = [int(d) for d in manager.action_term_dim]
    blocks, start = [], 0
    for name, dim in zip(names, dims):
        blocks.append((name, manager.get_term(name), slice(start, start + dim)))
        start += dim
    return blocks


def term_rows(term, device):
    count = len(term._joint_names)

    def row(value):
        tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
        if tensor.dim() == 0:
            return tensor.expand(1, count).clone()
        return tensor.reshape(-1, count)[:1].clone()

    clip = getattr(term, "_clip", None)
    low = high = None
    if clip is not None:
        clip = torch.as_tensor(clip, dtype=torch.float32, device=device)
        low, high = row(clip[..., 0]), row(clip[..., 1])
    return row(term._scale), row(term._offset), low, high


def term_config(term, device):
    names = [str(n) for n in term._joint_names]
    scale, offset, low, high = term_rows(term, device)
    cfg = getattr(term, "cfg", None)
    delay = getattr(cfg, "actuation_delay_substeps", None)
    return {
        "joint_order": names,
        "action_scale": {n: float(scale[0, i]) for i, n in enumerate(names)},
        "action_offset": {n: float(offset[0, i]) for i, n in enumerate(names)},
        "action_clip": None if low is None else {
            n: [float(low[0, i]), float(high[0, i])] for i, n in enumerate(names)},
        "slew": {
            "enabled": bool(getattr(cfg, "slew_enabled", hasattr(term, "_slew_position"))),
            "max_speed": float(cfg.max_speed) if hasattr(cfg, "max_speed") else None,
            "max_accel": float(cfg.max_accel) if hasattr(cfg, "max_accel") else None,
        },
        "actuation_delay_substeps": None if delay is None else [int(v) for v in delay],
    }


def _differs(trained, value):
    trained = float(trained)
    return abs(trained - float(value)) > max(1e-6, 1e-6 * abs(trained))


def extra_action_term_issues(saved_actions, live_terms, strict=False, cli_slew=False, delay_pinned=False):
    saved_actions = {k: v for k, v in (saved_actions or {}).items() if k != LEG_TERM and v is not None}
    live_terms = dict(live_terms or {})
    issues = []
    for name in sorted(set(saved_actions) - set(live_terms)):
        issues.append("action term %s trained, missing in the evaluated env" % name)
    for name in sorted(set(live_terms) - set(saved_actions)):
        issues.append("action term %s evaluated, absent in the trained params" % name)
    for name in sorted(set(saved_actions) & set(live_terms)):
        saved, live = saved_actions[name], live_terms[name]
        trained_names = [str(n) for n in saved.get("joint_names") or []]
        if trained_names and trained_names != live["joint_order"]:
            issues.append("actions.%s.joint_names trained %s, evaluating %s" % (name, trained_names, live["joint_order"]))
        for field, key in (("scale", "action_scale"), ("offset", "action_offset")):
            trained = saved.get(field)
            if not isinstance(trained, dict):
                if strict:
                    issues.append("actions.%s.%s missing in the saved params; --strict cannot verify it" % (name, field))
                continue
            for joint, value in live[key].items():
                if joint not in trained:
                    if strict:
                        issues.append("actions.%s.%s[%s] missing in the saved params" % (name, field, joint))
                    continue
                if _differs(trained[joint], value):
                    issues.append("%s.%s[%s] trained %.9f, evaluating %.9f"
                                  % (name, field, joint, float(trained[joint]), value))
        trained_clip, live_clip = saved.get("clip"), live.get("action_clip") or {}
        if not isinstance(trained_clip, dict):
            if strict or live_clip:
                issues.append("actions.%s.clip trained %r, evaluating %r" % (name, trained_clip, live_clip or None))
        else:
            for joint, (low, high) in live_clip.items():
                bounds = trained_clip.get(joint)
                if bounds is None:
                    if strict:
                        issues.append("actions.%s.clip[%s] missing in the saved params" % (name, joint))
                    continue
                for side, trained, value in (("low", bounds[0], low), ("high", bounds[1], high)):
                    if _differs(trained, value):
                        issues.append("%s.clip[%s] %s trained %.9f, evaluating %.9f"
                                      % (name, joint, side, float(trained), value))
        slew = live["slew"]
        for field, key in (("slew_enabled", "enabled"), ("max_speed", "max_speed"), ("max_accel", "max_accel")):
            if field not in saved:
                if strict:
                    issues.append("actions.%s.%s missing in the saved params" % (name, field))
                continue
            trained, value = saved[field], slew.get(key)
            if key == "enabled":
                if bool(trained) is False and value is True and cli_slew:
                    continue
                same = value is not None and bool(trained) == bool(value)
            else:
                same = value is not None and not _differs(trained, value)
            if not same:
                issues.append("%s.%s trained %r, evaluating %r" % (name, field, trained, value))
        trained_delay = saved.get("actuation_delay_substeps")
        trained_delay = None if trained_delay is None else [int(v) for v in trained_delay]
        if not delay_pinned and trained_delay != live.get("actuation_delay_substeps"):
            issues.append("%s.actuation_delay_substeps trained %r, evaluating %r"
                          % (name, trained_delay, live.get("actuation_delay_substeps")))
    return issues


class ArmCellStats:
    def __init__(self, names, scale, offset, clip_low, clip_high, runner_clip, default_pos, rated=None,
                 swing_columns=None, num_envs=1, device="cpu"):
        self.names = [str(n) for n in names]
        count = len(self.names)
        self.scale, self.offset = scale, offset
        self.clip_low, self.clip_high = clip_low, clip_high
        self.runner_clip = None if runner_clip is None else float(runner_clip)
        self.default_pos = default_pos
        self.rated = {n: (None if (rated or {}).get(n) is None else float(rated[n])) for n in self.names}
        self.swing_columns = dict(swing_columns or {})
        self.steps = 0
        self.dev_sum = torch.zeros(count, dtype=torch.float64, device=device)
        self.dev_max = torch.zeros(count, dtype=torch.float64, device=device)
        self.tau_sum = torch.zeros(count, dtype=torch.float64, device=device)
        self.tau_max = torch.zeros(count, dtype=torch.float64, device=device)
        self.clip_hits = torch.zeros(count, dtype=torch.float64, device=device)
        self.swing = {key: torch.zeros(5, num_envs, dtype=torch.float64, device=device) for key in self.swing_columns}

    def update(self, raw, q, torque, swing_values=None):
        pre = raw if self.runner_clip is None else torch.clamp(raw, -self.runner_clip, self.runner_clip)
        pre = pre * self.scale + self.offset
        if self.clip_low is not None:
            over = (pre < self.clip_low) | (pre > self.clip_high)
            self.clip_hits += over.double().mean(dim=0)
        deviation = (q - self.default_pos).abs().double()
        self.dev_sum += deviation.mean(dim=0)
        self.dev_max = torch.maximum(self.dev_max, deviation.amax(dim=0))
        effort = torque.abs().double()
        self.tau_sum += effort.mean(dim=0)
        self.tau_max = torch.maximum(self.tau_max, effort.amax(dim=0))
        for key, (x, y) in (swing_values or {}).items():
            x, y = x.double(), y.double()
            self.swing[key] += torch.stack((x, y, x * x, y * y, x * y))
        self.steps += 1

    def summary(self):
        steps = max(self.steps, 1)
        names = self.names

        def per_joint(values):
            return {n: float(values[i]) for i, n in enumerate(names)}

        clip = self.clip_hits / steps
        tau_mean, tau_max = self.tau_sum / steps, self.tau_max
        out = {
            "joints": list(names),
            "samples_per_env": int(self.steps),
            "dev_mean_rad": per_joint(self.dev_sum / steps),
            "dev_max_rad": per_joint(self.dev_max),
            "torque_mean_nm": per_joint(tau_mean),
            "torque_max_nm": per_joint(tau_max),
            "rated_torque_nm": dict(self.rated),
            "torque_mean_over_rated": {n: (None if self.rated[n] is None else float(tau_mean[i]) / self.rated[n])
                                       for i, n in enumerate(names)},
            "torque_max_over_rated": {n: (None if self.rated[n] is None else float(tau_max[i]) / self.rated[n])
                                      for i, n in enumerate(names)},
            "clip_frac": per_joint(clip),
            "clip_frac_max": float(clip.max()) if len(names) else 0.0,
            "clip_frac_max_joint": names[int(clip.argmax())] if len(names) else None,
        }
        swing = {}
        for key, (left, right) in self.swing_columns.items():
            swing[key] = pearson_per_env(self.swing[key], self.steps)
            swing[key]["joints"] = [left, right]
        out["swing_corr"] = swing
        return out


MAX_HARMONIC = 5


class MotionStats:
    def __init__(self, names, dt, steps, num_envs, targets=None, cutoff_hz=2.0, device="cpu", units=None):
        self.names = [str(n) for n in names]
        self.dt = float(dt)
        self.cutoff_hz = float(cutoff_hz)
        self.targets = {n: float(v) for n, v in (targets or {}).items() if n in self.names}
        self.units = {n: (units or {}).get(n, "rad") for n in self.names}
        self.series = torch.zeros(int(steps), int(num_envs), len(self.names), dtype=torch.float32, device=device)
        self.steps = 0

    def update(self, values):
        if self.steps < self.series.shape[0]:
            self.series[self.steps] = values
            self.steps += 1

    def summary(self, valid=None, reference_p2p=None, gait_hz=None):
        out = {"channels": list(self.names), "samples_per_env": int(self.steps), "cutoff_hz": self.cutoff_hz,
               "gait_hz": None if not gait_hz else float(gait_hz), "envs": 0, "per_channel": {}, "symmetry": {}}
        x = self.series[: self.steps].double()
        if valid is not None:
            x = x[:, valid]
        if self.steps < 8 or x.shape[1] == 0:
            return out
        out["envs"] = int(x.shape[1])
        mean = x.mean(dim=0)
        centered = x - mean
        p2p = torch.quantile(x, 0.98, dim=0) - torch.quantile(x, 0.02, dim=0)
        std = centered.pow(2).mean(dim=0).sqrt()
        rate = (x[1:] - x[:-1]).abs() / self.dt
        speed = rate.mean(dim=0)
        speed_p99 = torch.quantile(rate, 0.99, dim=0)
        window = torch.hann_window(self.steps, periodic=False, dtype=x.dtype, device=x.device).reshape(-1, 1, 1)
        power = torch.fft.rfft(centered * window, dim=0).abs() ** 2
        freq = torch.fft.rfftfreq(self.steps, d=self.dt).to(x.device)
        total = power[1:].sum(dim=0)
        active = total > 1e-12
        safe = torch.clamp(total, min=1e-12)

        def frac(mask):
            return torch.where(active, power[mask].sum(dim=0) / safe, torch.zeros_like(total))

        fast_frac = frac(freq > self.cutoff_hz)
        peak = torch.where(active, freq[1:][power[1:].argmax(dim=0)], torch.zeros_like(total))
        bands = regularity = None
        if gait_hz:
            width = max(0.2 * float(gait_hz), 1.5 * float(freq[1]))
            order = torch.round(freq / float(gait_hz))
            near = ((freq - order * float(gait_hz)).abs() <= width) & (order >= 1) & (order <= MAX_HARMONIC)
            bands = {"h1": frac(near & (order == 1)), "h2": frac(near & (order == 2)), "h3plus": frac(near & (order >= 3))}
            bands["other"] = torch.where(active, 1.0 - bands["h1"] - bands["h2"] - bands["h3plus"], torch.zeros_like(total))
            lag = int(round(1.0 / (float(gait_hz) * self.dt)))
            if 0 < lag < self.steps - 8:
                variance = torch.clamp((centered ** 2).mean(dim=0), min=1e-12)
                regularity = torch.where(active, (centered[:-lag] * centered[lag:]).mean(dim=0) / variance,
                                         torch.zeros_like(total))
        for i, name in enumerate(self.names):
            row = {
                "unit": self.units[name],
                "mean": float(mean[:, i].mean()),
                "p2p": float(p2p[:, i].median()),
                "p2p_p95": float(torch.quantile(p2p[:, i], 0.95)),
                "std": float(std[:, i].mean()),
                "mean_abs_vel": float(speed[:, i].mean()),
                "vel_p99": float(speed_p99[:, i].median()),
                "fast_power_frac": float(fast_frac[:, i].mean()),
                "peak_hz": float(peak[:, i].median()),
            }
            if bands is not None:
                row["harmonic"] = {key: float(value[:, i].mean()) for key, value in bands.items()}
                row["harmonic_amp"] = {key: float((2.0 * torch.clamp(value[:, i], min=0.0)).sqrt().mul(std[:, i]).mean())
                                       for key, value in bands.items()}
            if regularity is not None:
                row["stride_regularity"] = float(regularity[:, i].mean())
            if name in self.targets:
                row["target"] = self.targets[name]
                row["mean_minus_target"] = row["mean"] - self.targets[name]
            reference = (reference_p2p or {}).get(name)
            if reference is not None:
                row["reference_p2p"] = float(reference)
                row["p2p_over_reference"] = row["p2p"] / reference if reference > 1e-9 else None
            out["per_channel"][name] = row
        for name in self.names:
            if not name.startswith("left_"):
                continue
            other = "right_" + name[len("left_"):]
            if other not in out["per_channel"]:
                continue
            left, right = out["per_channel"][name]["p2p"], out["per_channel"][other]["p2p"]
            out["symmetry"][name[len("left_"):]] = {
                "p2p_mean": 0.5 * (left + right),
                "p2p_index": abs(left - right) / max(0.5 * (left + right), 1e-9),
            }
        return out


class LoadStats:
    def __init__(self, names, rated, vel_limit, groups, num_envs, device="cpu"):
        self.names = [str(n) for n in names]
        count = len(self.names)
        self.rated = {n: (None if (rated or {}).get(n) is None else float(rated[n])) for n in self.names}
        self.vel_limit = None if vel_limit is None else [float(v) for v in vel_limit]
        self.groups = {key: [self.names.index(n) for n in members if n in self.names] for key, members in groups.items()}
        shape = (int(num_envs), count)
        self.tau_sq = torch.zeros(shape, dtype=torch.float64, device=device)
        self.vel_max = torch.zeros(shape, dtype=torch.float64, device=device)
        self.power = torch.zeros(int(num_envs), dtype=torch.float64, device=device)
        self.rate = torch.zeros(shape, dtype=torch.float64, device=device)
        self.second = torch.zeros(shape, dtype=torch.float64, device=device)
        self.previous = []
        self.steps = 0

    def update(self, torque, velocity, targets):
        torque, velocity, targets = torque.double(), velocity.double(), targets.double()
        self.tau_sq += torque ** 2
        self.vel_max = torch.maximum(self.vel_max, velocity.abs())
        self.power += (torque * velocity).abs().sum(dim=1)
        if self.previous:
            self.rate += (targets - self.previous[-1]).abs()
        if len(self.previous) == 2:
            self.second += (targets - 2.0 * self.previous[1] + self.previous[0]).abs()
        self.previous = (self.previous + [targets.clone()])[-2:]
        self.steps += 1

    def summary(self, valid=None, mass_kg=None, speed_m_s=None):
        out = {"joints": list(self.names), "samples_per_env": int(self.steps), "envs": 0}
        rows = slice(None) if valid is None else valid
        tau_sq, vel_max, power = self.tau_sq[rows], self.vel_max[rows], self.power[rows]
        rate, second = self.rate[rows], self.second[rows]
        if self.steps < 3 or tau_sq.shape[0] == 0:
            return out
        out["envs"] = int(tau_sq.shape[0])
        rms = (tau_sq / self.steps).sqrt().mean(dim=0)
        peak = torch.quantile(vel_max, 0.95, dim=0)
        rate = (rate / (self.steps - 1)).mean(dim=0)
        second = (second / (self.steps - 2)).mean(dim=0)

        def per_joint(values):
            return {n: float(values[i]) for i, n in enumerate(self.names)}

        def worst(values):
            usable = {n: v for n, v in values.items() if v is not None}
            if not usable:
                return None, None
            name = max(usable, key=usable.get)
            return usable[name], name

        out["torque_rms_nm"] = per_joint(rms)
        out["torque_rms_over_rated"] = {n: (None if self.rated[n] is None else float(rms[i]) / self.rated[n])
                                        for i, n in enumerate(self.names)}
        out["torque_rms_over_rated_max"], out["torque_rms_over_rated_max_joint"] = worst(out["torque_rms_over_rated"])
        out["vel_peak_rad_s"] = per_joint(peak)
        out["vel_peak_over_limit"] = {n: (None if self.vel_limit is None or self.vel_limit[i] <= 0.0
                                          else float(peak[i]) / self.vel_limit[i]) for i, n in enumerate(self.names)}
        out["vel_peak_over_limit_max"], out["vel_peak_over_limit_max_joint"] = worst(out["vel_peak_over_limit"])
        out["power_mean_w"] = float((power / self.steps).mean())
        out["cost_of_transport"] = None
        if mass_kg and speed_m_s and abs(speed_m_s) > 0.05:
            out["cost_of_transport"] = out["power_mean_w"] / (float(mass_kg) * 9.81 * abs(float(speed_m_s)))
        out["target_rate_rad"] = {}
        out["target_second_diff_rad"] = {}
        for key, ids in self.groups.items():
            if not ids:
                continue
            for label, values in (("target_rate_rad", rate), ("target_second_diff_rad", second)):
                group = values[ids]
                out[label][key] = {"mean": float(group.mean()), "max": float(group.max()),
                                   "max_joint": self.names[ids[int(group.argmax())]]}
        return out


def swing_reference_p2p(reward_params, joint_names, command_vx):
    if not reward_params:
        return {}
    amplitude = reward_params.get("amplitude")
    speed_ref = reward_params.get("speed_ref")
    if amplitude is None or not speed_ref:
        return {}
    gain = min(abs(float(command_vx)) / float(speed_ref), 1.0)
    return {n: 2.0 * float(amplitude) * gain for n in joint_names if "shoulder_pitch" in n}


def tilt_angles(projected_gravity):
    g = projected_gravity
    roll = torch.atan2(-g[:, 1], -g[:, 2])
    pitch = torch.atan2(g[:, 0], torch.sqrt(g[:, 1] ** 2 + g[:, 2] ** 2))
    return roll, pitch


def pearson_per_env(sums, count, min_std=1e-6):
    if count < 2:
        return {"mean": None, "min": None, "max": None, "envs": 0}
    sx, sy, sxx, syy, sxy = sums
    n = float(count)
    var_x = torch.clamp(sxx / n - (sx / n) ** 2, min=0.0)
    var_y = torch.clamp(syy / n - (sy / n) ** 2, min=0.0)
    cov = sxy / n - (sx / n) * (sy / n)
    valid = (var_x.sqrt() > min_std) & (var_y.sqrt() > min_std)
    if not bool(valid.any()):
        return {"mean": None, "min": None, "max": None, "envs": 0}
    r = torch.clamp(cov[valid] / (var_x[valid].sqrt() * var_y[valid].sqrt()), -1.0, 1.0)
    mean = float(r.mean())
    return {"mean": mean if math.isfinite(mean) else None, "min": float(r.min()), "max": float(r.max()),
            "envs": int(valid.sum())}


def swing_columns(joint_names, pairs=SWING_PAIRS):
    names = list(joint_names)
    out = {}
    for arm, leg in pairs:
        if arm in names and leg in names:
            out[arm.replace("_joint", "") + "__" + leg.replace("_joint", "")] = (arm, leg)
    return out
