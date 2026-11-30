"""Add forward-walking command samples to the existing Isaac velocity term."""

import math

import torch
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand


SOURCE_PATH = "source/f1_rl_lab/f1_rl_lab/command_exposure.py"


class ForwardExposureVelocityCommand(UniformVelocityCommand):
    """Retain standing and general commands alongside two forward groups."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        exposure = self.cfg.forward_exposure
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        moving = ids[~self.is_standing_env[ids]]
        groups = moving.remainder(exposure["group_modulus"])
        straight = moving[groups == 0]
        steering = moving[groups == 1]
        # Steering keeps the parent sampler's lateral and angular commands.
        self.vel_command_b[straight, 0] = exposure["vx"]
        self.vel_command_b[straight, 1:] = 0
        self.vel_command_b[steering, 0] = exposure["vx"]

    def audit_forward_commands(self, *, after_step=True):
        """Verify actual commands after reset or a native feedback step."""
        groups = torch.arange(self.num_envs, device=self.device).remainder(
            self.cfg.forward_exposure["group_modulus"])
        moving = ~self.is_standing_env
        straight = moving & (groups == 0)
        steering = moving & (groups == 1)
        command = self.command
        vx = self.cfg.forward_exposure["vx"]
        if not (torch.all(command[straight | steering, 0] == vx)
                and torch.all(command[straight, 1:] == 0)):
            raise ValueError("Native commands do not match the registered forward exposure")
        # Isaac applies the standing mask in its command update, after reset.
        if after_step and not torch.all(command[~moving] == 0):
            raise ValueError("A native standing command is nonzero after command update")
        steering_nonzero = steering & (command[:, 1:] != 0).any(dim=1)
        counts = {
            "environments": self.num_envs,
            "standing": int((~moving).sum().item()),
            "pure_forward": int(straight.sum().item()),
            "forward_with_steering": int(steering_nonzero.sum().item()),
        }
        if not counts["pure_forward"] or not counts["forward_with_steering"]:
            raise ValueError("Native command snapshot lacks a targeted forward group")
        return counts


class SignedTurnVelocityCommand(UniformVelocityCommand):
    """Keep forward motion while introducing equally sampled signed yaw steps."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        exposure = cfg.forward_exposure
        groups = torch.arange(self.num_envs, device=self.device).remainder(exposure["group_modulus"])
        self._left = groups == 0
        self._right = groups == 1
        turn_s = exposure["signed_turn"].get("turn_s")
        if turn_s is not None:
            if not 0 < float(turn_s) < float(cfg.resampling_time_range[0]) - float(exposure["signed_turn"]["straight_s"]):
                raise ValueError("Registered turn_s must leave a positive straight lead-in inside the cycle")
            self._turn_time_left = float(turn_s)
        else:
            self._turn_time_left = cfg.resampling_time_range[0] - exposure["signed_turn"]["straight_s"]
        self._ordinary = ~(self._left | self._right)
        self._ordinary_resample_s = exposure.get("ordinary_resample_s")
        stop = exposure.get("stop_subgroup")
        if stop is not None:
            self._stop = groups == int(stop["group"])
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            self._stop_sub = (ids // int(exposure["group_modulus"])) % int(stop["submodulus"])
            self._stop_spec = {k: float(stop[k]) for k in ("straight_s", "turn_s", "stop_s", "hold_s")}
            self._stop_counts = {"trigger": [0, 0, 0], "complete": [0, 0, 0], "early": [0, 0, 0]}
        else:
            self._stop = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._stop_sub = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._stop_counts = None
        self._stop_triggered = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._stop_completed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_cmd = self.command.clone()
        self._walk_to_stop = 0
        self._turn_to_stop = 0
        self._stop_transitions_since_reset = 0

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        targeted = ids[(self._left[ids] | self._right[ids]) & ~self.is_standing_env[ids]]
        self.vel_command_b[targeted, 0] = self.cfg.forward_exposure["vx"]
        self.vel_command_b[targeted, 1:] = 0
        stop_ids = ids[self._stop[ids] & ~self.is_standing_env[ids]]
        if stop_ids.numel():
            self.vel_command_b[stop_ids, 0] = self.cfg.forward_exposure["vx"]
            self.vel_command_b[stop_ids, 1:] = 0
        stop_reset = ids[self._stop[ids]]
        if stop_reset.numel() and self._stop_counts is not None:
            early = self._stop_triggered[stop_reset] & ~self._stop_completed[stop_reset]
            for sub in range(3):
                self._stop_counts["early"][sub] += int(
                    (early & (self._stop_sub[stop_reset] == sub)).sum().item())
            self._stop_triggered[stop_reset] = False
            self._stop_completed[stop_reset] = False
        # Single native countdown: CommandTerm._resample already wrote cfg.resampling_time_range
        # into time_left before this call, so override per group here (ordinary 10 s, turn/stop 20 s).
        ordinary_ids = ids[self._ordinary[ids] & ~self._stop[ids]]
        turn_ids = ids[self._left[ids] | self._right[ids]]
        if self._ordinary_resample_s and ordinary_ids.numel():
            self.time_left[ordinary_ids] = float(self._ordinary_resample_s)
        if turn_ids.numel():
            self.time_left[turn_ids] = float(self.cfg.resampling_time_range[1])

    def _turn_masks(self):
        turning = (self.time_left <= self._turn_time_left) & ~self.is_standing_env
        return turning & self._left, turning & self._right

    def _update_command(self):
        previous = self._prev_cmd.clone()
        super()._update_command()
        left, right = self._turn_masks()
        yaw_rate = self.cfg.forward_exposure["signed_turn"]["yaw_rate"]
        self.vel_command_b[left, 2] = yaw_rate
        self.vel_command_b[right, 2] = -yaw_rate
        valid = torch.ones_like(self.command[:, 0], dtype=torch.bool)
        episode = getattr(getattr(self, "_env", None), "episode_length_buf", None)
        if episode is not None:
            valid = episode > 1
        if self._stop.any():
            spec = self._stop_spec
            period = float(self.cfg.resampling_time_range[1])
            stop_moving = self._stop & ~self.is_standing_env
            walk = stop_moving & (self.time_left > period - spec["straight_s"])
            turn = (stop_moving & (self.time_left <= period - spec["straight_s"])
                    & (self.time_left > spec["stop_s"]))
            hold = stop_moving & (self.time_left <= spec["stop_s"])
            vx = self.cfg.forward_exposure["vx"]
            self.vel_command_b[walk, 0] = vx
            self.vel_command_b[walk, 1:] = 0
            self.vel_command_b[turn, 0] = vx
            self.vel_command_b[turn, 1] = 0
            self.vel_command_b[turn, 2] = 0
            self.vel_command_b[turn & (self._stop_sub == 1), 2] = yaw_rate
            self.vel_command_b[turn & (self._stop_sub == 2), 2] = -yaw_rate
            self.vel_command_b[hold] = 0
            triggered_now = (hold & (previous.abs().sum(dim=1) > 1e-6)
                             & (self.command.abs().sum(dim=1) <= 1e-6)
                             & valid & ~self._stop_triggered)
            self._stop_triggered |= triggered_now
            for sub in range(3):
                self._stop_counts["trigger"][sub] += int(
                    (triggered_now & (self._stop_sub == sub)).sum().item())
            completed_now = (hold & self._stop_triggered & ~self._stop_completed
                             & (self.time_left <= spec["stop_s"] - spec["hold_s"])
                             & (self.command.abs().sum(dim=1) <= 1e-6))
            self._stop_completed |= completed_now
            for sub in range(3):
                self._stop_counts["complete"][sub] += int(
                    (completed_now & (self._stop_sub == sub)).sum().item())
        current = self.command
        stopped = (previous.abs().sum(dim=1) > 1e-6) & (current.abs().sum(dim=1) <= 1e-6) & valid
        self._walk_to_stop += int(stopped.sum().item())
        self._turn_to_stop += int((stopped & (self._left | self._right)).sum().item())
        self._stop_transitions_since_reset = self._walk_to_stop
        self._prev_cmd = current.clone()

    def audit_forward_commands(self, *, after_step=True):
        moving = ~self.is_standing_env
        targeted = moving & (self._left | self._right)
        left, right = self._turn_masks()
        straight = targeted & ~(left | right)
        exposure = self.cfg.forward_exposure
        command = self.command
        yaw_rate = exposure["signed_turn"]["yaw_rate"]
        if not (torch.all(command[targeted, 0] == exposure["vx"])
                and torch.all(command[targeted, 1] == 0)
                and torch.all(command[straight, 2] == 0)
                and torch.all(command[left, 2] == yaw_rate)
                and torch.all(command[right, 2] == -yaw_rate)):
            raise ValueError("Native commands do not match the signed turn schedule")
        if after_step and not torch.all(command[~moving] == 0):
            raise ValueError("A native standing command is nonzero after command update")
        stop_moving = self._stop & moving
        if self._stop.any():
            spec = self._stop_spec
            period = float(self.cfg.resampling_time_range[1])
            walk = stop_moving & (self.time_left > period - spec["straight_s"])
            turn = (stop_moving & (self.time_left <= period - spec["straight_s"])
                    & (self.time_left > spec["stop_s"]))
            hold = stop_moving & (self.time_left <= spec["stop_s"])
            if not (torch.all(command[walk, 0] == exposure["vx"])
                    and torch.all(command[walk, 1:] == 0)
                    and torch.all(command[turn, 0] == exposure["vx"])
                    and torch.all(command[turn, 1] == 0)
                    and torch.all(command[turn & (self._stop_sub == 0), 2] == 0)
                    and torch.all(command[turn & (self._stop_sub == 1), 2] == yaw_rate)
                    and torch.all(command[turn & (self._stop_sub == 2), 2] == -yaw_rate)
                    and torch.all(command[hold] == 0)):
                raise ValueError("Stop-subgroup commands do not match the walk-turn-stop schedule")
        counts = {
            "environments": self.num_envs,
            "standing": int((~moving).sum().item()),
            "pure_forward": int(straight.sum().item()),
            "left_group_moving": int((moving & self._left).sum().item()),
            "right_group_moving": int((moving & self._right).sum().item()),
            "positive_yaw_active": int(left.sum().item()),
            "negative_yaw_active": int(right.sum().item()),
            "turn_window_s": float(self._turn_time_left),
            "ordinary_resample_s": self._ordinary_resample_s,
            "walk_to_stop_unreset": int(self._walk_to_stop),
            "turn_to_stop_unreset": int(self._turn_to_stop),
        }
        if self._stop_counts is not None:
            counts["stop_group_moving"] = int(stop_moving.sum().item())
            counts["stop_walk_active"] = int((stop_moving & (self.time_left > float(self.cfg.resampling_time_range[1]) - self._stop_spec["straight_s"])).sum().item())
            counts["stop_hold_active"] = int((stop_moving & (self.time_left <= self._stop_spec["stop_s"])).sum().item())
            counts["stop_counts"] = {k: list(v) for k, v in self._stop_counts.items()}
        if not after_step and (not counts["left_group_moving"] or not counts["right_group_moving"]):
            raise ValueError("Native command snapshot lacks a signed turn group")
        return counts


class WalkingRouteVelocityCommand(ForwardExposureVelocityCommand):
    """Practice forward walking, path recovery and a gradual stop."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        groups = torch.arange(self.num_envs, device=self.device).remainder(
            cfg.forward_exposure["group_modulus"])
        self._forward = groups < 2
        self._route = groups == 1
        self._route_origin = torch.zeros_like(self.vel_command_b[:, :2])
        self._route_heading = torch.zeros_like(self.vel_command_b[:, 0])

    def _target_speed(self):
        return min(self.cfg.forward_exposure["vx"], self.cfg.ranges.lin_vel_x[1])

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        selected = ids[self._forward[ids] & ~self.is_standing_env[ids]]
        self._route_origin[selected] = self.robot.data.root_pos_w[selected, :2]
        self._route_heading[selected] = self.robot.data.heading_w[selected]
        self.vel_command_b[selected, 0] = self._target_speed()
        self.vel_command_b[selected, 1:] = 0

    def _update_command(self):
        super()._update_command()
        active = self._forward & ~self.is_standing_env
        steering = self._route & active
        cfg = self.cfg.forward_exposure["route_stop"]
        envelope = ((self.time_left - cfg["hold_s"]) / cfg["ramp_s"]).clamp(0, 1)
        forward = self._target_speed()
        offset = self.robot.data.heading_w - self._route_heading
        error = torch.atan2(offset.sin(), offset.cos())
        xy = self.robot.data.root_pos_w[:, :2] - self._route_origin
        cross_track = -self._route_heading.sin() * xy[:, 0] + self._route_heading.cos() * xy[:, 1]
        lateral = -error.sin() * forward - error.cos() * cfg["cross_track_gain"] * cross_track
        yaw = -cfg["heading_gain"] * error
        self.vel_command_b[active, 0] = forward * envelope[active]
        self.vel_command_b[steering, 1] = lateral[steering].clamp(*self.cfg.ranges.lin_vel_y) * envelope[steering]
        self.vel_command_b[steering, 2] = yaw[steering].clamp(*self.cfg.ranges.ang_vel_z) * envelope[steering]

    def audit_forward_commands(self, *, after_step=True):
        active = self._forward & ~self.is_standing_env
        straight = active & ~self._route
        steering = active & self._route
        if not (torch.all(self.command[active, 0] >= 0) and torch.all(self.command[straight, 1:] == 0)):
            raise ValueError("Forward-route samples contain reverse or nonstraight commands")
        if after_step and not torch.all(self.command[self.is_standing_env] == 0):
            raise ValueError("Standing commands are nonzero after command update")
        return {
            "environments": self.num_envs,
            "standing": int(self.is_standing_env.sum().item()),
            "pure_forward": int(straight.sum().item()),
            "forward_route": int(steering.sum().item()),
            "targeted_stopped": int((active & (self.command[:, 0] == 0)).sum().item()),
        }


def install_forward_exposure(cfg, exposure):
    required = {"vx", "group_modulus"}
    allowed = required | {"route_stop", "signed_turn", "ordinary_resample_s", "stop_subgroup"}
    if not required <= set(exposure) or set(exposure) - allowed:
        raise ValueError("Forward exposure requires its nominal speed and group modulus")
    vx, modulus = exposure["vx"], exposure["group_modulus"]
    routes = exposure.get("route_stop")
    lo, hi = cfg.limit_ranges.lin_vel_x if routes is not None else cfg.ranges.lin_vel_x
    if not (type(modulus) is int and modulus >= 3 and math.isfinite(vx) and vx > 0 and lo <= vx <= hi):
        raise ValueError("Invalid forward exposure or speed outside the registered range")
    if cfg.class_type is not UniformVelocityCommand or cfg.heading_command:
        raise ValueError("Forward exposure requires the original body-frame velocity command")
    if routes is not None:
        if (set(routes) != {"heading_gain", "cross_track_gain", "ramp_s", "hold_s"}
                or not all(math.isfinite(v) and v > 0 for v in routes.values())
                or routes["ramp_s"] + routes["hold_s"] >= cfg.resampling_time_range[0]
                or cfg.ranges.lin_vel_x[1] <= 0):
            raise ValueError("Invalid route correction or stopping schedule")
        cfg.class_type = WalkingRouteVelocityCommand
    elif "signed_turn" in exposure:
        turn = exposure["signed_turn"]
        period_lo, period_hi = cfg.resampling_time_range
        turn_fields = {"straight_s", "yaw_rate"} | ({"turn_s"} if "turn_s" in turn else set())
        ordinary = exposure.get("ordinary_resample_s")
        if (set(turn) != turn_fields
                or period_lo != period_hi
                or not 0 < turn["straight_s"] < period_lo
                or not 0 < turn["yaw_rate"] < math.inf
                or ("turn_s" in turn and not 0 < turn["turn_s"] < period_lo - turn["straight_s"])
                or (ordinary is not None and not 0 < float(ordinary) <= period_lo)):
            raise ValueError("Invalid signed turn timing or yaw rate")
        yaw_lo, yaw_hi = cfg.ranges.ang_vel_z
        if not (yaw_lo <= -turn["yaw_rate"] and turn["yaw_rate"] <= yaw_hi):
            raise ValueError("Signed turn yaw exceeds the restored command range")
        stop = exposure.get("stop_subgroup")
        if stop is not None:
            if (set(stop) != {"group", "submodulus", "straight_s", "turn_s", "stop_s", "hold_s"}
                    or type(stop["group"]) is not int or not 2 <= stop["group"] < modulus
                    or type(stop["submodulus"]) is not int or stop["submodulus"] != 3
                    or not all(isinstance(stop[k], (int, float)) and math.isfinite(stop[k])
                               and stop[k] > 0 for k in ("straight_s", "turn_s", "stop_s", "hold_s"))
                    or abs(float(stop["straight_s"]) + float(stop["turn_s"]) + float(stop["stop_s"])
                           - period_hi) > 1e-9
                    or float(stop["hold_s"]) >= float(stop["stop_s"])):
                raise ValueError("Invalid walk-turn-stop subgroup schedule")
        cfg.class_type = SignedTurnVelocityCommand
    else:
        cfg.class_type = ForwardExposureVelocityCommand
    cfg.forward_exposure = dict(exposure)


def install_stop_subgroup(cfg, stop):
    """Register the walk-turn-stop subgroup on top of an identical parent exposure."""
    vx = cfg.forward_exposure.get("vx")
    modulus = cfg.forward_exposure.get("group_modulus")
    period_lo, period_hi = cfg.resampling_time_range
    if (set(stop) != {"group", "submodulus", "straight_s", "turn_s", "stop_s", "hold_s"}
            or type(modulus) is not int
            or type(stop["group"]) is not int or not 2 <= stop["group"] < modulus
            or type(stop["submodulus"]) is not int or stop["submodulus"] != 3
            or not all(isinstance(stop[k], (int, float)) and math.isfinite(stop[k])
                       and stop[k] > 0 for k in ("straight_s", "turn_s", "stop_s", "hold_s"))
            or abs(float(stop["straight_s"]) + float(stop["turn_s"]) + float(stop["stop_s"])
                   - float(period_hi)) > 1e-9
            or float(stop["hold_s"]) >= float(stop["stop_s"])
            or "stop_subgroup" in cfg.forward_exposure):
        raise ValueError("Invalid walk-turn-stop subgroup schedule")
    cfg.forward_exposure["stop_subgroup"] = {k: (int(stop[k]) if k in ("group", "submodulus") else float(stop[k]))
                                             for k in ("group", "submodulus", "straight_s", "turn_s", "stop_s", "hold_s")}
    return {"from": None, "to": dict(cfg.forward_exposure["stop_subgroup"])}


def audit_command_cycle(term, step_dt, seconds=21.0, tol=0.04):
    """Verify the real command term's native resampling cycle before PPO.

    Drives CommandTerm.compute over simulated time (the same per-step path used in
    training) and records every _resample_command call. Confirms: ordinary groups
    expire once near ordinary_resample_s and once per native period (no double
    sample), turn groups expire once per native period (not at the ordinary mark),
    and the turn window starts after the registered straight lead-in.
    """
    dt = float(step_dt)
    steps = int(round(float(seconds) / dt))
    events = []
    clock = [0.0]
    original = term._resample_command

    def wrapped(env_ids):
        ids = torch.as_tensor(env_ids, device=term.device, dtype=torch.long)
        events.append((clock[0], ids.clone()))
        return original(env_ids)

    turn_first = [None]
    snapshots = {}
    snapshot_targets = {"walk": 4.9, "turn": 6.0, "hold": 10.2, "hold_late": 18.2}
    term._resample_command = wrapped
    try:
        for i in range(steps):
            term.compute(dt)
            clock[0] = round((i + 1) * dt, 4)
            if turn_first[0] is None:
                turning = ((term._left | term._right) & ~term.is_standing_env
                           & (term.command[:, 2].abs() > 0))
                if turning.any():
                    turn_first[0] = clock[0]
            for tag, target in snapshot_targets.items():
                if tag not in snapshots and clock[0] >= target:
                    snapshots[tag] = {"t": clock[0], "command": term.command.clone(),
                                      "stop_moving": (term._stop & ~term.is_standing_env).clone(),
                                      "sub": term._stop_sub.clone()}
    finally:
        term._resample_command = original
    moving_before = ~term.is_standing_env.clone()
    stop_counts_before = ({k: list(v) for k, v in term._stop_counts.items()}
                          if term._stop_counts is not None else None)
    stop_schedule_ok = None
    stop_complete_ok = None
    if term._stop.any():
        vx = float(term.cfg.forward_exposure["vx"])
        yaw = float(term.cfg.forward_exposure["signed_turn"]["yaw_rate"])
        masks = snapshots["walk"]
        ms, sub = masks["stop_moving"], masks["sub"]
        walk_cmd = masks["command"]
        turn_cmd = snapshots["turn"]["command"]
        hold_cmd = snapshots["hold"]["command"]
        late_cmd = snapshots["hold_late"]["command"]
        walk_ok = bool(torch.all(walk_cmd[ms, 0] == vx) and torch.all(walk_cmd[ms, 1:] == 0))
        turn_schedule_ok = bool(
            torch.all(turn_cmd[ms, 0] == vx)
            and torch.all(turn_cmd[ms, 1] == 0)
            and torch.all(turn_cmd[ms & (sub == 0), 2] == 0)
            and torch.all(turn_cmd[ms & (sub == 1), 2] == yaw)
            and torch.all(turn_cmd[ms & (sub == 2), 2] == -yaw))
        hold_ok = bool(torch.all(hold_cmd[ms] == 0) and torch.all(late_cmd[ms] == 0))
        stop_schedule_ok = walk_ok and turn_schedule_ok and hold_ok
        stop_complete_ok = bool(
            snapshots["hold_late"]["t"] - snapshots["hold"]["t"] >= 7.5
            and torch.all(hold_cmd[ms] == 0) and torch.all(late_cmd[ms] == 0))
    # Restore a clean, deterministic command state so training diagnostics start from zero.
    try:
        term.reset(torch.arange(term.num_envs, device=term.device))
    except Exception:
        pass
    for attr in ("_walk_to_stop", "_turn_to_stop", "_stop_transitions_since_reset"):
        if hasattr(term, attr):
            setattr(term, attr, 0)
    if hasattr(term, "_prev_cmd"):
        term._prev_cmd = term.command.clone()

    moving = moving_before

    def per_env(mask):
        out = {int(e): [] for e in torch.nonzero(mask & moving).flatten().tolist()}
        for (et, ids) in events:
            for e in ids.tolist():
                if e in out:
                    out[e].append(et)
        return out

    def near(ts, target):
        return [x for x in ts if abs(x - target) <= tol]

    period = float(term.cfg.resampling_time_range[1])
    ordinary_s = float(term._ordinary_resample_s) if term._ordinary_resample_s else period
    ordinary_times = per_env(term._ordinary & ~term._stop)
    turn_times = per_env(term._left | term._right)
    stop_times = per_env(term._stop)
    separate = abs(ordinary_s - period) > 1e-9

    def ordinary_ok(times):
        if not times:
            return False
        ok = True
        for ts in times.values():
            ok &= len(near(ts, period)) == 1
            if separate:
                ok &= len(near(ts, ordinary_s)) == 1
        return ok

    def turn_ok(times):
        if not times:
            return False
        ok = True
        for ts in times.values():
            ok &= len(near(ts, period)) == 1
            if separate:
                ok &= len(near(ts, ordinary_s)) == 0
        return ok

    turn_start = period - float(term._turn_time_left)
    turn_lead_ok = turn_first[0] is not None and abs(turn_first[0] - turn_start) <= dt * 1.5
    stop_resample_ok = None
    stop_counts = None
    if term._stop.any():
        stop_resample_ok = bool(stop_times) and all(
            len(near(ts, period)) == 1 and (not separate or len(near(ts, ordinary_s)) == 0)
            for ts in stop_times.values())
        stop_counts = (stop_counts_before if stop_counts_before is not None
                       else {k: [0, 0, 0] for k in ("trigger", "complete", "early")})
    report = {
        "step_dt": dt, "steps": steps, "period_s": period, "ordinary_s": ordinary_s,
        "turn_start_s": turn_start, "observed_turn_start_s": turn_first[0],
        "ordinary_envs": len(ordinary_times), "turn_envs": len(turn_times),
        "ordinary_ok": ordinary_ok(ordinary_times), "turn_ok": turn_ok(turn_times),
        "turn_lead_ok": turn_lead_ok,
    }
    if term._stop.any():
        report.update({"stop_envs": len(stop_times), "stop_resample_ok": stop_resample_ok,
                       "stop_schedule_ok": stop_schedule_ok, "stop_complete_ok": stop_complete_ok,
                       "stop_counts": stop_counts,
                       "stop_ok": bool(stop_resample_ok and stop_schedule_ok and stop_complete_ok)})
    report["ok"] = bool(report["ordinary_ok"] and report["turn_ok"] and report["turn_lead_ok"]
                        and report.get("stop_ok", True))
    return report
