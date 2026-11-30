"""Failure-mode checks for the new action contract; not simulator readiness."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/f1_rl_lab"))
from f1_rl_lab.action_limits import action_source_binding, position_clip_contract, verify_runtime_action_contract
from f1_rl_lab.contract import load_contract
from f1_rl_lab.continuation import apply_delta
from f1_rl_lab.interface import ActorHistory, joint_targets


class ActionLimitTests(unittest.TestCase):
    def setUp(self):
        self.contract = load_contract()
        self.clip = position_clip_contract(self.contract)

    def test_both_limit_boundaries_and_interior_match_torch_processed_positions(self):
        for raw in (np.zeros(29, dtype=np.float32), np.full(29, -100, dtype=np.float32),
                    np.full(29, 100, dtype=np.float32), np.linspace(-4, 4, 29, dtype=np.float32)):
            original = raw.copy()
            unbounded = np.array(self.contract["default_joint_pos"]) + raw * self.contract["action_scale"]
            np.testing.assert_array_equal(joint_targets(raw, self.contract), unbounded)
            expected = torch.clamp(torch.tensor(raw) * self.contract["action_scale"]
                                   + torch.tensor(self.contract["default_joint_pos"]),
                                   min=torch.tensor(self.clip["lower"]), max=torch.tensor(self.clip["upper"]))
            np.testing.assert_allclose(joint_targets(raw, self.contract, self.clip), expected.numpy(), rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(raw, original)

    def test_raw_last_action_history_is_preserved_when_targets_saturate(self):
        raw = np.full(29, 100, dtype=np.float32)
        clipped = joint_targets(raw, self.contract, self.clip)
        self.assertTrue(np.all(clipped <= self.clip["upper"]))
        terms = {term["name"]: np.zeros(term["dim"], dtype=np.float32)
                 for term in self.contract["observation_terms"]}
        terms["last_action"] = raw
        observation = ActorHistory(self.contract).push(terms)
        np.testing.assert_array_equal(observation[-5 * 29:].reshape(5, 29), np.tile(raw, (5, 1)))

    def test_changed_joint_order_or_limits_are_rejected(self):
        for key in ("joint_names", "lower", "upper"):
            wrong = copy.deepcopy(self.clip)
            wrong[key] = wrong[key][::-1]
            if wrong == self.clip:
                wrong[key][0] += 0.1
            with self.assertRaises(ValueError):
                joint_targets(np.zeros(29), self.contract, wrong)

    def test_v2_execution_source_binding_rejects_stale_code_and_keeps_legacy_rule(self):
        verify_runtime_action_contract({"action_clip": None}, self.contract, ROOT)
        runtime = {"format": "f1_fullbody_runtime_v2", "action_clip": self.clip,
                   "action_interface_sources": action_source_binding(ROOT)}
        verify_runtime_action_contract(runtime, self.contract, ROOT)
        runtime["action_interface_sources"][next(iter(runtime["action_interface_sources"]))] = "stale"
        with self.assertRaisesRegex(ValueError, "source binding"):
            verify_runtime_action_contract(runtime, self.contract, ROOT)

    def test_continuation_changes_only_native_target_clip_not_parent_rewards(self):
        parent = json.loads((ROOT / "configs/training_delta.json").read_text(encoding="utf-8"))["parent_reward_weights"]
        rewards = {name: NS(weight=weight) for name, weight in parent.items()}
        rewards["gait"].weight = .5
        rewards["track_ang_vel_z"].params = {"std": .5}
        env = NS(rewards=NS(**rewards), actions=NS(JointPositionAction=NS(clip=None)),
                 commands=NS(base_velocity=NS(ranges=NS())))
        delta = {"reward_override": {"gait": {"from": .5, "to": 1.}},
                 "reward_param_override": {"track_ang_vel_z": {"std": {"from": .5, "to": .1}}},
                 "parent_reward_weights": parent, "resume_command_ranges": {"lin_vel_x": [-.5, 1.]},
                 "action_postprocessing_override": {"parent_action_clip": None, "to": self.clip}}
        result = apply_delta(env, delta)
        self.assertEqual(result["reward_weights_after"], parent)
        self.assertEqual(env.actions.JointPositionAction.clip,
                         {name: (lo, hi) for name, lo, hi in zip(self.clip["joint_names"], self.clip["lower"], self.clip["upper"])})
        with self.assertRaises(ValueError):
            apply_delta(env, delta)


    def test_runtime_v6_loaded_foot_and_standing_coexist_and_r41_backward_compatible(self):
        from f1_rl_lab.contract import sha256
        from f1_rl_lab.foot_posture import LOADED_LATERAL_TILT_FORMULAS
        agg = "positive_world_fz_moving"
        feet = ["left_ankle_roll", "right_ankle_roll"]
        ankles = [f"{s}_ankle_{a}_joint" for s in ("left", "right") for a in ("pitch", "roll")]
        ids = [self.contract["model_joint_names"].index(n) for n in ankles]
        foot = "source/f1_rl_lab/f1_rl_lab/foot_posture.py"
        stand = "source/f1_rl_lab/f1_rl_lab/standing_smoothness.py"

        def runtime(with_standing):
            obj = {"contact_lateral_tilt": {"aggregation": agg, "formula": LOADED_LATERAL_TILT_FORMULAS[agg],
                                            "function": "feet_loaded_lateral_tilt", "command_name": "base_velocity",
                                            "asset_body_names": feet, "sensor_body_names": feet},
                   "custom_reward_sources": {foot: sha256(ROOT / foot)}}
            if with_standing:
                obj["custom_reward_sources"][stand] = sha256(ROOT / stand)
                obj["zero_command_ankle_action_rate_l2"] = {"ankle_joint_names": ankles, "ankle_action_ids": ids,
                                                            "gate": "all(command_vx,command_vy,command_wz)==0"}
            return {"format": "f1_fullbody_runtime_v6", "action_clip": None, "action_input_projection": None,
                    "action_interface_sources": action_source_binding(ROOT, projection=True), "training_objective": obj}

        verify_runtime_action_contract(runtime(False), self.contract, ROOT)  # original r41 checkpoint
        verify_runtime_action_contract(runtime(True), self.contract, ROOT)   # both terms in one v6 checkpoint
        bad = runtime(True)
        bad["training_objective"]["zero_command_ankle_action_rate_l2"]["ankle_action_ids"] = ids[::-1]
        with self.assertRaisesRegex(ValueError, "Loaded-foot runtime_v6"):
            verify_runtime_action_contract(bad, self.contract, ROOT)

    def test_runtime_v6_stop_subgroup_exposure_is_bound_to_delta(self):
        from f1_rl_lab.contract import sha256
        from f1_rl_lab.foot_posture import LOADED_LATERAL_TILT_FORMULAS
        agg = "positive_world_fz_moving"
        feet = ["left_ankle_roll", "right_ankle_roll"]
        source = "source/f1_rl_lab/f1_rl_lab/command_exposure.py"
        foot = "source/f1_rl_lab/f1_rl_lab/foot_posture.py"
        delta = json.loads((ROOT / "configs/training_delta.json").read_text(encoding="utf-8"))

        def runtime(stop_delta):
            exposure = {**delta["forward_exposure"], "source_sha256": sha256(ROOT / source)}
            if stop_delta is not None:
                exposure["stop_subgroup"] = stop_delta
            obj = {"contact_lateral_tilt": {"aggregation": agg, "formula": LOADED_LATERAL_TILT_FORMULAS[agg],
                                            "function": "feet_loaded_lateral_tilt", "command_name": "base_velocity",
                                            "asset_body_names": feet, "sensor_body_names": feet},
                   "custom_reward_sources": {foot: sha256(ROOT / foot)},
                   "command_sampling": {"forward_exposure": exposure}}
            return {"format": "f1_fullbody_runtime_v6", "action_clip": None, "action_input_projection": None,
                    "action_interface_sources": action_source_binding(ROOT, projection=True),
                    "training_objective": obj}

        verify_runtime_action_contract(runtime(delta["stop_subgroup"]), self.contract, ROOT)
        bad = runtime(dict(delta["stop_subgroup"], hold_s=10.0))
        with self.assertRaisesRegex(ValueError, "Walk-turn-stop subgroup"):
            verify_runtime_action_contract(bad, self.contract, ROOT)
        with self.assertRaisesRegex(ValueError, "registered state"):
            verify_runtime_action_contract(runtime(None), self.contract, ROOT)


if __name__ == "__main__":
    unittest.main()
