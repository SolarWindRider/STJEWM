"""Regressions for the closed-loop evaluation protocol (2026-11-24 LeWM audit).

Covers the three fixes that followed the audit:
  * CEM proposes in standardised action space at the data's action scale (not N(0, 1) in native units);
  * `predict` is read as one-step-ahead with a context that grows inside the rollout, and plan steps
    may bundle several raw actions (frame skip);
  * success is judged at ANY step of the budget, and simulator init states are restored with their
    recorded velocities.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from code.core.cem import CEM, make_native_action_predict_hook, uniform_action_stats
from code.core.encode import encode_history, encode_obs
from code.data.base import WindowDataset, WindowSpec
from code.core.envs.base import BaseEnv, EnvSpec
from code.eval import closed_loop as CL


def _recording_model(seen):
    """Latent = state; records every (context tokens, aligned actions) the planner feeds it."""

    class _Model(torch.nn.Module):
        action_dim = 1

        def forward(self, obs, action):
            return {"emb": obs}

        def predict(self, ctx_emb, ctx_act):
            seen.append((ctx_emb.detach().clone(), ctx_act.detach().clone()))
            return ctx_emb + ctx_act[..., :1]

    return _Model()


class CEMProtocolTests(unittest.TestCase):
    def test_proposals_follow_the_data_action_scale_and_stay_inside_the_bounds(self):
        seen = []
        cem = CEM(_recording_model(seen), action_dim=1, horizon=3, n_samples=2000, n_elites=30, n_iters=1,
                  device="cpu", action_mean=[0.0], action_std=[0.21],
                  action_low=[-100.0], action_high=[100.0])
        plan = cem.plan(torch.zeros(1), torch.ones(1))
        first = seen[0][1][:, 0, 0]                       # first iteration, first plan step
        self.assertAlmostEqual(float(first.std()), 0.21, delta=0.02)
        tight = CEM(_recording_model([]), action_dim=1, horizon=3, n_samples=2000, n_elites=30, n_iters=1,
                    device="cpu", action_mean=[0.0], action_std=[0.21], action_low=[-0.1], action_high=[0.1])
        tight.plan(torch.zeros(1), torch.ones(1))
        self.assertLessEqual(float(tight.low[0]), -0.1)
        self.assertEqual(tuple(plan.shape), (3, 1))

    def test_needs_action_statistics_or_bounds(self):
        with self.assertRaises(ValueError):
            CEM(_recording_model([]), action_dim=1, device="cpu")
        mean, std = uniform_action_stats([-1.0, -2.0], [1.0, 2.0])
        np.testing.assert_allclose(mean, [0.0, 0.0])
        np.testing.assert_allclose(std, [2 / np.sqrt(12), 4 / np.sqrt(12)])

    def test_context_grows_inside_the_rollout_and_actions_stay_aligned(self):
        seen = []
        cem = CEM(_recording_model(seen), action_dim=2, horizon=5, n_samples=4, n_elites=2, n_iters=1,
                  history_size=3, device="cpu", action_low=[-1.0, -1.0], action_high=[1.0, 1.0])
        z0, z_goal = torch.randn(2, 3), torch.randn(3)
        torch.manual_seed(0)
        cem.plan(z0, z_goal)
        first_rollout = seen[:5]                          # 5 plan steps of the first cost evaluation
        widths = [ctx.shape[1] for ctx, _ in first_rollout]
        self.assertEqual(widths, [1, 2, 3, 3, 3])
        n = first_rollout[0][1].shape[0]
        torch.testing.assert_close(first_rollout[0][0], z0[-1:].expand(n, 1, 3))
        acts = [act for _, act in first_rollout]
        # token k is paired with the action of step k: consecutive windows overlap on the shared steps
        torch.testing.assert_close(acts[1][:, :1], acts[0])            # a0
        torch.testing.assert_close(acts[2][:, :2], acts[1])            # a0, a1
        torch.testing.assert_close(acts[3][:, :2], acts[2][:, 1:])     # a1, a2
        torch.testing.assert_close(acts[4][:, :2], acts[3][:, 1:])     # a2, a3
        for (ctx_t, _), (ctx_next, _) in zip(first_rollout, first_rollout[1:]):    # ... and on the shared latents
            L = min(ctx_t.shape[1], ctx_next.shape[1] - 1)
            torch.testing.assert_close(ctx_next[:, :L], ctx_t[:, -L:])

    def test_action_block_bundles_and_pads_each_raw_action(self):
        seen = []
        hook = make_native_action_predict_hook(4, [-1.0, -1.0], [1.0, 1.0], "cpu", None, action_block=3)
        hook(_recording_model(seen), torch.zeros(2, 1, 1), torch.tensor([[[0.1, 0.2, 5.0, -0.3, 0.4, 0.0]]]).repeat(2, 1, 1))
        got = seen[-1][1]
        self.assertEqual(tuple(got.shape), (2, 1, 12))    # 3 raw actions, each padded 2 -> 4
        torch.testing.assert_close(got[0, 0, 2:4], torch.zeros(2))
        torch.testing.assert_close(got[0, 0, 4], torch.tensor(1.0))     # clamped to the bound
        self.assertEqual(CEM(_recording_model([]), action_dim=2, device="cpu", action_low=[-1, -1],
                             action_high=[1, 1], action_block=3).step_dim, 6)


class _ScalarEnv(BaseEnv):
    """x' = x + a on [0, 1]; success when |x - goal| < 0.05."""

    def __init__(self):
        super().__init__()
        self.spec = EnvSpec(env_id="toy/scalar", obs_dim=1, action_dim=1,
                            action_low=np.array([-0.2], np.float32), action_high=np.array([0.2], np.float32),
                            obs_keys=("state",), max_episode_steps=100)
        self._success_tol = 0.05
        self.x, self.visited = 0.0, []

    def reset(self, seed=None, **kwargs):
        self.x, self.visited = 0.0, []
        return {"state": self.get_state()}

    def restore_state(self, state, sim_state):
        self.x, self.visited = float(state[0]), [float(state[0])]

    def step(self, action):
        self.x = float(np.clip(self.x + float(np.asarray(action).reshape(-1)[0]), 0.0, 1.0))
        self.visited.append(self.x)
        return {"state": self.get_state()}, 0.0, False, {}

    def get_state(self):
        return np.array([self.x], np.float32)

    def check_success(self, state, goal_state):
        d = abs(float(state[0]) - float(goal_state[0]))
        return d < self._success_tol, d


class _ControllableModel(torch.nn.Module):
    """z' = z + a: with the right actions any goal is reachable."""
    action_dim = 1

    def forward(self, obs, action):
        return {"emb": obs}

    def predict(self, ctx_emb, ctx_act):
        return ctx_emb + ctx_act


class _DriftingModel(_ControllableModel):
    """z' = z + 0.05 whatever the action: the trajectory passes through every point it crosses."""

    def predict(self, ctx_emb, ctx_act):
        return ctx_emb + 0.05


class _DriftingEnv(_ScalarEnv):
    """x' = x + 0.05 whatever the action: the trajectory crosses every point on its way."""

    def __init__(self):
        super().__init__()
        self._success_tol = 0.02

    def step(self, action):
        self.x = float(np.clip(self.x + 0.05, 0.0, 1.0))
        self.visited.append(self.x)
        return {"state": self.get_state()}, 0.0, False, {}


def _npz(path, obs, actions, dones):
    np.savez(path, observations=np.asarray(obs, np.float32).reshape(len(obs), 1, -1),
             actions=np.asarray(actions, np.float32).reshape(len(actions), 1, -1),
             next_observations=np.asarray(obs, np.float32).reshape(len(obs), 1, -1), dones=np.asarray(dones, np.int32)[:, None],
             rewards=np.zeros((len(obs), 1), np.float32))
    return str(path)


class ClosedLoopProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_success_counts_at_any_step_of_the_budget(self):
        # one 28-row episode -> exactly one window: init 0.0, goal = obs[25] = 0.30
        obs = 0.012 * np.arange(28)
        path = _npz(Path(self.tmp.name) / "drift.npz", obs, np.linspace(-0.2, 0.2, 28), [0] * 27 + [1])
        res = CL.eval_closed_loop(_DriftingModel(), _DriftingEnv(), path, n_episodes=1, n_seeds=1, cem_samples=50,
                                  cem_elites=10, cem_iters=2, horizon=5, eval_budget=10, goal_offset=25,
                                  history_size=1, device="cpu")
        ep = res.per_episode[0]
        self.assertTrue(ep["env_success"])                          # reached 0.30 at step 6
        self.assertFalse(ep["env_success_final"])                    # but ended at 0.5
        self.assertEqual(ep["first_success_step"], 6)
        self.assertEqual(ep["actions_taken"], 10)
        self.assertEqual(res.success_rate_env, 1.0)
        self.assertEqual(res.success_rate_env_final, 0.0)
        self.assertEqual(res.protocol["success_rule"], "env-native success at ANY step within the eval budget")

    def test_controllable_model_reaches_the_goal_and_the_active_filter_keeps_far_goals(self):
        rng = np.random.default_rng(0)
        x, xs, acts = 0.5, [], []
        for _ in range(400):                               # reflecting random walk inside [0.2, 0.8]
            a = rng.uniform(-0.05, 0.05)
            if not 0.2 <= x + a <= 0.8:
                a = -a
            x = x + a
            xs.append(x)
            acts.append(a)
        obs, actions = np.array(xs), np.array(acts)
        path = _npz(Path(self.tmp.name) / "walk.npz", obs, actions, [0] * 399 + [1])
        kwargs = dict(n_episodes=6, n_seeds=1, cem_samples=300, cem_elites=30, cem_iters=10, horizon=25,
                      eval_budget=25, goal_offset=25, history_size=1, device="cpu")
        res = CL.eval_closed_loop(_ControllableModel(), _ScalarEnv(), path, **kwargs)
        self.assertEqual(res.success_rate_env, 1.0)                 # every sampled goal is reached
        self.assertEqual(res.success_rate_env_final, 1.0)
        self.assertEqual(res.protocol["cem_proposal"]["statistics"], "evaluation_dataset")
        cache = Path(self.tmp.name) / "cache"
        filtered = CL.eval_closed_loop(_ControllableModel(), _ScalarEnv(), path, active_goal_disp=2.0,
                                       active_goal_cache=str(cache), **kwargs)
        info = filtered.protocol["active_goal_filter"]
        self.assertEqual(info["protocol"], "active_motion_goal_v2_anytime")
        self.assertGreaterEqual(info["n_qualifying"], 6)            # goals >= 0.1 away, not reached by standing still
        self.assertEqual(filtered.success_rate_env, 1.0)
        self.assertTrue((cache / Path(info["cache"]).name).exists())

    def test_window_dataset_exposes_per_row_simulator_state(self):
        ds = WindowDataset(np.arange(40, dtype=np.float32)[:, None], np.zeros((40, 1), np.float32),
                           WindowSpec(obs_dim=1, action_dim=1, history_size=1, goal_offset=3),
                           init_extra={"qvel": np.arange(40, dtype=np.float32)[:, None] * 2})
        item = ds[5]
        self.assertEqual(float(item["init_qvel"][0]), 10.0)
        self.assertEqual(float(item["init_state"][0]), 5.0)
        with self.assertRaises(ValueError):
            WindowDataset(np.zeros((40, 1)), np.zeros((40, 1)), WindowSpec(1, 1), init_extra={"qvel": np.zeros((3, 1))})

    def test_simulator_state_restore_requires_and_replays_recorded_velocities(self):
        from code.core.envs.dmc_env import DMCStateEnv
        env = DMCStateEnv("cartpole")
        env.reset(seed=0)
        qpos = env.get_state()
        with self.assertRaisesRegex(ValueError, "recorded velocities"):
            CL._set_env_state(env, qpos)
        CL._set_env_state(env, qpos, sim_state={"qvel": np.array([0.3, -0.7], np.float32)})
        np.testing.assert_allclose(env._data.qvel, [0.3, -0.7], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "dims"):
            CL._set_env_state(env, qpos, sim_state={"qvel": np.array([0.3], np.float32)})

    def test_reacher_goal_compares_joint_angles_and_supports_the_active_filter(self):
        from code.core.envs.reacher_env import JOINT_TOL, ReacherEnv
        env = ReacherEnv()
        self.assertEqual(env._success_tol, JOINT_TOL)
        ok, dist = env.check_success([0.0, 0.0, 1.0, 1.0], [0.03, 0.04, 1.0, 1.0])
        self.assertTrue(ok)
        self.assertAlmostEqual(dist, 0.05 / np.sqrt(2))
        # the target site is not part of the goal: only the joint angles are compared
        ok, dist = env.check_success([0.0, 0.0, 1.0, 1.0], [0.0, 0.0, -1.0, -1.0])
        self.assertTrue(ok)
        self.assertEqual(dist, 0.0)
        ok, _ = env.check_success([0.0, 0.0, 1.0, 1.0], [0.06, 0.06, 1.0, 1.0])
        self.assertFalse(ok)

    def test_floor_driver_env_filter_accepts_dataset_and_closed_loop_names(self):
        from code.scripts.extra_closed_loop_evals import entry_names
        entry = {"env_id": "cartpole_2d"}
        self.assertEqual(entry_names(entry), ("cartpole_2d", "cartpole", "cartpole_2d"))
        self.assertEqual(entry_names({"env_id": "cheetah_velhidden"}),
                         ("cheetah_velhidden", "cheetah_qpos_masked", "cheetah_qpos_masked"))
        self.assertEqual(entry_names({"env_id": "reacher"}), ("reacher", "reacher", "reacher"))
        self.assertTrue({"cartpole"} & set(entry_names(entry)))      # the closed-loop name the v4 grid uses
        self.assertFalse({"pendulum"} & set(entry_names(entry)))


class RecordedRolloutReplayTest(unittest.TestCase):
    def test_recorded_actions_replay_the_recorded_trajectory_on_locomotion_envs(self):
        manifest = Path("/home/lx/snn/data/dm_control/eval_fullstate/manifest.json")
        if not manifest.exists():
            self.skipTest("full-state evaluation rollouts not collected")
        from code.core.envs.dmc_env import DMCStateEnv
        kinds = {"walker": "walker", "hopper": "hopper", "humanoid": "humanoid", "quadruped": "quadruped"}
        for env_id, kind in kinds.items():
            entry = json.loads(manifest.read_text())[env_id]
            d = np.load(entry["path"])
            env, rng = DMCStateEnv(kind), np.random.default_rng(0)
            counts = np.cumsum(np.concatenate([[0], d["dones"].reshape(-1).astype(bool)]))
            starts = np.arange(len(counts) - 26)
            idx = rng.choice(starts[counts[starts + 25] - counts[starts] == 0], size=64, replace=False)   # within one episode
            env.reset(seed=0)
            worst = 0.0
            for i in idx:
                CL._set_env_state(env, d["observations"][i, 0], sim_state={k: d[k][i, 0] for k in ("qvel", "act", "qacc_warmstart")})
                for t in range(25):
                    env.step(d["actions"][i + t, 0])
                goal = d["observations"][i + 25, 0]
                ok, _ = env.check_success(env.get_state(), goal)
                worst = max(worst, 0.0 if ok else 1.0)
                self.assertTrue(ok, f"{env_id}: recorded actions no longer reach the recorded goal at row {i}")
            self.assertEqual(worst, 0.0)


if __name__ == "__main__":
    unittest.main()
