"""O4 privileged-observation wrapper: observation = base observation + qvel.

The base env stays qpos-only; this wrapper concatenates the simulator qvel into
the observation so models trained on the O4 datasets (obs = qpos+qvel) can be
evaluated closed-loop. Restore semantics are unchanged (the base restore already
writes qvel from the recorded sim state).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


class QvelObsEnv:
    """Delegate everything to the base env; expose obs = base_obs ++ qvel."""

    def __init__(self, base):
        self._base = base
        b = base
        while hasattr(b, "_base"):
            b = b._base
        self._inner = b
        self._nv = b._data.qvel.shape[0]
        base_obs = base.spec.obs_dim
        from types import SimpleNamespace
        self.spec = SimpleNamespace(
            env_id=base.spec.env_id,
            obs_dim=base_obs + self._nv,
            action_dim=base.spec.action_dim,
            action_low=base.spec.action_low,
            action_high=base.spec.action_high,
            max_episode_steps=getattr(base.spec, "max_episode_steps", None),
        )
        self._env_kind = getattr(base, "_env_kind", None)

    def reset(self, seed=None, **kw):
        return self._base.reset(seed=seed, **kw)

    def step(self, action):
        return self._base.step(action)

    def get_state(self) -> np.ndarray:
        base_state = self._base.get_state()
        qv = np.asarray(self._inner._data.qvel, np.float32).reshape(-1)
        return np.concatenate([np.asarray(base_state, np.float32).reshape(-1), qv])

    def check_success(self, state, goal):
        # native metric uses the BASE observation dims (first obs_dim entries)
        base_state = np.asarray(state, np.float64).reshape(-1)[: self._base.spec.obs_dim]
        base_goal = np.asarray(goal, np.float64).reshape(-1)[: self._base.spec.obs_dim]
        return self._base.check_success(base_state, base_goal)

    @property
    def observation_mask_indices(self):
        return getattr(self._base, "observation_mask_indices", ())

    def __getattr__(self, name):  # delegate the rest (render, _model, _data, ...)
        return getattr(self._base, name)
